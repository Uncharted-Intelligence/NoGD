"""Apply and reverse a sparse stock-Qwen3 architecture expansion."""
import json
import math
import os
from pathlib import Path
import shutil
import struct
import tempfile

from . import checkpoint as cp
from .errors import DependencyMissing
from .width_patch import digest, payload

SCHEMA = "nogd.qwen3-architecture.patch.v1"
EXPONENT_MASK = {"BF16": 0x7F80, "F16": 0x7C00, "F32": 0x7F800000}


def _np():
    try:
        import numpy as np
    except ModuleNotFoundError as error:
        raise DependencyMissing("numpy", "analysis") from error
    return np


def _zip_strict(left, right):
    left = list(left)
    right = list(right)
    if len(left) != len(right):
        raise ValueError("Architecture patch shape lengths differ")
    return zip(left, right)


def read_payload(root, record):
    data = cp.child(root, record["file"]).read_bytes()
    if digest(data) != record["sha256"]:
        raise ValueError("Architecture patch payload hash mismatch")
    return data


def array(raw, shape, dtype):
    if dtype not in EXPONENT_MASK:
        raise ValueError("Architecture patches require BF16, F16 or F32 tensors")
    return _np().frombuffer(raw, dtype=f"<u{cp.WIDTH[dtype]}").reshape(shape)


def slices(bounds):
    return tuple(slice(start, stop) for start, stop in bounds)


def prefix(shape):
    return tuple(slice(0, length) for length in shape)


def complementary_boxes(before, after):
    """Partition coordinates outside the inherited rectangular prefix."""
    for axis, (old, new) in enumerate(_zip_strict(before, after)):
        if old < new:
            bounds = [[0, d] for d in before[:axis]] + [[old, new]] + [[0, d] for d in after[axis+1:]]
            if all(start < stop for start, stop in bounds):
                yield bounds


def encode_box(root, name, data, bounds, dtype):
    np = _np()
    flat = data[slices(bounds)].ravel()
    positions = np.flatnonzero(flat)
    if not len(positions):
        return None
    if flat.size > 2**32:
        raise ValueError("Architecture patch region exceeds its sparse index width")
    values = flat[positions]
    mask = EXPONENT_MASK[dtype]
    if np.any((values & mask) == mask):
        raise ValueError("Nonfinite architecture patch coefficients")
    return dict(bounds=bounds, indices=payload(root, name + ".indices", positions.astype("<u4").tobytes()),
                values=payload(root, name + ".values", values.tobytes()))


def storage_dtype(name, before, shape):
    if before is None:
        return "F32"
    if len(shape) == 1 and name.endswith("norm.weight") and list(shape) != before["shape"]:
        return "F32"
    return before["dtype"]


def inherited(source, patch, name, before, stored, dtype, label):
    if before is None:
        return None, None, [0] * stored.ndim
    shape = before["shape"]
    if len(shape) != stored.ndim or any(a > b for a, b in _zip_strict(shape, stored.shape)):
        raise ValueError("Architecture patch cannot shrink or change the rank of inherited weights")
    original = cp.tensor_bytes(source, name, {name: before})
    metadata = dict(shape=shape, dtype=before["dtype"], sha256=digest(original))
    if dtype == before["dtype"] and stored[prefix(shape)].tobytes() == original:
        return metadata, None, shape
    if len(shape) != 1 or not name.endswith("norm.weight"):
        raise ValueError("Architecture patch changed inherited coefficients outside a normalization vector")
    return metadata, payload(patch, label + ".original", original), [0]


def encode_tensor(source, patch, tensor, index, entry):
    from .teach_width import raw
    old, new, info, filename = entry
    dtype = storage_dtype(old, info, tensor.shape)
    raw_data = raw(tensor, dtype)
    stored = array(raw_data, tensor.shape, dtype)
    label = f"tensor-{index:04d}"
    before, restoration, shape = inherited(source, patch, old, info, stored, dtype, label)
    boxes = [encode_box(patch, f"{label}-{i}", stored, bound, dtype)
             for i, bound in enumerate(complementary_boxes(shape, stored.shape))]
    after = dict(shape=list(stored.shape), dtype=dtype, sha256=digest(raw_data))
    return dict(original=old, expanded=new, shard=filename, before=before, after=after,
                restore=restoration, boxes=[item for item in boxes if item])


def restored(patch, record, raw):
    recovery = record["restore"]
    if recovery is not None:
        return read_payload(patch, recovery)
    layout = record["after"]
    data = array(raw, layout["shape"], layout["dtype"])
    return data[prefix(record["before"]["shape"])].tobytes()


def expand_box(patch, result, box, dtype):
    np = _np()
    limits = box["bounds"]
    if len(limits) != result.ndim or any(not 0 <= a < b <= n for (a, b), n in _zip_strict(limits, result.shape)):
        raise ValueError("Invalid sparse architecture patch bounds")
    view = result[slices(limits)]
    indices = np.frombuffer(read_payload(patch, box["indices"]), dtype="<u4")
    values = array(read_payload(patch, box["values"]), [len(indices)], dtype)
    if len(indices) and (int(indices[-1]) >= view.size or np.any(indices[1:] <= indices[:-1])):
        raise ValueError("Invalid sparse architecture patch indices")
    view.flat[indices] = values


def expanded(patch, record, raw):
    np = _np()
    target = record["after"]
    dtype, shape = target["dtype"], target["shape"]
    result = np.zeros(shape, dtype=f"<u{cp.WIDTH[dtype]}")
    before = record["before"]
    if before is not None and record["restore"] is None:
        inherited_data = array(raw, before["shape"], before["dtype"])
        result[prefix(before["shape"])] = inherited_data
    for box in record["boxes"]:
        expand_box(patch, result, box, dtype)
    return result.tobytes()


def physical_layout(tensors, names, state, tied):
    if names.keys() != tensors.keys() or len(set(names.values())) != len(names):
        raise ValueError("Expanded checkpoint must map every original tensor exactly once")
    ordered = sorted(tensors, key=lambda key: (tensors[key]["file"], tensors[key]["data_offsets"][0]))
    root_shard = tensors[ordered[0]]["file"]
    missing = set(names.values()) - state.keys()
    if missing:
        raise ValueError("Expanded checkpoint omits inherited tensors")
    entries = [(name, names[name], tensors[name], tensors[name]["file"]) for name in ordered]
    new = state.keys() - names.values()
    if tied:
        new -= {"lm_head.weight"}
    if any(not name.startswith("model.layers.") for name in new):
        raise ValueError("Unsupported extra tensors in the expanded Qwen3 model")
    return entries + [(None, name, None, root_shard) for name in sorted(new)]


def shard_header(metadata, members):
    layout = {}
    if "__metadata__" in metadata:
        layout["__metadata__"] = metadata["__metadata__"]
    offset = 0
    for member in members:
        spec = member["after"]
        end = offset + math.prod(spec["shape"]) * cp.WIDTH[spec["dtype"]]
        layout[member["expanded"]] = dict(dtype=spec["dtype"], shape=spec["shape"], data_offsets=[offset, end])
        offset = end
    data = json.dumps(layout, separators=(",", ":")).encode()
    data += b" " * ((-len(data)) % 8)
    return struct.pack("<Q", len(data)) + data


def file_bindings(source, patch, records, config):
    files = []
    for index, name in enumerate(sorted({r["shard"] for r in records})):
        old_header, stop = cp.header(cp.child(source, name))
        with cp.child(source, name).open("rb") as stream:
            before = stream.read(stop)
        after = shard_header(old_header, [r for r in records if r["shard"] == name])
        files.append(file_record(patch, name, f"header-{index:02d}", before, after, "shard"))
    settings = {"config.json": config}
    index_path = cp.child(source, "model.safetensors.index.json")
    if index_path.is_file():
        index = json.loads(index_path.read_bytes())
        index["weight_map"] = {r["expanded"]: r["shard"] for r in records}
        index.setdefault("metadata", {})["total_size"] = sum(tensor_size(r["after"]) for r in records)
        settings[index_path.name] = index
    for index, (name, data) in enumerate(settings.items()):
        new = (json.dumps(data, indent=2, allow_nan=False) + "\n").encode()
        files.append(file_record(patch, name, f"metadata-{index:02d}", cp.child(source, name).read_bytes(), new, "metadata"))
    return files


def tensor_size(layout):
    return math.prod(layout["shape"]) * cp.WIDTH[layout["dtype"]]


def file_record(patch, name, label, before, after, kind):
    return dict(name=name, kind=kind, before=payload(patch, label + ".before", before),
                after=payload(patch, label + ".after", after))


def write_sparse_tensor(sink, data):
    """Write tensor bytes and represent contiguous zero pages by filesystem holes."""
    np = _np()
    page = 4096
    length = len(data) // page * page
    if length < 16 * page:
        sink.write(data)
        return
    view = memoryview(data)
    words = np.frombuffer(view[:length], dtype=np.uint64).reshape(-1, page // 8)
    occupied = words.any(axis=1)
    start = 0
    for end in [*(np.flatnonzero(occupied[1:] != occupied[:-1]) + 1), len(occupied)]:
        if occupied[start]:
            sink.write(view[start * page:end * page])
        else:
            sink.seek(int((end - start) * page), os.SEEK_CUR)
        start = end
    sink.write(view[length:])


def shard(source, target, patch, entry, tensors, records, reverse):
    members = [r for r in records if r["shard"] == entry["name"] and (not reverse or r["original"] is not None)]
    read_side, write_side = ("after", "before") if reverse else ("before", "after")
    restore = restored if reverse else expanded
    with target.open("xb") as sink:
        sink.write(read_payload(patch, entry[write_side]))
        for row in members:
            name = row["expanded" if reverse else "original"]
            raw = cp.tensor_bytes(source, name, tensors) if name is not None else b""
            if name is not None and digest(raw) != row[read_side]["sha256"]:
                raise ValueError("Architecture patch input tensor digest mismatch")
            output = restore(patch, row, raw)
            if digest(output) != row[write_side]["sha256"]:
                raise ValueError("Architecture patch reconstructed tensor digest mismatch")
            write_sparse_tensor(sink, output)
        sink.truncate(sink.tell())


def materialize(source, target, patch, manifest, identity, reverse):
    tensors = cp.inventory(source)
    files = {entry["name"]:entry for entry in manifest["files"]}
    target.mkdir()
    side = "before" if reverse else "after"
    for name in identity["files"]:
        destination = cp.relative_child(target, name)
        destination.parent.mkdir(parents=True, exist_ok=True)
        entry = files.get(name)
        if entry is None:
            shutil.copyfile(cp.relative_child(source, name), destination)
        elif entry["kind"] == "metadata":
            destination.write_bytes(read_payload(patch, entry[side]))
        elif entry["kind"] == "shard":
            shard(source, destination, patch, entry, tensors, manifest["tensors"], reverse)
        else:
            raise ValueError("Invalid architecture patch file record")
    if cp.fingerprint(source) != identity:
        raise ValueError("Checkpoint changed during architecture patch operation")
    return cp.fingerprint(target)


def build(source, output, names, state, config, hypothesis):
    """Store sparse changes, then bind the exact independently reopened target checkpoint."""
    source = Path(source).resolve()
    output = cp.new_directory(output, source)
    identity, tensors = cp.fingerprint(source), cp.inventory(source)
    native = json.loads(cp.child(source, "config.json").read_bytes())
    if any(c.get("model_type") != "qwen3" or c.get("quantization_config") for c in (native, config)):
        raise ValueError("Architecture patches require stock unquantized Qwen3")
    entries = physical_layout(tensors, names, state, config.get("tie_word_embeddings", False))
    with tempfile.TemporaryDirectory(prefix=".nogd-architecture-", dir=output.parent) as temporary:
        patch = Path(temporary) / "patch"
        patch.mkdir()
        records = [encode_tensor(source, patch, state[row[1]], i, row) for i, row in enumerate(entries)]
        manifest = dict(schema=SCHEMA, source=identity, hypothesis=hypothesis, training=False, tensors=records,
                        files=file_bindings(source, patch, records, config))
        manifest["candidate"] = materialize(source, Path(temporary) / "candidate", patch, manifest, identity, False)
        manifest["patch_sha256"] = cp.object_sha(manifest)
        cp.write_json(patch / "patch.json", manifest)
        os.rename(patch, output)
    return manifest


def validate_payloads(patch, manifest):
    for row in manifest["tensors"]:
        if row["restore"] is not None:
            read_payload(patch, row["restore"])
        for box in row["boxes"]:
            read_payload(patch, box["indices"])
            read_payload(patch, box["values"])
    for row in manifest["files"]:
        read_payload(patch, row["before"])
        read_payload(patch, row["after"])


def checked_manifest(source, patch, reverse):
    manifest = json.loads(cp.child(patch, "patch.json").read_bytes())
    content = dict(manifest)
    key = content.pop("patch_sha256")
    if manifest["schema"] != SCHEMA or cp.object_sha(content) != key:
        raise ValueError("Architecture patch manifest digest mismatch")
    identity = cp.fingerprint(source)
    if manifest["candidate" if reverse else "source"] != identity:
        raise ValueError("Architecture patch checkpoint fingerprint mismatch")
    remaining_stack = cp.verify_reversal_record(source, key, identity) if reverse else None
    validate_payloads(patch, manifest)
    return manifest, identity, remaining_stack


def export_patch(source, patch, output, reverse=False):
    source, patch = Path(source).resolve(), Path(patch).resolve()
    output = cp.new_directory(output, source)
    if output == patch or patch in output.parents or output in patch.parents:
        raise ValueError("Output must be disjoint from patch")
    manifest, identity, remaining_stack = checked_manifest(source, patch, reverse)
    with tempfile.TemporaryDirectory(prefix=".nogd-architecture-export-", dir=output.parent) as temporary:
        target = Path(temporary) / "candidate"
        candidate = materialize(source, target, patch, manifest, identity, reverse)
        if candidate != manifest["source" if reverse else "candidate"]:
            raise ValueError("Architecture patch output fingerprint mismatch")
        proof = cp.next_export_record(
            source,
            manifest["patch_sha256"],
            identity,
            candidate,
            reverse,
            verification="Every shard and metadata file verified against the manifest fingerprint; source unchanged",
            modified_tensors=[r["tensor"] for r in manifest["tensors"]],
            hypothesis=manifest.get("hypothesis", ""),
            remaining_stack=remaining_stack,
        )
        cp.write_json(target / "nogd_export.json", proof)
        os.rename(target, output)
    return proof
