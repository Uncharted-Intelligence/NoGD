"""Bounded safetensors reads and reversible edits; no torch dependency."""
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
import tempfile


WIDTH = {"BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E4M3FN": 1,
         "F8_E5M2": 1, "BF16": 2, "F16": 2, "I16": 2, "U16": 2,
         "F32": 4, "I32": 4, "U32": 4, "F64": 8, "I64": 8, "U64": 8}
FORMATS = {"F32": "f", "F64": "d", "F16": "e"}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def object_sha(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix="." + path.name + ".", suffix=".tmp", dir=str(path.parent))
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(value, indent=2, allow_nan=False) + "\n")
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise


def child(root, name):
    """Only flat checkpoint/patch filenames; resolve symlink escapes too."""
    root = Path(root).resolve()
    if not isinstance(name, str) or Path(name).name != name or name in ("", ".", ".."):
        raise ValueError("expected a flat filename")
    p = root / name
    if p.resolve().parent != root:
        raise ValueError("file escapes its directory")
    return p


def relative_child(root, relpath):
    """Resolve a safe relative POSIX path strictly inside `root` (blocks traversal & symlink escape)."""
    root = Path(root).resolve()
    if not isinstance(relpath, str) or not relpath or relpath.startswith("/") or "\\" in relpath:
        raise ValueError("expected a safe relative path")
    parts = relpath.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise ValueError("invalid relative path segment: " + relpath)
    p = root.joinpath(*parts)
    resolved = p.resolve()
    try:
        resolved.relative_to(root)
    except ValueError as error:
        raise ValueError("file escapes its directory: " + relpath) from error
    return p


_SIDECAR_SUFFIXES = (".json", ".jinja", ".txt", ".model", ".tiktoken", ".spm", ".bpe", ".merges")
_SIDECAR_NAMES = frozenset({"LICENSE", "LICENSE.md", "NOTICE", "NOTICE.txt", "README.md"})


def _iter_sidecar_relpaths(root):
    """Collect safe top-level and nested model/tokenizer sidecars (e.g., additional_chat_templates/*)."""
    root = Path(root).resolve()
    names = set()
    for p in root.iterdir():
        if p.is_symlink():
            continue
        if p.is_file():
            if (p.name.endswith(_SIDECAR_SUFFIXES) or p.name in _SIDECAR_NAMES) and not p.name.startswith("nogd_"):
                names.add(p.name)
        elif p.is_dir() and not p.name.startswith(".") and p.name != "__pycache__":
            for sub in p.rglob("*"):
                if sub.is_symlink() or not sub.is_file():
                    continue
                rel = sub.relative_to(root)
                if any(part.startswith(".") or part == "__pycache__" for part in rel.parts):
                    continue
                if sub.name.startswith("nogd_"):
                    continue
                if sub.name.endswith(_SIDECAR_SUFFIXES) or sub.name in _SIDECAR_NAMES:
                    names.add(rel.as_posix())
    return names


def _load_export_stack(source):
    rec_path = Path(source) / "nogd_export.json"
    if not rec_path.exists():
        return None, []
    rec = json.loads(rec_path.read_text(encoding="utf-8"))
    if isinstance(rec.get("stack"), list):
        return rec, list(rec["stack"])
    if not rec.get("reversed") and "patch_sha256" in rec and "candidate" in rec:
        return rec, [{
            "patch_sha256": rec["patch_sha256"],
            "source": rec.get("source"),
            "candidate": rec["candidate"],
        }]
    return rec, []


def verify_reversal_record(source, patch_id, identity):
    """Verify that `source` is the active candidate for `patch_id` (supports stacked apply/revert)."""
    rec, stack = _load_export_stack(source)
    if rec is None:
        raise FileNotFoundError(str(Path(source) / "nogd_export.json"))
    if stack:
        top = stack[-1]
        if top.get("patch_sha256") == patch_id and top.get("candidate") == identity:
            return stack[:-1]
    if not rec.get("reversed") and rec.get("patch_sha256") == patch_id and rec.get("candidate") == identity:
        return []
    raise ValueError("reversal source differs from the recorded candidate")


def next_export_record(
    source,
    patch_id,
    identity,
    candidate,
    reverse,
    *,
    verification="all tensors in edited shards read back; source unchanged",
    modified_tensors=(),
    hypothesis="",
    remaining_stack=None,
):
    if reverse:
        stack = list(remaining_stack) if remaining_stack is not None else []
    else:
        _, prev_stack = _load_export_stack(source)
        stack = prev_stack + [{
            "patch_sha256": patch_id,
            "source": identity,
            "candidate": candidate,
        }]
    record = {
        "schema": "nogd.export.v1",
        "patch_sha256": patch_id,
        "source": identity,
        "candidate": candidate,
        "reversed": bool(reverse),
        "stack": stack,
        "verification": verification,
        "qualification": "not evaluated",
    }
    if modified_tensors:
        record["modified_tensors"] = list(modified_tensors)
    if hypothesis:
        record["hypothesis"] = str(hypothesis)
    return record


def header(path):
    size = Path(path).stat().st_size
    with Path(path).open("rb") as f:
        prefix = f.read(8)
        if len(prefix) != 8:
            raise ValueError("truncated safetensors header")
        length, = struct.unpack("<Q", prefix)
        if not 2 <= length <= min(100_000_000, size - 8):
            raise ValueError("invalid safetensors header length")
        h = json.loads(f.read(length))
    if not isinstance(h, dict):
        raise ValueError("safetensors header must be a JSON object")
    ranges = []
    for name, t in h.items():
        if name == "__metadata__":
            continue
        shape, (a, b), dtype = t["shape"], t["data_offsets"], t["dtype"]
        if any(type(n) is not int or n < 0 for n in shape):
            raise ValueError("invalid shape")
        if dtype not in WIDTH or not 0 <= a <= b <= size - length - 8:
            raise ValueError("unsupported dtype or invalid tensor offset")
        if b - a != math.prod(shape) * WIDTH[dtype]:
            raise ValueError("tensor byte count does not match shape")
        ranges.append((a, b))
    end = 0
    for a, b in sorted(ranges):
        if a != end:
            raise ValueError("overlap or hole in safetensors payload")
        end = b
    if end != size - length - 8:
        raise ValueError("trailing safetensors payload")
    return h, length + 8


def inventory(root):
    root = Path(root).resolve()
    index_path = root / "model.safetensors.index.json"
    if index_path.exists():
        index = json.loads(index_path.read_text())["weight_map"]
        files = sorted(set(index.values()))
    else:
        files = sorted(p.name for p in root.glob("*.safetensors"))
        if len(files) != 1:
            raise ValueError("expected one safetensors file or model.safetensors.index.json")
        index = None
    result = {}
    for name in files:
        h, start = header(child(root, name))
        for key, value in h.items():
            if key == "__metadata__":
                continue
            if key in result or (index is not None and index.get(key) != name):
                raise ValueError("duplicate tensor or index mismatch")
            result[key] = dict(value, file=name, start=start,
                               stored_elements=math.prod(value["shape"]))
    if index is not None and set(index) != set(result):
        raise ValueError("missing indexed tensors")
    return result


def fingerprint(root):
    root = Path(root)
    tensors = inventory(root)
    names = {t["file"] for t in tensors.values()} | {"config.json"}
    # Bind prompts/token IDs, nested chat templates, and weights; never copy executable model code.
    names |= _iter_sidecar_relpaths(root)
    files = {n: sha(relative_child(root, n)) for n in sorted(names)}
    return {"sha256": object_sha(files), "files": files}


def tensor_bytes(root, name, tensors=None):
    t = (tensors or inventory(root))[name]
    a, b = t["data_offsets"]
    with child(root, t["file"]).open("rb") as f:
        f.seek(t["start"] + a)
        raw = f.read(b - a)
    if len(raw) != b - a:
        raise ValueError("truncated tensor")
    return raw


def unpack(raw, dtype):
    if dtype == "BF16":
        return [struct.unpack("<f", struct.pack("<I", v[0] << 16))[0]
                for v in struct.iter_unpack("<H", raw)]
    if dtype in FORMATS:
        return [v[0] for v in struct.iter_unpack("<" + FORMATS[dtype], raw)]
    raise ValueError("numeric reads support BF16/F16/F32/F64; packed weights require a format adapter")


def pack(value, dtype):
    if not math.isfinite(value):
        raise ValueError("non-finite edited value")
    if dtype == "BF16":
        try:
            bits, = struct.unpack("<I", struct.pack("<f", value))
        except OverflowError as error:
            raise ValueError("edit overflows storage dtype") from error
        rounded = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) & 0xFFFF
        raw = struct.pack("<H", rounded)
    elif dtype in FORMATS:
        try:
            raw = struct.pack("<" + FORMATS[dtype], value)
        except OverflowError as error:
            raise ValueError("edit overflows storage dtype") from error
    else:
        raise ValueError("numeric writes support BF16/F16/F32/F64; got " + str(dtype))
    if not math.isfinite(unpack(raw, dtype)[0]):
        raise ValueError("edit overflows storage dtype")
    return raw


def read_slice(root, name, offset=0, count=16):
    t = inventory(root)[name]
    if offset < 0 or not 1 <= count <= 4096 or offset + count > t["stored_elements"]:
        raise ValueError("slice outside tensor or exceeds 4096 elements")
    width = WIDTH[t["dtype"]]
    with child(root, t["file"]).open("rb") as f:
        f.seek(t["start"] + t["data_offsets"][0] + offset * width)
        raw = f.read(count * width)
    values = unpack(raw, t["dtype"])
    return {"tensor": name, "shape": t["shape"], "dtype": t["dtype"],
            "flat_offset": offset, "values": [v if math.isfinite(v) else str(v) for v in values]}


def new_directory(path, forbidden):
    path, forbidden = Path(path).resolve(), Path(forbidden).resolve()
    if path.exists() or path == forbidden or forbidden in path.parents or path in forbidden.parents:
        raise ValueError("output must be a new directory disjoint from the source")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


MATRIX_OPS = frozenset({"add_direction", "subtract_direction", "project_out", "rank1_update"})


def _select_indices(spec, limit, label):
    if spec is None:
        return list(range(limit))
    if not isinstance(spec, list) or not spec or len(set(spec)) != len(spec):
        raise ValueError("invalid " + label + " selection")
    if any(type(i) is not int or not 0 <= i < limit for i in spec):
        raise ValueError("invalid " + label + " selection")
    return spec


def _finite_vector(vec, expected_len, label):
    if not isinstance(vec, (list, tuple)) or len(vec) != expected_len:
        raise ValueError("%s must have length %d" % (label, expected_len))
    out = [float(x) for x in vec]
    if any(not math.isfinite(x) for x in out):
        raise ValueError(label + " contains non-finite values")
    return out


try:
    import numpy as _np
except ImportError:  # pragma: no cover - optional dependency
    _np = None


def _apply_matrix_op(op, before, shape, dtype):
    """Apply a structured 2D weight-space operation (directional / project_out / rank1)."""
    if len(shape) != 2:
        raise ValueError(op["kind"] + " requires a 2D matrix tensor")
    rows, cols = shape
    values = unpack(before, dtype)
    kind = op["kind"]
    if _np is not None:
        arr = _np.asarray(values, dtype=_np.float64).reshape(rows, cols)
        if kind == "rank1_update":
            u = _np.asarray(_finite_vector(op["u"], rows, "u"), dtype=_np.float64)
            v = _np.asarray(_finite_vector(op["v"], cols, "v"), dtype=_np.float64)
            alpha = float(op.get("alpha", 1.0))
            if not math.isfinite(alpha):
                raise ValueError("non-finite alpha")
            sel_rows = _select_indices(op.get("rows"), rows, "row")
            sel_cols = _select_indices(op.get("columns"), cols, "column")
            arr[_np.ix_(sel_rows, sel_cols)] += alpha * _np.outer(u[sel_rows], v[sel_cols])
        else:
            axis = op.get("axis", "cols")
            if axis not in ("cols", "rows"):
                raise ValueError("axis must be 'cols' or 'rows'")
            expected_len = rows if axis == "cols" else cols
            vec = _np.asarray(_finite_vector(op["vector"], expected_len, "vector"), dtype=_np.float64)
            if kind in ("add_direction", "subtract_direction"):
                alpha = float(op.get("alpha", 1.0))
                if not math.isfinite(alpha):
                    raise ValueError("non-finite alpha")
                scale = alpha if kind == "add_direction" else -alpha
                if axis == "cols":
                    sel = _select_indices(op.get("columns"), cols, "column")
                    arr[:, sel] += (scale * vec)[:, None]
                else:
                    sel = _select_indices(op.get("rows"), rows, "row")
                    arr[sel, :] += (scale * vec)[None, :]
            elif kind == "project_out":
                norm_sq = float(_np.dot(vec, vec))
                if norm_sq <= 0.0:
                    raise ValueError("project_out requires a non-zero vector")
                if axis == "cols":
                    sel = _select_indices(op.get("columns"), cols, "column")
                    coeffs = (vec @ arr[:, sel]) / norm_sq
                    arr[:, sel] -= _np.outer(vec, coeffs)
                else:
                    sel = _select_indices(op.get("rows"), rows, "row")
                    coeffs = (arr[sel, :] @ vec) / norm_sq
                    arr[sel, :] -= _np.outer(coeffs, vec)
        values = arr.reshape(-1).tolist()
    elif kind == "rank1_update":
        u = _finite_vector(op["u"], rows, "u")
        v = _finite_vector(op["v"], cols, "v")
        alpha = float(op.get("alpha", 1.0))
        if not math.isfinite(alpha):
            raise ValueError("non-finite alpha")
        sel_rows = _select_indices(op.get("rows"), rows, "row")
        sel_cols = _select_indices(op.get("columns"), cols, "column")
        for r in sel_rows:
            ur = alpha * u[r]
            if ur == 0.0:
                continue
            base = r * cols
            for c in sel_cols:
                values[base + c] += ur * v[c]
    else:
        axis = op.get("axis", "cols")
        if axis not in ("cols", "rows"):
            raise ValueError("axis must be 'cols' or 'rows'")
        expected_len = rows if axis == "cols" else cols
        vec = _finite_vector(op["vector"], expected_len, "vector")
        if kind in ("add_direction", "subtract_direction"):
            alpha = float(op.get("alpha", 1.0))
            if not math.isfinite(alpha):
                raise ValueError("non-finite alpha")
            scale = alpha if kind == "add_direction" else -alpha
            if axis == "cols":
                sel = _select_indices(op.get("columns"), cols, "column")
                for c in sel:
                    for r in range(rows):
                        values[r * cols + c] += scale * vec[r]
            else:
                sel = _select_indices(op.get("rows"), rows, "row")
                for r in sel:
                    base = r * cols
                    for c in range(cols):
                        values[base + c] += scale * vec[c]
        elif kind == "project_out":
            norm_sq = sum(x * x for x in vec)
            if norm_sq <= 0.0:
                raise ValueError("project_out requires a non-zero vector")
            if axis == "cols":
                sel = _select_indices(op.get("columns"), cols, "column")
                for c in sel:
                    dot = sum(values[r * cols + c] * vec[r] for r in range(rows))
                    coeff = dot / norm_sq
                    for r in range(rows):
                        values[r * cols + c] -= coeff * vec[r]
            else:
                sel = _select_indices(op.get("rows"), rows, "row")
                for r in sel:
                    base = r * cols
                    dot = sum(values[base + c] * vec[c] for c in range(cols))
                    coeff = dot / norm_sq
                    for c in range(cols):
                        values[base + c] -= coeff * vec[c]
    out = bytearray()
    for val in values:
        out.extend(pack(val, dtype))
    return out


def build_patch(source, output, recipe):
    """Explicit channel/entry, structured directional, or raw tensor edits."""
    source = Path(source).resolve()
    output = new_directory(output, source)
    tensors = inventory(source)
    identity = fingerprint(source)
    if recipe.get("source_sha256") != identity["sha256"]:
        raise ValueError("recipe must bind the exact source fingerprint")
    config = json.loads((source / "config.json").read_text())
    if config.get("quantization_config") or config.get("text_config", {}).get("quantization_config"):
        raise ValueError("quantized checkpoint edits need a quantization-specific adapter; inspection is supported")
    if not recipe.get("operations") or not recipe.get("hypothesis"):
        raise ValueError("patch requires operations and a hypothesis")
    work = Path(tempfile.mkdtemp(prefix=".nogd-patch-", dir=output.parent))
    try:
        entries, seen = [], set()
        for i, op in enumerate(recipe["operations"]):
            name = op["tensor"]
            if name in seen:
                raise ValueError("combine edits to a tensor into one operation")
            seen.add(name)
            t = tensors[name]
            if t["dtype"] not in ("BF16", "F16", "F32", "F64"):
                raise ValueError("only floating point tensors are editable")
            before = tensor_bytes(source, name, tensors)
            after = bytearray(before)
            width = WIDTH[t["dtype"]]
            if op["kind"] == "replace":
                replacement = Path(op["file"])
                if sha(replacement) != op["sha256"]:
                    raise ValueError("replacement payload hash mismatch")
                after = bytearray(replacement.read_bytes())
                if len(after) != len(before):
                    raise ValueError("replacement shape/dtype byte count mismatch")
                if any(not math.isfinite(v) for v in unpack(after, t["dtype"])):
                    raise ValueError("replacement contains non-finite values")
            elif op["kind"] in MATRIX_OPS:
                after = _apply_matrix_op(op, before, t["shape"], t["dtype"])
            else:
                if op["kind"] not in ("scale", "set"):
                    raise ValueError(
                        "supported edits: scale, set, replace, add_direction, subtract_direction, project_out, rank1_update"
                    )
                if "columns" in op:
                    if len(t["shape"]) != 2:
                        raise ValueError("column edits require a matrix")
                    rows, cols = t["shape"]
                    selected = op["columns"]
                    if not isinstance(selected, list) or not selected or len(set(selected)) != len(selected) or any(type(c) is not int or not 0 <= c < cols for c in selected):
                        raise ValueError("invalid column selection")
                    indices = (r * cols + c for r in range(rows) for c in selected)
                else:
                    if "indices" not in op:
                        raise ValueError("scalar edit requires 'indices' or 'columns'")
                    indices = op["indices"]
                    if not isinstance(indices, list) or not indices or len(set(indices)) != len(indices):
                        raise ValueError("invalid or duplicate edit indices")
                for j in indices:
                    if type(j) is not int or not 0 <= j < t["stored_elements"]:
                        raise ValueError("edit index outside tensor")
                    old = unpack(before[j * width:(j + 1) * width], t["dtype"])[0]
                    value = old * op["value"] if op["kind"] == "scale" else op["value"]
                    after[j * width:(j + 1) * width] = pack(value, t["dtype"])
            changed = sum(before[j:j + width] != after[j:j + width] for j in range(0, len(before), width))
            bname, aname = f"{i:04d}.before.bin", f"{i:04d}.after.bin"
            (work / bname).write_bytes(before)
            (work / aname).write_bytes(after)
            entries.append({"tensor": name, "shape": t["shape"], "dtype": t["dtype"],
                            "before": bname, "after": aname, "before_sha256": sha(work / bname),
                            "after_sha256": sha(work / aname), "changed_elements": changed})
        manifest = {"schema": "nogd.patch.v1", "source": identity,
                    "hypothesis": recipe["hypothesis"], "training": False,
                    "tensors": entries, "qualification": "untested"}
        manifest["patch_sha256"] = object_sha(manifest)
        write_json(work / "patch.json", manifest)
        os.rename(work, output)
        return manifest
    except BaseException:
        shutil.rmtree(work)
        raise


def export_patch(source, patch, output, reverse=False):
    source, patch = Path(source).resolve(), Path(patch).resolve()
    output = new_directory(output, source)
    if output == patch or patch in output.parents or output in patch.parents:
        raise ValueError("output must be disjoint from patch directory")
    manifest = json.loads((patch / "patch.json").read_text())
    if manifest.get("schema") == "nogd.mlp-width.patch.v1":
        from .width_patch import export_patch as export_width
        return export_width(source, patch, output, reverse)
    if manifest.get("schema") == "nogd.qwen3-architecture.patch.v1":
        from .architecture_patch import export_patch as export_architecture
        return export_architecture(source, patch, output, reverse)
    if manifest.get("schema") == "nogd.quant-patch.v1":
        from .quant_wsp import export_quant_patch
        return export_quant_patch(source, patch, output, reverse)
    if manifest.get("schema") != "nogd.patch.v1":
        raise ValueError("unsupported patch schema: " + str(manifest.get("schema")))
    binding = dict(manifest)
    patch_id = binding.pop("patch_sha256")
    if patch_id != object_sha(binding):
        raise ValueError("patch manifest was altered")
    identity = fingerprint(source)
    remaining_stack = None
    if reverse:
        remaining_stack = verify_reversal_record(source, patch_id, identity)
    elif identity != manifest["source"]:
        raise ValueError("source checkpoint does not match patch")
    tensors = inventory(source)
    work = Path(tempfile.mkdtemp(prefix=".nogd-export-", dir=output.parent))
    try:
        for name in identity["files"]:
            dst = relative_child(work, name)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(relative_child(source, name), dst)  # never hard-link mutable weight files
        changed_files = set()
        for t in manifest["tensors"]:
            old, new = ("after", "before") if reverse else ("before", "after")
            info = tensors[t["tensor"]]
            if info["shape"] != t["shape"] or info["dtype"] != t["dtype"]:
                raise ValueError("patch tensor layout mismatch")
            raw = tensor_bytes(source, t["tensor"], tensors)
            payload = child(patch, t[new])
            if hashlib.sha256(raw).hexdigest() != t[old + "_sha256"] or sha(payload) != t[new + "_sha256"]:
                raise ValueError("patch/source tensor hash mismatch")
            replacement = payload.read_bytes()
            if len(replacement) != len(raw):
                raise ValueError("payload length mismatch")
            with (work / info["file"]).open("r+b") as f:
                f.seek(info["start"] + info["data_offsets"][0])
                f.write(replacement)
            changed_files.add(info["file"])
        # Independently read back every tensor in changed shards, including untouched tensors.
        target_hash = {t["tensor"]: t[("before" if reverse else "after") + "_sha256"] for t in manifest["tensors"]}
        for name, info in tensors.items():
            if info["file"] in changed_files:
                expected = target_hash.get(name)
                if expected is None:
                    expected = hashlib.sha256(tensor_bytes(source, name, tensors)).hexdigest()
                if hashlib.sha256(tensor_bytes(work, name, tensors)).hexdigest() != expected:
                    raise ValueError("export readback failed: " + name)
        candidate = fingerprint(work)
        if fingerprint(source) != identity:
            raise ValueError("source changed during export")
        if reverse and candidate != manifest["source"]:
            raise ValueError("reversal did not restore the original checkpoint")
        record = next_export_record(
            source,
            patch_id,
            identity,
            candidate,
            reverse,
            modified_tensors=[t["tensor"] for t in manifest["tensors"]],
            hypothesis=manifest.get("hypothesis", ""),
            remaining_stack=remaining_stack,
        )
        write_json(work / "nogd_export.json", record)
        os.rename(work, output)
        return record
    except BaseException:
        shutil.rmtree(work)
        raise
