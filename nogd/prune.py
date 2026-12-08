"""Zero-training skill extraction, structured channel pruning, and N:M sparsity.

Isolates the active subnetwork (capability mask) for a target skill from a frozen
checkpoint without gradient descent or retraining:
  - `prune_channels`: reversible `nogd.patch.v1` zeroing low-importance columns/rows
    based on either weight-only L2 norms or task-specific importance scores.
  - `prune_from_atlas`: converts a `nogd atlas` component ablation report into a
    reversible pruning patch over redundant blocks/MLPs/heads.
  - `compact_checkpoint`: physically slices kept channels/rows into a smaller
    standalone safetensors checkpoint with exact provenance and compression stats.
"""
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import tempfile
from tempfile import TemporaryDirectory

from . import analyze
from .checkpoint import (
    build_patch,
    child,
    fingerprint,
    inventory,
    new_directory,
    pack,
    relative_child,
    sha,
    tensor_bytes,
    unpack,
    write_json,
)


def _rank_indices(count, scores, keep_fraction, keep_indices):
    if keep_indices is not None:
        kept = sorted(set(int(i) for i in keep_indices))
        if not kept or any(i < 0 or i >= count for i in kept):
            raise ValueError("keep_indices must be non-empty valid indices in [0, %d)" % count)
        pruned = [i for i in range(count) if i not in set(kept)]
        return kept, pruned
    if keep_fraction is None or not (0.0 < float(keep_fraction) <= 1.0):
        raise ValueError("keep_fraction must be in (0, 1] when keep_indices is not provided")
    k = max(1, min(count, int(round(count * float(keep_fraction)))))
    ranked = sorted(range(count), key=lambda i: (-float(scores[i]), i))
    kept = sorted(ranked[:k])
    pruned = sorted(ranked[k:])
    return kept, pruned


def prune_channels(
    source,
    output,
    tensor,
    *,
    keep_fraction=None,
    keep_indices=None,
    scores=None,
    axis="cols",
    hypothesis="Zero-training skill-mask channel pruning.",
):
    """Build a reversible `nogd.patch.v1` zeroing pruned columns or rows of a 2D tensor.

    If `scores` is omitted, uses weight-only L2 norms along `axis` (zero forward passes).
    Writes `mask.json` inside `output` alongside the standard patch bundle.
    """
    if axis not in ("cols", "rows"):
        raise ValueError("axis must be 'cols' or 'rows'")
    source = Path(source).resolve()
    inv = inventory(source)
    if tensor not in inv:
        raise KeyError("unknown tensor: " + tensor)
    meta = inv[tensor]
    if len(meta["shape"]) != 2:
        raise ValueError("channel pruning requires a 2D tensor")
    if meta["dtype"] not in ("BF16", "F16", "F32", "F64"):
        raise ValueError("channel pruning requires a floating-point tensor")
    rows, cols = meta["shape"]
    count = cols if axis == "cols" else rows

    vals = unpack(tensor_bytes(source, tensor, inv), meta["dtype"])
    if axis == "cols":
        energies = [sum(vals[r * cols + c] ** 2 for r in range(rows)) for c in range(cols)]
    else:
        energies = [sum(vals[r * cols + c] ** 2 for c in range(cols)) for r in range(rows)]

    if scores is None:
        score_list = [math.sqrt(e) for e in energies]
        score_source = "l2_norm"
    else:
        score_list = [float(x) for x in scores]
        if len(score_list) != count or any(not math.isfinite(x) for x in score_list):
            raise ValueError("scores must be %d finite numbers" % count)
        score_source = "external"

    kept, pruned = _rank_indices(count, score_list, keep_fraction, keep_indices)
    total_energy = sum(energies)
    kept_energy = sum(energies[i] for i in kept)
    retained_energy = (kept_energy / total_energy) if total_energy > 0.0 else 1.0

    fp = fingerprint(source)
    if axis == "cols" and pruned:
        manifest = build_patch(
            source,
            output,
            {
                "source_sha256": fp["sha256"],
                "hypothesis": hypothesis,
                "operations": [
                    {
                        "tensor": tensor,
                        "kind": "scale",
                        "columns": pruned,
                        "value": 0.0,
                    }
                ],
            },
        )
    else:
        pruned_set = set(pruned)
        updated = bytearray()
        for r in range(rows):
            base = r * cols
            for c in range(cols):
                idx = c if axis == "cols" else r
                val = 0.0 if idx in pruned_set else vals[base + c]
                updated.extend(pack(val, meta["dtype"]))
        with TemporaryDirectory(prefix=".nogd-prune-") as work_str:
            blob = Path(work_str) / "pruned.bin"
            blob.write_bytes(updated)
            manifest = build_patch(
                source,
                output,
                {
                    "source_sha256": fp["sha256"],
                    "hypothesis": hypothesis,
                    "operations": [
                        {
                            "tensor": tensor,
                            "kind": "replace",
                            "file": str(blob),
                            "sha256": sha(blob),
                        }
                    ],
                },
            )

    mask_report = {
        "schema": "nogd.prune-mask.v1",
        "source_sha256": fp["sha256"],
        "patch_sha256": manifest["patch_sha256"],
        "tensor": tensor,
        "shape": [rows, cols],
        "axis": axis,
        "score_source": score_source,
        "total_channels": count,
        "kept_count": len(kept),
        "pruned_count": len(pruned),
        "keep_fraction": len(kept) / count,
        "retained_energy_fraction": retained_energy,
        "kept_indices": kept,
        "pruned_indices": pruned,
    }
    write_json(Path(output) / "mask.json", mask_report)
    return {"manifest": manifest, "mask": mask_report}


def _atlas_component_matches(tname, comp_name):
    """Match an atlas component name (tensor prefix or `blockN`/`mlpN`/`mixerN`) to a checkpoint tensor."""
    if tname == comp_name or tname.startswith(comp_name + "."):
        return True
    import re
    m = re.fullmatch(r"(block|mlp|mixer)(\d+)", str(comp_name))
    if not m:
        return False
    kind, idx = m.group(1), m.group(2)
    layer_markers = (f".layers.{idx}.", f"layers.{idx}.")
    if not any(marker in tname for marker in layer_markers):
        return False
    if kind == "block":
        return True
    if kind == "mlp":
        return ".mlp." in tname
    return any(tok in tname for tok in (".self_attn.", ".attention.", ".linear_attn.", ".mixer."))


def prune_from_atlas(
    source,
    output,
    atlas_path,
    *,
    max_loss_rise=0.01,
    hypothesis="Zero-training pruning of redundant components from atlas ablation report.",
):
    """Select redundant components from a `nogd atlas` JSON report and build a reversible zeroing patch.

    Matches atlas component names whose ablation loss rise (`zero` or `mean`) is <= `max_loss_rise`
    against tensors in `source` (matching tensor prefixes or `nogd atlas` names like `mlp0`/`mixer0`/`block0`).
    """
    source = Path(source).resolve()
    atlas = json.loads(Path(atlas_path).read_text(encoding="utf-8"))
    components = atlas.get("components", [])
    if not components:
        raise ValueError("atlas report contains no components")

    inv = inventory(source)
    redundant = []
    for comp in components:
        name = comp.get("name", "")
        rise = comp.get("zero", comp.get("mean"))
        if rise is None:
            continue
        if float(rise) <= float(max_loss_rise):
            redundant.append((name, float(rise)))

    matched_tensors = []
    seen = set()
    for comp_name, rise in redundant:
        for tname in sorted(inv):
            if tname in seen:
                continue
            if _atlas_component_matches(tname, comp_name):
                meta = inv[tname]
                if meta["dtype"] in ("BF16", "F16", "F32", "F64"):
                    seen.add(tname)
                    matched_tensors.append((tname, comp_name, rise))

    if not matched_tensors:
        raise ValueError(
            "no floating-point tensors matched redundant atlas components at max_loss_rise=%r" % (max_loss_rise,)
        )

    fp = fingerprint(source)
    operations = []
    with TemporaryDirectory(prefix=".nogd-atlas-prune-") as work_str:
        work = Path(work_str)
        for idx, (tname, _, _) in enumerate(matched_tensors):
            meta = inv[tname]
            nbytes = len(tensor_bytes(source, tname, inv))
            blob = work / ("zero_%04d.bin" % idx)
            blob.write_bytes(bytes(nbytes))
            operations.append({
                "kind": "replace",
                "tensor": tname,
                "file": str(blob),
                "sha256": sha(blob),
            })
        manifest = build_patch(
            source,
            output,
            {
                "source_sha256": fp["sha256"],
                "hypothesis": hypothesis,
                "operations": operations,
            },
        )

    summary = {
        "schema": "nogd.atlas-prune.v1",
        "source_sha256": fp["sha256"],
        "patch_sha256": manifest["patch_sha256"],
        "atlas": str(Path(atlas_path).resolve()),
        "max_loss_rise": float(max_loss_rise),
        "redundant_components": [{"name": n, "loss_rise": r} for n, r in redundant],
        "zeroed_tensors": [{"tensor": t, "component": c, "loss_rise": r} for t, c, r in matched_tensors],
    }
    write_json(Path(output) / "atlas-prune.json", summary)
    return {"manifest": manifest, "summary": summary}


_HF_MLP_TYPES = frozenset({"qwen3", "qwen2", "llama", "mistral", "gemma", "gemma2", "gemma3_text", "phi3", "deepseek_v2", "deepseek_v3"})
_MLP_LAYER_RE = re.compile(r"^(.*\.layers\.(\d+)\.mlp)\.(gate_proj|up_proj|down_proj)\.weight$")


def _plan_config_updates(source, inv, validated_rules, explicit_updates, allow_config_mismatch):
    """Infer or validate config.json dimension updates so compacted HF checkpoints reload cleanly."""
    cfg_path = source / "config.json"
    if not cfg_path.exists():
        return None, {}
    config = json.loads(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        return None, {}
    updates = dict(explicit_updates or {})
    model_type = config.get("model_type")

    # Collect all MLP layers present in checkpoint
    mlp_layers = {}
    for name in inv:
        m = _MLP_LAYER_RE.match(name)
        if m:
            mlp_layers.setdefault(int(m.group(2)), {})[m.group(3)] = name

    touched_mlp = [n for n in validated_rules if _MLP_LAYER_RE.match(n)]
    if touched_mlp and mlp_layers:
        inferred_widths = set()
        expected_inter = config.get("intermediate_size")
        for layer_idx, projs in sorted(mlp_layers.items()):
            layer_widths = {}
            for role, tname in projs.items():
                meta = inv[tname]
                expected_axis = "cols" if role == "down_proj" else "rows"
                if tname in validated_rules:
                    axis, keep = validated_rules[tname]
                    if axis != expected_axis:
                        if not allow_config_mismatch and "intermediate_size" not in updates:
                            raise ValueError(
                                "compacting %s along %r changes hidden_size rather than intermediate_size; "
                                "pass config_updates or allow_config_mismatch=True only if intentional" % (tname, axis)
                            )
                        continue
                    layer_widths[role] = len(keep)
                else:
                    layer_widths[role] = meta["shape"][1] if expected_axis == "cols" else meta["shape"][0]
            if len(set(layer_widths.values())) != 1:
                if not allow_config_mismatch and "intermediate_size" not in updates:
                    raise ValueError(
                        "inconsistent MLP intermediate compaction in layer %d (%s); "
                        "compact gate_proj/up_proj (rows) and down_proj (cols) to the same width"
                        % (layer_idx, layer_widths)
                    )
            else:
                inferred_widths.add(next(iter(layer_widths.values())))

        if len(inferred_widths) == 1:
            new_inter = next(iter(inferred_widths))
            if expected_inter is not None and new_inter != expected_inter and "intermediate_size" not in updates:
                updates["intermediate_size"] = new_inter
        elif len(inferred_widths) > 1 and expected_inter is not None and not allow_config_mismatch and "intermediate_size" not in updates:
            raise ValueError(
                "non-uniform MLP intermediate widths across layers (%s) cannot be represented by scalar "
                "config.json intermediate_size=%s; compact all layers to one width or pass explicit config_updates"
                % (sorted(inferred_widths), expected_inter)
            )

    # Guard against slicing other hidden/vocab dimensions on known HF models without explicit config_updates
    if model_type in _HF_MLP_TYPES and not updates and not allow_config_mismatch:
        for tname in validated_rules:
            if not _MLP_LAYER_RE.match(tname):
                raise ValueError(
                    "compacting %s on model_type=%r may invalidate config.json dimensions; "
                    "pass explicit config_updates or allow_config_mismatch=True" % (tname, model_type)
                )

    if updates:
        config.update(updates)
        return config, updates
    return None, {}


def compact_checkpoint(source, spec, output, *, config_updates=None, allow_config_mismatch=False):
    """Physically slice kept columns/rows into a smaller standalone safetensors checkpoint.

    `spec` maps tensor names to `{"axis": "cols"|"rows", "keep_indices": [...]}` (and may
    optionally include `"__config_updates__": {...}`). Validates every selection and
    updates coupled Hugging Face `config.json` fields (such as `intermediate_size`) before
    staging atomically into `output`. Compaction creates a standalone checkpoint rather
    than a revert patch; keep the original source directory for rollback.
    """
    source = Path(source).resolve()
    output = new_directory(output, source)
    inv = inventory(source)
    fp = fingerprint(source)
    if not isinstance(spec, dict) or not spec:
        raise ValueError("compaction spec must be a non-empty mapping of tensor -> {axis, keep_indices}")

    spec_copy = dict(spec)
    inline_cfg_updates = spec_copy.pop("__config_updates__", None)
    merged_cfg_updates = dict(inline_cfg_updates or {})
    if config_updates:
        merged_cfg_updates.update(config_updates)
    if not spec_copy:
        raise ValueError("compaction spec must contain at least one tensor entry")

    unknown = [t for t in spec_copy if t not in inv]
    if unknown:
        raise KeyError("unknown tensors in compaction spec: " + ", ".join(unknown))

    # 1. Validate EVERY tensor rule BEFORE creating any files on disk
    validated = {}
    for name, rule in spec_copy.items():
        if not isinstance(rule, dict):
            raise ValueError("compaction rule for %s must be an object" % name)
        meta = inv[name]
        axis = rule.get("axis", "cols")
        if axis not in ("cols", "rows"):
            raise ValueError("axis must be 'cols' or 'rows' for " + name)
        if len(meta["shape"]) != 2:
            raise ValueError("structural slicing requires a 2D tensor: " + name)
        rows, cols = meta["shape"]
        limit = cols if axis == "cols" else rows
        raw_keep = rule.get("keep_indices")
        if not isinstance(raw_keep, (list, tuple)) or not raw_keep:
            raise ValueError("invalid keep_indices for " + name)
        if any(type(i) is not int or i < 0 or i >= limit for i in raw_keep):
            raise ValueError("invalid keep_indices for " + name)
        keep = sorted(set(raw_keep))
        validated[name] = (axis, keep)

    # 2. Validate & plan config.json dimension updates (prevents unloadable HF checkpoints)
    updated_config, applied_cfg_updates = _plan_config_updates(
        source, inv, validated, merged_cfg_updates, allow_config_mismatch
    )

    # 3. Stage the entire compacted checkpoint in a temp dir and publish atomically
    work = Path(tempfile.mkdtemp(prefix=".nogd-compact-", dir=output.parent))
    try:
        for fname in fp["files"]:
            if not fname.endswith(".safetensors") and fname != "model.safetensors.index.json":
                dst = relative_child(work, fname)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(relative_child(source, fname), dst)
        if updated_config is not None:
            write_json(work / "config.json", updated_config)

        header = {}
        payload = bytearray()
        source_bytes = 0
        compact_bytes = 0
        source_params = 0
        compact_params = 0
        sliced = []

        for name in sorted(inv):
            meta = inv[name]
            raw = tensor_bytes(source, name, inv)
            source_bytes += len(raw)
            source_params += meta["stored_elements"]
            if name not in validated:
                start = len(payload)
                payload.extend(raw)
                header[name] = {
                    "dtype": meta["dtype"],
                    "shape": list(meta["shape"]),
                    "data_offsets": [start, len(payload)],
                }
                compact_bytes += len(raw)
                compact_params += meta["stored_elements"]
                continue

            axis, keep = validated[name]
            rows, cols = meta["shape"]
            vals = unpack(raw, meta["dtype"])
            out_bytes = bytearray()
            if axis == "cols":
                new_shape = [rows, len(keep)]
                for r in range(rows):
                    base = r * cols
                    for c in keep:
                        out_bytes.extend(pack(vals[base + c], meta["dtype"]))
            else:
                new_shape = [len(keep), cols]
                for r in keep:
                    base = r * cols
                    for c in range(cols):
                        out_bytes.extend(pack(vals[base + c], meta["dtype"]))
            start = len(payload)
            payload.extend(out_bytes)
            header[name] = {
                "dtype": meta["dtype"],
                "shape": new_shape,
                "data_offsets": [start, len(payload)],
            }
            compact_bytes += len(out_bytes)
            compact_params += new_shape[0] * new_shape[1]
            sliced.append({
                "tensor": name,
                "axis": axis,
                "original_shape": [rows, cols],
                "compacted_shape": new_shape,
                "kept_indices": keep,
            })

        raw_header = json.dumps(header, separators=(",", ":")).encode()
        raw_header += b" " * (-len(raw_header) % 8)
        (work / "model.safetensors").write_bytes(
            struct.pack("<Q", len(raw_header)) + raw_header + bytes(payload)
        )
        compact_fp = fingerprint(work)
        report = {
            "schema": "nogd.compact.v1",
            "source_sha256": fp["sha256"],
            "compacted_sha256": compact_fp["sha256"],
            "output": str(output),
            "reversible_patch": False,
            "config_updates": applied_cfg_updates,
            "source_parameters": source_params,
            "compacted_parameters": compact_params,
            "parameter_ratio": (compact_params / source_params) if source_params else 1.0,
            "source_bytes": source_bytes,
            "compacted_bytes": compact_bytes,
            "size_ratio": (compact_bytes / source_bytes) if source_bytes else 1.0,
            "sliced_tensors": sliced,
        }
        write_json(work / "nogd_compact.json", report)
        os.rename(work, output)
        return report
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise


def prune_nm(
    source,
    output,
    tensor,
    *,
    n=2,
    m=4,
    axis="cols",
    input_norms=None,
    hypothesis="Hardware-friendly N:M semi-structured sparsity pruning (optional Wanda weighting).",
):
    """Enforce exact N:M semi-structured sparsity (e.g. 2:4) on a 2D tensor via a reversible patch.

    In every contiguous block of `m` elements along `axis` (rows of length cols if `axis="cols"`),
    keeps the `n` elements with largest importance score (`|W_{r,c}| * input_norms[c]` when
    Wanda `input_norms` are given, else `|W_{r,c}|`) and zeroes the remaining `m - n` elements.
    """
    if type(n) is not int or type(m) is not int or not (1 <= n < m):
        raise ValueError("N:M sparsity requires integers 1 <= n < m")
    if axis not in ("cols", "rows"):
        raise ValueError("axis must be 'cols' or 'rows'")
    source = Path(source).resolve()
    inv = inventory(source)
    if tensor not in inv:
        raise KeyError("unknown tensor: " + tensor)
    meta = inv[tensor]
    if len(meta["shape"]) != 2 or meta["dtype"] not in ("BF16", "F16", "F32", "F64"):
        raise ValueError("N:M pruning requires a 2D floating-point tensor")
    rows, cols = meta["shape"]
    if axis == "cols" and cols % m != 0:
        raise ValueError("tensor cols (%d) must be divisible by m (%d)" % (cols, m))
    if axis == "rows" and rows % m != 0:
        raise ValueError("tensor rows (%d) must be divisible by m (%d)" % (rows, m))

    if input_norms is not None:
        if isinstance(input_norms, dict) and "input_norms" in input_norms:
            input_norms = input_norms["input_norms"]
        in_norms = [float(x) for x in input_norms]
        expected = cols if axis == "cols" else rows
        if len(in_norms) != expected or any(not math.isfinite(x) or x < 0.0 for x in in_norms):
            raise ValueError("input_norms must be %d finite non-negative values" % expected)
    else:
        in_norms = None

    vals = unpack(tensor_bytes(source, tensor, inv), meta["dtype"])
    new_vals = list(vals)
    pruned_count = 0
    total_energy = sum(v * v for v in vals)

    if axis == "cols":
        for r in range(rows):
            base = r * cols
            for b in range(0, cols, m):
                block = [
                    (abs(vals[base + c]) * (in_norms[c] if in_norms is not None else 1.0), c)
                    for c in range(b, b + m)
                ]
                block.sort(key=lambda item: (-item[0], item[1]))
                for _, c in block[n:]:
                    if new_vals[base + c] != 0.0:
                        pruned_count += 1
                    new_vals[base + c] = 0.0
    else:
        for c in range(cols):
            for b in range(0, rows, m):
                block = [
                    (abs(vals[r * cols + c]) * (in_norms[r] if in_norms is not None else 1.0), r)
                    for r in range(b, b + m)
                ]
                block.sort(key=lambda item: (-item[0], item[1]))
                for _, r in block[n:]:
                    if new_vals[r * cols + c] != 0.0:
                        pruned_count += 1
                    new_vals[r * cols + c] = 0.0

    kept_energy = sum(v * v for v in new_vals)
    updated = bytearray()
    for v in new_vals:
        updated.extend(pack(v, meta["dtype"]))

    fp = fingerprint(source)
    with TemporaryDirectory(prefix=".nogd-nm-prune-") as work_str:
        blob = Path(work_str) / "nm.bin"
        blob.write_bytes(updated)
        manifest = build_patch(
            source,
            output,
            {
                "source_sha256": fp["sha256"],
                "hypothesis": hypothesis,
                "operations": [
                    {"kind": "replace", "tensor": tensor, "file": str(blob), "sha256": sha(blob)}
                ],
            },
        )

    report = {
        "schema": "nogd.nm-prune.v1",
        "tensor": tensor,
        "shape": [rows, cols],
        "pattern": "%d:%d" % (n, m),
        "axis": axis,
        "wanda_weighted": in_norms is not None,
        "zeroed_elements": pruned_count,
        "target_sparsity": 1.0 - (n / m),
        "retained_energy_fraction": (kept_energy / total_energy) if total_energy > 0.0 else 1.0,
        "patch_sha256": manifest["patch_sha256"],
    }
    write_json(Path(output) / "nm-prune.json", report)
    return {"manifest": manifest, "report": report}
