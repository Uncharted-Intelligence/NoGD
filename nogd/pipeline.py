"""Declarative multi-step Weight-Space Programming (WSP) pipeline runner.

Composes arbitrary sequences of weight-space operations across one or more
tensors in memory and compiles the net delta into one atomic, reversible
`nogd.patch.v1` bundle with a step-by-step audit trace (`pipeline-report.json`).

Supported step ops:
  - `set`, `scale`, `add_direction`, `subtract_direction`, `project_out`, `rank1_update`
  - `project_out_subspace` (Gabliteration multi-directional orthogonalization)
  - `spectral_truncate`, `spectral_scale`, `spectral_clamp` (SVD-space editing)
  - `prune_channels` (zero-training channel masking)
  - `nullspace_project` (AlphaEdit projection of cumulative delta onto null space)
"""
import math
import os
from pathlib import Path
import shutil
import tempfile
from tempfile import TemporaryDirectory

from . import gabliterate as gab_mod
from . import nullspace as ns_mod
from . import prune as prune_mod
from . import spectral as spec_mod
from .checkpoint import (
    MATRIX_OPS,
    _apply_matrix_op,
    build_patch,
    fingerprint,
    inventory,
    new_directory,
    pack,
    sha,
    tensor_bytes,
    unpack,
    write_json,
)

PIPELINE_SCHEMA = "nogd.pipeline.v1"


def _flat_to_2d(vals, shape):
    if len(shape) != 2:
        raise ValueError("2D tensor required, got shape " + str(shape))
    rows, cols = shape
    return [vals[r * cols : (r + 1) * cols] for r in range(rows)]


def _2d_to_flat(mat):
    return [x for row in mat for x in row]


def _pack_all(vals, dtype):
    out = bytearray()
    for x in vals:
        out.extend(pack(x, dtype))
    return bytes(out)


def run_pipeline(source, spec, output):
    """Execute a declarative multi-step WSP `spec` on `source` and emit one reversible patch."""
    source = Path(source).resolve()
    inv = inventory(source)
    fp = fingerprint(source)

    if "source_sha256" in spec and spec["source_sha256"] != fp["sha256"]:
        raise ValueError("pipeline source_sha256 does not match source checkpoint")
    hypothesis = spec.get("hypothesis")
    steps = spec.get("steps")
    if not hypothesis or not isinstance(steps, list) or not steps:
        raise ValueError("pipeline spec requires a non-empty hypothesis and steps list")

    base_state = {}
    cur_state = {}
    meta_map = {}

    def _ensure_loaded(tname):
        if tname not in inv:
            raise KeyError("unknown tensor: " + tname)
        if tname not in cur_state:
            meta = inv[tname]
            if meta["dtype"] not in ("BF16", "F16", "F32", "F64"):
                raise ValueError("pipeline only edits floating-point tensors: " + tname)
            vals = unpack(tensor_bytes(source, tname, inv), meta["dtype"])
            base_state[tname] = list(vals)
            cur_state[tname] = list(vals)
            meta_map[tname] = meta
        return cur_state[tname], meta_map[tname]

    step_reports = []
    for idx, step in enumerate(steps):
        op = step.get("op")
        tname = step.get("tensor")
        if not op or not tname:
            raise ValueError("step %d requires 'op' and 'tensor'" % idx)
        vals, meta = _ensure_loaded(tname)
        shape = meta["shape"]
        dtype = meta["dtype"]
        before_vals = list(vals)
        detail = {}

        if op in ("set", "scale"):
            if "columns" in step:
                if len(shape) != 2:
                    raise ValueError("column edits require a 2D tensor")
                rows, cols = shape
                selected = step["columns"]
                if not isinstance(selected, list) or not selected or len(set(selected)) != len(selected) or any(type(c) is not int or not 0 <= c < cols for c in selected):
                    raise ValueError("invalid column selection")
                indices = [r * cols + c for r in range(rows) for c in selected]
            else:
                if "indices" not in step:
                    raise ValueError("%s step requires 'indices' or 'columns'" % op)
                indices = step["indices"]
                if not isinstance(indices, list) or not indices or any(type(j) is not int or not 0 <= j < len(vals) for j in indices):
                    raise ValueError("invalid index selection")
            val_arg = float(step["value"])
            if not math.isfinite(val_arg):
                raise ValueError("value must be finite")
            new_vals = list(vals)
            for j in indices:
                new_vals[j] = new_vals[j] * val_arg if op == "scale" else val_arg
        elif op in MATRIX_OPS:
            op_dict = dict(step, kind=op)
            if isinstance(op_dict.get("vector"), dict) and "vector" in op_dict["vector"]:
                op_dict["vector"] = op_dict["vector"]["vector"]
            raw_before = _pack_all(vals, dtype)
            raw_after = _apply_matrix_op(op_dict, raw_before, shape, dtype)
            new_vals = unpack(raw_after, dtype)
        elif op == "project_out_subspace":
            if len(shape) != 2:
                raise ValueError("project_out_subspace requires a 2D tensor")
            mat = _flat_to_2d(vals, shape)
            raw_dirs = step["directions"]
            if isinstance(raw_dirs, dict) and "vector" in raw_dirs:
                raw_dirs = [raw_dirs["vector"]]
            basis = gab_mod.orthonormal_basis(raw_dirs)
            new_mat, _, ab, aa = gab_mod.project_out_subspace_matrix(
                mat, basis, alpha=step.get("alpha", 1.0), axis=step.get("axis", "cols")
            )
            new_vals = _2d_to_flat(new_mat)
            detail = {"subspace_rank": len(basis), "alignment_before": ab, "alignment_after": aa}
        elif op in ("spectral_truncate", "spectral_scale", "spectral_clamp"):
            if len(shape) != 2:
                raise ValueError(op + " requires a 2D tensor")
            mat = _flat_to_2d(vals, shape)
            mode = op.split("_", 1)[1]
            new_mat, info = spec_mod.apply_spectral_transform(
                mat,
                mode=mode,
                rank=step.get("rank"),
                scale_factors=step.get("scale_factors"),
                min_sv=step.get("min_sv"),
                max_sv=step.get("max_sv"),
                randomized=bool(step.get("randomized", False)),
            )
            new_vals = _2d_to_flat(new_mat)
            detail = {"energy_ratio": info["energy_ratio"]}
        elif op == "prune_channels":
            if len(shape) != 2:
                raise ValueError("prune_channels requires a 2D tensor")
            rows, cols = shape
            axis = step.get("axis", "cols")
            if axis not in ("cols", "rows"):
                raise ValueError("prune_channels axis must be 'cols' or 'rows'")
            count = cols if axis == "cols" else rows
            if axis == "cols":
                scores = step.get("scores") or [
                    math.sqrt(sum(vals[r * cols + c] ** 2 for r in range(rows))) for c in range(cols)
                ]
            else:
                scores = step.get("scores") or [
                    math.sqrt(sum(vals[r * cols + c] ** 2 for c in range(cols))) for r in range(rows)
                ]
            kept, pruned = prune_mod._rank_indices(
                count, scores, step.get("keep_fraction"), step.get("keep_indices")
            )
            pruned_set = set(pruned)
            new_vals = list(vals)
            for r in range(rows):
                for c in range(cols):
                    if (c if axis == "cols" else r) in pruned_set:
                        new_vals[r * cols + c] = 0.0
            detail = {"kept_count": len(kept), "pruned_count": len(pruned)}
        elif op == "prune_nm":
            if len(shape) != 2:
                raise ValueError("prune_nm requires a 2D tensor")
            rows, cols = shape
            n_keep, m_block = int(step.get("n", 2)), int(step.get("m", 4))
            axis = step.get("axis", "cols")
            if not (1 <= n_keep < m_block) or axis not in ("cols", "rows"):
                raise ValueError("prune_nm requires 1 <= n < m and axis in ('cols', 'rows')")
            in_norms = step.get("input_norms")
            if isinstance(in_norms, dict) and "input_norms" in in_norms:
                in_norms = in_norms["input_norms"]
            if in_norms is not None:
                in_norms = [float(x) for x in in_norms]
                expected = cols if axis == "cols" else rows
                if len(in_norms) != expected or any(not math.isfinite(x) or x < 0.0 for x in in_norms):
                    raise ValueError("input_norms must be %d finite non-negative values" % expected)
            if (axis == "cols" and cols % m_block != 0) or (axis == "rows" and rows % m_block != 0):
                raise ValueError("tensor dimension along %s must be divisible by m=%d" % (axis, m_block))
            new_vals = list(vals)
            pruned_count = 0
            if axis == "cols":
                for r in range(rows):
                    base = r * cols
                    for b in range(0, cols, m_block):
                        block = [(abs(vals[base + c]) * (in_norms[c] if in_norms is not None else 1.0), c) for c in range(b, b + m_block)]
                        block.sort(key=lambda item: (-item[0], item[1]))
                        for _, c in block[n_keep:]:
                            if new_vals[base + c] != 0.0:
                                pruned_count += 1
                            new_vals[base + c] = 0.0
            else:
                for c in range(cols):
                    for b in range(0, rows, m_block):
                        block = [(abs(vals[r * cols + c]) * (in_norms[r] if in_norms is not None else 1.0), r) for r in range(b, b + m_block)]
                        block.sort(key=lambda item: (-item[0], item[1]))
                        for _, r in block[n_keep:]:
                            if new_vals[r * cols + c] != 0.0:
                                pruned_count += 1
                            new_vals[r * cols + c] = 0.0
            detail = {"n": n_keep, "m": m_block, "axis": axis, "pruned_count": pruned_count}
        elif op == "rome":
            if len(shape) != 2:
                raise ValueError("rome step requires a 2D tensor")
            from . import rome as rome_mod
            mat = _flat_to_2d(vals, shape)
            delta_w, rinfo = rome_mod.compute_memit_delta(
                mat,
                step["keys"],
                step["target_values"],
                covariance=step.get("covariance"),
                activations=step.get("activations"),
                ridge=step.get("ridge", 1e-4),
                nullspace_threshold=step.get("nullspace_threshold", 1e-4),
            )
            rows, cols = shape
            new_vals = _2d_to_flat([[mat[r][c] + delta_w[r][c] for c in range(cols)] for r in range(rows)])
            detail = rinfo
        elif op == "nullspace_project":
            if len(shape) != 2:
                raise ValueError("nullspace_project requires a 2D tensor")
            # Project the *cumulative* delta (cur - base) onto the null space of `activations`
            rows, cols = shape
            base_mat = _flat_to_2d(base_state[tname], shape)
            cur_mat = _flat_to_2d(vals, shape)
            delta_mat = [[cur_mat[r][c] - base_mat[r][c] for c in range(cols)] for r in range(rows)]
            acts = step["activations"]
            side = step.get("side", "right")
            threshold = step.get("threshold", 1e-4)
            ns = ns_mod.compute_nullspace_projector(acts, threshold=threshold)
            drift_before = ns_mod.preservation_drift(delta_mat, acts, side=side)
            proj_delta = ns_mod.project_delta(delta_mat, ns, side=side)
            drift_after = ns_mod.preservation_drift(proj_delta, acts, side=side)
            new_vals = _2d_to_flat(
                [[base_mat[r][c] + proj_delta[r][c] for c in range(cols)] for r in range(rows)]
            )
            detail = {
                "preserved_rank": ns["preserved_rank"],
                "null_rank": ns["null_rank"],
                "drift_before": drift_before["frobenius"],
                "drift_after": drift_after["frobenius"],
            }
        else:
            raise ValueError("unsupported pipeline op: " + str(op))

        cur_state[tname] = new_vals
        step_frob = math.sqrt(sum((a - b) ** 2 for a, b in zip(new_vals, before_vals)))
        step_reports.append({
            "step": idx,
            "op": op,
            "tensor": tname,
            "step_frobenius_delta": step_frob,
            **({"detail": detail} if detail else {}),
        })

    output = new_directory(output, source)
    stage = Path(tempfile.mkdtemp(prefix=".nogd-pipeline-out-", dir=output.parent))
    try:
        operations = []
        with TemporaryDirectory(prefix=".nogd-pipeline-") as work_str:
            work = Path(work_str)
            for idx, tname in enumerate(sorted(cur_state)):
                raw = _pack_all(cur_state[tname], meta_map[tname]["dtype"])
                blob = work / ("pipe_%04d.bin" % idx)
                blob.write_bytes(raw)
                operations.append({
                    "kind": "replace",
                    "tensor": tname,
                    "file": str(blob),
                    "sha256": sha(blob),
                })
            patch_dir = stage / "patch"
            manifest = build_patch(
                source,
                patch_dir,
                {
                    "source_sha256": fp["sha256"],
                    "hypothesis": hypothesis,
                    "operations": operations,
                },
            )

        report = {
            "schema": PIPELINE_SCHEMA,
            "source_sha256": fp["sha256"],
            "patch_sha256": manifest["patch_sha256"],
            "touched_tensors": sorted(cur_state),
            "steps_executed": len(step_reports),
            "steps": step_reports,
        }
        write_json(patch_dir / "pipeline-report.json", report)
        os.rename(patch_dir, output)
        return {"manifest": manifest, "report": report}
    finally:
        shutil.rmtree(stage, ignore_errors=True)
