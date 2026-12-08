"""Gabliteration: multi-directional, layer-weighted residual orthogonalization.

Generalizes single-vector abliteration by:
  1. Orthonormalizing a multi-directional behavioral subspace Q via Modified Gram-Schmidt.
  2. Applying per-layer/per-tensor strength schedules alpha_l:
       W' = W - alpha_l * (Q Q^T) W   (axis="cols", residual-writing matrices)
       W' = W - alpha_l * W (Q Q^T)   (axis="rows")
  3. Optionally guarding each tensor delta with AlphaEdit null-space projection
     (`nogd.nullspace`) so preserved calibration activations incur zero drift.
  4. Emitting one atomic, SHA-256-verified reversible `nogd.patch.v1` bundle.
"""
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from . import nullspace as ns_mod
from .checkpoint import build_patch, fingerprint, inventory, pack, sha, tensor_bytes, unpack, write_json

try:
    import numpy as _np
except ImportError:  # pragma: no cover - optional dependency
    _np = None


def orthonormal_basis(vectors, *, tol=1e-8):
    """Build an orthonormal basis (list of unit vectors) for `vectors` via Modified Gram-Schmidt."""
    if isinstance(vectors, dict) and "vector" in vectors:
        vectors = [vectors["vector"]]
    if not isinstance(vectors, (list, tuple)) or not vectors:
        raise ValueError("directions must be a non-empty list of vectors")
    unwrapped = [raw["vector"] if isinstance(raw, dict) and "vector" in raw else raw for raw in vectors]
    dim = len(unwrapped[0])
    if dim == 0:
        raise ValueError("direction vectors must be non-empty")
    basis = []
    for raw in unwrapped:
        if len(raw) != dim:
            raise ValueError("all direction vectors must have the same length (%d)" % dim)
        v = [float(x) for x in raw]
        if any(not math.isfinite(x) for x in v):
            raise ValueError("direction vector contains non-finite values")
        for q in basis:
            dot = sum(vi * qi for vi, qi in zip(v, q))
            v = [vi - dot * qi for vi, qi in zip(v, q)]
        norm = math.sqrt(sum(x * x for x in v))
        if norm > tol:
            basis.append([x / norm for x in v])
    if not basis:
        raise ValueError("direction vectors have zero span")
    return basis


def project_out_subspace_matrix(matrix, basis, *, alpha=1.0, axis="cols"):
    """Compute `(new_matrix, delta_matrix, alignment_before, alignment_after)` for a 2D matrix."""
    if axis not in ("cols", "rows"):
        raise ValueError("axis must be 'cols' or 'rows'")
    alpha = float(alpha)
    if not math.isfinite(alpha) or not (0.0 <= alpha <= 2.0):
        raise ValueError("alpha must be finite and in [0, 2]")
    rows = len(matrix)
    cols = len(matrix[0])
    dim = len(basis[0])
    expected = rows if axis == "cols" else cols
    if dim != expected:
        raise ValueError("subspace dim (%d) does not match tensor %s dim (%d)" % (dim, axis, expected))

    if _np is not None:
        w = _np.asarray(matrix, dtype=_np.float64)
        q = _np.asarray(basis, dtype=_np.float64)  # (k, dim)
        if axis == "cols":
            proj_before = q @ w  # (k, cols)
            delta = -alpha * (q.T @ proj_before)
            new_w = w + delta
            proj_after = q @ new_w
        else:
            proj_before = w @ q.T  # (rows, k)
            delta = -alpha * (proj_before @ q)
            new_w = w + delta
            proj_after = new_w @ q.T
        return (
            new_w.tolist(),
            delta.tolist(),
            float(_np.linalg.norm(proj_before)),
            float(_np.linalg.norm(proj_after)),
        )

    delta = [[0.0] * cols for _ in range(rows)]
    align_before_sq = 0.0
    if axis == "cols":
        for c in range(cols):
            for q in basis:
                dot = sum(matrix[r][c] * q[r] for r in range(rows))
                align_before_sq += dot * dot
                coeff = -alpha * dot
                for r in range(rows):
                    delta[r][c] += coeff * q[r]
    else:
        for r in range(rows):
            for q in basis:
                dot = sum(matrix[r][c] * q[c] for c in range(cols))
                align_before_sq += dot * dot
                coeff = -alpha * dot
                for c in range(cols):
                    delta[r][c] += coeff * q[c]

    new_mat = [[matrix[r][c] + delta[r][c] for c in range(cols)] for r in range(rows)]
    align_after_sq = 0.0
    if axis == "cols":
        for c in range(cols):
            for q in basis:
                dot = sum(new_mat[r][c] * q[r] for r in range(rows))
                align_after_sq += dot * dot
    else:
        for r in range(rows):
            for q in basis:
                dot = sum(new_mat[r][c] * q[c] for c in range(cols))
                align_after_sq += dot * dot

    return new_mat, delta, math.sqrt(align_before_sq), math.sqrt(align_after_sq)


def gabliterate(
    source,
    output,
    targets,
    directions,
    *,
    axis="cols",
    activations_by_tensor=None,
    nullspace_threshold=1e-4,
    nullspace_side="right",
    hypothesis="Multi-directional layer-weighted orthogonalization (Gabliteration).",
):
    """Orthogonalize multiple target matrices against a direction subspace in one reversible patch.

    `targets`: list of `{"tensor": name, "alpha": float}` (or plain tensor names, defaulting alpha=1.0).
    `directions`: list of 1D vectors spanning the subspace to remove.
    `activations_by_tensor`: optional dict `{tensor_name: activations_2d}` for AlphaEdit null-space guarding.
    """
    source = Path(source).resolve()
    inv = inventory(source)
    fp = fingerprint(source)
    basis = orthonormal_basis(directions)
    if not targets:
        raise ValueError("targets must be non-empty")

    norm_targets = []
    seen = set()
    for item in targets:
        if isinstance(item, str):
            tname, alpha = item, 1.0
        else:
            tname = item["tensor"]
            alpha = float(item.get("alpha", 1.0))
        if tname in seen:
            raise ValueError("duplicate target tensor: " + tname)
        seen.add(tname)
        if tname not in inv:
            raise KeyError("unknown tensor: " + tname)
        meta = inv[tname]
        if len(meta["shape"]) != 2 or meta["dtype"] not in ("BF16", "F16", "F32", "F64"):
            raise ValueError("gabliterate requires 2D floating-point tensors: " + tname)
        norm_targets.append((tname, alpha, meta))

    activations_by_tensor = activations_by_tensor or {}
    operations = []
    tensor_reports = []

    with TemporaryDirectory(prefix=".nogd-gabliterate-") as work_str:
        work = Path(work_str)
        for idx, (tname, alpha, meta) in enumerate(norm_targets):
            rows, cols = meta["shape"]
            vals = unpack(tensor_bytes(source, tname, inv), meta["dtype"])
            mat = [vals[r * cols : (r + 1) * cols] for r in range(rows)]
            new_mat, delta, ab, aa = project_out_subspace_matrix(mat, basis, alpha=alpha, axis=axis)

            drift_after = None
            if tname in activations_by_tensor:
                acts = activations_by_tensor[tname]
                ns = ns_mod.compute_nullspace_projector(acts, threshold=nullspace_threshold)
                delta = ns_mod.project_delta(delta, ns, side=nullspace_side)
                new_mat = [[mat[r][c] + delta[r][c] for c in range(cols)] for r in range(rows)]
                drift_after = ns_mod.preservation_drift(delta, acts, side=nullspace_side)
                # Recompute post-guard alignment
                aa_sq = 0.0
                if axis == "cols":
                    for c in range(cols):
                        for q in basis:
                            dot = sum(new_mat[r][c] * q[r] for r in range(rows))
                            aa_sq += dot * dot
                else:
                    for r in range(rows):
                        for q in basis:
                            dot = sum(new_mat[r][c] * q[c] for c in range(cols))
                            aa_sq += dot * dot
                aa = math.sqrt(aa_sq)

            frob_delta = math.sqrt(sum(delta[r][c] ** 2 for r in range(rows) for c in range(cols)))
            updated = bytearray()
            for r in range(rows):
                for c in range(cols):
                    updated.extend(pack(new_mat[r][c], meta["dtype"]))
            blob = work / ("gab_%04d.bin" % idx)
            blob.write_bytes(updated)
            operations.append({
                "kind": "replace",
                "tensor": tname,
                "file": str(blob),
                "sha256": sha(blob),
            })
            tensor_reports.append({
                "tensor": tname,
                "alpha": alpha,
                "frobenius_delta": frob_delta,
                "subspace_alignment_before": ab,
                "subspace_alignment_after": aa,
                "nullspace_guarded": tname in activations_by_tensor,
                "preservation_drift": drift_after,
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

    report = {
        "schema": "nogd.gabliteration.v1",
        "patch_sha256": manifest["patch_sha256"],
        "axis": axis,
        "subspace_rank": len(basis),
        "subspace_dim": len(basis[0]),
        "tensors": tensor_reports,
    }
    write_json(Path(output) / "gabliteration-report.json", report)
    return {"manifest": manifest, "report": report}
