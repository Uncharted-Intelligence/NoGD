"""AlphaEdit-style null-space projection for training-free weight edits.

Projects candidate weight updates onto the null space of preserved activation
covariance C = (1/N) K_0^T K_0 so that (DeltaW @ P) @ k_0 == 0 for every
preserved input k_0, eliminating collateral drift without gradient descent.

Uses NumPy when installed and falls back to an exact pure-stdlib symmetric
Jacobi eigensolver so core functionality works with zero external dependencies.
"""
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from .checkpoint import build_patch, fingerprint, inventory, pack, sha, tensor_bytes, unpack

try:
    import numpy as _np
except ImportError:  # pragma: no cover - optional dependency
    _np = None


def _validate_matrix(mat, label):
    if isinstance(mat, dict) and "activations" in mat:
        mat = mat["activations"]
    if not isinstance(mat, (list, tuple)) or not mat:
        raise ValueError(label + " must be a non-empty 2D sequence")
    cols = len(mat[0])
    if cols == 0:
        raise ValueError(label + " must have at least one column")
    out = []
    for row in mat:
        if len(row) != cols:
            raise ValueError(label + " must have uniform row length")
        vals = [float(x) for x in row]
        if any(not math.isfinite(x) for x in vals):
            raise ValueError(label + " contains non-finite values")
        out.append(vals)
    return out


def _jacobi_eigh(matrix, max_sweeps=100, tol=1e-12):
    """Pure-stdlib cyclic Jacobi eigendecomposition for real symmetric matrices."""
    n = len(matrix)
    a = [row[:] for row in matrix]
    v = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for _ in range(max_sweeps):
        max_off = 0.0
        for p in range(n):
            for q in range(p + 1, n):
                apq = a[p][q]
                if abs(apq) > max_off:
                    max_off = abs(apq)
                if abs(apq) <= tol:
                    continue
                app = a[p][p]
                aqq = a[q][q]
                tau = (aqq - app) / (2.0 * apq)
                t = (1.0 / (abs(tau) + math.sqrt(1.0 + tau * tau))) * (1.0 if tau >= 0.0 else -1.0)
                c = 1.0 / math.sqrt(1.0 + t * t)
                s = t * c
                a[p][p] = app - t * apq
                a[q][q] = aqq + t * apq
                a[p][q] = 0.0
                a[q][p] = 0.0
                for k in range(n):
                    if k != p and k != q:
                        akp, akq = a[k][p], a[k][q]
                        a[k][p] = a[p][k] = c * akp - s * akq
                        a[k][q] = a[q][k] = s * akp + c * akq
                for k in range(n):
                    vkp, vkq = v[k][p], v[k][q]
                    v[k][p] = c * vkp - s * vkq
                    v[k][q] = s * vkp + c * vkq
        if max_off <= tol:
            break
    evals = [a[i][i] for i in range(n)]
    # Return (evals, eigenvectors_as_columns)
    return evals, v


def _matmul(a, b):
    rows, inner = len(a), len(a[0])
    cols = len(b[0])
    if len(b) != inner:
        raise ValueError("matrix dimension mismatch: (%d, %d) @ (%d, %d)" % (rows, inner, len(b), cols))
    if _np is not None:
        return (_np.asarray(a, dtype=_np.float64) @ _np.asarray(b, dtype=_np.float64)).tolist()
    bt = [[b[k][j] for k in range(inner)] for j in range(cols)]
    return [
        [sum(x * y for x, y in zip(row, col)) for col in bt]
        for row in a
    ]


def compute_nullspace_projector(activations, *, threshold=1e-4):
    """Compute the orthogonal projector P = U_null U_null^T onto the null space of `activations`.

    `activations` is an (N, d) matrix where each row is a preserved activation/key vector.
    Eigenvalues of C = (1/N) K_0^T K_0 with lambda <= threshold * max(lambda_max, 1e-12)
    span the null space.
    """
    if threshold < 0.0 or not math.isfinite(threshold):
        raise ValueError("threshold must be a finite non-negative number")
    k0 = _validate_matrix(activations, "activations")
    n_samples, dim = len(k0), len(k0[0])

    if _np is not None:
        arr = _np.asarray(k0, dtype=_np.float64)
        max_abs = float(_np.max(_np.abs(arr))) if arr.size else 0.0
        scale = max_abs if max_abs > 1.0 else 1.0
        scaled = arr / scale
        with _np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            cov = (scaled.T @ scaled) / float(n_samples)
        if not _np.all(_np.isfinite(cov)):
            raise ValueError("non-finite covariance encountered during null-space projection")
        evals, evecs = _np.linalg.eigh(cov)
        max_eig = float(max(evals.max(), 0.0)) * (scale * scale)
        cutoff = threshold * max(float(max(evals.max(), 0.0)), 1e-12)
        mask = evals <= cutoff
        u_null = evecs[:, mask]
        if u_null.shape[1]:
            with _np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                proj_arr = u_null @ u_null.T
            proj = proj_arr.tolist()
        else:
            proj = [[0.0] * dim for _ in range(dim)]
        null_rank = int(mask.sum())
    else:
        cov = [
            [sum(k0[s][i] * k0[s][j] for s in range(n_samples)) / float(n_samples) for j in range(dim)]
            for i in range(dim)
        ]
        evals, evecs = _jacobi_eigh(cov)
        max_eig = max(max(evals), 0.0)
        cutoff = threshold * max(max_eig, 1e-12)
        null_cols = [j for j, val in enumerate(evals) if val <= cutoff]
        null_rank = len(null_cols)
        proj = [
            [sum(evecs[i][c] * evecs[j][c] for c in null_cols) for j in range(dim)]
            for i in range(dim)
        ]

    return {
        "projector": proj,
        "dim": dim,
        "samples": n_samples,
        "preserved_rank": dim - null_rank,
        "null_rank": null_rank,
        "max_eigenvalue": max_eig,
        "threshold": float(threshold),
    }


def project_delta(delta_w, projector, *, side="right"):
    """Project a 2D weight delta `delta_w` onto the null space defined by `projector`.

    - `side="right"` (default): returns `delta_w @ P`, guaranteeing `(delta_w @ P) @ k_0 == 0`
      for preserved input/key vectors `k_0` (AlphaEdit standard for linear layer weights `y = W x`).
    - `side="left"`: returns `P @ delta_w`, guaranteeing `k_0^T @ (P @ delta_w) == 0`.
    """
    dw = _validate_matrix(delta_w, "delta_w")
    proj = projector["projector"] if isinstance(projector, dict) else _validate_matrix(projector, "projector")
    if side == "right":
        return _matmul(dw, proj)
    if side == "left":
        return _matmul(proj, dw)
    raise ValueError("side must be 'right' or 'left'")


def preservation_drift(delta_w, activations, *, side="right"):
    """Measure Frobenius and max-abs output drift induced by `delta_w` on `activations`."""
    dw = _validate_matrix(delta_w, "delta_w")
    k0 = _validate_matrix(activations, "activations")
    if side == "right":
        # Each row of k0 is an input vector x; output drift is dw @ k0^T
        k0_t = [[k0[s][j] for s in range(len(k0))] for j in range(len(k0[0]))]
        drift = _matmul(dw, k0_t)
    elif side == "left":
        drift = _matmul(k0, dw)
    else:
        raise ValueError("side must be 'right' or 'left'")
    sq_sum = 0.0
    max_abs = 0.0
    for row in drift:
        for val in row:
            av = abs(val)
            if av > max_abs:
                max_abs = av
            sq_sum += val * val
    return {"frobenius": math.sqrt(sq_sum), "max_abs": max_abs}


def build_nullspace_patch(
    source,
    output,
    tensor_name,
    delta_w,
    activations,
    hypothesis,
    *,
    threshold=1e-4,
    side="right",
):
    """Project `delta_w` onto the null space of `activations` and export a reversible NoGD patch."""
    source = Path(source).resolve()
    inv = inventory(source)
    if tensor_name not in inv:
        raise KeyError("unknown tensor: " + tensor_name)
    meta = inv[tensor_name]
    if len(meta["shape"]) != 2 or meta["dtype"] not in ("BF16", "F16", "F32", "F64"):
        raise ValueError("null-space patch requires a 2D floating-point weight matrix")
    rows, cols = meta["shape"]
    dw = _validate_matrix(delta_w, "delta_w")
    if len(dw) != rows or len(dw[0]) != cols:
        raise ValueError("delta_w shape mismatch: expected (%d, %d)" % (rows, cols))

    ns = compute_nullspace_projector(activations, threshold=threshold)
    drift_before = preservation_drift(dw, activations, side=side)
    dw_proj = project_delta(dw, ns, side=side)
    drift_after = preservation_drift(dw_proj, activations, side=side)

    current = unpack(tensor_bytes(source, tensor_name, inv), meta["dtype"])
    updated = bytearray()
    for r in range(rows):
        base = r * cols
        for c in range(cols):
            updated.extend(pack(current[base + c] + dw_proj[r][c], meta["dtype"]))

    fp = fingerprint(source)
    with TemporaryDirectory(prefix=".nogd-nullspace-") as work_str:
        blob = Path(work_str) / "projected.bin"
        blob.write_bytes(updated)
        manifest = build_patch(
            source,
            output,
            {
                "source_sha256": fp["sha256"],
                "hypothesis": hypothesis,
                "operations": [
                    {
                        "kind": "replace",
                        "tensor": tensor_name,
                        "file": str(blob),
                        "sha256": sha(blob),
                    }
                ],
            },
        )
    return {
        "manifest": manifest,
        "projection": {k: v for k, v in ns.items() if k != "projector"},
        "side": side,
        "drift_before": drift_before,
        "drift_after": drift_after,
    }
