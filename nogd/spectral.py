"""Singular Value Weight Editing (SVD-space surgery & low-rank compression).

Factorizes a 2D weight matrix W = U Sigma V^T and edits only the singular values
Sigma (`truncate`, `scale`, `clamp`) while preserving learned orthogonal bases
U and V^T, exporting a standard reversible `nogd.patch.v1` bundle.

Uses NumPy when installed and falls back to an exact pure-stdlib Jacobi SVD so
core functionality works with zero external dependencies.
"""
import math
from pathlib import Path
import random
from tempfile import TemporaryDirectory

from .checkpoint import build_patch, fingerprint, inventory, pack, sha, tensor_bytes, unpack, write_json
from .nullspace import _jacobi_eigh, _matmul

try:
    import numpy as _np
except ImportError:  # pragma: no cover - optional dependency
    _np = None


def _qr_columns(mat):
    """Thin Modified Gram-Schmidt QR returning orthonormal columns Q (m x k)."""
    m = len(mat)
    k = len(mat[0])
    q_cols = []
    for j in range(k):
        v = [mat[r][j] for r in range(m)]
        for q in q_cols:
            dot = sum(vi * qi for vi, qi in zip(v, q))
            v = [vi - dot * qi for vi, qi in zip(v, q)]
        norm = math.sqrt(sum(x * x for x in v))
        if norm > 1e-12:
            q_cols.append([x / norm for x in v])
    if not q_cols:
        return [[0.0] for _ in range(m)]
    r_k = len(q_cols)
    return [[q_cols[j][r] for j in range(r_k)] for r in range(m)]


def randomized_svd(matrix, rank, *, oversample=8, n_iter=2, seed=0):
    """Halko-Martinsson-Tropp randomized truncated SVD (U_r, S_r, Vt_r).

    Runs in O(m * n * (rank + oversample)) instead of O(m * n * min(m, n)),
    accelerating large LLM weight matrices while preserving accuracy.
    """
    m = len(matrix)
    n = len(matrix[0])
    k = min(int(rank), m, n)
    if k < 1:
        raise ValueError("rank must be >= 1")
    l = min(k + int(oversample), m, n)
    if l >= min(m, n):
        u, s, vt = full_svd(matrix)
        return [row[:k] for row in u], s[:k], vt[:k]

    if _np is not None:
        arr = _np.asarray(matrix, dtype=_np.float64)
        rng = _np.random.default_rng(int(seed))
        omega = rng.standard_normal((n, l))
        y = arr @ omega
        q, _ = _np.linalg.qr(y, mode="reduced")
        for _ in range(int(n_iter)):
            z = arr.T @ q
            qz, _ = _np.linalg.qr(z, mode="reduced")
            y = arr @ qz
            q, _ = _np.linalg.qr(y, mode="reduced")
        b = q.T @ arr
        ub, s, vt = _np.linalg.svd(b, full_matrices=False)
        u = q @ ub
        return u[:, :k].tolist(), s[:k].tolist(), vt[:k, :].tolist()

    rng = random.Random(int(seed))
    omega = [[rng.gauss(0.0, 1.0) for _ in range(l)] for _ in range(n)]
    y = _matmul(matrix, omega)
    q = _qr_columns(y)
    at = [[matrix[r][c] for r in range(m)] for c in range(n)]
    for _ in range(int(n_iter)):
        qz = _qr_columns(_matmul(at, q))
        q = _qr_columns(_matmul(matrix, qz))
    qt = [[q[r][c] for r in range(m)] for c in range(len(q[0]))]
    b = _matmul(qt, matrix)
    ub, s, vt = full_svd(b)
    u = _matmul(q, ub)
    return [row[:k] for row in u], s[:k], vt[:k]


def full_svd(matrix):
    """Compute thin SVD (U, S, Vt) of a 2D list `matrix` (m x n), sorted by descending S.

    Returns `(U, S, Vt)` where `U` is `m x k`, `S` is length `k = min(m, n)`, `Vt` is `k x n`.
    """
    m = len(matrix)
    n = len(matrix[0])
    k = min(m, n)
    if _np is not None:
        arr = _np.asarray(matrix, dtype=_np.float64)
        u, s, vt = _np.linalg.svd(arr, full_matrices=False)
        return u.tolist(), s.tolist(), vt.tolist()

    if m <= n:
        gram = [
            [sum(matrix[i][c] * matrix[j][c] for c in range(n)) for j in range(m)]
            for i in range(m)
        ]
        evals, evecs = _jacobi_eigh(gram)
        order = sorted(range(m), key=lambda idx: -evals[idx])
        s = [math.sqrt(max(0.0, evals[idx])) for idx in order]
        u = [[evecs[r][idx] for idx in order] for r in range(m)]
        vt = []
        for rank_idx, sv in enumerate(s):
            if sv > 1e-12:
                vt.append([
                    sum(u[r][rank_idx] * matrix[r][c] for r in range(m)) / sv
                    for c in range(n)
                ])
            else:
                vt.append([0.0] * n)
        return u, s, vt
    else:
        gram = [
            [sum(matrix[r][i] * matrix[r][j] for r in range(m)) for j in range(n)]
            for i in range(n)
        ]
        evals, evecs = _jacobi_eigh(gram)
        order = sorted(range(n), key=lambda idx: -evals[idx])
        s = [math.sqrt(max(0.0, evals[idx])) for idx in order]
        vt = [[evecs[c][idx] for c in range(n)] for idx in order]
        u_cols = []
        for rank_idx, sv in enumerate(s):
            if sv > 1e-12:
                u_cols.append([
                    sum(matrix[r][c] * vt[rank_idx][c] for c in range(n)) / sv
                    for r in range(m)
                ])
            else:
                u_cols.append([0.0] * m)
        u = [[u_cols[j][r] for j in range(k)] for r in range(m)]
        return u, s, vt


def reconstruct_svd(u, s, vt):
    """Reconstruct `U @ diag(S) @ Vt` as a 2D list of floats."""
    if _np is not None:
        u_a = _np.asarray(u, dtype=_np.float64)
        s_a = _np.asarray(s, dtype=_np.float64)
        vt_a = _np.asarray(vt, dtype=_np.float64)
        return ((u_a * s_a) @ vt_a).tolist()
    m = len(u)
    k = len(s)
    n = len(vt[0])
    out = [[0.0] * n for _ in range(m)]
    for j in range(k):
        sj = s[j]
        if sj == 0.0:
            continue
        vj = vt[j]
        for r in range(m):
            urj = u[r][j] * sj
            if urj == 0.0:
                continue
            row = out[r]
            for c in range(n):
                row[c] += urj * vj[c]
    return out


def apply_spectral_transform(
    matrix,
    *,
    mode,
    rank=None,
    scale_factors=None,
    min_sv=None,
    max_sv=None,
    randomized=False,
):
    """Transform a 2D matrix in singular-value space, returning `(new_matrix, info)`."""
    if mode not in ("truncate", "scale", "clamp"):
        raise ValueError("mode must be 'truncate', 'scale', or 'clamp'")
    max_rank = min(len(matrix), len(matrix[0]))
    if randomized and mode == "truncate":
        if rank is None or type(rank) is not int or not 1 <= rank <= max_rank:
            raise ValueError("truncate requires integer rank in [1, %d]" % max_rank)
        u, s, vt = randomized_svd(matrix, rank=rank)
        k = len(s)
        new_s = list(s)
        orig_energy = sum(matrix[r][c] ** 2 for r in range(len(matrix)) for c in range(len(matrix[0])))
    else:
        u, s, vt = full_svd(matrix)
        k = len(s)
        new_s = list(s)
        orig_energy = sum(v * v for v in s)

    if mode == "truncate":
        if rank is None or type(rank) is not int or not 1 <= rank <= max_rank:
            raise ValueError("truncate requires integer rank in [1, %d]" % max_rank)
        for i in range(rank, k):
            new_s[i] = 0.0
    elif mode == "scale":
        if scale_factors is None:
            raise ValueError("scale mode requires scale_factors")
        if isinstance(scale_factors, dict):
            for idx_key, factor in scale_factors.items():
                idx = int(idx_key) - 1  # 1-based singular rank
                if not 0 <= idx < k:
                    raise ValueError("singular rank out of range [1, %d]: %s" % (k, idx_key))
                f = float(factor)
                if not math.isfinite(f) or f < 0.0:
                    raise ValueError("scale factor must be finite and >= 0")
                new_s[idx] = s[idx] * f
        elif isinstance(scale_factors, (list, tuple)):
            if len(scale_factors) > k:
                raise ValueError("too many scale_factors (max %d)" % k)
            for idx, factor in enumerate(scale_factors):
                f = float(factor)
                if not math.isfinite(f) or f < 0.0:
                    raise ValueError("scale factor must be finite and >= 0")
                new_s[idx] = s[idx] * f
        else:
            raise ValueError("scale_factors must be a list or dict mapping 1-based rank -> factor")
    elif mode == "clamp":
        lo = 0.0 if min_sv is None else float(min_sv)
        hi = float("inf") if max_sv is None else float(max_sv)
        if math.isnan(lo) or math.isnan(hi) or not math.isfinite(lo) or lo < 0.0 or hi < lo:
            raise ValueError("invalid clamp bounds [min_sv, max_sv]")
        for i in range(k):
            if s[i] > 0.0:
                new_s[i] = max(lo, min(hi, s[i]))

    rebuilt = reconstruct_svd(u, new_s, vt)
    new_energy = sum(v * v for v in new_s)
    frob_diff = math.sqrt(
        sum((rebuilt[r][c] - matrix[r][c]) ** 2 for r in range(len(matrix)) for c in range(len(matrix[0])))
    )
    info = {
        "mode": mode,
        "singular_values_before": s,
        "singular_values_after": new_s,
        "energy_ratio": (new_energy / orig_energy) if orig_energy > 0.0 else 1.0,
        "frobenius_diff": frob_diff,
    }
    return rebuilt, info


def spectral_edit(
    source,
    output,
    tensor,
    *,
    mode,
    rank=None,
    scale_factors=None,
    min_sv=None,
    max_sv=None,
    randomized=False,
    hypothesis="Singular-value spectral weight edit.",
):
    """Apply an SVD-space edit to a 2D checkpoint tensor and emit a reversible `nogd.patch.v1`."""
    source = Path(source).resolve()
    inv = inventory(source)
    if tensor not in inv:
        raise KeyError("unknown tensor: " + tensor)
    meta = inv[tensor]
    if len(meta["shape"]) != 2:
        raise ValueError("spectral edit requires a 2D matrix tensor")
    if meta["dtype"] not in ("BF16", "F16", "F32", "F64"):
        raise ValueError("spectral edit requires a floating-point tensor")
    rows, cols = meta["shape"]
    vals = unpack(tensor_bytes(source, tensor, inv), meta["dtype"])
    mat = [vals[r * cols : (r + 1) * cols] for r in range(rows)]

    rebuilt, info = apply_spectral_transform(
        mat,
        mode=mode,
        rank=rank,
        scale_factors=scale_factors,
        min_sv=min_sv,
        max_sv=max_sv,
        randomized=randomized,
    )
    updated = bytearray()
    for r in range(rows):
        for c in range(cols):
            updated.extend(pack(rebuilt[r][c], meta["dtype"]))

    fp = fingerprint(source)
    with TemporaryDirectory(prefix=".nogd-spectral-") as work_str:
        blob = Path(work_str) / "spectral.bin"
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
                        "tensor": tensor,
                        "file": str(blob),
                        "sha256": sha(blob),
                    }
                ],
            },
        )
    report = {
        "schema": "nogd.spectral.v1",
        "tensor": tensor,
        "shape": [rows, cols],
        "dtype": meta["dtype"],
        "patch_sha256": manifest["patch_sha256"],
        **info,
    }
    write_json(Path(output) / "spectral-report.json", report)
    return {"manifest": manifest, "report": report}
