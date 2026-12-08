"""Closed-form ROME, MEMIT, and Null-Space-Constrained Associative Weight Editing.

Treats a linear weight matrix W in R^{m x d} as an associative memory mapping keys k
to values v = W k, and solves for the exact closed-form update DeltaW with zero
gradient descent:
  - Single-fact ROME:  DeltaW = ((v* - W k*) (C^-1 k*)^T) / (k*^T C^-1 k*)
  - Batch MEMIT:       DeltaW = (V* - W K*) (K*^T C^-1 K* + ridge I)^-1 K*^T C^-1
  - AlphaEdit-MEMIT:   projects keys through the null-space projector P of preserved
                       activations K_0 so (DeltaW) K_0 == 0 AND (W + DeltaW) K* == V*.

Pure-stdlib linear algebra (Gaussian elimination with partial pivoting) with optional
NumPy fast-path; exports a standard reversible `nogd.patch.v1` bundle.
"""
import math
import os
from pathlib import Path
import shutil
import tempfile
from tempfile import TemporaryDirectory

from . import nullspace as ns_mod
from .checkpoint import build_patch, fingerprint, inventory, new_directory, pack, sha, tensor_bytes, unpack, write_json

try:
    import numpy as _np
except ImportError:  # pragma: no cover - optional dependency
    _np = None


def _solve_linear_system(a_mat, b_mat):
    """Solve A X = B for square A (n x n) and B (n x r) using partial-pivoting Gaussian elimination."""
    n = len(a_mat)
    r = len(b_mat[0])
    if _np is not None:
        try:
            return _np.linalg.solve(_np.asarray(a_mat, dtype=_np.float64), _np.asarray(b_mat, dtype=_np.float64)).tolist()
        except _np.linalg.LinAlgError as error:
            raise ValueError("singular or ill-conditioned linear system; increase ridge") from error

    aug = [list(a_mat[i]) + list(b_mat[i]) for i in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda row: abs(aug[row][col]))
        if abs(aug[pivot][col]) <= 1e-14:
            raise ValueError("singular or ill-conditioned linear system; increase ridge")
        if pivot != col:
            aug[col], aug[pivot] = aug[pivot], aug[col]
        piv_val = aug[col][col]
        aug[col] = [x / piv_val for x in aug[col]]
        for row in range(n):
            if row == col:
                continue
            factor = aug[row][col]
            if factor == 0.0:
                continue
            aug[row] = [aug[row][j] - factor * aug[col][j] for j in range(n + r)]
    return [aug[i][n:] for i in range(n)]


def _transpose(m):
    return [[m[r][c] for r in range(len(m))] for c in range(len(m[0]))]


def _matmul(a, b):
    return ns_mod._matmul(a, b)


def compute_memit_delta(
    weight_mat,
    keys,
    target_values,
    *,
    covariance=None,
    activations=None,
    ridge=1e-4,
    nullspace_threshold=1e-4,
):
    """Compute exact closed-form ROME/MEMIT (or AlphaEdit-MEMIT) weight delta `DeltaW`.

    - `weight_mat`: (m x d) weight matrix W.
    - `keys`: list of p key vectors, each length d (rows of K_star^T, i.e. p x d).
    - `target_values`: list of p desired output vectors, each length m (p x m).
    - `covariance`: optional (d x d) key covariance matrix C (defaults to I_d).
    - `activations`: optional (N x d) preserved activation keys K_0; when given, uses
      AlphaEdit null-space projection P so DeltaW @ K_0^T == 0 while solving for K*, V*.
    """
    m = len(weight_mat)
    d = len(weight_mat[0])
    k_rows = ns_mod._validate_matrix(keys, "keys")
    v_rows = ns_mod._validate_matrix(target_values, "target_values")
    p = len(k_rows)
    if len(v_rows) != p:
        raise ValueError("keys and target_values must have the same count")
    if len(k_rows[0]) != d or len(v_rows[0]) != m:
        raise ValueError("key/value dimensions must match W shape (%d, %d)" % (m, d))
    if ridge < 0.0 or not math.isfinite(ridge):
        raise ValueError("ridge must be finite and >= 0")

    # K_star is (d x p), V_star is (m x p)
    k_star = _transpose(k_rows)
    v_star = _transpose(v_rows)
    # Residual R = V_star - W @ K_star  (m x p)
    wk = _matmul(weight_mat, k_star)
    residual = [[v_star[r][c] - wk[r][c] for c in range(p)] for r in range(m)]

    ns_info = None
    if activations is not None and covariance is not None:
        raise ValueError("pass either activations (AlphaEdit-MEMIT) or covariance (MEMIT), not both")
    if activations is not None:
        if isinstance(activations, dict) and "activations" in activations:
            activations = activations["activations"]
        ns_info = ns_mod.compute_nullspace_projector(activations, threshold=nullspace_threshold)
        # Right-hand factor M = P @ K_star  (d x p)
        m_mat = _matmul(ns_info["projector"], k_star)
    elif covariance is not None:
        cov = ns_mod._validate_matrix(covariance, "covariance")
        if len(cov) != d or len(cov[0]) != d:
            raise ValueError("covariance must be (%d, %d)" % (d, d))
        cov_reg = [[cov[i][j] + (ridge if i == j else 0.0) for j in range(d)] for i in range(d)]
        # M = C^-1 @ K_star  (d x p)
        m_mat = _solve_linear_system(cov_reg, k_star)
    else:
        m_mat = k_star

    # Check key feasibility under null-space constraint (keys blocked by protected span K0)
    infeasible_keys = []
    if activations is not None:
        for c in range(p):
            res_norm = math.sqrt(sum(residual[r][c] ** 2 for r in range(m)))
            k_norm = math.sqrt(sum(k_star[r][c] ** 2 for r in range(d)))
            pk_norm = math.sqrt(sum(m_mat[r][c] ** 2 for r in range(d)))
            if res_norm > 1e-6 and (k_norm <= 1e-12 or pk_norm <= 1e-6 * k_norm):
                infeasible_keys.append(c)

    # Gram G = K_star^T @ M + ridge * I_p  (p x p)
    gram = _matmul(k_rows, m_mat)
    for i in range(p):
        gram[i][i] += ridge

    # Solve G @ X = R^T  -> X is (p x m), so X^T = R @ G^-1 is (m x p)
    x_sol = _solve_linear_system(gram, _transpose(residual))
    coeff = _transpose(x_sol)  # (m x p)
    # DeltaW = (R @ G^-1) @ M^T  (m x d)
    delta_w = _matmul(coeff, _transpose(m_mat))

    # Measure recall error before & after on (keys, target_values)
    def _recall_err(w_cur):
        pred = _matmul(w_cur, k_star)
        sq = sum((pred[r][c] - v_star[r][c]) ** 2 for r in range(m) for c in range(p))
        return math.sqrt(sq)

    w_new = [[weight_mat[r][c] + delta_w[r][c] for c in range(d)] for r in range(m)]
    err_before = _recall_err(weight_mat)
    err_after = _recall_err(w_new)
    drift_after = (
        ns_mod.preservation_drift(delta_w, activations, side="right")
        if activations is not None
        else None
    )
    feasible = len(infeasible_keys) == 0
    return delta_w, {
        "facts": p,
        "feasible": feasible,
        "infeasible_keys": infeasible_keys,
        "recall_error_before": err_before,
        "solver_recall_error_after": err_after,
        "recall_error_after": err_after,
        "frobenius_delta": math.sqrt(sum(delta_w[r][c] ** 2 for r in range(m) for c in range(d))),
        "nullspace": ({k: v for k, v in ns_info.items() if k != "projector"} if ns_info else None),
        "preservation_drift": drift_after,
        "solver_preservation_drift": drift_after,
    }


def edit_facts(
    source,
    output,
    tensor,
    keys,
    target_values,
    *,
    covariance=None,
    activations=None,
    ridge=1e-4,
    nullspace_threshold=1e-4,
    max_recall_error=None,
    allow_infeasible=False,
    hypothesis="Closed-form ROME/MEMIT associative fact edit.",
):
    """Apply a closed-form ROME/MEMIT edit to `tensor` and emit a reversible `nogd.patch.v1`.

    Verifies recall error and preservation drift on the ACTUAL packed/unpacked target dtype
    bytes (`F16`/`BF16`/`F32`/`F64`) rather than only float64 intermediates. Reports
    `feasible=False` and `ok=False` when any requested key is blocked by the protected
    activation span `activations` or when stored recall error exceeds `max_recall_error`.
    """
    source = Path(source).resolve()
    inv = inventory(source)
    if tensor not in inv:
        raise KeyError("unknown tensor: " + tensor)
    meta = inv[tensor]
    if len(meta["shape"]) != 2 or meta["dtype"] not in ("BF16", "F16", "F32", "F64"):
        raise ValueError("ROME/MEMIT edit requires a 2D floating-point tensor")
    rows, cols = meta["shape"]
    vals = unpack(tensor_bytes(source, tensor, inv), meta["dtype"])
    w_mat = [vals[r * cols : (r + 1) * cols] for r in range(rows)]

    delta_w, info = compute_memit_delta(
        w_mat,
        keys,
        target_values,
        covariance=covariance,
        activations=activations,
        ridge=ridge,
        nullspace_threshold=nullspace_threshold,
    )
    updated = bytearray()
    for r in range(rows):
        for c in range(cols):
            updated.extend(pack(w_mat[r][c] + delta_w[r][c], meta["dtype"]))

    # Read back ACTUAL stored dtype weights to measure post-serialization recall & drift
    stored_vals = unpack(bytes(updated), meta["dtype"])
    w_stored = [stored_vals[r * cols : (r + 1) * cols] for r in range(rows)]
    delta_stored = [[w_stored[r][c] - w_mat[r][c] for c in range(cols)] for r in range(rows)]
    k_rows = ns_mod._validate_matrix(keys, "keys")
    v_rows = ns_mod._validate_matrix(target_values, "target_values")
    k_star = _transpose(k_rows)
    v_star = _transpose(v_rows)
    pred_stored = _matmul(w_stored, k_star)
    p_cnt = len(k_rows)
    stored_err = math.sqrt(sum((pred_stored[r][c] - v_star[r][c]) ** 2 for r in range(rows) for c in range(p_cnt)))
    act_unwrapped = activations["activations"] if isinstance(activations, dict) and "activations" in activations else activations
    stored_drift = (
        ns_mod.preservation_drift(delta_stored, act_unwrapped, side="right")
        if act_unwrapped is not None
        else None
    )

    tol_ok = True if max_recall_error is None else (stored_err <= float(max_recall_error))
    feasible = bool(info["feasible"])
    ok = (feasible or bool(allow_infeasible)) and tol_ok
    info["recall_error_after"] = stored_err
    info["stored_recall_error_after"] = stored_err
    info["quantization_residual"] = abs(stored_err - info["solver_recall_error_after"])
    info["preservation_drift"] = stored_drift
    info["stored_preservation_drift"] = stored_drift
    info["recall_met"] = tol_ok and feasible
    info["ok"] = ok

    fp = fingerprint(source)
    output = new_directory(output, source)
    stage = Path(tempfile.mkdtemp(prefix=".nogd-rome-out-", dir=output.parent))
    try:
        with TemporaryDirectory(prefix=".nogd-rome-") as work_str:
            blob = Path(work_str) / "rome.bin"
            blob.write_bytes(updated)
            patch_dir = stage / "patch"
            manifest = build_patch(
                source,
                patch_dir,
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
            "schema": "nogd.rome.v1",
            "tensor": tensor,
            "shape": [rows, cols],
            "dtype": meta["dtype"],
            "patch_sha256": manifest["patch_sha256"],
            **info,
        }
        write_json(patch_dir / "rome-report.json", report)
        os.rename(patch_dir, output)
        return {"ok": ok, "manifest": manifest, "report": report}
    finally:
        shutil.rmtree(stage, ignore_errors=True)
