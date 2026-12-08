"""Hybrid Weight-Space Programming (WSP): Python + Inline Solved Perceptrons -> Circuit Weights.

Combines interpretable symbolic Python logic (`H`, `R`, `I`, `G`, `MUL`, `MUX`,
`LOOKUP`, `ARGMAX`) with inline closed-form `solved_perceptron` and
`prototype_head` sub-functions solved via exact Ridge / least-squares and
prototype clustering (zero gradient descent, zero backpropagation), then traces
and compiles the entire hybrid program from all-zero tensors into one reversible
`nogd.circuit.v1` CSR safetensors checkpoint.

Core linear algebra runs in pure Python stdlib with an automatic NumPy fast path
when NumPy is installed.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
import json
import math
import numbers
from pathlib import Path
import random
import shutil
import struct
import sys

from .assoc import AssociativeMemory
from .audit import (
    check_boundaries,
    check_efficiency,
    check_locality,
    check_lockstep,
    check_rollback,
    check_zero_ablation,
)
from .circuit import (
    CompiledNetwork,
    Graph,
    _parabolic_lookup,
    compile_checkpoint,
)

try:
    import numpy as _np
except ImportError:  # pragma: no cover - optional fast path
    _np = None

HAS_NUMPY = _np is not None
SOLVE_SCHEMA = "nogd.hybrid.v1"
EXACT_LIMIT = 2.0 ** 52
VALID_PERCEPTRON_ACTIVATIONS = frozenset({"linear", "relu", "step"})
VALID_PROTOTYPE_METRICS = frozenset({"cosine", "dot", "neg_l2_shifted", "exact_neg_l2"})


class PurityError(RuntimeError):
    """Raised when data-dependent untraceable Python control flow or builtins execute during trace."""


# ---------------------------------------------------------------------------
# Exact F32 & dyadic helpers
# ---------------------------------------------------------------------------
def f32_round(value):
    """Round a finite float to IEEE-754 single precision (F32)."""
    val = float(value)
    if not math.isfinite(val):
        raise ValueError("non-finite weight value: %r" % (value,))
    try:
        out = struct.unpack("<f", struct.pack("<f", val))[0]
    except OverflowError as error:
        raise ValueError("weight overflows float32: %r" % (value,)) from error
    if not math.isfinite(out):
        raise ValueError("weight overflows float32: %r" % (value,))
    return 0.0 if out == 0.0 else out


def f32_exact(value):
    """Return True iff `value` is finite and losslessly representable in F32."""
    val = float(value)
    if not math.isfinite(val):
        return False
    try:
        return struct.unpack("<f", struct.pack("<f", val))[0] == val
    except OverflowError:
        return False


def dyadic_quantize(value, bits):
    """Round `value` onto the exact dyadic grid `k / 2**bits`, preserving F32 exactness."""
    val = float(value)
    if not math.isfinite(val):
        raise ValueError("non-finite value: %r" % (value,))
    if bits is None:
        return f32_round(val)
    scale = math.ldexp(1.0, int(bits))
    q = round(val * scale) / scale
    if q == 0.0:
        return 0.0
    if f32_exact(q):
        return q
    return f32_round(q)


def is_pow2(c):
    """Return True iff `|c|` is an exact finite power of two."""
    c = abs(float(c))
    return c != 0.0 and math.isfinite(c) and math.frexp(c)[0] == 0.5


def dyexp(c):
    """Smallest integer `q >= 0` such that `c * 2**q` is an exact integer."""
    c = float(c)
    if c == 0.0 or not math.isfinite(c):
        return 0
    m, e = math.frexp(abs(c))
    mi, ex = int(m * (1 << 53)), e - 53
    while mi % 2 == 0:
        mi //= 2
        ex += 1
    return max(0, -ex)


def _isnum(x):
    if isinstance(x, bool):
        return False
    if _np is not None and isinstance(x, _np.bool_):
        return False
    return isinstance(x, (int, float, numbers.Real))


class _TaintedFloat(float):
    """Float placeholder marking outputs of not-yet-solved inline sites during bottom-up capture."""

    def _prop(self, *_args, **_kwargs):
        return _TaintedFloat(0.0)

    __add__ = __radd__ = __sub__ = __rsub__ = _prop
    __mul__ = __rmul__ = __truediv__ = __rtruediv__ = _prop
    __neg__ = __pos__ = __abs__ = _prop


def _is_tainted(x):
    return isinstance(x, _TaintedFloat)


def _any_tainted(*xs):
    return any(isinstance(x, _TaintedFloat) for x in xs)


def _site():
    f = sys._getframe(2)
    this_file = __file__
    while f is not None:
        if f.f_code.co_filename != this_file:
            return "%s:%d" % (Path(f.f_code.co_filename).name, f.f_lineno)
        f = f.f_back
    return "<unknown>"


# ---------------------------------------------------------------------------
# Closed-form linear algebra (stdlib + optional NumPy fast path)
# ---------------------------------------------------------------------------
def _solve_linear_system_stdlib(a_mat, b_mat):
    """Solve `A X = B` for square `A (n x n)` and `B (n x r)` using partial pivoting."""
    n = len(a_mat)
    r = len(b_mat[0])
    aug = [list(a_mat[i]) + list(b_mat[i]) for i in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda row: abs(aug[row][col]))
        piv_val = aug[pivot][col]
        if abs(piv_val) <= 1e-14:
            raise ValueError("singular or ill-conditioned linear system; increase ridge")
        if pivot != col:
            aug[col], aug[pivot] = aug[pivot], aug[col]
        inv_piv = 1.0 / piv_val
        piv_row = [x * inv_piv for x in aug[col]]
        aug[col] = piv_row
        for row in range(n):
            if row == col:
                continue
            factor = aug[row][col]
            if factor == 0.0:
                continue
            cur = aug[row]
            for j in range(col, n + r):
                cur[j] -= factor * piv_row[j]
    return [aug[i][n:] for i in range(n)]


def _normalize_xy_lists(X, Y):
    """Validate and convert `(X, Y)` to Python float lists, returning `(x_rows, y_rows, was_1d)`."""
    if len(X) == 0:
        raise ValueError("X must be non-empty")
    x_rows = [[float(v) for v in row] for row in X]
    d = len(x_rows[0])
    if d == 0 or any(len(row) != d for row in x_rows):
        raise ValueError("X must be a non-empty rectangular 2D sequence")
    if len(Y) != len(x_rows):
        raise ValueError("X and Y must have the same number of samples")
    if _isnum(Y[0]):
        y_rows = [[float(v)] for v in Y]
        was_1d = True
    else:
        y_rows = [[float(v) for v in row] for row in Y]
        m = len(y_rows[0])
        if m == 0 or any(len(row) != m for row in y_rows):
            raise ValueError("Y must have uniform output dimension")
        was_1d = False
    return x_rows, y_rows, was_1d


def _quantize_matrix(mat, *, quantize_bits=None, prune_tol=0.0, f32_weights=True):
    out = []
    pt = float(prune_tol)
    for row in mat:
        qrow = []
        for v in row:
            fv = float(v)
            if abs(fv) < pt:
                qrow.append(0.0)
            elif quantize_bits is not None:
                qrow.append(dyadic_quantize(fv, quantize_bits))
            elif f32_weights:
                qrow.append(f32_round(fv))
            else:
                qrow.append(fv)
        out.append(qrow)
    return out


def solve_ridge_from_gram(
    xtx,
    xty,
    *,
    ridge=1e-2,
    fit_intercept=True,
    quantize_bits=None,
    prune_tol=0.0,
    f32_weights=True,
    use_numpy=None,
):
    """Solve closed-form Ridge regression directly from precomputed `(A^T A, A^T Y)`.

    When `fit_intercept=True`, the last row/column of `xtx` and last row of `xty`
    correspond to the constant `1.0` column, and are NOT penalized by `ridge`.
    Returns `(weights_m_x_d, bias_m)`.
    """
    if ridge < 0.0 or not math.isfinite(ridge):
        raise ValueError("ridge must be finite and >= 0")
    use_np = (_np is not None) if use_numpy is None else bool(use_numpy)
    if use_np and _np is None:
        raise RuntimeError("use_numpy=True requested, but numpy is not installed")

    if use_np:
        g = _np.array(xtx, dtype=_np.float64, copy=True)
        rhs = _np.asarray(xty, dtype=_np.float64)
        was_1d = rhs.ndim == 1
        if was_1d:
            rhs = rhs[:, None]
        p = g.shape[0]
        reg_dim = p - 1 if fit_intercept else p
        if ridge > 0.0:
            idx = _np.arange(reg_dim)
            g[idx, idx] += float(ridge)
        if fit_intercept:
            # Tiny jitter only if constant column has zero mass
            if g[p - 1, p - 1] == 0.0:
                g[p - 1, p - 1] = 1.0
        theta = _np.linalg.solve(g, rhs)  # (p, m)
        if fit_intercept:
            w_raw = theta[:-1, :].T.tolist()
            b_raw = theta[-1, :].tolist()
        else:
            w_raw = theta.T.tolist()
            b_raw = [0.0] * theta.shape[1]
    else:
        p = len(xtx)
        g = [[float(xtx[i][j]) for j in range(p)] for i in range(p)]
        if _isnum(xty[0]):
            rhs = [[float(v)] for v in xty]
        else:
            rhs = [[float(v) for v in row] for row in xty]
        reg_dim = p - 1 if fit_intercept else p
        if ridge > 0.0:
            for i in range(reg_dim):
                g[i][i] += float(ridge)
        if fit_intercept and g[p - 1][p - 1] == 0.0:
            g[p - 1][p - 1] = 1.0
        theta = _solve_linear_system_stdlib(g, rhs)  # (p, m)
        m = len(theta[0])
        if fit_intercept:
            w_raw = [[theta[j][c] for j in range(p - 1)] for c in range(m)]
            b_raw = [theta[p - 1][c] for c in range(m)]
        else:
            w_raw = [[theta[j][c] for j in range(p)] for c in range(m)]
            b_raw = [0.0] * m

    weights = _quantize_matrix(
        w_raw,
        quantize_bits=quantize_bits,
        prune_tol=prune_tol,
        f32_weights=f32_weights,
    )
    bias = _quantize_matrix(
        [b_raw],
        quantize_bits=quantize_bits,
        prune_tol=0.0,
        f32_weights=f32_weights,
    )[0]
    return weights, bias


def solve_ridge_weights(
    X,
    Y,
    *,
    ridge=1e-2,
    fit_intercept=True,
    sample_weights=None,
    quantize_bits=None,
    prune_tol=0.0,
    f32_weights=True,
    use_numpy=None,
):
    """Exact closed-form Ridge regression (`(A^T D A + ridge * R)^-1 A^T D Y`), zero GD.

    Returns `(weights_m_x_d, bias_m, was_1d)`.
    """
    if ridge < 0.0 or not math.isfinite(ridge):
        raise ValueError("ridge must be finite and >= 0")
    use_np = (_np is not None) if use_numpy is None else bool(use_numpy)
    if use_np and _np is None:
        raise RuntimeError("use_numpy=True requested, but numpy is not installed")

    if use_np:
        x_arr = _np.asarray(X, dtype=_np.float64)
        y_arr = _np.asarray(Y, dtype=_np.float64)
        if x_arr.ndim != 2 or x_arr.shape[0] == 0 or x_arr.shape[1] == 0:
            raise ValueError("X must be a non-empty 2D array")
        was_1d = y_arr.ndim == 1
        if was_1d:
            y_arr = y_arr[:, None]
        if y_arr.shape[0] != x_arr.shape[0]:
            raise ValueError("X and Y sample counts must match")
        n, d = x_arr.shape
        if fit_intercept:
            ones = _np.ones((n, 1), dtype=_np.float64)
            a_arr = _np.hstack([x_arr, ones])
        else:
            a_arr = x_arr
        if sample_weights is not None:
            sw = _np.asarray(sample_weights, dtype=_np.float64)
            if sw.shape != (n,) or _np.any(sw < 0.0):
                raise ValueError("sample_weights must be length-N non-negative floats")
            aw = a_arr * sw[:, None]
            xtx = aw.T @ a_arr
            xty = aw.T @ y_arr
        else:
            xtx = a_arr.T @ a_arr
            xty = a_arr.T @ y_arr
        weights, bias = solve_ridge_from_gram(
            xtx,
            xty,
            ridge=ridge,
            fit_intercept=fit_intercept,
            quantize_bits=quantize_bits,
            prune_tol=prune_tol,
            f32_weights=f32_weights,
            use_numpy=True,
        )
        return weights, bias, was_1d

    x_rows, y_rows, was_1d = _normalize_xy_lists(X, Y)
    n, d, m = len(x_rows), len(x_rows[0]), len(y_rows[0])
    p = d + (1 if fit_intercept else 0)
    if sample_weights is not None:
        sw = [float(w) for w in sample_weights]
        if len(sw) != n or any(w < 0.0 or not math.isfinite(w) for w in sw):
            raise ValueError("sample_weights must be length-N finite non-negative floats")
    else:
        sw = None

    xtx = [[0.0] * p for _ in range(p)]
    xty = [[0.0] * m for _ in range(p)]
    for s in range(n):
        row = x_rows[s] + ([1.0] if fit_intercept else [])
        yrow = y_rows[s]
        w_s = 1.0 if sw is None else sw[s]
        if w_s == 0.0:
            continue
        for i in range(p):
            ri = row[i]
            if ri == 0.0:
                continue
            wri = w_s * ri
            g_i = xtx[i]
            for j in range(i, p):
                rj = row[j]
                if rj != 0.0:
                    g_i[j] += wri * rj
            rhs_i = xty[i]
            for c in range(m):
                yc = yrow[c]
                if yc != 0.0:
                    rhs_i[c] += wri * yc
    for i in range(p):
        for j in range(i):
            xtx[i][j] = xtx[j][i]

    weights, bias = solve_ridge_from_gram(
        xtx,
        xty,
        ridge=ridge,
        fit_intercept=fit_intercept,
        quantize_bits=quantize_bits,
        prune_tol=prune_tol,
        f32_weights=f32_weights,
        use_numpy=False,
    )
    return weights, bias, was_1d


def _apply_activation_float(val, activation):
    if activation == "linear":
        return val
    if activation == "relu":
        return val if val > 0.0 else 0.0
    if activation == "step":
        return 1.0 if val > 0.0 else 0.0
    raise ValueError("unsupported activation: %r" % (activation,))


def _extract_feature_vector(inputs, feature_names):
    """Accept either a sequence of length `d` or a `{feature_name: val}` mapping."""
    if isinstance(inputs, dict):
        if feature_names is None:
            names = tuple(inputs.keys())
            return [inputs[k] for k in names], names
        missing = [k for k in feature_names if k not in inputs]
        if missing:
            raise KeyError("missing input features: " + ", ".join(missing[:5]))
        return [inputs[k] for k in feature_names], tuple(feature_names)
    seq = list(inputs)
    if feature_names is not None and len(seq) != len(feature_names):
        raise ValueError(
            "expected %d input features, got %d" % (len(feature_names), len(seq))
        )
    names = tuple(feature_names) if feature_names is not None else tuple("f%d" % i for i in range(len(seq)))
    return seq, names


# ---------------------------------------------------------------------------
# SolvedPerceptron (closed-form linear / ReLU / step sub-module)
# ---------------------------------------------------------------------------
class SolvedPerceptron:
    """Closed-form solved affine (+ optional ReLU/step) perceptron with diagnostics & tracing."""

    def __init__(
        self,
        name,
        weights,
        bias,
        *,
        feature_names=None,
        output_names=None,
        activation="linear",
        scalar_output=False,
        ridge=0.0,
        quantize_bits=None,
        diagnostics=None,
    ):
        if activation not in VALID_PERCEPTRON_ACTIVATIONS:
            raise ValueError("activation must be one of: " + ", ".join(sorted(VALID_PERCEPTRON_ACTIVATIONS)))
        self.name = str(name)
        self.weights = [[float(v) for v in row] for row in weights]
        self.bias = [float(b) for b in bias]
        if not self.weights or len(self.weights) != len(self.bias):
            raise ValueError("weights and bias row counts must match and be non-empty")
        self.out_dim = len(self.weights)
        self.in_dim = len(self.weights[0])
        if any(len(r) != self.in_dim for r in self.weights):
            raise ValueError("weights must be rectangular")
        self.feature_names = (
            tuple(feature_names)
            if feature_names is not None
            else tuple("f%d" % i for i in range(self.in_dim))
        )
        if len(self.feature_names) != self.in_dim:
            raise ValueError("feature_names length must match in_dim")
        self.output_names = (
            tuple(output_names)
            if output_names is not None
            else tuple("%s_out%d" % (self.name, i) for i in range(self.out_dim))
        )
        if len(self.output_names) != self.out_dim:
            raise ValueError("output_names length must match out_dim")
        self.activation = activation
        self.scalar_output = bool(scalar_output and self.out_dim == 1)
        self.ridge = float(ridge)
        self.quantize_bits = quantize_bits
        self.diagnostics = dict(diagnostics or {})
        self._nz_rows = [
            [(j, w) for j, w in enumerate(row) if w != 0.0]
            for row in self.weights
        ]

    @property
    def nonzero_weights(self):
        return sum(len(r) for r in self._nz_rows) + sum(1 for b in self.bias if b != 0.0)

    def __call__(self, inputs):
        vec, _ = _extract_feature_vector(inputs, self.feature_names)
        tracer = _ACTIVE_TRACER.get()
        if tracer is not None:
            outs = tracer.emit_perceptron(self, vec)
            return outs[0] if self.scalar_output else tuple(outs)

        outs = []
        act = self.activation
        for r_idx, nz in enumerate(self._nz_rows):
            acc = self.bias[r_idx]
            for j, w in nz:
                acc += vec[j] * w
            outs.append(_apply_activation_float(acc, act))
        return outs[0] if self.scalar_output else tuple(outs)

    def predict_one(self, inputs):
        return self(inputs)

    def predict_batch(self, X, *, use_numpy=None):
        """Evaluate on a batch of samples `(N, d)` returning `(N, m)` list (or `(N,)` if scalar_output)."""
        use_np = (_np is not None) if use_numpy is None else bool(use_numpy)
        if use_np and _np is not None:
            x_arr = _np.asarray(X, dtype=_np.float64)
            w_arr = _np.asarray(self.weights, dtype=_np.float64)
            b_arr = _np.asarray(self.bias, dtype=_np.float64)
            z = x_arr @ w_arr.T + b_arr[None, :]
            if self.activation == "relu":
                z = _np.maximum(0.0, z)
            elif self.activation == "step":
                z = (z > 0.0).astype(_np.float64)
            if self.scalar_output:
                return z[:, 0].tolist()
            return z.tolist()

        return [self(row) for row in X]

    def evaluate(self, X, Y, *, task="auto", max_errors=20, use_numpy=None):
        """Compute per-perceptron unit diagnostics on `(X, Y)`."""
        preds = self.predict_batch(X, use_numpy=use_numpy)
        n = len(preds)
        if n == 0:
            raise ValueError("cannot evaluate on empty dataset")

        if task == "auto":
            if self.out_dim >= 2:
                task = "multiclass"
            else:
                y_vals = set(float(v if _isnum(v) else v[0]) for v in Y)
                if y_vals.issubset({-1.0, 0.0, 1.0}):
                    task = "binary"
                else:
                    task = "regression"

        if task == "multiclass":
            # Y may be integer class labels OR 2D one-hot / target rows
            if _isnum(Y[0]):
                labels = [int(round(float(v))) for v in Y]
            else:
                labels = [max(range(len(row)), key=lambda c: row[c]) for row in Y]
            correct = 0
            per_cls_tot = Counter()
            per_cls_ok = Counter()
            confusions = Counter()
            mis_idx = []
            for idx, (p_row, y_true) in enumerate(zip(preds, labels)):
                y_pred = max(range(self.out_dim), key=lambda c: p_row[c])
                per_cls_tot[y_true] += 1
                if y_pred == y_true:
                    correct += 1
                    per_cls_ok[y_true] += 1
                else:
                    confusions[(y_true, y_pred)] += 1
                    if len(mis_idx) < max_errors:
                        mis_idx.append(idx)
            return {
                "name": self.name,
                "task": "multiclass",
                "samples": n,
                "accuracy": correct / float(n),
                "correct": correct,
                "errors": n - correct,
                "per_class_accuracy": {
                    str(c): round(per_cls_ok[c] / float(per_cls_tot[c]), 6)
                    for c in sorted(per_cls_tot)
                },
                "top_confusions": [
                    {"true": t, "pred": p, "count": cnt}
                    for (t, p), cnt in confusions.most_common(12)
                ],
                "first_error_indices": mis_idx,
                "nonzero_weights": self.nonzero_weights,
            }

        if task == "binary":
            p_flat = [p if _isnum(p) else p[0] for p in preds]
            y_flat = [float(v if _isnum(v) else v[0]) for v in Y]
            is_pm1 = min(y_flat) < 0.0
            thresh = 0.5 if (self.activation == "step" or not is_pm1) else 0.0
            tp = fp = tn = fn = 0
            sq_err = 0.0
            margins = []
            mis_idx = []
            for idx, (pv, yv) in enumerate(zip(p_flat, y_flat)):
                sq_err += (pv - yv) ** 2
                y_pos = yv > (0.0 if is_pm1 else 0.5)
                p_pos = pv > thresh
                margin = (pv - thresh) if y_pos else (thresh - pv)
                margins.append(margin)
                if y_pos and p_pos:
                    tp += 1
                elif not y_pos and not p_pos:
                    tn += 1
                elif not y_pos and p_pos:
                    fp += 1
                    if len(mis_idx) < max_errors:
                        mis_idx.append(idx)
                else:
                    fn += 1
                    if len(mis_idx) < max_errors:
                        mis_idx.append(idx)
            prec = tp / float(tp + fp) if (tp + fp) else 0.0
            rec = tp / float(tp + fn) if (tp + fn) else 0.0
            f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
            return {
                "name": self.name,
                "task": "binary",
                "samples": n,
                "accuracy": (tp + tn) / float(n),
                "precision": prec,
                "recall": rec,
                "f1": f1,
                "tp": tp,
                "fp": fp,
                "tn": tn,
                "fn": fn,
                "mse": sq_err / float(n),
                "margin_mean": sum(margins) / float(n),
                "margin_min": min(margins),
                "first_error_indices": mis_idx,
                "nonzero_weights": self.nonzero_weights,
            }

        # regression
        if self.scalar_output:
            p_rows = [[p] for p in preds]
            y_rows = [[float(v)] for v in Y]
        else:
            p_rows = preds
            y_rows = [[float(v)] for v in Y] if _isnum(Y[0]) else [[float(v) for v in row] for row in Y]
        m = len(p_rows[0])
        sq = 0.0
        abs_e = 0.0
        y_mean = [sum(row[c] for row in y_rows) / float(n) for c in range(m)]
        tot_var = 0.0
        for pr, yr in zip(p_rows, y_rows):
            for c in range(m):
                diff = pr[c] - yr[c]
                sq += diff * diff
                abs_e += abs(diff)
                dv = yr[c] - y_mean[c]
                tot_var += dv * dv
        mse = sq / float(n * m)
        r2 = 1.0 - (sq / tot_var) if tot_var > 1e-12 else 1.0
        return {
            "name": self.name,
            "task": "regression",
            "samples": n,
            "mse": mse,
            "rmse": math.sqrt(mse),
            "mae": abs_e / float(n * m),
            "r2": r2,
            "nonzero_weights": self.nonzero_weights,
        }

    def attribute(self, inputs, *, output_index=0, top_k=10):
        """Return exact named feature contributions `w[c, j] * x[j]` for one input."""
        vec, names = _extract_feature_vector(inputs, self.feature_names)
        c = int(output_index)
        if not 0 <= c < self.out_dim:
            raise IndexError("output_index out of range")
        row = self.weights[c]
        contribs = []
        pre = self.bias[c]
        for j, (fname, w) in enumerate(zip(names, row)):
            xv = float(vec[j])
            contrib = w * xv
            pre += contrib
            if contrib != 0.0:
                contribs.append({
                    "feature": fname,
                    "index": j,
                    "value": xv,
                    "weight": w,
                    "contribution": contrib,
                })
        pos = sorted((it for it in contribs if it["contribution"] > 0.0), key=lambda it: -it["contribution"])[:top_k]
        neg = sorted((it for it in contribs if it["contribution"] < 0.0), key=lambda it: it["contribution"])[:top_k]
        top_abs = sorted(contribs, key=lambda it: -abs(it["contribution"]))[:top_k]
        return {
            "perceptron": self.name,
            "output_name": self.output_names[c],
            "output_index": c,
            "bias": self.bias[c],
            "pre_activation": pre,
            "output": _apply_activation_float(pre, self.activation),
            "top_positive": pos,
            "top_negative": neg,
            "top_abs": top_abs,
        }

    def explain_misclassification(self, inputs, true_class, pred_class=None, *, top_k=10):
        """Explain which named features drove `pred_class` over `true_class` on one sample."""
        vec, names = _extract_feature_vector(inputs, self.feature_names)
        if self.out_dim == 1:
            # Binary: true_class in {0, 1} or {-1, +1}
            is_true_pos = float(true_class) > 0.0
            sign_wrong = -1.0 if is_true_pos else 1.0
            attr = self.attribute(vec, output_index=0, top_k=self.in_dim)
            pushed_wrong = []
            supported_true = []
            for it in attr["top_abs"]:
                wrong_push = sign_wrong * it["contribution"]
                entry = dict(it, wrong_margin_contribution=wrong_push)
                if wrong_push > 0.0:
                    pushed_wrong.append(entry)
                else:
                    supported_true.append(entry)
            pushed_wrong.sort(key=lambda it: -it["wrong_margin_contribution"])
            supported_true.sort(key=lambda it: it["wrong_margin_contribution"])
            return {
                "perceptron": self.name,
                "true_class": true_class,
                "score": attr["pre_activation"],
                "bias": attr["bias"],
                "pushed_wrong": pushed_wrong[:top_k],
                "supported_true": supported_true[:top_k],
            }

        raw_scores = []
        for c in range(self.out_dim):
            s = self.bias[c]
            for j, w in self._nz_rows[c]:
                s += float(vec[j]) * w
            raw_scores.append(s)
        t_c = int(true_class)
        p_c = int(max(range(self.out_dim), key=lambda c: raw_scores[c])) if pred_class is None else int(pred_class)
        w_p, w_t = self.weights[p_c], self.weights[t_c]
        diffs = []
        for j, fname in enumerate(names):
            dw = w_p[j] - w_t[j]
            xv = float(vec[j])
            dc = dw * xv
            if dc != 0.0:
                diffs.append({
                    "feature": fname,
                    "index": j,
                    "value": xv,
                    "weight_diff": dw,
                    "margin_shift": dc,
                })
        pushed_wrong = sorted((d for d in diffs if d["margin_shift"] > 0.0), key=lambda d: -d["margin_shift"])[:top_k]
        supported_true = sorted((d for d in diffs if d["margin_shift"] < 0.0), key=lambda d: d["margin_shift"])[:top_k]
        return {
            "perceptron": self.name,
            "true_class": t_c,
            "pred_class": p_c,
            "true_score": raw_scores[t_c],
            "pred_score": raw_scores[p_c],
            "margin_gap": raw_scores[p_c] - raw_scores[t_c],
            "bias_diff": self.bias[p_c] - self.bias[t_c],
            "pushed_wrong": pushed_wrong,
            "supported_true": supported_true,
        }

    def diagnose_errors(self, X, labels, *, top_k_features=12, max_examples=10, use_numpy=None):
        """Aggregate feature attributions across all misclassifications for iterative debugging."""
        preds = self.predict_batch(X, use_numpy=use_numpy)
        feat_blame = defaultdict(float)
        feat_help = defaultdict(float)
        pair_counts = Counter()
        pair_blame = defaultdict(lambda: defaultdict(float))
        examples = []
        n_err = 0

        y_flat_diag = [float(v if _isnum(v) else v[0]) for v in labels] if self.out_dim == 1 and labels else []
        diag_is_pm1 = bool(y_flat_diag) and min(y_flat_diag) < 0.0
        diag_thresh = 0.5 if (self.activation == "step" or not diag_is_pm1) else 0.0

        for idx, (x_row, p_val, y_true) in enumerate(zip(X, preds, labels)):
            if self.out_dim == 1:
                yv = float(y_true if _isnum(y_true) else y_true[0])
                y_pos = yv > (0.0 if diag_is_pm1 else 0.5)
                p_pos = (p_val if _isnum(p_val) else p_val[0]) > diag_thresh
                if y_pos == p_pos:
                    continue
                n_err += 1
                exp = self.explain_misclassification(x_row, y_true, top_k=top_k_features)
                key = (int(y_pos), int(p_pos))
                pair_counts[key] += 1
                for it in exp["pushed_wrong"]:
                    feat_blame[it["feature"]] += it["wrong_margin_contribution"]
                    pair_blame[key][it["feature"]] += it["wrong_margin_contribution"]
                for it in exp["supported_true"]:
                    feat_help[it["feature"]] += -it["wrong_margin_contribution"]
                if len(examples) < max_examples:
                    examples.append({"index": idx, **exp})
            else:
                y_t = int(y_true)
                y_p = max(range(self.out_dim), key=lambda c: p_val[c])
                if y_p == y_t:
                    continue
                n_err += 1
                exp = self.explain_misclassification(x_row, y_t, y_p, top_k=top_k_features)
                key = (y_t, y_p)
                pair_counts[key] += 1
                for it in exp["pushed_wrong"]:
                    feat_blame[it["feature"]] += it["margin_shift"]
                    pair_blame[key][it["feature"]] += it["margin_shift"]
                for it in exp["supported_true"]:
                    feat_help[it["feature"]] += -it["margin_shift"]
                if len(examples) < max_examples:
                    examples.append({"index": idx, **exp})

        top_pairs = []
        for (yt, yp), cnt in pair_counts.most_common(10):
            top_feats = sorted(pair_blame[(yt, yp)].items(), key=lambda kv: -kv[1])[:5]
            top_pairs.append({
                "true": yt,
                "pred": yp,
                "count": cnt,
                "top_misleading_features": [{"feature": f, "total_shift": round(v, 4)} for f, v in top_feats],
            })

        return {
            "perceptron": self.name,
            "samples": len(X),
            "errors": n_err,
            "accuracy": (len(X) - n_err) / float(len(X)) if len(X) else 0.0,
            "top_confusions": top_pairs,
            "top_misleading_features": [
                {"feature": f, "total_shift": round(v, 4)}
                for f, v in sorted(feat_blame.items(), key=lambda kv: -kv[1])[:top_k_features]
            ],
            "top_helpful_features": [
                {"feature": f, "total_support": round(v, 4)}
                for f, v in sorted(feat_help.items(), key=lambda kv: -kv[1])[:top_k_features]
            ],
            "sample_explanations": examples,
        }

    def to_dict(self):
        return {
            "kind": "perceptron",
            "name": self.name,
            "weights": self.weights,
            "bias": self.bias,
            "feature_names": list(self.feature_names),
            "output_names": list(self.output_names),
            "activation": self.activation,
            "scalar_output": self.scalar_output,
            "ridge": self.ridge,
            "quantize_bits": self.quantize_bits,
            "diagnostics": self.diagnostics,
        }

    @classmethod
    def from_dict(cls, data):
        return cls(
            name=data["name"],
            weights=data["weights"],
            bias=data["bias"],
            feature_names=data.get("feature_names"),
            output_names=data.get("output_names"),
            activation=data.get("activation", "linear"),
            scalar_output=data.get("scalar_output", False),
            ridge=data.get("ridge", 0.0),
            quantize_bits=data.get("quantize_bits"),
            diagnostics=data.get("diagnostics"),
        )


def solve_perceptron(
    name,
    X,
    Y,
    *,
    feature_names=None,
    output_names=None,
    ridge=1e-2,
    fit_intercept=True,
    activation="linear",
    sample_weights=None,
    quantize_bits=None,
    prune_tol=0.0,
    f32_weights=True,
    use_numpy=None,
):
    """Solve one `SolvedPerceptron` in exact closed form (Ridge / least-squares, zero GD)."""
    weights, bias, was_1d = solve_ridge_weights(
        X,
        Y,
        ridge=ridge,
        fit_intercept=fit_intercept,
        sample_weights=sample_weights,
        quantize_bits=quantize_bits,
        prune_tol=prune_tol,
        f32_weights=f32_weights,
        use_numpy=use_numpy,
    )
    perc = SolvedPerceptron(
        name=name,
        weights=weights,
        bias=bias,
        feature_names=feature_names,
        output_names=output_names,
        activation=activation,
        scalar_output=was_1d,
        ridge=ridge,
        quantize_bits=quantize_bits,
    )
    n_samples = len(X)
    total_w = perc.out_dim * perc.in_dim + perc.out_dim
    nz = perc.nonzero_weights
    perc.diagnostics = {
        "solver": "ridge",
        "samples": n_samples,
        "in_dim": perc.in_dim,
        "out_dim": perc.out_dim,
        "nonzero_weights": nz,
        "total_weights": total_w,
        "sparsity": round(1.0 - (nz / float(total_w)), 6) if total_w else 0.0,
    }
    return perc


def solve_l2_svm_perceptron(
    name,
    X,
    Y,
    *,
    feature_names=None,
    output_names=None,
    ridge=1.0,
    fit_intercept=True,
    activation="linear",
    max_iters=6,
    min_support=1,
    quantize_bits=None,
    prune_tol=0.0,
    f32_weights=True,
    use_numpy=None,
):
    """Solve an L2-loss SVM perceptron via iterative active-set closed-form Ridge (zero GD).

    Targets `0.5 * ridge * ||w||^2 + 0.5 * sum_{y_i f(x_i) < 1} (1 - y_i f(x_i))^2`
    by iteratively solving exact closed-form Ridge on the support-vector active set
    `S = {i : y_i * (w . x_i + b) < 1}` up to `max_iters` steps (Newton active-set method —
    zero learning rate, zero gradient descent). Check `perc.diagnostics["all_converged"]`
    and `perc.diagnostics["stopped_reason"]` to verify exact fixed-point convergence vs
    iteration cap or quantization effects. Supports 1D binary targets in `{-1, +1}` and
    2D multi-output one-vs-rest targets in `{-1, +1}^{N x m}`.
    """
    if ridge <= 0.0 or not math.isfinite(ridge):
        raise ValueError("ridge must be finite and > 0 for L2-SVM")
    use_np = (_np is not None) if use_numpy is None else bool(use_numpy)
    if use_np and _np is None:
        raise RuntimeError("use_numpy=True requested, but numpy is not installed")

    sv_counts = []
    iters_used = []
    converged_flags = []
    stopped_reasons = []

    if use_np:
        x_arr = _np.asarray(X, dtype=_np.float64)
        y_arr = _np.asarray(Y, dtype=_np.float64)
        if x_arr.ndim != 2 or x_arr.shape[0] == 0 or x_arr.shape[1] == 0:
            raise ValueError("X must be a non-empty 2D array")
        was_1d = y_arr.ndim == 1
        if was_1d:
            y_arr = y_arr[:, None]
        n, d = x_arr.shape
        m = y_arr.shape[1]
        a_arr = _np.hstack([x_arr, _np.ones((n, 1), dtype=_np.float64)]) if fit_intercept else x_arr
        p = a_arr.shape[1]
        reg = _np.eye(p, dtype=_np.float64) * float(ridge)
        if fit_intercept:
            reg[p - 1, p - 1] = 0.0
        # Initial closed-form Ridge warm start shared across all outputs
        gram_init = a_arr.T @ a_arr + reg
        if fit_intercept and gram_init[p - 1, p - 1] == 0.0:
            gram_init[p - 1, p - 1] = 1.0
        theta_init = _np.linalg.solve(gram_init, a_arr.T @ y_arr)  # (p, m)

        w_raw = []
        b_raw = []
        for c in range(m):
            yc = y_arr[:, c]
            th = theta_init[:, c].copy()
            used = 0
            last_sv = n
            conv = False
            reason = "max_iters_reached"
            for it in range(int(max_iters)):
                margins = yc * (a_arr @ th)
                sv = margins < 1.0
                n_sv = int(sv.sum())
                last_sv = n_sv
                if n_sv == 0:
                    conv = True
                    reason = "all_margins_satisfied"
                    break
                if n_sv < int(min_support):
                    reason = "min_support_floor"
                    break
                a_sv = a_arr[sv]
                y_sv = yc[sv]
                g_sv = a_sv.T @ a_sv + reg
                if fit_intercept and g_sv[p - 1, p - 1] == 0.0:
                    g_sv[p - 1, p - 1] = 1.0
                th_new = _np.linalg.solve(g_sv, a_sv.T @ y_sv)
                used = it + 1
                if _np.allclose(th_new, th, atol=1e-6):
                    th = th_new
                    conv = True
                    reason = "converged"
                    break
                th = th_new
            sv_counts.append(last_sv)
            iters_used.append(used)
            converged_flags.append(conv)
            stopped_reasons.append(reason)
            if fit_intercept:
                w_raw.append(th[:-1].tolist())
                b_raw.append(float(th[-1]))
            else:
                w_raw.append(th.tolist())
                b_raw.append(0.0)
    else:
        x_rows, y_rows, was_1d = _normalize_xy_lists(X, Y)
        n, d, m = len(x_rows), len(x_rows[0]), len(y_rows[0])
        w_init, b_init, _ = solve_ridge_weights(
            x_rows, y_rows, ridge=ridge, fit_intercept=fit_intercept,
            quantize_bits=None, f32_weights=False, use_numpy=False,
        )
        w_raw = []
        b_raw = []
        for c in range(m):
            wc = list(w_init[c])
            bc = float(b_init[c])
            used = 0
            last_sv = n
            conv = False
            reason = "max_iters_reached"
            for it in range(int(max_iters)):
                sv_x = []
                sv_y = []
                for s in range(n):
                    yc = y_rows[s][c]
                    pred = bc + sum(wc[j] * x_rows[s][j] for j in range(d))
                    if yc * pred < 1.0:
                        sv_x.append(x_rows[s])
                        sv_y.append(yc)
                last_sv = len(sv_x)
                if last_sv == 0:
                    conv = True
                    reason = "all_margins_satisfied"
                    break
                if last_sv < int(min_support):
                    reason = "min_support_floor"
                    break
                w_new, b_new, _ = solve_ridge_weights(
                    sv_x, sv_y, ridge=ridge, fit_intercept=fit_intercept,
                    quantize_bits=None, f32_weights=False, use_numpy=False,
                )
                used = it + 1
                max_diff = max(
                    abs(b_new[0] - bc),
                    max((abs(a - b) for a, b in zip(w_new[0], wc)), default=0.0),
                )
                wc, bc = w_new[0], b_new[0]
                if max_diff <= 1e-6:
                    conv = True
                    reason = "converged"
                    break
            sv_counts.append(last_sv)
            iters_used.append(used)
            converged_flags.append(conv)
            stopped_reasons.append(reason)
            w_raw.append(wc)
            b_raw.append(bc)

    weights = _quantize_matrix(
        w_raw, quantize_bits=quantize_bits, prune_tol=prune_tol, f32_weights=f32_weights,
    )
    bias = _quantize_matrix(
        [b_raw], quantize_bits=quantize_bits, prune_tol=0.0, f32_weights=f32_weights,
    )[0]
    perc = SolvedPerceptron(
        name=name,
        weights=weights,
        bias=bias,
        feature_names=feature_names,
        output_names=output_names,
        activation=activation,
        scalar_output=was_1d,
        ridge=ridge,
        quantize_bits=quantize_bits,
    )
    # Compute squared-hinge objective on stored (post-quantization) weights
    if use_np:
        w_st = _np.asarray(weights, dtype=_np.float64)
        b_st = _np.asarray(bias, dtype=_np.float64)
        preds = x_arr @ w_st.T + b_st[None, :]
        hinge = _np.maximum(0.0, 1.0 - y_arr * preds)
        objectives = [
            float(0.5 * ridge * _np.sum(w_st[c] ** 2) + 0.5 * _np.sum(hinge[:, c] ** 2))
            for c in range(m)
        ]
    else:
        objectives = []
        for c in range(m):
            wc_s, bc_s = weights[c], bias[c]
            reg_term = 0.5 * ridge * sum(v * v for v in wc_s)
            hinge_term = 0.0
            for s in range(n):
                pred = bc_s + sum(wc_s[j] * x_rows[s][j] for j in range(d))
                h = max(0.0, 1.0 - y_rows[s][c] * pred)
                hinge_term += 0.5 * h * h
            objectives.append(reg_term + hinge_term)

    total_w = perc.out_dim * perc.in_dim + perc.out_dim
    nz = perc.nonzero_weights
    perc.diagnostics = {
        "solver": "l2_svm_active_set",
        "samples": len(X),
        "in_dim": perc.in_dim,
        "out_dim": perc.out_dim,
        "nonzero_weights": nz,
        "total_weights": total_w,
        "sparsity": round(1.0 - (nz / float(total_w)), 6) if total_w else 0.0,
        "support_vectors": sv_counts,
        "active_set_iters": iters_used,
        "converged": converged_flags,
        "all_converged": all(converged_flags),
        "stopped_reason": stopped_reasons,
        "objective": objectives[0] if was_1d else objectives,
    }
    return perc


# ---------------------------------------------------------------------------
# PrototypeHead (closed-form style prototypes + nogd.assoc compatibility)
# ---------------------------------------------------------------------------
def _kmeans_closed_form(rows, k, *, iters=15, seed=0, use_numpy=None):
    """Deterministic k-means++ initialization + closed-form centroid updates (zero GD)."""
    n = len(rows)
    if n == 0:
        raise ValueError("cannot cluster empty rows")
    k = min(int(k), n)
    use_np = (_np is not None) if use_numpy is None else bool(use_numpy)

    if use_np and _np is not None:
        arr = _np.asarray(rows, dtype=_np.float64)
        rng = random.Random(seed)
        centers = _np.empty((k, arr.shape[1]), dtype=_np.float64)
        first = rng.randrange(n)
        centers[0] = arr[first]
        min_d2 = _np.sum((arr - centers[0]) ** 2, axis=1)
        for c in range(1, k):
            # Deterministic farthest-point / max-distance seeding for clean reproducibility
            idx = int(_np.argmax(min_d2))
            centers[c] = arr[idx]
            d2 = _np.sum((arr - centers[c]) ** 2, axis=1)
            min_d2 = _np.minimum(min_d2, d2)
        arr_sq = _np.sum(arr * arr, axis=1, keepdims=True)
        for _ in range(iters):
            c_sq = _np.sum(centers * centers, axis=1)[None, :]
            dists = arr_sq + c_sq - 2.0 * (arr @ centers.T)
            assign = _np.argmin(dists, axis=1)
            moved = False
            for c in range(k):
                mask = assign == c
                if _np.any(mask):
                    new_c = arr[mask].mean(axis=0)
                    if not _np.allclose(new_c, centers[c], atol=1e-7):
                        moved = True
                    centers[c] = new_c
            if not moved:
                break
        return centers.tolist()

    # Pure stdlib fallback
    d = len(rows[0])
    pts = [[float(v) for v in r] for r in rows]
    rng = random.Random(seed)
    centers = [pts[rng.randrange(n)][:] ]
    min_d2 = [sum((a - b) ** 2 for a, b in zip(p, centers[0])) for p in pts]
    for _ in range(1, k):
        idx = max(range(n), key=lambda i: min_d2[i])
        c_new = pts[idx][:]
        centers.append(c_new)
        for i, p in enumerate(pts):
            d2 = sum((a - b) ** 2 for a, b in zip(p, c_new))
            if d2 < min_d2[i]:
                min_d2[i] = d2
    for _ in range(iters):
        sums = [[0.0] * d for _ in range(k)]
        counts = [0] * k
        for p in pts:
            best_c = min(range(k), key=lambda c: sum((a - b) ** 2 for a, b in zip(p, centers[c])))
            counts[best_c] += 1
            sc = sums[best_c]
            for j in range(d):
                sc[j] += p[j]
        moved = False
        for c in range(k):
            if counts[c] > 0:
                inv = 1.0 / counts[c]
                nc = [v * inv for v in sums[c]]
                if any(abs(a - b) > 1e-7 for a, b in zip(nc, centers[c])):
                    moved = True
                centers[c] = nc
        if not moved:
            break
    return centers


class PrototypeHead:
    """Closed-form prototype bank compilable both into `nogd.circuit` and `nogd.assoc`."""

    def __init__(
        self,
        name,
        centers,
        class_ids,
        *,
        labels=None,
        feature_names=None,
        metric="cosine",
        activation="relu",
        bias_offsets=None,
        scale=1.0,
        quantize_bits=None,
        f32_weights=True,
        diagnostics=None,
    ):
        if metric not in VALID_PROTOTYPE_METRICS:
            raise ValueError("metric must be one of: " + ", ".join(sorted(VALID_PROTOTYPE_METRICS)))
        if activation not in VALID_PERCEPTRON_ACTIVATIONS:
            raise ValueError("activation must be one of: " + ", ".join(sorted(VALID_PERCEPTRON_ACTIVATIONS)))
        self.name = str(name)
        self.centers = [[float(v) for v in row] for row in centers]
        self.class_ids = [int(c) for c in class_ids]
        if not self.centers or len(self.centers) != len(self.class_ids):
            raise ValueError("centers and class_ids must be non-empty and aligned")
        self.num_prototypes = len(self.centers)
        self.in_dim = len(self.centers[0])
        self.labels = (
            tuple(labels)
            if labels is not None
            else tuple("%s_c%d_p%d" % (self.name, c, i) for i, c in enumerate(self.class_ids))
        )
        self.feature_names = (
            tuple(feature_names)
            if feature_names is not None
            else tuple("f%d" % i for i in range(self.in_dim))
        )
        self.metric = metric
        self.activation = activation
        self.scale = float(scale)
        self.quantize_bits = quantize_bits
        self.diagnostics = dict(diagnostics or {})

        # Precompute exact compiled affine parameters (W, b) for circuit compilation
        offsets = [0.0] * self.num_prototypes if bias_offsets is None else [float(b) for b in bias_offsets]
        raw_w = []
        raw_b = []
        for k, center in enumerate(self.centers):
            norm_sq = sum(v * v for v in center)
            if metric == "cosine":
                norm = math.sqrt(norm_sq)
                inv = (self.scale / norm) if norm > 1e-12 else 0.0
                raw_w.append([v * inv for v in center])
                raw_b.append(offsets[k])
            elif metric == "dot":
                raw_w.append([v * self.scale for v in center])
                raw_b.append(offsets[k])
            else:  # neg_l2_shifted or exact_neg_l2
                raw_w.append([2.0 * self.scale * v for v in center])
                raw_b.append(-self.scale * norm_sq + offsets[k])

        self.weights = _quantize_matrix(raw_w, quantize_bits=quantize_bits, f32_weights=f32_weights)
        self.bias = _quantize_matrix([raw_b], quantize_bits=quantize_bits, f32_weights=f32_weights)[0]
        self._nz_rows = [[(j, w) for j, w in enumerate(row) if w != 0.0] for row in self.weights]

    def __call__(self, inputs):
        vec, _ = _extract_feature_vector(inputs, self.feature_names)
        tracer = _ACTIVE_TRACER.get()
        if tracer is not None:
            return tuple(tracer.emit_prototype_head(self, vec))

        norm_x_sq = 0.0
        if self.metric == "exact_neg_l2":
            scale_q = dyadic_quantize(self.scale, self.quantize_bits) if self.quantize_bits is not None else f32_round(self.scale)
            norm_x_sq = scale_q * sum(v * v for v in vec)
        outs = []
        for k, nz in enumerate(self._nz_rows):
            acc = self.bias[k] - norm_x_sq
            for j, w in nz:
                acc += vec[j] * w
            outs.append(_apply_activation_float(acc, self.activation))
        return tuple(outs)

    def predict_batch(self, X, *, use_numpy=None):
        use_np = (_np is not None) if use_numpy is None else bool(use_numpy)
        if use_np and _np is not None:
            x_arr = _np.asarray(X, dtype=_np.float64)
            w_arr = _np.asarray(self.weights, dtype=_np.float64)
            b_arr = _np.asarray(self.bias, dtype=_np.float64)
            z = x_arr @ w_arr.T + b_arr[None, :]
            if self.metric == "exact_neg_l2":
                scale_q = dyadic_quantize(self.scale, self.quantize_bits) if self.quantize_bits is not None else f32_round(self.scale)
                z = z - scale_q * _np.sum(x_arr * x_arr, axis=1, keepdims=True)
            if self.activation == "relu":
                z = _np.maximum(0.0, z)
            elif self.activation == "step":
                z = (z > 0.0).astype(_np.float64)
            return z.tolist()
        return [list(self(row)) for row in X]

    def evaluate(self, X, labels, *, use_numpy=None):
        """Evaluate 1-NN prototype accuracy on `(X, labels)`."""
        sims = self.predict_batch(X, use_numpy=use_numpy)
        correct = 0
        usage = Counter()
        for row, y_true in zip(sims, labels):
            best_k = max(range(self.num_prototypes), key=lambda k: row[k])
            usage[self.labels[best_k]] += 1
            if self.class_ids[best_k] == int(y_true):
                correct += 1
        return {
            "name": self.name,
            "prototypes": self.num_prototypes,
            "samples": len(X),
            "nearest_prototype_accuracy": correct / float(len(X)) if len(X) else 0.0,
            "active_prototypes": len(usage),
        }

    def to_associative_memory(self, *, num_classes=None, threshold=-1e9, top_k=1):
        """Export prototype bank as a `nogd.assoc.AssociativeMemory` (one-hot class values)."""
        classes = sorted(set(self.class_ids))
        n_cls = int(num_classes) if num_classes is not None else (max(classes) + 1)
        assoc_metric = "cosine" if self.metric == "cosine" else ("dot" if self.metric == "dot" else "neg_l2")
        mem = AssociativeMemory(
            key_dim=self.in_dim,
            value_dim=n_cls,
            metric=assoc_metric,
            threshold=threshold,
            top_k=top_k,
        )
        for center, cid, lab in zip(self.centers, self.class_ids, self.labels):
            val = [1.0 if c == cid else 0.0 for c in range(n_cls)]
            mem.add(center, val, label=lab)
        return mem

    def to_dict(self):
        return {
            "kind": "prototype_head",
            "name": self.name,
            "centers": self.centers,
            "class_ids": self.class_ids,
            "labels": list(self.labels),
            "feature_names": list(self.feature_names),
            "metric": self.metric,
            "activation": self.activation,
            "weights": self.weights,
            "bias": self.bias,
            "scale": self.scale,
            "quantize_bits": self.quantize_bits,
            "diagnostics": self.diagnostics,
        }

    @classmethod
    def from_dict(cls, data):
        obj = cls(
            name=data["name"],
            centers=data["centers"],
            class_ids=data["class_ids"],
            labels=data.get("labels"),
            feature_names=data.get("feature_names"),
            metric=data.get("metric", "cosine"),
            activation=data.get("activation", "relu"),
            scale=data.get("scale", 1.0),
            quantize_bits=data.get("quantize_bits"),
            diagnostics=data.get("diagnostics"),
        )
        if "weights" in data and "bias" in data:
            obj.weights = [[float(v) for v in r] for r in data["weights"]]
            obj.bias = [float(b) for b in data["bias"]]
            obj._nz_rows = [[(j, w) for j, w in enumerate(r) if w != 0.0] for r in obj.weights]
        return obj


def solve_prototypes(
    name,
    X,
    labels,
    *,
    per_class=4,
    feature_names=None,
    metric="neg_l2_shifted",
    activation="relu",
    bias_percentile=0.5,
    scale=1.0,
    iters=15,
    seed=0,
    quantize_bits=None,
    f32_weights=True,
    use_numpy=None,
):
    """Fit closed-form per-class style prototypes via deterministic k-means (zero GD)."""
    if len(X) != len(labels):
        raise ValueError("X and labels must have the same length (%d != %d)" % (len(X), len(labels)))
    if len(X) == 0:
        raise ValueError("cannot fit prototypes on empty dataset")
    if bias_percentile is not None and not (0.0 <= float(bias_percentile) <= 1.0):
        raise ValueError("bias_percentile must be in [0.0, 1.0]")
    use_np = (_np is not None) if use_numpy is None else bool(use_numpy)
    by_cls = defaultdict(list)
    if use_np and _np is not None:
        x_arr = _np.asarray(X, dtype=_np.float64)
        lab_arr = _np.asarray(labels, dtype=_np.int64)
        classes = sorted(int(c) for c in _np.unique(lab_arr))
        centers = []
        class_ids = []
        proto_labels = []
        for cid in classes:
            sub = x_arr[lab_arr == cid]
            cs = _kmeans_closed_form(sub, per_class, iters=iters, seed=seed + cid * 97, use_numpy=True)
            for j, cvec in enumerate(cs):
                centers.append(cvec)
                class_ids.append(cid)
                proto_labels.append("%s_c%d_p%d" % (name, cid, j))
    else:
        for row, lab in zip(X, labels):
            by_cls[int(lab)].append(row)
        centers = []
        class_ids = []
        proto_labels = []
        for cid in sorted(by_cls):
            cs = _kmeans_closed_form(by_cls[cid], per_class, iters=iters, seed=seed + cid * 97, use_numpy=False)
            for j, cvec in enumerate(cs):
                centers.append(cvec)
                class_ids.append(cid)
                proto_labels.append("%s_c%d_p%d" % (name, cid, j))

    # Calibrate ReLU activation offsets from training score quantiles so ~half of samples activate
    bias_offsets = [0.0] * len(centers)
    if activation == "relu" and bias_percentile is not None:
        probe = PrototypeHead(
            name=name,
            centers=centers,
            class_ids=class_ids,
            labels=proto_labels,
            feature_names=feature_names,
            metric=metric,
            activation="linear",
            scale=scale,
            quantize_bits=None,
            f32_weights=False,
        )
        raw_scores = probe.predict_batch(X, use_numpy=use_np)
        if use_np and _np is not None:
            sc_arr = _np.asarray(raw_scores, dtype=_np.float64)
            q_vals = _np.quantile(sc_arr, float(bias_percentile), axis=0)
            bias_offsets = (-q_vals).tolist()
        else:
            n = len(raw_scores)
            q_idx = max(0, min(n - 1, int(round(float(bias_percentile) * (n - 1)))))
            for k in range(len(centers)):
                col = sorted(raw_scores[i][k] for i in range(n))
                bias_offsets[k] = -col[q_idx]

    head = PrototypeHead(
        name=name,
        centers=centers,
        class_ids=class_ids,
        labels=proto_labels,
        feature_names=feature_names,
        metric=metric,
        activation=activation,
        bias_offsets=bias_offsets,
        scale=scale,
        quantize_bits=quantize_bits,
        f32_weights=f32_weights,
    )
    head.diagnostics = {
        "samples": len(X),
        "prototypes": len(centers),
        "per_class": int(per_class),
        "metric": metric,
    }
    return head


# ---------------------------------------------------------------------------
# Symbolic Tracer & Dual-Mode Hybrid Circuit Primitives
# ---------------------------------------------------------------------------
_ACTIVE_TRACER: ContextVar = ContextVar("_nogd_solve_active_tracer", default=None)
_ACTIVE_BANK: ContextVar = ContextVar("_nogd_solve_active_bank", default=None)
_ACTIVE_CAPTURE: ContextVar = ContextVar("_nogd_solve_active_capture", default=None)


class TracedVal:
    """Symbolic affine expression over circuit units; enforces PurityError on untraceable ops."""

    __slots__ = ("T", "t", "c", "_m")

    def __init__(self, tracer, terms, const=0.0):
        self.T = tracer
        self.t = terms
        self.c = float(const)
        self._m = None

    def meta(self):
        if self._m is None:
            self._m = self.T.expr_meta(self.t, self.c)
        return self._m

    @property
    def exact(self):
        return self.meta()[3]

    def binary(self):
        if len(self.t) == 1 and self.c == 0.0:
            (u, k), = self.t.items()
            if k == 1.0:
                return self.T.unit_binary(u)
        lo, hi, q, ex = self.meta()
        return ex and q == 0 and lo >= 0.0 and hi <= 1.0

    def _impure(self, *_):
        raise PurityError("data-dependent Python control flow / builtin at %s" % _site())

    __bool__ = __lt__ = __le__ = __gt__ = __ge__ = __float__ = __int__ = __index__ = _impure
    __abs__ = __round__ = __floor__ = __ceil__ = __trunc__ = __pow__ = __mod__ = __floordiv__ = _impure
    __eq__ = __ne__ = _impure
    __hash__ = object.__hash__

    def __add__(self, other):
        return _t_add(self.T, self, other, 1.0)

    def __radd__(self, other):
        return _t_add(self.T, other, self, 1.0)

    def __sub__(self, other):
        return _t_add(self.T, self, other, -1.0)

    def __rsub__(self, other):
        return _t_add(self.T, other, self, -1.0)

    def __neg__(self):
        return _t_scale(self.T, self, -1.0)

    def __mul__(self, other):
        if isinstance(other, TracedVal):
            raise PurityError("var * var product outside MUL/G at %s" % _site())
        if not _isnum(other):
            return NotImplemented
        return _t_scale(self.T, self, float(other))

    __rmul__ = __mul__

    def __truediv__(self, other):
        if isinstance(other, TracedVal) or not _isnum(other) or not is_pow2(float(other)):
            raise PurityError("non-power-of-2 or traced division at %s" % _site())
        return _t_scale(self.T, self, 1.0 / float(other))


def _mkvar(T, terms, const=0.0):
    clean = {u: k for u, k in terms.items() if k != 0.0}
    return TracedVal(T, clean, const) if clean else float(const)


def _all_f32(terms, const):
    return f32_exact(const) and all(f32_exact(k) for k in terms.values())


def _t_add(T, a, b, sb):
    if _isnum(a) and _isnum(b):
        return float(a) + sb * float(b)
    if _isnum(b) and b == 0.0:
        return a
    if _isnum(a) and a == 0.0:
        return _t_scale(T, b, sb)
    t, c = ({}, float(a)) if _isnum(a) else (dict(a.t), a.c)
    if _isnum(b):
        c += sb * float(b)
    else:
        for u, k in b.t.items():
            nv = t.get(u, 0.0) + sb * k
            if nv == 0.0:
                t.pop(u, None)
            else:
                t[u] = nv
        c += sb * b.c
    r = _mkvar(T, t, c)
    if _isnum(r) or _all_f32(r.t, r.c):
        return r
    # Materialize operands if fusing produced non-F32 coefficients
    ua = T.materialize(a)
    ub = T.materialize(b)
    if ua == ub:
        coef = 1.0 + sb
        return 0.0 if coef == 0.0 else TracedVal(T, {ua: coef}, 0.0)
    return TracedVal(T, {ua: 1.0, ub: float(sb)}, 0.0)


def _t_scale(T, a, k):
    k = float(k)
    if _isnum(a):
        return k * float(a)
    if k == 0.0:
        return 0.0
    if k == 1.0:
        return a
    if not f32_exact(k):
        T.nonf32.append(("scale", k, _site()))
    scaled_t = {u: kk * k for u, kk in a.t.items()}
    scaled_c = a.c * k
    if is_pow2(k) or _all_f32(scaled_t, scaled_c):
        return _mkvar(T, scaled_t, scaled_c)
    u = T.materialize(a)
    return TracedVal(T, {u: k}, 0.0)


class HybridTracer:
    """Symbolic unit DAG builder for hybrid Python + inline solved perceptron programs."""

    def __init__(self, input_names, memory_names=(), *, input_specs=None, memory_specs=None):
        self.input_names = tuple(input_names)
        self.memory_names = tuple(memory_names)
        self.kind = []
        self.name = []
        self.terms = []
        self.const = []
        self.gterms = []
        self.gconst = []
        self.lk = []
        self.lo = []
        self.hi = []
        self.q = []
        self.depth = []
        self.cache = {}
        self.const_units = {}
        self.nonf32 = []
        self.submodules = []
        self._used_names = set()
        self._name_counters = Counter()

        in_specs = dict(input_specs or {})
        mem_specs = dict(memory_specs or {})
        self._new("one", "one", 1.0, 1.0, 0)
        self.inputs = [
            self._new("input", nm, *in_specs.get(nm, (-math.inf, math.inf, None)))
            for nm in self.input_names
        ]
        self.mems = [
            self._new("mem", nm, *mem_specs.get(nm, (-math.inf, math.inf, None)))
            for nm in self.memory_names
        ]

    def _unique_name(self, preferred):
        if not preferred:
            preferred = "u%d" % len(self.kind)
        if preferred not in self._used_names:
            self._used_names.add(preferred)
            return preferred
        k = self._name_counters[preferred] + 1
        cand = "%s_%d" % (preferred, k)
        while cand in self._used_names:
            k += 1
            cand = "%s_%d" % (preferred, k)
        self._name_counters[preferred] = k
        self._used_names.add(cand)
        return cand

    def _new(self, kind, name, lo, hi, q, terms=None, const=0.0, gterms=None, gconst=0.0, lk=None):
        uid = len(self.kind)
        refs = list(terms or ()) + list(gterms or ())
        if lk is not None:
            refs.append(lk[0])
            refs.extend(lk[2] or ())
        uname = self._unique_name(name)
        self.kind.append(kind)
        self.name.append(uname)
        self.terms.append(dict(terms or {}))
        self.const.append(float(const))
        self.gterms.append(dict(gterms or {}))
        self.gconst.append(float(gconst))
        self.lk.append(lk)
        self.lo.append(float(lo))
        self.hi.append(float(hi))
        self.q.append(q)
        self.depth.append(1 + max((self.depth[r] for r in refs), default=-1) if refs else 0)
        return uid

    def unit_exact(self, u):
        q = self.q[u]
        b = max(abs(self.lo[u]), abs(self.hi[u]))
        return q is not None and math.isfinite(b) and b * (2.0 ** q) < EXACT_LIMIT

    def unit_binary(self, u):
        return self.kind[u] == "step" or (self.q[u] == 0 and self.lo[u] >= 0.0 and self.hi[u] <= 1.0)

    def expr_meta(self, t, c):
        lo = hi = float(c)
        absb = abs(float(c))
        q = dyexp(c)
        exact = math.isfinite(c)
        for u, k in t.items():
            a, b = sorted((k * self.lo[u], k * self.hi[u]))
            lo += a
            hi += b
            absb += abs(k) * max(abs(self.lo[u]), abs(self.hi[u]))
            if not self.unit_exact(u):
                exact = False
            elif exact:
                q = max(q, self.q[u] + dyexp(k))
        exact = exact and math.isfinite(absb) and absb * (2.0 ** q) < EXACT_LIMIT
        return lo, hi, (q if exact else None), exact

    def make(self, kind, terms, const, meta, *, gterms=None, gconst=0.0, lk=None, name=None):
        const = float(const)
        gconst = float(gconst)
        for c in [*terms.values(), const, *(gterms or {}).values(), gconst]:
            if not f32_exact(c):
                self.nonf32.append((kind, c, _site()))
        key = (
            kind,
            tuple(sorted(terms.items())),
            const,
            tuple(sorted((gterms or {}).items())),
            gconst,
            lk,
        )
        if name is None and key in self.cache:
            return self.cache[key]
        u = self._new(kind, name, *meta, terms=terms, const=const, gterms=gterms, gconst=gconst, lk=lk)
        if name is None:
            self.cache[key] = u
        return u

    def const_unit(self, c):
        c = float(c)
        if c not in self.const_units:
            self.const_units[c] = self.make("linear", {}, c, (c, c, dyexp(c)))
        return self.const_units[c]

    def atom(self, u):
        return TracedVal(self, {u: 1.0}, 0.0)

    def materialize(self, x, *, name=None):
        if _isnum(x):
            return self.const_unit(float(x))
        if name is None and len(x.t) == 1 and x.c == 0.0 and next(iter(x.t.values())) == 1.0:
            return next(iter(x.t))
        return self.make("linear", x.t, x.c, x.meta()[:3], name=name)

    def _materialize_feature_vec(self, vec):
        """Materialize multi-term expressions so shared features stay compact in CSR."""
        uids = []
        for x in vec:
            if _isnum(x):
                uids.append((None, float(x)))
            elif len(x.t) == 1 and x.c == 0.0 and next(iter(x.t.values())) == 1.0:
                uids.append((next(iter(x.t)), 1.0))
            else:
                uids.append((self.materialize(x), 1.0))
        return uids

    def emit_perceptron(self, perc: SolvedPerceptron, vec):
        """Emit one circuit unit per output neuron of `perc`."""
        in_refs = self._materialize_feature_vec(vec)
        out_atoms = []
        for r_idx, nz in enumerate(perc._nz_rows):
            terms = {}
            const = perc.bias[r_idx]
            for j, w in nz:
                uid, val = in_refs[j]
                if uid is None:
                    const += w * val
                else:
                    terms[uid] = terms.get(uid, 0.0) + w
            terms = {u: k for u, k in terms.items() if k != 0.0}
            lo, hi, q, _ = self.expr_meta(terms, const)
            act = perc.activation
            if act == "step":
                meta = (0.0, 1.0, 0)
            elif act == "relu":
                meta = (max(0.0, lo), max(0.0, hi), q)
            else:
                meta = (lo, hi, q)
            uname = perc.output_names[r_idx]
            u = self.make(act, terms, const, meta, name=uname)
            out_atoms.append(self.atom(u))
        self.submodules.append({
            "kind": "perceptron",
            "name": perc.name,
            "in_dim": perc.in_dim,
            "out_dim": perc.out_dim,
            "activation": perc.activation,
            "nonzero_weights": perc.nonzero_weights,
            "output_units": list(perc.output_names),
        })
        return out_atoms

    def emit_prototype_head(self, head: PrototypeHead, vec):
        """Emit one circuit unit per prototype in `head`."""
        in_refs = self._materialize_feature_vec(vec)
        norm_sq_uid = None
        scale_q = None
        if head.metric == "exact_neg_l2":
            scale_q = dyadic_quantize(head.scale, head.quantize_bits) if head.quantize_bits is not None else f32_round(head.scale)
            sq_terms = {}
            sq_const = 0.0
            for uid, val in in_refs:
                if uid is None:
                    sq_const += val * val
                else:
                    lo_u, hi_u, q_u = self.lo[uid], self.hi[uid], self.q[uid]
                    ps = [lo_u * lo_u, hi_u * hi_u, lo_u * hi_u]
                    sq_lo = 0.0 if (lo_u <= 0.0 <= hi_u) else min(ps)
                    sq_hi = max(ps)
                    sq_q = (2 * q_u) if q_u is not None else None
                    u_sq = self.make(
                        "bilinear",
                        {uid: 1.0},
                        0.0,
                        (sq_lo, sq_hi, sq_q),
                        gterms={uid: 1.0},
                        gconst=0.0,
                    )
                    sq_terms[u_sq] = sq_terms.get(u_sq, 0.0) + 1.0
            norm_sq_uid = self.make("linear", sq_terms, sq_const, self.expr_meta(sq_terms, sq_const)[:3])

        out_atoms = []
        for k, nz in enumerate(head._nz_rows):
            terms = {}
            const = head.bias[k]
            for j, w in nz:
                uid, val = in_refs[j]
                if uid is None:
                    const += w * val
                else:
                    terms[uid] = terms.get(uid, 0.0) + w
            if norm_sq_uid is not None and scale_q:
                terms[norm_sq_uid] = terms.get(norm_sq_uid, 0.0) - scale_q
            terms = {u: coef for u, coef in terms.items() if coef != 0.0}
            lo, hi, q, _ = self.expr_meta(terms, const)
            act = head.activation
            if act == "step":
                meta = (0.0, 1.0, 0)
            elif act == "relu":
                meta = (max(0.0, lo), max(0.0, hi), q)
            else:
                meta = (lo, hi, q)
            u = self.make(act, terms, const, meta, name=head.labels[k])
            out_atoms.append(self.atom(u))
        self.submodules.append({
            "kind": "prototype_head",
            "name": head.name,
            "in_dim": head.in_dim,
            "prototypes": head.num_prototypes,
            "metric": head.metric,
            "activation": head.activation,
        })
        return out_atoms


# ---------------------------------------------------------------------------
# Dual-mode circuit primitives (float eval OR symbolic trace)
# ---------------------------------------------------------------------------
def _meta_of(T, x):
    return (float(x), float(x), dyexp(float(x)), True) if _isnum(x) else x.meta()


def _terms_of(x):
    return ({}, float(x)) if _isnum(x) else (x.t, x.c)


def H(x):
    """Strict positive step: 1.0 if x > 0.0 else 0.0."""
    if _is_tainted(x):
        return _TaintedFloat(0.0)
    T = _ACTIVE_TRACER.get()
    if T is None or _isnum(x):
        return 1.0 if float(x) > 0.0 else 0.0
    return T.atom(T.make("step", x.t, x.c, (0.0, 1.0, 0)))


def R(x):
    """ReLU: max(0.0, x)."""
    if _is_tainted(x):
        return _TaintedFloat(0.0)
    T = _ACTIVE_TRACER.get()
    if T is None or _isnum(x):
        fx = float(x)
        return fx if fx > 0.0 else 0.0
    lo, hi, q, _ = x.meta()
    return T.atom(T.make("relu", x.t, x.c, (max(0.0, lo), max(0.0, hi), q)))


def I(x):
    """Explicit linear identity materialization."""
    if _is_tainted(x):
        return _TaintedFloat(0.0)
    T = _ACTIVE_TRACER.get()
    if T is None or _isnum(x):
        return float(x)
    return T.atom(T.materialize(x))


def G(gate, value):
    """ReGLU gated product: max(0.0, gate) * value."""
    if _any_tainted(gate, value):
        return _TaintedFloat(0.0)
    T = _ACTIVE_TRACER.get()
    if T is None:
        fg = float(gate)
        return (fg * float(value)) if fg > 0.0 else 0.0
    if _isnum(gate):
        return _t_scale(T, value, float(gate)) if float(gate) > 0.0 else 0.0
    if _isnum(value) and float(value) == 0.0:
        return 0.0
    if _isnum(value) and gate.binary():
        return _t_scale(T, gate, float(value))
    (glo, ghi, gq, _), (vlo, vhi, vq, _) = _meta_of(T, gate), _meta_of(T, value)
    if gate.binary():
        lo, hi, q = min(0.0, vlo), max(0.0, vhi), vq
    else:
        ps = [a * b for a in (max(0.0, glo), max(0.0, ghi)) for b in (vlo, vhi)]
        lo, hi = min(ps), max(ps)
        q = (gq + vq) if (gq is not None and vq is not None) else None
    vt, vc = _terms_of(value)
    return T.atom(T.make("reglu", vt, vc, (lo, hi, q), gterms=gate.t, gconst=gate.c))


def MUL(left, right):
    """Bilinear product: left * right."""
    if _any_tainted(left, right):
        return _TaintedFloat(0.0)
    T = _ACTIVE_TRACER.get()
    if T is None:
        return float(left) * float(right)
    if _isnum(left):
        return _t_scale(T, right, float(left))
    if _isnum(right):
        return _t_scale(T, left, float(right))
    (llo, lhi, lq, _), (rlo, rhi, rq, _) = _meta_of(T, left), _meta_of(T, right)
    ps = [a * b for a in (llo, lhi) for b in (rlo, rhi)]
    lo, hi = min(ps), max(ps)
    q = (lq + rq) if (lq is not None and rq is not None) else None
    lt, lc = _terms_of(left)
    rt, rc = _terms_of(right)
    return T.atom(T.make("bilinear", rt, rc, (lo, hi, q), gterms=lt, gconst=lc))


def NOT(a):
    """Boolean negation over {0, 1}."""
    return H(0.5 - a)


def AND(*xs):
    """Boolean conjunction over {0, 1} inputs."""
    if not xs:
        return 1.0
    s = xs[0]
    for x in xs[1:]:
        s = s + x
    return H(s + (0.5 - float(len(xs))))


def OR(*xs):
    """Boolean disjunction over {0, 1} inputs."""
    if not xs:
        return 0.0
    s = xs[0]
    for x in xs[1:]:
        s = s + x
    return H(s)


def MUX(cond, a, b):
    """Conditional select for binary `cond in {0, 1}`: returns `a` if `cond == 1` else `b`."""
    if _any_tainted(cond, a, b):
        return _TaintedFloat(0.0)
    T = _ACTIVE_TRACER.get()
    if T is None:
        return float(a) if float(cond) > 0.5 else float(b)
    r = G(cond, a) + G(1.0 - cond, b)
    if isinstance(r, TracedVal) and not _isnum(cond) and cond.binary():
        (alo, ahi, aq, aex), (blo, bhi, bq, bex) = _meta_of(T, a), _meta_of(T, b)
        lo, hi, q, ex = r.meta()
        ex = ex and aex and bex
        r._m = (max(lo, min(alo, blo)), min(hi, max(ahi, bhi)), q if ex else None, ex)
    return r


def BRANCH(cond, seq_a, seq_b):
    """Vector conditional branch: selects elementwise from `seq_a` if `cond == 1` else `seq_b`."""
    if len(seq_a) != len(seq_b):
        raise ValueError("BRANCH sequences must have identical length")
    return tuple(MUX(cond, a, b) for a, b in zip(seq_a, seq_b))


def LOOKUP(query, table):
    """2D parabolic hard-max lookup (static floats or dynamic values)."""
    table = tuple(table)
    if not table:
        raise ValueError("LOOKUP table must be non-empty")
    if _is_tainted(query) or any(_is_tainted(x) for x in table):
        return _TaintedFloat(0.0)
    T = _ACTIVE_TRACER.get()
    if T is None or _isnum(query):
        return table[_parabolic_lookup(float(query), tuple(range(len(table))))]
    qu = T.materialize(query)
    if all(_isnum(x) for x in table):
        vals = tuple(float(x) for x in table)
        for x in vals:
            if not f32_exact(x):
                T.nonf32.append(("table", x, _site()))
        meta = (min(vals), max(vals), max(dyexp(x) for x in vals))
        return T.atom(T.make("lookup", {}, 0.0, meta, lk=(qu, vals, None)))
    srcs = tuple(T.materialize(x) for x in table)
    qs = [T.q[s] for s in srcs]
    meta = (
        min(T.lo[s] for s in srcs),
        max(T.hi[s] for s in srcs),
        None if None in qs else max(qs),
    )
    return T.atom(T.make("lookup", {}, 0.0, meta, lk=(qu, None, srcs)))


def ABS(x):
    """Exact absolute value: R(x) + R(-x)."""
    return R(x) + R(-x)


def MAX(a, b):
    """Exact pairwise maximum: b + R(a - b)."""
    return b + R(a - b)


def MIN(a, b):
    """Exact pairwise minimum: a - R(a - b)."""
    return a - R(a - b)


def CLAMP(x, lo, hi):
    """Exact clamp to `[lo, hi]`."""
    return MIN(MAX(x, lo), hi)


def ARGMAX(scores):
    """Exact transitive pairwise argmax returning 1-hot binary tuple (smaller index wins ties).

    Uses only `K*(K-1)/2` strict pairwise `H(s_a - s_b)` comparisons (`a > b`) plus `K`
    output `H` units with zero epsilon tolerance.
    """
    scores = tuple(scores)
    k = len(scores)
    if k == 0:
        raise ValueError("ARGMAX requires at least one score")
    if k == 1:
        return (1.0,)
    gt = {}
    for a in range(1, k):
        for b in range(a):
            gt[(a, b)] = H(scores[a] - scores[b])
    out = []
    for i in range(k):
        acc = 0.5 - float(i)
        for j in range(i):
            acc = acc + gt[(i, j)]
        for j in range(i + 1, k):
            acc = acc - gt[(j, i)]
        out.append(H(acc))
    return tuple(out)


# ---------------------------------------------------------------------------
# SolverBank & Inline solved_perceptron / prototype_head
# ---------------------------------------------------------------------------
class SolverBank:
    """Registry of inline solved perceptrons, prototype heads, and bottom-up solve specs."""

    def __init__(self):
        self.models = {}
        self.specs = {}
        self.diagnostics = {}

    def __contains__(self, name):
        return name in self.models

    def __getitem__(self, name):
        return self.models[name]

    def set(self, model):
        self.models[model.name] = model
        return model

    def register_perceptron(
        self,
        name,
        target_fn,
        *,
        subset_fn=None,
        solver="ridge",
        ridge=1e-2,
        fit_intercept=True,
        activation="linear",
        output_names=None,
        quantize_bits=None,
        prune_tol=0.0,
        f32_weights=True,
        weight_fn=None,
        max_iters=6,
    ):
        """Register a bottom-up closed-form Ridge or L2-SVM spec for inline `solved_perceptron`."""
        if solver not in ("ridge", "l2_svm"):
            raise ValueError("solver must be 'ridge' or 'l2_svm'")
        self.specs[name] = {
            "kind": "perceptron",
            "solver": solver,
            "target_fn": target_fn,
            "subset_fn": subset_fn,
            "ridge": ridge,
            "fit_intercept": fit_intercept,
            "activation": activation,
            "output_names": output_names,
            "quantize_bits": quantize_bits,
            "prune_tol": prune_tol,
            "f32_weights": f32_weights,
            "weight_fn": weight_fn,
            "max_iters": max_iters,
        }
        return self

    def register_prototypes(
        self,
        name,
        label_fn,
        *,
        subset_fn=None,
        per_class=4,
        metric="neg_l2_shifted",
        activation="relu",
        bias_percentile=0.5,
        scale=1.0,
        iters=15,
        seed=0,
        quantize_bits=None,
        f32_weights=True,
    ):
        """Register a bottom-up closed-form prototype spec for inline `prototype_head(name, ...)`."""
        self.specs[name] = {
            "kind": "prototype_head",
            "label_fn": label_fn,
            "subset_fn": subset_fn,
            "per_class": per_class,
            "metric": metric,
            "activation": activation,
            "bias_percentile": bias_percentile,
            "scale": scale,
            "iters": iters,
            "seed": seed,
            "quantize_bits": quantize_bits,
            "f32_weights": f32_weights,
        }
        return self

    def solve_perceptron(self, name, X, Y, **kwargs):
        """Directly solve and store one `SolvedPerceptron` in this bank."""
        perc = solve_perceptron(name, X, Y, **kwargs)
        self.models[name] = perc
        return perc

    def solve_l2_svm_perceptron(self, name, X, Y, **kwargs):
        """Directly solve and store one active-set L2-SVM `SolvedPerceptron` in this bank."""
        perc = solve_l2_svm_perceptron(name, X, Y, **kwargs)
        self.models[name] = perc
        return perc

    def solve_prototypes(self, name, X, labels, **kwargs):
        """Directly solve and store one `PrototypeHead` in this bank."""
        head = solve_prototypes(name, X, labels, **kwargs)
        self.models[name] = head
        return head

    def summary(self):
        out = {}
        for name, m in self.models.items():
            if isinstance(m, SolvedPerceptron):
                out[name] = {
                    "kind": "perceptron",
                    "in_dim": m.in_dim,
                    "out_dim": m.out_dim,
                    "activation": m.activation,
                    "nonzero_weights": m.nonzero_weights,
                    "ridge": m.ridge,
                    "quantize_bits": m.quantize_bits,
                    "diagnostics": m.diagnostics,
                }
            else:
                out[name] = {
                    "kind": "prototype_head",
                    "in_dim": m.in_dim,
                    "prototypes": m.num_prototypes,
                    "metric": m.metric,
                    "activation": m.activation,
                    "diagnostics": m.diagnostics,
                }
        return out

    def save(self, path):
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": SOLVE_SCHEMA,
            "models": {name: m.to_dict() for name, m in self.models.items()},
            "diagnostics": self.diagnostics,
        }
        p.write_text(json.dumps(payload, indent=1) + "\n")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text())
        bank = cls()
        for name, mdict in data.get("models", {}).items():
            if mdict.get("kind") == "prototype_head":
                bank.models[name] = PrototypeHead.from_dict(mdict)
            else:
                bank.models[name] = SolvedPerceptron.from_dict(mdict)
        bank.diagnostics = data.get("diagnostics", {})
        return bank


@contextmanager
def solver_context(bank):
    """Bind a `SolverBank` for inline `solved_perceptron` / `prototype_head` calls."""
    tok = _ACTIVE_BANK.set(bank)
    try:
        yield bank
    finally:
        _ACTIVE_BANK.reset(tok)


def solved_perceptron(name, inputs, *, feature_names=None, out_dim=1, scalar_output=None, bank=None):
    """Inline solved perceptron call inside any hybrid Python program.

    - In capture/fit mode: records `(inputs, feature_names)` for bottom-up solving
      when `name` is not yet solved, returning placeholder zeros of the declared shape.
    - In eval mode: evaluates `bank[name](inputs)` in exact F32/dyadic arithmetic.
    - In trace mode: emits exact `nogd.circuit` units into the active `HybridTracer`.
    """
    active_bank = bank if bank is not None else _ACTIVE_BANK.get()
    if active_bank is None:
        raise RuntimeError("solved_perceptron(%r) called outside solver_context(bank)" % (name,))

    capture = _ACTIVE_CAPTURE.get()
    if capture is not None and name not in active_bank.models:
        vec, names = _extract_feature_vector(inputs, feature_names)
        if not any(_is_tainted(v) for v in vec):
            capture.record(name, "perceptron", [float(v) for v in vec], names)
        if scalar_output is None:
            scalar_output = (out_dim == 1)
        if scalar_output and out_dim == 1:
            return _TaintedFloat(0.0)
        return tuple(_TaintedFloat(0.0) for _ in range(int(out_dim)))

    if name not in active_bank.models:
        raise KeyError("unsolved perceptron %r; run fit_hybrid() or solve_perceptron() first" % (name,))
    model = active_bank.models[name]
    if not isinstance(model, SolvedPerceptron):
        raise TypeError("bank entry %r is not a SolvedPerceptron" % (name,))
    if capture is not None:
        vec, _ = _extract_feature_vector(inputs, model.feature_names)
        if any(_is_tainted(v) for v in vec):
            if model.scalar_output:
                return _TaintedFloat(0.0)
            return tuple(_TaintedFloat(0.0) for _ in range(model.out_dim))
    return model(inputs)


def prototype_head(name, inputs, *, feature_names=None, num_prototypes=1, bank=None):
    """Inline closed-form prototype head call inside any hybrid Python program."""
    active_bank = bank if bank is not None else _ACTIVE_BANK.get()
    if active_bank is None:
        raise RuntimeError("prototype_head(%r) called outside solver_context(bank)" % (name,))

    capture = _ACTIVE_CAPTURE.get()
    if capture is not None and name not in active_bank.models:
        vec, names = _extract_feature_vector(inputs, feature_names)
        if not any(_is_tainted(v) for v in vec):
            capture.record(name, "prototype_head", [float(v) for v in vec], names)
        return tuple(_TaintedFloat(0.0) for _ in range(int(num_prototypes)))

    if name not in active_bank.models:
        raise KeyError("unsolved prototype_head %r; run fit_hybrid() or solve_prototypes() first" % (name,))
    model = active_bank.models[name]
    if not isinstance(model, PrototypeHead):
        raise TypeError("bank entry %r is not a PrototypeHead" % (name,))
    if capture is not None:
        vec, _ = _extract_feature_vector(inputs, model.feature_names)
        if any(_is_tainted(v) for v in vec):
            return tuple(_TaintedFloat(0.0) for _ in range(model.num_prototypes))
    return model(inputs)


class _CaptureSession:
    """Tracks inline unsolved sites encountered during one bottom-up fitting round."""

    def __init__(self):
        self.ready_order = []
        self.ready_kind = {}
        self.ready_names = {}
        self.ready_rows = defaultdict(list)
        self.ready_sample_indices = defaultdict(list)
        self.current_sample_idx = -1

    def start_sample(self, idx):
        self.current_sample_idx = idx

    def record(self, name, kind, vec, feat_names):
        if name not in self.ready_kind:
            self.ready_order.append(name)
            self.ready_kind[name] = kind
            self.ready_names[name] = tuple(feat_names)
        self.ready_rows[name].append(vec)
        self.ready_sample_indices[name].append(self.current_sample_idx)


def fit_hybrid(
    program_fn,
    X_train,
    y_train,
    bank: SolverBank,
    *,
    max_rounds=16,
    use_numpy=None,
    evaluate_train=True,
):
    """Solve all inline `solved_perceptron` and `prototype_head` sites bottom-up in closed form.

    Executes `program_fn(obs)` across `X_train` in topological rounds. On each round,
    every unsolved site whose inputs depend only on already-solved values is captured
    and solved in exact closed form (Ridge or k-means prototypes, zero GD). Repeats
    until all inline sites are solved.
    """
    if len(X_train) != len(y_train) or len(X_train) == 0:
        raise ValueError("X_train and y_train must be non-empty and have matching length")

    solved_rounds = []
    for round_idx in range(max_rounds):
        cap = _CaptureSession()
        tok_b = _ACTIVE_BANK.set(bank)
        tok_c = _ACTIVE_CAPTURE.set(cap)
        try:
            for idx, obs in enumerate(X_train):
                cap.start_sample(idx)
                program_fn(obs)
        finally:
            _ACTIVE_CAPTURE.reset(tok_c)
            _ACTIVE_BANK.reset(tok_b)

        if not cap.ready_order:
            break

        round_solved = []
        for name in cap.ready_order:
            if name not in bank.specs:
                raise KeyError(
                    "inline site %r encountered during fit_hybrid(), but no spec was registered on SolverBank"
                    % (name,)
                )
            spec = bank.specs[name]
            rows = cap.ready_rows[name]
            s_indices = cap.ready_sample_indices[name]
            feat_names = cap.ready_names[name]
            subset_fn = spec.get("subset_fn")

            sel_x = []
            sel_y = []
            sel_w = []
            weight_fn = spec.get("weight_fn")
            for row, s_idx in zip(rows, s_indices):
                y_item = y_train[s_idx]
                if subset_fn is not None and not subset_fn(y_item, X_train[s_idx]):
                    continue
                sel_x.append(row)
                if spec["kind"] == "perceptron":
                    sel_y.append(spec["target_fn"](y_item))
                    if weight_fn is not None:
                        sel_w.append(float(weight_fn(y_item)))
                else:
                    sel_y.append(int(spec["label_fn"](y_item)))

            if not sel_x:
                raise ValueError("subset_fn selected 0 training samples for site %r" % (name,))

            if spec["kind"] == "perceptron":
                if spec.get("solver", "ridge") == "l2_svm":
                    perc = bank.solve_l2_svm_perceptron(
                        name,
                        sel_x,
                        sel_y,
                        feature_names=feat_names,
                        output_names=spec.get("output_names"),
                        ridge=spec["ridge"],
                        fit_intercept=spec["fit_intercept"],
                        activation=spec["activation"],
                        max_iters=spec.get("max_iters", 6),
                        quantize_bits=spec["quantize_bits"],
                        prune_tol=spec["prune_tol"],
                        f32_weights=spec["f32_weights"],
                        use_numpy=use_numpy,
                    )
                else:
                    perc = bank.solve_perceptron(
                        name,
                        sel_x,
                        sel_y,
                        feature_names=feat_names,
                        output_names=spec.get("output_names"),
                        ridge=spec["ridge"],
                        fit_intercept=spec["fit_intercept"],
                        activation=spec["activation"],
                        sample_weights=sel_w if weight_fn is not None else None,
                        quantize_bits=spec["quantize_bits"],
                        prune_tol=spec["prune_tol"],
                        f32_weights=spec["f32_weights"],
                        use_numpy=use_numpy,
                    )
                if evaluate_train:
                    perc.diagnostics["train_eval"] = perc.evaluate(sel_x, sel_y, use_numpy=use_numpy)
                round_solved.append(name)
            else:
                head = bank.solve_prototypes(
                    name,
                    sel_x,
                    sel_y,
                    per_class=spec["per_class"],
                    feature_names=feat_names,
                    metric=spec["metric"],
                    activation=spec["activation"],
                    bias_percentile=spec["bias_percentile"],
                    scale=spec["scale"],
                    iters=spec["iters"],
                    seed=spec["seed"],
                    quantize_bits=spec["quantize_bits"],
                    f32_weights=spec["f32_weights"],
                    use_numpy=use_numpy,
                )
                if evaluate_train:
                    head.diagnostics["train_eval"] = head.evaluate(sel_x, sel_y, use_numpy=use_numpy)
                round_solved.append(name)

        solved_rounds.append({"round": round_idx, "solved": round_solved})
    else:
        raise RuntimeError("fit_hybrid exceeded max_rounds=%d without resolving all sites" % max_rounds)

    return {
        "rounds": solved_rounds,
        "models": bank.summary(),
    }


# ---------------------------------------------------------------------------
# Unified Tracing -> Graph -> Compiled nogd.circuit.v1 Checkpoint
# ---------------------------------------------------------------------------
def _refs(T, u):
    r = list(T.terms[u]) + list(T.gterms[u])
    if T.lk[u] is not None:
        r.append(T.lk[u][0])
        r.extend(T.lk[u][2] or ())
    return r


def trace_hybrid(
    program_fn,
    input_names,
    bank: SolverBank,
    *,
    memory_names=(),
    input_specs=None,
    memory_specs=None,
    output_names=None,
):
    """Symbolically trace `program_fn` once into a `HybridTracer` DAG.

    If `memory_names` is empty, calls `program_fn(traced_inputs)` expecting a sequence
    of outputs (or single scalar). If `memory_names` is non-empty, calls
    `program_fn(traced_inputs, traced_mems)` expecting `(outputs, next_mems)`.
    """
    T = HybridTracer(
        input_names=input_names,
        memory_names=memory_names,
        input_specs=input_specs,
        memory_specs=memory_specs,
    )
    tok_t = _ACTIVE_TRACER.set(T)
    tok_b = _ACTIVE_BANK.set(bank)
    try:
        t_in = tuple(T.atom(u) for u in T.inputs)
        if memory_names:
            t_mem = tuple(T.atom(u) for u in T.mems)
            res = program_fn(t_in, t_mem)
            if not (isinstance(res, tuple) and len(res) == 2):
                raise PurityError("recurrent hybrid program must return (outputs, next_memory)")
            raw_outs, raw_fbs = res
            if _isnum(raw_outs) or isinstance(raw_outs, TracedVal):
                raw_outs = (raw_outs,)
            if _isnum(raw_fbs) or isinstance(raw_fbs, TracedVal):
                raw_fbs = (raw_fbs,)
            if len(raw_fbs) != len(memory_names):
                raise PurityError("next_memory length must match memory_names")
            fb_uids = [T.materialize(v) for v in raw_fbs]
        else:
            raw_outs = program_fn(t_in)
            if _isnum(raw_outs) or isinstance(raw_outs, TracedVal):
                raw_outs = (raw_outs,)
            fb_uids = []
        if output_names is not None and len(output_names) != len(raw_outs):
            raise ValueError("output_names length must match program output count")
        out_uids = [
            T.materialize(v, name=output_names[i] if output_names is not None else None)
            for i, v in enumerate(raw_outs)
        ]
    finally:
        _ACTIVE_BANK.reset(tok_b)
        _ACTIVE_TRACER.reset(tok_t)

    return T, out_uids, fb_uids


def build_hybrid_graph(T: HybridTracer, roots):
    """Dead-code-eliminate, layer ASAP by depth, and emit a `nogd.circuit.Graph`."""
    live = set()
    stack = list(roots)
    while stack:
        u = stack.pop()
        if u not in live:
            live.add(u)
            stack.extend(_refs(T, u))

    by_depth = defaultdict(list)
    for u in sorted(live):
        if T.kind[u] not in ("one", "input", "mem"):
            by_depth[T.depth[u]].append(u)

    g = Graph(inputs=T.input_names, memory=T.memory_names)

    def _terms(t, c):
        d = {T.name[u]: k for u, k in t.items()}
        if c != 0.0:
            d["one"] = c
        return d

    stats = Counter()
    for d in sorted(by_depth):
        eqs = {}
        for u in by_depth[d]:
            k = T.kind[u]
            stats[k] += 1
            if k == "lookup":
                continue
            if k in ("reglu", "bilinear"):
                eqs[T.name[u]] = (k, (_terms(T.gterms[u], T.gconst[u]), _terms(T.terms[u], T.const[u])))
            else:
                eqs[T.name[u]] = (k, _terms(T.terms[u], T.const[u]))
        if eqs:
            g.add(**eqs)
        for u in by_depth[d]:
            if T.kind[u] == "lookup":
                qu, vals, srcs = T.lk[u]
                g.add_lookup(
                    T.name[u],
                    query=T.name[qu],
                    table=list(vals) if vals is not None else [T.name[s] for s in srcs],
                )
                stats["dynamic_lookup" if srcs else "static_lookup"] += 1

    used_inputs = {T.name[v] for u in live for v in _refs(T, u) if T.kind[v] == "input"}
    info = {
        "units": sum(1 for u in live if T.kind[u] not in ("one", "input", "mem")),
        "kinds": dict(stats),
        "affine_depths": len(by_depth),
        "layers": len(g.layers),
        "inexact_units": sum(
            1 for u in live if T.kind[u] not in ("one", "input", "mem") and not T.unit_exact(u)
        ),
        "unused_inputs": [nm for nm in T.input_names if nm not in used_inputs],
        "nonf32_constants": len(T.nonf32),
        "submodules": list(T.submodules),
    }
    return g, info


def compile_hybrid(
    program_fn,
    input_names,
    bank: SolverBank,
    dest,
    *,
    memory_names=(),
    input_specs=None,
    memory_specs=None,
    output_names=None,
    halt=None,
    compact=True,
    sparse=True,
    strict_f32=True,
    force=False,
    hypothesis="Compiled hybrid Python + inline solved perceptrons into reversible NoGD checkpoint.",
    extra_config=None,
    verify_rollback=True,
):
    """Trace and compile a hybrid Python + solved-perceptron program into one CSR checkpoint."""
    dest = Path(dest)
    if dest.exists() and not force:
        raise FileExistsError("%s already exists (pass force=True to replace)" % dest)

    T, out_uids, fb_uids = trace_hybrid(
        program_fn,
        input_names=input_names,
        bank=bank,
        memory_names=memory_names,
        input_specs=input_specs,
        memory_specs=memory_specs,
        output_names=output_names,
    )
    g, graph_info = build_hybrid_graph(T, out_uids + fb_uids)
    if strict_f32 and graph_info["nonf32_constants"]:
        raise PurityError("non-F32-exact constants encountered: %r" % (T.nonf32[:5],))

    cfg_extra = dict(extra_config or {})
    cfg_extra["hybrid_wsp"] = {
        "schema": SOLVE_SCHEMA,
        "submodules": graph_info["submodules"],
        "inexact_units": graph_info["inexact_units"],
        "nonf32_constants": graph_info["nonf32_constants"],
    }

    if dest.exists() and force:
        shutil.rmtree(dest)

    compiled = compile_checkpoint(
        g,
        outputs=[T.name[u] for u in out_uids],
        dest=dest,
        feedback=[[T.name[u]] for u in fb_uids],
        halt=halt,
        compact=compact,
        sparse=sparse,
        hypothesis=hypothesis,
        extra_config=cfg_extra,
        verify_rollback=verify_rollback,
    )
    return {
        "graph": graph_info,
        "compiled": compiled,
    }


def make_reference_fn(program_fn, bank: SolverBank, *, has_memory=False):
    """Wrap `program_fn` in a reference callable compatible with `nogd.audit`."""
    def _ref(obs, state=()):
        with solver_context(bank):
            if has_memory:
                outs, nxt = program_fn(tuple(obs), tuple(state))
                if _isnum(outs):
                    outs = (outs,)
                if _isnum(nxt):
                    nxt = (nxt,)
                return tuple(float(x) for x in outs), tuple(float(x) for x in nxt)
            outs = program_fn(tuple(obs))
            if _isnum(outs):
                outs = (outs,)
            return tuple(float(x) for x in outs)
    return _ref


def audit_hybrid(
    compiled_result,
    program_fn,
    bank: SolverBank,
    *,
    lockstep_observations,
    boundary_cases=None,
    locality_observations=None,
    locality_indices=None,
    tol=0.0,
    has_memory=False,
):
    """Run the full `nogd.audit` verification suite against a compiled hybrid checkpoint."""
    compiled = compiled_result["compiled"] if "compiled" in compiled_result else compiled_result
    net = CompiledNetwork(compiled["net"])
    ref = make_reference_fn(program_fn, bank, has_memory=has_memory)

    report = {
        "zero_ablation": check_zero_ablation(compiled["zero"]),
        "rollback": check_rollback(compiled["zero"], compiled["net"], compiled["patch"]),
        "efficiency": check_efficiency(compiled["net"]),
        "lockstep": check_lockstep(net, ref, [list(lockstep_observations)], tol=tol),
    }
    checks = ["zero_ablation", "rollback", "efficiency", "lockstep"]
    if boundary_cases:
        report["boundaries"] = check_boundaries(net, ref, boundary_cases, tol=tol)
        checks.append("boundaries")
    if locality_observations and locality_indices:
        report["locality"] = check_locality(
            net,
            observations=locality_observations,
            perturb_indices=list(locality_indices),
            values=(-1.0, 1.0, 100.0, -7.5, 255.0),
            tol=0.0,
        )
        checks.append("locality")
    report["ok"] = all(report[k]["ok"] for k in checks)
    return report


def solve_demo(dest):
    """Self-verifying Hybrid WSP demo: Python logic + named closed-form perceptrons -> CSR weights.

    Builds a 3-class fruit classifier (apple, orange, lemon) by combining ordinary
    Python branching (`BRANCH(H(peel_dimples - 0.5), ...)`) with named closed-form
    perceptrons (`citrus_expert`, `smooth_expert`, `orange_vs_apple`, `fruit_combiner`),
    compiles from all-zero weights into one reversible `.safetensors` checkpoint, and
    verifies zero-ablation, SHA-256 rollback, exact lockstep, boundaries, and locality.
    """
    dest = Path(dest)
    input_names = ("orange_hue", "peel_dimples", "roundness", "acidity", "pad_noise")
    input_specs = {
        "orange_hue": (0.0, 2.0, 2),
        "peel_dimples": (0.0, 2.0, 2),
        "roundness": (0.0, 2.0, 2),
        "acidity": (0.0, 2.0, 2),
        "pad_noise": (-100.0, 100.0, 4),
    }
    class_names = ("apple", "orange", "lemon")

    def fruit_hybrid(obs):
        orange_hue, peel_dimples, roundness, acidity, _pad_noise = obs
        has_citrus_peel = H(peel_dimples - 0.5)
        hue_x_dimples = MUL(orange_hue, peel_dimples)
        feats = {
            "orange_hue": orange_hue,
            "peel_dimples": peel_dimples,
            "roundness": roundness,
            "acidity": acidity,
            "hue_x_dimples": hue_x_dimples,
        }
        citrus_expert = solved_perceptron("citrus_expert", feats, out_dim=3)
        smooth_expert = solved_perceptron("smooth_expert", feats, out_dim=3)
        orange_vs_apple = solved_perceptron("orange_vs_apple", feats, out_dim=1)
        routed = BRANCH(has_citrus_peel, citrus_expert, smooth_expert)
        stage2 = {
            "routed_apple": routed[0],
            "routed_orange": routed[1],
            "routed_lemon": routed[2],
            "ova_pos": R(orange_vs_apple),
            "ova_neg": R(-orange_vs_apple),
            "has_citrus_peel": has_citrus_peel,
        }
        logits = solved_perceptron("fruit_combiner", stage2, out_dim=3)
        return ARGMAX(logits)

    def _sample(rng, per_class):
        X, y = [], []
        ranges = (
            # apple (0): lower orange hue, mostly smooth skin, round, low acidity
            ((0, 3), (0, 3), (4, 7), (0, 2)),
            # orange (1): high orange hue, mostly dimpled peel, round, medium acidity
            ((4, 7), (1, 6), (4, 7), (2, 4)),
            # lemon (2): low-mid orange hue, mostly dimpled peel, oval, high acidity
            ((1, 3), (1, 6), (0, 2), (5, 8)),
        )
        for cls, (rh, rd, rr, ra) in enumerate(ranges):
            for _ in range(per_class):
                X.append((
                    rng.randint(*rh) / 4.0,
                    rng.randint(*rd) / 4.0,
                    rng.randint(*rr) / 4.0,
                    rng.randint(*ra) / 4.0,
                    rng.randint(-40, 40) / 4.0,
                ))
                y.append(cls)
        return X, y

    X_train, y_train = _sample(random.Random(11), per_class=60)
    X_test, y_test = _sample(random.Random(29), per_class=20)

    bank = SolverBank()
    bank.register_perceptron(
        "citrus_expert",
        target_fn=lambda c: [1.0 if k == c else -1.0 for k in range(3)],
        subset_fn=lambda _c, obs: obs[1] > 0.5,
        ridge=1e-2,
        quantize_bits=10,
    )
    bank.register_perceptron(
        "smooth_expert",
        target_fn=lambda c: [1.0 if k == c else -1.0 for k in range(3)],
        subset_fn=lambda _c, obs: obs[1] <= 0.5,
        ridge=1e-2,
        quantize_bits=10,
    )
    bank.register_perceptron(
        "orange_vs_apple",
        target_fn=lambda c: 1.0 if c == 1 else -1.0,
        subset_fn=lambda c, _obs: c in (0, 1),
        solver="l2_svm",
        ridge=1e-2,
        quantize_bits=10,
    )
    bank.register_perceptron(
        "fruit_combiner",
        target_fn=lambda c: [1.0 if k == c else -1.0 for k in range(3)],
        solver="l2_svm",
        ridge=1e-2,
        quantize_bits=10,
    )

    fit_report = fit_hybrid(fruit_hybrid, X_train, y_train, bank, use_numpy=False)
    compiled_res = compile_hybrid(
        fruit_hybrid,
        input_names=input_names,
        bank=bank,
        dest=dest,
        input_specs=input_specs,
        output_names=[f"is_{c}" for c in class_names],
        compact=True,
        sparse=True,
        hypothesis="Hybrid Python + named closed-form perceptrons fruit classifier (zero gradient descent).",
    )

    boundary_cases = [
        (0.0, 0.0, 0.0, 0.0, 0.0),
        (2.0, 2.0, 2.0, 2.0, 0.0),
        (0.75, 0.5, 1.0, 0.5, 0.0),
        (1.0, 0.5, 1.0, 0.5, 0.0),
        (0.5, 0.5, 0.5, 1.25, 0.0),
    ]
    audit = audit_hybrid(
        compiled_res,
        fruit_hybrid,
        bank,
        lockstep_observations=X_test[:24],
        boundary_cases=boundary_cases,
        locality_observations=X_test[:12],
        locality_indices=[4],
        tol=0.0,
    )

    net = CompiledNetwork(compiled_res["compiled"]["net"])
    zero_net = CompiledNetwork(compiled_res["compiled"]["zero"])
    net_correct = sum(
        1 for obs, yt in zip(X_test, y_test) if max(range(3), key=lambda k: net.evaluate(obs)[0][k]) == yt
    )
    zero_correct = sum(
        1 for obs, yt in zip(X_test, y_test) if max(range(3), key=lambda k: zero_net.evaluate(obs)[0][k]) == yt
    )
    net_acc = net_correct / len(y_test)
    zero_acc = zero_correct / len(y_test)

    ok = bool(audit["ok"] and net_acc >= 0.98)
    report = {
        "ok": ok,
        "task": "apples_vs_oranges_vs_lemons",
        "classes": list(class_names),
        "named_perceptrons": sorted(bank.models.keys()),
        "fit_rounds": [r["solved"] for r in fit_report["rounds"]],
        "test_samples": len(y_test),
        "compiled_test_accuracy": net_acc,
        "zero_test_accuracy": zero_acc,
        "compiled": compiled_res["compiled"],
        "audit": audit,
    }
    from .checkpoint import write_json
    write_json(dest / "solve-demo-report.json", report)
    return report
