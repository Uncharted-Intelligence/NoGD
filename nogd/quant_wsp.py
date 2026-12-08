"""Quantized Weight-Space Programming adapter (FP8 E4M3FN & symmetric I8).

Pure-stdlib exact FP8 E4M3FN codec + per-tensor/per-row scale dequantization,
enabling weight-only inspection (`norms`/`svd`) and reversible WSP edits
(`subtract_direction`, `project_out`, `rank1_update`, `spectral_truncate`) on
quantized safetensors checkpoints with byte-for-byte rollback.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import tempfile

from .checkpoint import (
    child,
    fingerprint,
    inventory,
    new_directory,
    next_export_record,
    object_sha,
    relative_child,
    sha,
    tensor_bytes,
    unpack,
    verify_reversal_record,
    write_json,
)
from .spectral import apply_spectral_transform, full_svd

QUANT_PATCH_SCHEMA = "nogd.quant-patch.v1"
SUPPORTED_QUANT_DTYPES = frozenset({"F8_E4M3FN", "F8_E4M3", "I8"})


def decode_fp8_e4m3fn(byte_val):
    """Exact IEEE FP8 E4M3FN (1 sign, 4 exp bias=7, 3 mantissa, no Inf, 0x7f/0xff=NaN)."""
    b = int(byte_val) & 0xFF
    sign = -1.0 if (b & 0x80) else 1.0
    exp = (b >> 3) & 0x0F
    mant = b & 0x07
    if exp == 15 and mant == 7:
        return float("nan")
    if exp == 0:
        return sign * (2.0 ** -6) * (mant / 8.0)
    return sign * (2.0 ** (exp - 7)) * (1.0 + mant / 8.0)


_FP8_TABLE = [decode_fp8_e4m3fn(b) for b in range(256)]
_FP8_POS_PAIRS = sorted(
    ((_FP8_TABLE[b], b) for b in range(127)),  # 0..126 are all finite non-negative E4M3FN values
    key=lambda kv: kv[0],
)


def encode_fp8_e4m3fn(value):
    """Round a finite float to the nearest representable FP8 E4M3FN byte (IEEE ties-to-even, clamped to [-448, 448], preserving -0.0)."""
    v = float(value)
    if not math.isfinite(v):
        raise ValueError("cannot encode non-finite value to FP8 E4M3FN")
    sign_bit = 0x80 if math.copysign(1.0, v) < 0.0 else 0
    av = min(448.0, abs(v))
    # Binary search over 127 sorted non-negative E4M3FN magnitudes (codes 0..126)
    lo, hi = 0, len(_FP8_POS_PAIRS) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if _FP8_POS_PAIRS[mid][0] < av:
            lo = mid + 1
        else:
            hi = mid
    best_code = _FP8_POS_PAIRS[lo][1]
    if lo > 0:
        d_lo = av - _FP8_POS_PAIRS[lo - 1][0]
        d_hi = _FP8_POS_PAIRS[lo][0] - av
        if d_lo < d_hi or (d_lo == d_hi and (_FP8_POS_PAIRS[lo - 1][1] & 1) == 0):
            best_code = _FP8_POS_PAIRS[lo - 1][1]
    return sign_bit | best_code


def _load_scales(model, inv, scale_tensor, rows):
    if scale_tensor is None:
        return [1.0] * rows
    if scale_tensor not in inv:
        raise KeyError("unknown scale tensor: " + scale_tensor)
    sm = inv[scale_tensor]
    svals = unpack(tensor_bytes(model, scale_tensor, inv), sm["dtype"])
    if len(svals) == 1:
        return [float(svals[0])] * rows
    if len(svals) == rows:
        return [float(x) for x in svals]
    raise ValueError("scale tensor must have 1 or %d elements, got %d" % (rows, len(svals)))


def dequantize_tensor(model, tensor, *, scale_tensor=None):
    """Dequantize a 2D FP8_E4M3FN or I8 tensor into a 2D float matrix `[rows][cols]`."""
    model = Path(model).resolve()
    inv = inventory(model)
    if tensor not in inv:
        raise KeyError("unknown tensor: " + tensor)
    meta = inv[tensor]
    dtype = meta["dtype"]
    if dtype not in SUPPORTED_QUANT_DTYPES:
        raise ValueError("unsupported quantized dtype %r; expected one of %s" % (dtype, sorted(SUPPORTED_QUANT_DTYPES)))
    if len(meta["shape"]) != 2:
        raise ValueError("quantized WSP requires a 2D tensor")
    rows, cols = meta["shape"]
    raw = tensor_bytes(model, tensor, inv)
    scales = _load_scales(model, inv, scale_tensor, rows)

    mat = []
    for r in range(rows):
        sc = scales[r]
        base = r * cols
        if dtype == "I8":
            row = [((raw[base + c] - 256 if raw[base + c] >= 128 else raw[base + c]) * sc) for c in range(cols)]
        else:
            row = []
            for c in range(cols):
                val = _FP8_TABLE[raw[base + c]] * sc
                if not math.isfinite(val):
                    raise ValueError("quantized tensor contains non-finite FP8 NaN byte")
                row.append(val)
        mat.append(row)
    return mat, (rows, cols), dtype, scales


def _quantize_matrix(mat, dtype, scales, *, original_raw=None, selected_cols=None):
    rows, cols = len(mat), len(mat[0])
    out = bytearray(original_raw) if original_raw is not None else bytearray(rows * cols)
    sq_err = 0.0
    max_err = 0.0
    touched = 0
    for r in range(rows):
        sc = scales[r] if abs(scales[r]) > 1e-12 else 1.0
        base = r * cols
        for c in range(cols):
            if selected_cols is not None and c not in selected_cols:
                continue
            touched += 1
            scaled = mat[r][c] / sc
            if dtype == "I8":
                q = max(-128, min(127, int(round(scaled))))
                out[base + c] = q & 0xFF
                recon = q * sc
            else:
                code = encode_fp8_e4m3fn(scaled)
                out[base + c] = code
                recon = _FP8_TABLE[code] * sc
            err = abs(recon - mat[r][c])
            if err > max_err:
                max_err = err
            sq_err += err * err
    denom = touched if touched else (rows * cols)
    rmse = math.sqrt(sq_err / denom)
    return bytes(out), {"rmse": rmse, "max_abs_error": max_err, "quantized_elements": touched}


def inspect_quant(model, tensor, *, scale_tensor=None, top_k=8):
    """Weight-only inspection (norms + SVD) directly on a quantized FP8/I8 tensor."""
    mat, (rows, cols), dtype, _ = dequantize_tensor(model, tensor, scale_tensor=scale_tensor)
    col_norms = [math.sqrt(sum(mat[r][c] ** 2 for r in range(rows))) for c in range(cols)]
    ranked = sorted(enumerate(col_norms), key=lambda kv: (-kv[1], kv[0]))
    _, s, _ = full_svd(mat)
    total_e = sum(x * x for x in s)
    return {
        "tensor": tensor,
        "shape": [rows, cols],
        "dtype": dtype,
        "scale_tensor": scale_tensor,
        "frobenius_norm": math.sqrt(total_e),
        "top_columns": [{"index": idx, "l2_norm": val} for idx, val in ranked[:top_k]],
        "top_singular_values": s[:top_k],
    }


def _validate_columns(spec_cols, cols):
    if spec_cols is None:
        return list(range(cols))
    if not isinstance(spec_cols, list) or not spec_cols or len(set(spec_cols)) != len(spec_cols):
        raise ValueError("columns must be a non-empty list of unique column indices")
    if any(type(c) is not int or not 0 <= c < cols for c in spec_cols):
        raise ValueError("column index out of bounds for width %d" % cols)
    return spec_cols


def _unwrap_vec(value):
    if isinstance(value, dict) and "vector" in value:
        return value["vector"]
    return value


def quant_edit(
    source,
    output,
    tensor,
    spec,
    *,
    scale_tensor=None,
    hypothesis="Reversible WSP edit on quantized FP8/I8 tensor.",
):
    """Dequantize -> apply WSP edit (`add_direction`/`subtract_direction`/`project_out`/`rank1_update`/`spectral_truncate`) -> re-quantize reversibly."""
    source = Path(source).resolve()
    output = new_directory(output, source)
    inv = inventory(source)
    fp = fingerprint(source)
    mat, (rows, cols), dtype, scales = dequantize_tensor(source, tensor, scale_tensor=scale_tensor)
    op = spec["op"]

    selected_cols = None
    if op in ("add_direction", "subtract_direction"):
        vec = [float(x) for x in _unwrap_vec(spec["vector"])]
        if len(vec) != rows or any(not math.isfinite(x) for x in vec):
            raise ValueError("vector must contain %d finite values" % rows)
        alpha_raw = float(spec.get("alpha", 1.0))
        if not math.isfinite(alpha_raw):
            raise ValueError("alpha must be finite")
        alpha = alpha_raw * (1.0 if op == "add_direction" else -1.0)
        sel = _validate_columns(spec.get("columns"), cols)
        selected_cols = set(sel)
        new_mat = [row[:] for row in mat]
        for c in sel:
            for r in range(rows):
                new_mat[r][c] += alpha * vec[r]
    elif op == "project_out":
        vec = [float(x) for x in _unwrap_vec(spec["vector"])]
        if len(vec) != rows or any(not math.isfinite(x) for x in vec):
            raise ValueError("project_out requires %d finite values" % rows)
        nsq = sum(x * x for x in vec)
        if nsq <= 0.0:
            raise ValueError("project_out requires a non-zero vector of length %d" % rows)
        sel = _validate_columns(spec.get("columns"), cols)
        selected_cols = set(sel)
        new_mat = [row[:] for row in mat]
        for c in sel:
            coeff = sum(new_mat[r][c] * vec[r] for r in range(rows)) / nsq
            for r in range(rows):
                new_mat[r][c] -= coeff * vec[r]
    elif op == "rank1_update":
        u = [float(x) for x in _unwrap_vec(spec["u"])]
        v = [float(x) for x in _unwrap_vec(spec["v"])]
        alpha = float(spec.get("alpha", 1.0))
        if len(u) != rows or len(v) != cols or not math.isfinite(alpha):
            raise ValueError("rank1_update requires u of length %d, v of length %d, and finite alpha" % (rows, cols))
        if any(not math.isfinite(x) for x in u) or any(not math.isfinite(x) for x in v):
            raise ValueError("rank1_update u and v must be finite")
        new_mat = [[mat[r][c] + alpha * u[r] * v[c] for c in range(cols)] for r in range(rows)]
    elif op == "spectral_truncate":
        new_mat, _ = apply_spectral_transform(mat, mode="truncate", rank=int(spec["rank"]))
    else:
        raise ValueError("unsupported quantized op: " + str(op))

    before = tensor_bytes(source, tensor, inv)
    after, qerr = _quantize_matrix(
        new_mat,
        dtype,
        scales,
        original_raw=before if selected_cols is not None else None,
        selected_cols=selected_cols,
    )
    changed = sum(1 for a, b in zip(before, after) if a != b)

    work = Path(tempfile.mkdtemp(prefix=".nogd-qpatch-", dir=output.parent))
    try:
        (work / "0000.before.bin").write_bytes(before)
        (work / "0000.after.bin").write_bytes(after)
        manifest = {
            "schema": QUANT_PATCH_SCHEMA,
            "source": fp,
            "hypothesis": hypothesis,
            "training": False,
            "quantization_error": qerr,
            "tensors": [{
                "tensor": tensor,
                "shape": [rows, cols],
                "dtype": dtype,
                "before": "0000.before.bin",
                "after": "0000.after.bin",
                "before_sha256": sha(work / "0000.before.bin"),
                "after_sha256": sha(work / "0000.after.bin"),
                "changed_elements": changed,
            }],
        }
        manifest["patch_sha256"] = object_sha(manifest)
        write_json(work / "patch.json", manifest)
        os.rename(work, output)
        return manifest
    except BaseException:
        shutil.rmtree(work)
        raise


def export_quant_patch(source, patch, output, reverse=False):
    """Apply or reverse a `nogd.quant-patch.v1` bundle with byte-for-byte verification."""
    source, patch = Path(source).resolve(), Path(patch).resolve()
    output = new_directory(output, source)
    if output == patch or patch in output.parents or output in patch.parents:
        raise ValueError("output must be disjoint from patch")
    manifest = json.loads((patch / "patch.json").read_text(encoding="utf-8"))
    if manifest.get("schema") != QUANT_PATCH_SCHEMA:
        raise ValueError("expected schema " + QUANT_PATCH_SCHEMA)
    binding = dict(manifest)
    patch_id = binding.pop("patch_sha256")
    if patch_id != object_sha(binding):
        raise ValueError("quant patch manifest was altered")
    identity = fingerprint(source)
    remaining_stack = None
    if reverse:
        remaining_stack = verify_reversal_record(source, patch_id, identity)
    elif identity != manifest["source"]:
        raise ValueError("source checkpoint does not match quant patch")

    tensors = inventory(source)
    work = Path(tempfile.mkdtemp(prefix=".nogd-qexport-", dir=output.parent))
    try:
        for name in identity["files"]:
            dst = relative_child(work, name)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(relative_child(source, name), dst)
        for t in manifest["tensors"]:
            old, new = ("after", "before") if reverse else ("before", "after")
            info = tensors[t["tensor"]]
            if list(info["shape"]) != list(t["shape"]) or info["dtype"] != t["dtype"]:
                raise ValueError("quant patch shape/dtype mismatch for " + t["tensor"])
            raw = tensor_bytes(source, t["tensor"], tensors)
            payload = child(patch, t[new])
            payload_bytes = payload.read_bytes()
            expected_len = info["data_offsets"][1] - info["data_offsets"][0]
            if len(payload_bytes) != expected_len:
                raise ValueError(
                    "quant patch payload byte length mismatch for %s: expected %d, got %d"
                    % (t["tensor"], expected_len, len(payload_bytes))
                )
            if hashlib.sha256(raw).hexdigest() != t[old + "_sha256"] or hashlib.sha256(payload_bytes).hexdigest() != t[new + "_sha256"]:
                raise ValueError("quant patch hash mismatch")
            with (work / info["file"]).open("r+b") as f:
                f.seek(info["start"] + info["data_offsets"][0])
                f.write(payload_bytes)
        if fingerprint(source) != identity:
            raise ValueError("source checkpoint changed during quant export")
        candidate = fingerprint(work)
        if reverse and candidate != manifest["source"]:
            raise ValueError("quant reversal did not restore original checkpoint")
        rec = next_export_record(
            source,
            patch_id,
            identity,
            candidate,
            reverse,
            verification="quantized payloads verified by byte length and SHA-256; source unchanged",
            modified_tensors=[t["tensor"] for t in manifest["tensors"]],
            hypothesis=manifest.get("hypothesis", ""),
            remaining_stack=remaining_stack,
        )
        write_json(work / "nogd_export.json", rec)
        os.rename(work, output)
        return rec
    except BaseException:
        shutil.rmtree(work)
        raise
