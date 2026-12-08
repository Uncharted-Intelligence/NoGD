"""Exact function-preserving weight-space equivalence transforms.

Implements zero-training, mathematically identical weight-space reparameterizations:
  - `fold_norm`: folds RMSNorm / LayerNorm gain vector `gamma` into downstream
    linear projections (`W[:, c] *= gamma[c]`, `gamma <- 1.0`), simplifying
    weight-space inspection, SVD analysis, and circuit compilation (FlashNorm / AdderBoard).
  - `smooth_scale`: SmoothQuant equivalence migration (`prev /= s`, `next[:, c] *= s[c]`),
    flattening outlier channels while preserving exact layer outputs `y = (x/s) (s W^T) = x W^T`.

All transforms export a standard SHA-256-verified reversible `nogd.patch.v1` bundle.
"""
import math
import os
from pathlib import Path
import shutil
import tempfile
from tempfile import TemporaryDirectory

from .checkpoint import build_patch, fingerprint, inventory, new_directory, pack, sha, tensor_bytes, unpack, write_json


def _validate_scales(scales, expected_len, label, *, allow_negative=False):
    out = [float(x) for x in scales]
    if len(out) != expected_len:
        raise ValueError("%s must have length %d, got %d" % (label, expected_len, len(out)))
    if any(not math.isfinite(x) or abs(x) <= 1e-12 for x in out):
        raise ValueError(label + " must contain finite non-zero values")
    if not allow_negative and any(x < 0.0 for x in out):
        raise ValueError(
            label + " must be strictly positive (> 0) to preserve ReLU/positive-homogeneous activations; "
            "pass allow_negative_scales=True only for purely linear pairs"
        )
    return out


def _sibling_bias_name(weight_name, inv, expected_len):
    if not weight_name.endswith(".weight"):
        return None
    cand = weight_name[:-7] + ".bias"
    meta = inv.get(cand)
    if meta and list(meta["shape"]) == [expected_len] and meta["dtype"] in ("BF16", "F16", "F32", "F64"):
        return cand
    return None


def _stage_patch_with_report(source, output, recipe, report_name, report_builder):
    output = new_directory(output, source)
    stage = Path(tempfile.mkdtemp(prefix=".nogd-equiv-out-", dir=output.parent))
    try:
        patch_dir = stage / "patch"
        manifest = build_patch(source, patch_dir, recipe)
        report = report_builder(manifest)
        write_json(patch_dir / report_name, report)
        os.rename(patch_dir, output)
        return {"manifest": manifest, "report": report}
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def fold_norm(
    source,
    output,
    norm_tensor,
    linear_tensors,
    *,
    norm_bias=None,
    linear_biases=None,
    norm_offset=0.0,
    allow_bias_drift=False,
    hypothesis="Exact RMSNorm/LayerNorm gain folding into downstream linear projections.",
):
    """Fold 1D normalization gain `gamma + norm_offset` (and optional bias `beta`) into downstream 2D linear projections.

    If the normalization layer has a nonzero sibling bias tensor (`<prefix>.bias` or explicit `norm_bias`),
    every downstream linear must have a matching bias tensor so `beta` can be folded as `b_lin' = b_lin + W @ beta`
    and `beta' = 0`. Otherwise raises `ValueError` unless `allow_bias_drift=True`.
    """
    if not linear_tensors:
        raise ValueError("linear_tensors must be non-empty")
    norm_offset = float(norm_offset)
    if not math.isfinite(norm_offset):
        raise ValueError("norm_offset must be finite")
    source = Path(source).resolve()
    inv = inventory(source)
    fp = fingerprint(source)
    if norm_tensor not in inv:
        raise KeyError("unknown norm tensor: " + norm_tensor)
    n_meta = inv[norm_tensor]
    if len(n_meta["shape"]) != 1 or n_meta["dtype"] not in ("BF16", "F16", "F32", "F64"):
        raise ValueError("norm_tensor must be a 1D floating-point tensor")
    dim = n_meta["shape"][0]
    gamma = [g + norm_offset for g in unpack(tensor_bytes(source, norm_tensor, inv), n_meta["dtype"])]

    # Detect or validate sibling norm bias (e.g., affine LayerNorm beta)
    nb_name = norm_bias if norm_bias is not None else _sibling_bias_name(norm_tensor, inv, dim)
    beta = None
    beta_nonzero = False
    if nb_name is not None:
        if nb_name not in inv:
            raise KeyError("unknown norm_bias tensor: " + nb_name)
        nb_meta = inv[nb_name]
        if list(nb_meta["shape"]) != [dim] or nb_meta["dtype"] not in ("BF16", "F16", "F32", "F64"):
            raise ValueError("norm_bias %s must be a 1D floating-point tensor of length %d" % (nb_name, dim))
        beta = unpack(tensor_bytes(source, nb_name, inv), nb_meta["dtype"])
        beta_nonzero = any(abs(v) > 0.0 for v in beta)

    # Resolve optional linear_biases mapping
    lin_bias_map = {}
    if isinstance(linear_biases, dict):
        lin_bias_map = dict(linear_biases)
    elif linear_biases is not None:
        if len(linear_biases) != len(linear_tensors):
            raise ValueError("linear_biases sequence must match linear_tensors length")
        lin_bias_map = dict(zip(linear_tensors, linear_biases))

    operations = []
    folded_biases = []
    with TemporaryDirectory(prefix=".nogd-fold-norm-") as work_str:
        work = Path(work_str)
        # Set norm gain to identity (1.0 - norm_offset so effective gain is 1.0)
        identity_val = 1.0 - norm_offset
        ones_raw = bytearray()
        for _ in range(dim):
            ones_raw.extend(pack(identity_val, n_meta["dtype"]))
        nb = work / "norm.bin"
        nb.write_bytes(ones_raw)
        operations.append({"kind": "replace", "tensor": norm_tensor, "file": str(nb), "sha256": sha(nb)})

        if beta_nonzero:
            # Verify all consumer linears have bias tensors before folding beta
            resolved_lin_biases = []
            for tname in linear_tensors:
                if tname not in inv:
                    raise KeyError("unknown linear tensor: " + tname)
                meta = inv[tname]
                if len(meta["shape"]) != 2 or meta["shape"][1] != dim or meta["dtype"] not in ("BF16", "F16", "F32", "F64"):
                    raise ValueError("linear tensor %s must be a 2D floating-point tensor with shape [*, %d]" % (tname, dim))
                rows = meta["shape"][0]
                bname = lin_bias_map.get(tname)
                if bname is None:
                    bname = _sibling_bias_name(tname, inv, rows)
                if bname is None:
                    if not allow_bias_drift:
                        raise ValueError(
                            "cannot preserve function: norm bias %r is nonzero and consumer linear %r has no bias tensor "
                            "(pass allow_bias_drift=True only if output change is intentional)" % (nb_name, tname)
                        )
                    resolved_lin_biases.append(None)
                else:
                    if bname not in inv:
                        raise KeyError("unknown linear bias tensor: " + bname)
                    bmeta = inv[bname]
                    if list(bmeta["shape"]) != [rows] or bmeta["dtype"] not in ("BF16", "F16", "F32", "F64"):
                        raise ValueError("linear bias %s must be 1D float with length %d" % (bname, rows))
                    resolved_lin_biases.append(bname)

            if all(b is not None for b in resolved_lin_biases):
                # Zero norm bias; fold W @ beta into every consumer linear bias
                nb_meta = inv[nb_name]
                zeros_raw = bytearray()
                for _ in range(dim):
                    zeros_raw.extend(pack(0.0, nb_meta["dtype"]))
                zpath = work / "norm_bias.bin"
                zpath.write_bytes(zeros_raw)
                operations.append({"kind": "replace", "tensor": nb_name, "file": str(zpath), "sha256": sha(zpath)})
            else:
                resolved_lin_biases = [None] * len(linear_tensors)
        else:
            resolved_lin_biases = [None] * len(linear_tensors)

        for idx, tname in enumerate(linear_tensors):
            if tname not in inv:
                raise KeyError("unknown linear tensor: " + tname)
            meta = inv[tname]
            if len(meta["shape"]) != 2 or meta["shape"][1] != dim or meta["dtype"] not in ("BF16", "F16", "F32", "F64"):
                raise ValueError("linear tensor %s must be a 2D floating-point tensor with shape [*, %d]" % (tname, dim))
            rows, cols = meta["shape"]
            vals = unpack(tensor_bytes(source, tname, inv), meta["dtype"])
            out_raw = bytearray()
            for r in range(rows):
                base = r * cols
                for c in range(cols):
                    out_raw.extend(pack(vals[base + c] * gamma[c], meta["dtype"]))
            blob = work / ("lin_%04d.bin" % idx)
            blob.write_bytes(out_raw)
            operations.append({"kind": "replace", "tensor": tname, "file": str(blob), "sha256": sha(blob)})

            bname = resolved_lin_biases[idx]
            if bname is not None and beta is not None:
                bmeta = inv[bname]
                bvals = unpack(tensor_bytes(source, bname, inv), bmeta["dtype"])
                b_raw = bytearray()
                for r in range(rows):
                    base = r * cols
                    shift = sum(vals[base + c] * beta[c] for c in range(cols))
                    b_raw.extend(pack(bvals[r] + shift, bmeta["dtype"]))
                bblob = work / ("lin_bias_%04d.bin" % idx)
                bblob.write_bytes(b_raw)
                operations.append({"kind": "replace", "tensor": bname, "file": str(bblob), "sha256": sha(bblob)})
                folded_biases.append(bname)

        return _stage_patch_with_report(
            source,
            output,
            {"source_sha256": fp["sha256"], "hypothesis": hypothesis, "operations": operations},
            "fold-norm-report.json",
            lambda manifest: {
                "schema": "nogd.fold-norm.v1",
                "norm_tensor": norm_tensor,
                "norm_bias": nb_name,
                "beta_folded": bool(folded_biases),
                "bias_drift_allowed": bool(beta_nonzero and not folded_biases),
                "dim": dim,
                "linear_tensors": list(linear_tensors),
                "folded_linear_biases": folded_biases,
                "patch_sha256": manifest["patch_sha256"],
            },
        )


def smooth_scale(
    source,
    output,
    prev_tensor,
    next_tensors,
    scales,
    *,
    prev_bias=None,
    allow_negative_scales=False,
    hypothesis="SmoothQuant exact equivalence scaling across adjacent layers.",
):
    """Migrate per-channel scale vector `scales` from `prev_tensor` (`/ s`) into `next_tensors` (`* s`).

    `prev_tensor` may be a 1D norm weight `[d]` or a 2D projection `[d, *]` (rows divided by `s`).
    If a matching sibling bias (`<prev_prefix>.bias` or explicit `prev_bias`) exists, it is also
    divided elementwise by `s` so affine outputs remain identical.
    Each `next_tensor` is a 2D projection `[*, d]` (columns multiplied by `s`).
    Strictly positive scales are required by default so ReLU and other positive-homogeneous
    activations remain unchanged; pass `allow_negative_scales=True` only for purely linear pairs.
    """
    if not next_tensors:
        raise ValueError("next_tensors must be non-empty")
    source = Path(source).resolve()
    inv = inventory(source)
    fp = fingerprint(source)
    if prev_tensor not in inv:
        raise KeyError("unknown prev_tensor: " + prev_tensor)
    p_meta = inv[prev_tensor]
    if len(p_meta["shape"]) not in (1, 2) or p_meta["dtype"] not in ("BF16", "F16", "F32", "F64"):
        raise ValueError("prev_tensor must be a 1D or 2D floating-point tensor")
    dim = p_meta["shape"][0]
    s_vec = _validate_scales(scales, dim, "scales", allow_negative=allow_negative_scales)

    pb_name = prev_bias if prev_bias is not None else _sibling_bias_name(prev_tensor, inv, dim)
    if pb_name is not None:
        if pb_name not in inv:
            raise KeyError("unknown prev_bias tensor: " + pb_name)
        pb_meta = inv[pb_name]
        if list(pb_meta["shape"]) != [dim] or pb_meta["dtype"] not in ("BF16", "F16", "F32", "F64"):
            raise ValueError("prev_bias %s must be a 1D floating-point tensor of length %d" % (pb_name, dim))

    operations = []
    with TemporaryDirectory(prefix=".nogd-smooth-") as work_str:
        work = Path(work_str)
        p_vals = unpack(tensor_bytes(source, prev_tensor, inv), p_meta["dtype"])
        p_raw = bytearray()
        if len(p_meta["shape"]) == 1:
            for d_idx, val in enumerate(p_vals):
                p_raw.extend(pack(val / s_vec[d_idx], p_meta["dtype"]))
        else:
            rows, cols = p_meta["shape"]
            for r in range(rows):
                inv_s = 1.0 / s_vec[r]
                base = r * cols
                for c in range(cols):
                    p_raw.extend(pack(p_vals[base + c] * inv_s, p_meta["dtype"]))
        pb = work / "prev.bin"
        pb.write_bytes(p_raw)
        operations.append({"kind": "replace", "tensor": prev_tensor, "file": str(pb), "sha256": sha(pb)})

        scaled_prev_bias = None
        if pb_name is not None:
            pb_meta = inv[pb_name]
            pb_vals = unpack(tensor_bytes(source, pb_name, inv), pb_meta["dtype"])
            if prev_bias is not None or any(abs(v) > 0.0 for v in pb_vals):
                pb_raw = bytearray()
                for d_idx, val in enumerate(pb_vals):
                    pb_raw.extend(pack(val / s_vec[d_idx], pb_meta["dtype"]))
                pbf = work / "prev_bias.bin"
                pbf.write_bytes(pb_raw)
                operations.append({"kind": "replace", "tensor": pb_name, "file": str(pbf), "sha256": sha(pbf)})
                scaled_prev_bias = pb_name

        for idx, tname in enumerate(next_tensors):
            if tname not in inv:
                raise KeyError("unknown next tensor: " + tname)
            meta = inv[tname]
            if len(meta["shape"]) != 2 or meta["shape"][1] != dim or meta["dtype"] not in ("BF16", "F16", "F32", "F64"):
                raise ValueError("next tensor %s must be a 2D floating-point tensor with shape [*, %d]" % (tname, dim))
            rows, cols = meta["shape"]
            vals = unpack(tensor_bytes(source, tname, inv), meta["dtype"])
            out_raw = bytearray()
            for r in range(rows):
                base = r * cols
                for c in range(cols):
                    out_raw.extend(pack(vals[base + c] * s_vec[c], meta["dtype"]))
            blob = work / ("next_%04d.bin" % idx)
            blob.write_bytes(out_raw)
            operations.append({"kind": "replace", "tensor": tname, "file": str(blob), "sha256": sha(blob)})

        return _stage_patch_with_report(
            source,
            output,
            {"source_sha256": fp["sha256"], "hypothesis": hypothesis, "operations": operations},
            "smooth-scale-report.json",
            lambda manifest: {
                "schema": "nogd.smooth-scale.v1",
                "prev_tensor": prev_tensor,
                "prev_bias": scaled_prev_bias,
                "next_tensors": list(next_tensors),
                "dim": dim,
                "min_scale": min(s_vec),
                "max_scale": max(s_vec),
                "allow_negative_scales": bool(allow_negative_scales),
                "patch_sha256": manifest["patch_sha256"],
            },
        )
