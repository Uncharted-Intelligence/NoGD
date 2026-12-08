"""Diff-to-LoRA extraction, circuit/tensor transplanting, and TIES merging.

Implements zero-training weight-space transfer & merging primitives:
  - `diff_to_lora`: extract DeltaW = W_tuned - W_base into a compact rank-r
    safetensors LoRA adapter (B, A) via truncated SVD.
  - `apply_lora`: apply a LoRA adapter (W <- W + alpha * B @ A) via a reversible
    `nogd.patch.v1` bundle.
  - `transplant`: splice selected tensors from a donor checkpoint into a recipient
    with blend factor alpha in (0, 1], via a reversible `nogd.patch.v1`.
  - `ties_merge`: Trim, Elect Sign, and Disjoint Merge task vectors across multiple
    donor checkpoints relative to a shared base, exported as a reversible `nogd.patch.v1`.
"""
import json
import math
from pathlib import Path
import random
import struct
from tempfile import TemporaryDirectory

from . import nullspace as ns_mod
from .checkpoint import (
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
from .spectral import full_svd

LORA_SCHEMA = "nogd.lora.v1"


def diff_to_lora(baseline, tuned, output, *, rank=8, tensors=None, min_diff=1e-9, randomized=False):
    """Extract low-rank LoRA factors (B, A) approximating `W_tuned - W_base` via truncated SVD.

    Writes `adapter.safetensors` containing `{tensor}.lora_B` `[m, r]` and `{tensor}.lora_A` `[r, n]`,
    plus `lora_config.json` with reconstruction error and retained energy per tensor.
    """
    if type(rank) is not int or rank < 1:
        raise ValueError("rank must be a positive integer")
    baseline = Path(baseline).resolve()
    tuned = Path(tuned).resolve()
    output = new_directory(output, baseline)
    if output == tuned or tuned in output.parents or output in tuned.parents:
        raise ValueError("output must be disjoint from tuned checkpoint")

    inv_b = inventory(baseline)
    inv_t = inventory(tuned)
    fp_b = fingerprint(baseline)
    fp_t = fingerprint(tuned)

    candidates = sorted(set(inv_b) & set(inv_t)) if tensors is None else list(tensors)
    header = {}
    payload = bytearray()
    extracted = []

    for name in candidates:
        if name not in inv_b or name not in inv_t:
            raise KeyError("tensor missing from baseline or tuned checkpoint: " + name)
        mb, mt = inv_b[name], inv_t[name]
        if len(mb["shape"]) != 2 or mb["shape"] != mt["shape"]:
            continue
        if mb["dtype"] not in ("BF16", "F16", "F32", "F64") or mt["dtype"] not in ("BF16", "F16", "F32", "F64"):
            continue
        raw_b = tensor_bytes(baseline, name, inv_b)
        raw_t = tensor_bytes(tuned, name, inv_t)
        if raw_b == raw_t and mb["dtype"] == mt["dtype"]:
            continue
        rows, cols = mb["shape"]
        vb = unpack(raw_b, mb["dtype"])
        vt = unpack(raw_t, mt["dtype"])
        delta = [[vt[r * cols + c] - vb[r * cols + c] for c in range(cols)] for r in range(rows)]
        frob = math.sqrt(sum(delta[r][c] ** 2 for r in range(rows) for c in range(cols)))
        if frob <= min_diff:
            continue

        if randomized:
            from .spectral import randomized_svd
            u, s, v_t = randomized_svd(delta, rank=min(rank, rows, cols))
            total_e = frob * frob
        else:
            u, s, v_t = full_svd(delta)
            total_e = sum(x * x for x in s)
        r_eff = min(rank, len(s))
        # Split sqrt(Sigma_r) evenly between B = U_r sqrt(S_r) and A = sqrt(S_r) V_r^T
        sqrt_s = [math.sqrt(max(0.0, s[j])) for j in range(r_eff)]
        b_flat = [u[r][j] * sqrt_s[j] for r in range(rows) for j in range(r_eff)]
        a_flat = [sqrt_s[j] * v_t[j][c] for j in range(r_eff) for c in range(cols)]

        kept_e = sum(s[j] * s[j] for j in range(r_eff))
        retained = (kept_e / total_e) if total_e > 0.0 else 1.0
        recon_err = math.sqrt(max(0.0, total_e - kept_e))

        b_bytes = struct.pack("<" + "f" * len(b_flat), *b_flat)
        a_bytes = struct.pack("<" + "f" * len(a_flat), *a_flat)
        b_name = name + ".lora_B"
        a_name = name + ".lora_A"

        start_b = len(payload)
        payload.extend(b_bytes)
        header[b_name] = {"dtype": "F32", "shape": [rows, r_eff], "data_offsets": [start_b, len(payload)]}

        start_a = len(payload)
        payload.extend(a_bytes)
        header[a_name] = {"dtype": "F32", "shape": [r_eff, cols], "data_offsets": [start_a, len(payload)]}

        extracted.append({
            "tensor": name,
            "shape": [rows, cols],
            "rank": r_eff,
            "lora_B": b_name,
            "lora_A": a_name,
            "delta_frobenius": frob,
            "reconstruction_error": recon_err,
            "energy_retained": retained,
        })

    if not extracted:
        raise ValueError("no changed 2D floating-point tensors found between baseline and tuned")

    output.mkdir(parents=True, exist_ok=False)
    raw_header = json.dumps(header, separators=(",", ":")).encode()
    raw_header += b" " * (-len(raw_header) % 8)
    (output / "adapter.safetensors").write_bytes(
        struct.pack("<Q", len(raw_header)) + raw_header + bytes(payload)
    )
    config = {
        "schema": LORA_SCHEMA,
        "baseline_sha256": fp_b["sha256"],
        "tuned_sha256": fp_t["sha256"],
        "requested_rank": rank,
        "tensors": extracted,
    }
    write_json(output / "lora_config.json", config)
    return config


def apply_lora(
    source,
    lora_dir,
    output,
    *,
    alpha=1.0,
    hypothesis="Apply extracted low-rank LoRA delta (W <- W + alpha * B @ A).",
):
    """Apply a `nogd.lora.v1` adapter to `source` and emit a reversible `nogd.patch.v1`."""
    alpha = float(alpha)
    if not math.isfinite(alpha):
        raise ValueError("alpha must be finite")
    source = Path(source).resolve()
    lora_dir = Path(lora_dir).resolve()
    cfg = json.loads((lora_dir / "lora_config.json").read_text())
    if cfg.get("schema") != LORA_SCHEMA:
        raise ValueError("expected LoRA schema %s" % LORA_SCHEMA)

    inv_src = inventory(source)
    inv_lora = inventory(lora_dir)
    fp_src = fingerprint(source)
    operations = []

    with TemporaryDirectory(prefix=".nogd-apply-lora-") as work_str:
        work = Path(work_str)
        for idx, item in enumerate(cfg["tensors"]):
            tname = item["tensor"]
            if tname not in inv_src:
                raise KeyError("target checkpoint missing tensor: " + tname)
            meta = inv_src[tname]
            rows, cols = meta["shape"]
            if [rows, cols] != item["shape"]:
                raise ValueError("shape mismatch on %s: %s vs %s" % (tname, meta["shape"], item["shape"]))
            r_eff = int(item["rank"])
            b_vals = unpack(tensor_bytes(lora_dir, item["lora_B"], inv_lora), "F32")
            a_vals = unpack(tensor_bytes(lora_dir, item["lora_A"], inv_lora), "F32")
            cur_vals = unpack(tensor_bytes(source, tname, inv_src), meta["dtype"])

            updated = bytearray()
            for r in range(rows):
                b_off = r * r_eff
                c_off = r * cols
                for c in range(cols):
                    delta = sum(b_vals[b_off + k] * a_vals[k * cols + c] for k in range(r_eff))
                    updated.extend(pack(cur_vals[c_off + c] + alpha * delta, meta["dtype"]))
            blob = work / ("lora_%04d.bin" % idx)
            blob.write_bytes(updated)
            operations.append({
                "kind": "replace",
                "tensor": tname,
                "file": str(blob),
                "sha256": sha(blob),
            })

        return build_patch(
            source,
            output,
            {
                "source_sha256": fp_src["sha256"],
                "hypothesis": hypothesis,
                "operations": operations,
            },
        )


def transplant(
    recipient,
    donor,
    output,
    tensors,
    *,
    alpha=1.0,
    hypothesis="Transplant selected tensors from donor into recipient checkpoint.",
):
    """Splice `tensors` from `donor` into `recipient` (`(1-alpha)*W_rec + alpha*W_don`), reversibly."""
    alpha = float(alpha)
    if not math.isfinite(alpha) or not (0.0 < alpha <= 1.0):
        raise ValueError("alpha must be finite and in (0, 1]")
    if not tensors:
        raise ValueError("tensors must be non-empty")
    recipient = Path(recipient).resolve()
    donor = Path(donor).resolve()
    inv_r = inventory(recipient)
    inv_d = inventory(donor)
    fp_r = fingerprint(recipient)
    fp_d = fingerprint(donor)

    operations = []
    with TemporaryDirectory(prefix=".nogd-transplant-") as work_str:
        work = Path(work_str)
        for idx, name in enumerate(tensors):
            if name not in inv_r or name not in inv_d:
                raise KeyError("tensor missing from recipient or donor: " + name)
            mr, md = inv_r[name], inv_d[name]
            if mr["shape"] != md["shape"] or mr["dtype"] != md["dtype"]:
                raise ValueError("shape/dtype mismatch on tensor: " + name)
            raw_r = tensor_bytes(recipient, name, inv_r)
            raw_d = tensor_bytes(donor, name, inv_d)
            if alpha == 1.0:
                out_bytes = raw_d
            else:
                vr = unpack(raw_r, mr["dtype"])
                vd = unpack(raw_d, md["dtype"])
                out_bytes = bytearray()
                for a_val, b_val in zip(vr, vd):
                    out_bytes.extend(pack((1.0 - alpha) * a_val + alpha * b_val, mr["dtype"]))
            blob = work / ("transplant_%04d.bin" % idx)
            blob.write_bytes(out_bytes)
            operations.append({
                "kind": "replace",
                "tensor": name,
                "file": str(blob),
                "sha256": sha(blob),
            })

        manifest = build_patch(
            recipient,
            output,
            {
                "source_sha256": fp_r["sha256"],
                "hypothesis": hypothesis,
                "operations": operations,
            },
        )
    report = {
        "schema": "nogd.transplant.v1",
        "recipient_sha256": fp_r["sha256"],
        "donor_sha256": fp_d["sha256"],
        "alpha": alpha,
        "tensors": list(tensors),
        "patch_sha256": manifest["patch_sha256"],
    }
    write_json(Path(output) / "transplant-report.json", report)
    return {"manifest": manifest, "report": report}


def ties_merge(
    base,
    donors,
    output,
    *,
    density=0.5,
    scale=1.0,
    tensors=None,
    hypothesis="TIES-Merging (Trim, Elect Sign, Disjoint Merge) across donor checkpoints.",
):
    """Merge multiple donor checkpoints relative to `base` via TIES and emit a reversible patch."""
    if not donors or len(donors) < 2:
        raise ValueError("ties_merge requires at least 2 donor checkpoints")
    density = float(density)
    scale = float(scale)
    if not (0.0 < density <= 1.0) or not math.isfinite(scale):
        raise ValueError("density must be in (0, 1] and scale must be finite")

    base = Path(base).resolve()
    donor_paths = [Path(d).resolve() for d in donors]
    inv_base = inventory(base)
    inv_donors = [inventory(d) for d in donor_paths]
    fp_base = fingerprint(base)
    fp_donors = [fingerprint(d)["sha256"] for d in donor_paths]

    if tensors is None:
        common = set(inv_base)
        for inv_d in inv_donors:
            common &= set(inv_d)
        target_tensors = sorted(
            t for t in common if inv_base[t]["dtype"] in ("BF16", "F16", "F32", "F64")
        )
    else:
        target_tensors = list(tensors)
    if not target_tensors:
        raise ValueError("no common floating-point tensors to merge")

    operations = []
    merged_stats = []
    with TemporaryDirectory(prefix=".nogd-ties-") as work_str:
        work = Path(work_str)
        for idx, name in enumerate(target_tensors):
            mb = inv_base[name]
            for inv_d in inv_donors:
                if name not in inv_d or inv_d[name]["shape"] != mb["shape"] or inv_d[name]["dtype"] != mb["dtype"]:
                    raise ValueError("donor tensor mismatch on " + name)
            base_vals = unpack(tensor_bytes(base, name, inv_base), mb["dtype"])
            n = len(base_vals)
            keep_k = max(1, int(round(n * density)))

            # Step 1: Trim each donor's task vector to top `density` by magnitude
            trimmed = []
            for d_path, inv_d in zip(donor_paths, inv_donors):
                d_vals = unpack(tensor_bytes(d_path, name, inv_d), mb["dtype"])
                delta = [dv - bv for dv, bv in zip(d_vals, base_vals)]
                if density < 1.0:
                    order = sorted(range(n), key=lambda i: -abs(delta[i]))
                    keep_set = set(order[:keep_k])
                    delta = [delta[i] if i in keep_set else 0.0 for i in range(n)]
                trimmed.append(delta)

            # Step 2 & 3: Elect Sign by total magnitude + Disjoint Merge
            merged_delta = [0.0] * n
            nonzero_merged = 0
            for i in range(n):
                pos_sum = sum(tv[i] for tv in trimmed if tv[i] > 0.0)
                neg_sum = sum(-tv[i] for tv in trimmed if tv[i] < 0.0)
                if pos_sum == 0.0 and neg_sum == 0.0:
                    continue
                if pos_sum >= neg_sum:
                    agree = [tv[i] for tv in trimmed if tv[i] > 0.0]
                else:
                    agree = [tv[i] for tv in trimmed if tv[i] < 0.0]
                if agree:
                    merged_delta[i] = scale * (sum(agree) / len(agree))
                    if merged_delta[i] != 0.0:
                        nonzero_merged += 1

            updated = bytearray()
            for bv, md in zip(base_vals, merged_delta):
                updated.extend(pack(bv + md, mb["dtype"]))
            blob = work / ("ties_%04d.bin" % idx)
            blob.write_bytes(updated)
            operations.append({
                "kind": "replace",
                "tensor": name,
                "file": str(blob),
                "sha256": sha(blob),
            })
            merged_stats.append({
                "tensor": name,
                "elements": n,
                "nonzero_merged": nonzero_merged,
                "frobenius_delta": math.sqrt(sum(d * d for d in merged_delta)),
            })

        manifest = build_patch(
            base,
            output,
            {
                "source_sha256": fp_base["sha256"],
                "hypothesis": hypothesis,
                "operations": operations,
            },
        )

    report = {
        "schema": "nogd.ties-merge.v1",
        "base_sha256": fp_base["sha256"],
        "donor_sha256s": fp_donors,
        "density": density,
        "scale": scale,
        "patch_sha256": manifest["patch_sha256"],
        "tensors": merged_stats,
    }
    write_json(Path(output) / "ties-report.json", report)
    return {"manifest": manifest, "report": report}


def slerp_merge(
    model_a,
    model_b,
    output,
    *,
    t=0.5,
    tensors=None,
    dot_threshold=0.9995,
    hypothesis="SLERP spherical linear interpolation between two checkpoints.",
):
    """Spherical linear interpolation (SLERP) between `model_a` and `model_b`, exported reversibly."""
    t = float(t)
    if not math.isfinite(t) or not (0.0 <= t <= 1.0):
        raise ValueError("t must be finite and in [0, 1]")
    model_a = Path(model_a).resolve()
    model_b = Path(model_b).resolve()
    inv_a = inventory(model_a)
    inv_b = inventory(model_b)
    fp_a = fingerprint(model_a)
    fp_b = fingerprint(model_b)

    target_tensors = (
        sorted(k for k in set(inv_a) & set(inv_b) if inv_a[k]["dtype"] in ("BF16", "F16", "F32", "F64"))
        if tensors is None
        else list(tensors)
    )
    if not target_tensors:
        raise ValueError("no common floating-point tensors for SLERP")

    operations = []
    stats = []
    with TemporaryDirectory(prefix=".nogd-slerp-") as work_str:
        work = Path(work_str)
        for idx, name in enumerate(target_tensors):
            ma, mb = inv_a[name], inv_b[name]
            if ma["shape"] != mb["shape"] or ma["dtype"] != mb["dtype"]:
                raise ValueError("shape/dtype mismatch on " + name)
            va = unpack(tensor_bytes(model_a, name, inv_a), ma["dtype"])
            vb = unpack(tensor_bytes(model_b, name, inv_b), mb["dtype"])
            na = math.sqrt(sum(x * x for x in va))
            nb = math.sqrt(sum(x * x for x in vb))
            used_lerp = False
            if na <= 1e-12 or nb <= 1e-12:
                merged = [(1.0 - t) * a + t * b for a, b in zip(va, vb)]
                used_lerp = True
                cos_val = 1.0
            else:
                cos_val = max(-1.0, min(1.0, sum(a * b for a, b in zip(va, vb)) / (na * nb)))
                if abs(cos_val) > dot_threshold:
                    merged = [(1.0 - t) * a + t * b for a, b in zip(va, vb)]
                    used_lerp = True
                else:
                    omega = math.acos(cos_val)
                    sin_o = math.sin(omega)
                    w0 = math.sin((1.0 - t) * omega) / sin_o
                    w1 = math.sin(t * omega) / sin_o
                    merged = [w0 * a + w1 * b for a, b in zip(va, vb)]
            updated = bytearray()
            for x in merged:
                updated.extend(pack(x, ma["dtype"]))
            blob = work / ("slerp_%04d.bin" % idx)
            blob.write_bytes(updated)
            operations.append({"kind": "replace", "tensor": name, "file": str(blob), "sha256": sha(blob)})
            stats.append({"tensor": name, "cosine": cos_val, "fallback_lerp": used_lerp})

        manifest = build_patch(
            model_a,
            output,
            {"source_sha256": fp_a["sha256"], "hypothesis": hypothesis, "operations": operations},
        )
    report = {
        "schema": "nogd.slerp.v1",
        "model_a_sha256": fp_a["sha256"],
        "model_b_sha256": fp_b["sha256"],
        "t": t,
        "patch_sha256": manifest["patch_sha256"],
        "tensors": stats,
    }
    write_json(Path(output) / "slerp-report.json", report)
    return {"manifest": manifest, "report": report}


def _ties_combine(task_vectors, scale):
    n = len(task_vectors[0])
    merged = [0.0] * n
    for i in range(n):
        pos_sum = sum(tv[i] for tv in task_vectors if tv[i] > 0.0)
        neg_sum = sum(-tv[i] for tv in task_vectors if tv[i] < 0.0)
        if pos_sum == 0.0 and neg_sum == 0.0:
            continue
        agree = [tv[i] for tv in task_vectors if (tv[i] > 0.0 if pos_sum >= neg_sum else tv[i] < 0.0)]
        if agree:
            merged[i] = scale * (sum(agree) / len(agree))
    return merged


def dare_merge(
    base,
    donors,
    output,
    *,
    drop_rate=0.5,
    scale=1.0,
    seed=0,
    ties=False,
    tensors=None,
    hypothesis="DARE (Drop And REscale) task-vector merging.",
):
    """DARE (Drop And REscale) merging across one or more donor checkpoints, reversibly."""
    if not donors:
        raise ValueError("dare_merge requires at least 1 donor checkpoint")
    drop_rate = float(drop_rate)
    scale = float(scale)
    if not (0.0 <= drop_rate < 1.0) or not math.isfinite(scale):
        raise ValueError("drop_rate must be in [0, 1) and scale must be finite")
    keep_prob = 1.0 - drop_rate
    rescale = 1.0 / keep_prob

    base = Path(base).resolve()
    donor_paths = [Path(d).resolve() for d in donors]
    inv_base = inventory(base)
    inv_donors = [inventory(d) for d in donor_paths]
    fp_base = fingerprint(base)

    if tensors is None:
        common = set(inv_base)
        for inv_d in inv_donors:
            common &= set(inv_d)
        target_tensors = sorted(t for t in common if inv_base[t]["dtype"] in ("BF16", "F16", "F32", "F64"))
    else:
        target_tensors = list(tensors)
    if not target_tensors:
        raise ValueError("no common floating-point tensors for DARE merge")

    operations = []
    with TemporaryDirectory(prefix=".nogd-dare-") as work_str:
        work = Path(work_str)
        for idx, name in enumerate(target_tensors):
            mb = inv_base[name]
            if mb["dtype"] not in ("BF16", "F16", "F32", "F64"):
                raise ValueError("DARE merge requires floating-point tensors: " + name)
            base_vals = unpack(tensor_bytes(base, name, inv_base), mb["dtype"])
            n = len(base_vals)
            vectors = []
            for d_idx, (d_path, inv_d) in enumerate(zip(donor_paths, inv_donors)):
                md = inv_d[name]
                if md["shape"] != mb["shape"] or md["dtype"] not in ("BF16", "F16", "F32", "F64"):
                    raise ValueError("donor tensor %s shape/dtype mismatch against base" % name)
                d_vals = unpack(tensor_bytes(d_path, name, inv_d), md["dtype"])
                rng = random.Random(int(seed) * 1000003 + idx * 10007 + d_idx)
                tv = [
                    ((dv - bv) * rescale if rng.random() < keep_prob else 0.0)
                    for dv, bv in zip(d_vals, base_vals)
                ]
                vectors.append(tv)
            if ties:
                merged = _ties_combine(vectors, scale)
            else:
                k = len(vectors)
                merged = [scale * (sum(tv[i] for tv in vectors) / k) for i in range(n)]
            updated = bytearray()
            for bv, md in zip(base_vals, merged):
                updated.extend(pack(bv + md, mb["dtype"]))
            blob = work / ("dare_%04d.bin" % idx)
            blob.write_bytes(updated)
            operations.append({"kind": "replace", "tensor": name, "file": str(blob), "sha256": sha(blob)})
        manifest = build_patch(
            base,
            output,
            {"source_sha256": fp_base["sha256"], "hypothesis": hypothesis, "operations": operations},
        )
    report = {
        "schema": "nogd.dare.v1",
        "base_sha256": fp_base["sha256"],
        "drop_rate": drop_rate,
        "scale": scale,
        "seed": seed,
        "ties": bool(ties),
        "patch_sha256": manifest["patch_sha256"],
        "tensors": target_tensors,
    }
    write_json(Path(output) / "dare-report.json", report)
    return {"manifest": manifest, "report": report}


def della_merge(
    base,
    donors,
    output,
    *,
    density=0.5,
    epsilon=0.2,
    scale=1.0,
    seed=0,
    tensors=None,
    hypothesis="DELLA magnitude-weighted drop-and-rescale merging.",
):
    """DELLA (Magprune + TIES sign-consensus) merging across donor checkpoints, reversibly."""
    if not donors:
        raise ValueError("della_merge requires at least 1 donor checkpoint")
    density = float(density)
    epsilon = float(epsilon)
    scale = float(scale)
    if not (0.0 < density <= 1.0) or epsilon < 0.0 or not math.isfinite(scale):
        raise ValueError("density must be in (0, 1], epsilon >= 0, scale finite")

    base = Path(base).resolve()
    donor_paths = [Path(d).resolve() for d in donors]
    inv_base = inventory(base)
    inv_donors = [inventory(d) for d in donor_paths]
    fp_base = fingerprint(base)

    if tensors is None:
        common = set(inv_base)
        for inv_d in inv_donors:
            common &= set(inv_d)
        target_tensors = sorted(t for t in common if inv_base[t]["dtype"] in ("BF16", "F16", "F32", "F64"))
    else:
        target_tensors = list(tensors)
    if not target_tensors:
        raise ValueError("no common floating-point tensors for DELLA merge")

    operations = []
    with TemporaryDirectory(prefix=".nogd-della-") as work_str:
        work = Path(work_str)
        for idx, name in enumerate(target_tensors):
            mb = inv_base[name]
            if mb["dtype"] not in ("BF16", "F16", "F32", "F64"):
                raise ValueError("DELLA merge requires floating-point tensors: " + name)
            base_vals = unpack(tensor_bytes(base, name, inv_base), mb["dtype"])
            n = len(base_vals)
            vectors = []
            for d_idx, (d_path, inv_d) in enumerate(zip(donor_paths, inv_donors)):
                md = inv_d[name]
                if md["shape"] != mb["shape"] or md["dtype"] not in ("BF16", "F16", "F32", "F64"):
                    raise ValueError("donor tensor %s shape/dtype mismatch against base" % name)
                d_vals = unpack(tensor_bytes(d_path, name, inv_d), md["dtype"])
                delta = [dv - bv for dv, bv in zip(d_vals, base_vals)]
                # Rank by ascending |delta|: larger magnitude -> higher keep probability
                order = sorted(range(n), key=lambda i: abs(delta[i]))
                ranks = [0] * n
                for r_pos, orig_i in enumerate(order):
                    ranks[orig_i] = r_pos
                rng = random.Random(int(seed) * 1000003 + idx * 10007 + d_idx)
                denom = max(1, n - 1)
                tv = [0.0] * n
                for i in range(n):
                    frac = ranks[i] / denom  # 0 (smallest) .. 1 (largest)
                    keep_p = max(0.01, min(1.0, (density - epsilon) + 2.0 * epsilon * frac))
                    if rng.random() < keep_p:
                        tv[i] = delta[i] / keep_p
                vectors.append(tv)
            merged = _ties_combine(vectors, scale)
            updated = bytearray()
            for bv, md in zip(base_vals, merged):
                updated.extend(pack(bv + md, mb["dtype"]))
            blob = work / ("della_%04d.bin" % idx)
            blob.write_bytes(updated)
            operations.append({"kind": "replace", "tensor": name, "file": str(blob), "sha256": sha(blob)})
        manifest = build_patch(
            base,
            output,
            {"source_sha256": fp_base["sha256"], "hypothesis": hypothesis, "operations": operations},
        )
    report = {
        "schema": "nogd.della.v1",
        "base_sha256": fp_base["sha256"],
        "density": density,
        "epsilon": epsilon,
        "scale": scale,
        "seed": seed,
        "patch_sha256": manifest["patch_sha256"],
        "tensors": target_tensors,
    }
    write_json(Path(output) / "della-report.json", report)
    return {"manifest": manifest, "report": report}


def _hungarian_max(score_mat):
    """Exact O(n^3) Hungarian algorithm maximizing sum_i score_mat[i][perm[i]]."""
    n = len(score_mat)
    max_val = max(max(row) for row in score_mat)
    cost = [[max_val - score_mat[i][j] for j in range(n)] for i in range(n)]
    u = [0.0] * (n + 1)
    v = [0.0] * (n + 1)
    p = [0] * (n + 1)
    way = [0] * (n + 1)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [float("inf")] * (n + 1)
        used = [False] * (n + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = float("inf")
            j1 = 0
            for j in range(1, n + 1):
                if not used[j]:
                    cur = cost[i0 - 1][j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    perm = [0] * n
    for j in range(1, n + 1):
        if p[j] > 0:
            perm[p[j] - 1] = j - 1
    return perm


def align_permutations(
    reference,
    donor,
    output,
    pairs,
    *,
    hypothesis="Git Re-Basin exact neuron permutation alignment into reference basin.",
):
    """Align `donor` hidden neurons to `reference` via exact Hungarian assignment, reversibly.

    `pairs`: list of `{"out_tensor": W_out, "in_tensor": W_in, "bias_tensor": optional_bias}`
    where row `i` of `W_out` (and optional `bias[i]`) feeds column `i` of `W_in`.
    """
    if not pairs:
        raise ValueError("pairs must be non-empty")
    reference = Path(reference).resolve()
    donor = Path(donor).resolve()
    inv_r = inventory(reference)
    inv_d = inventory(donor)
    fp_d = fingerprint(donor)

    # Working copy of donor tensor values (supports chained layers)
    cur_vals = {}
    meta_map = {}

    def _get(name, inv, root):
        if name not in inv:
            raise KeyError("missing tensor: " + name)
        m = inv[name]
        return unpack(tensor_bytes(root, name, inv), m["dtype"]), m

    def _get_donor(name):
        if name not in cur_vals:
            vals, m = _get(name, inv_d, donor)
            cur_vals[name] = vals
            meta_map[name] = m
        return cur_vals[name], meta_map[name]

    pair_reports = []
    for spec in pairs:
        out_name = spec["out_tensor"]
        in_name = spec["in_tensor"]
        bias_name = spec.get("bias_tensor")

        r_out, mr_out = _get(out_name, inv_r, reference)
        r_in, mr_in = _get(in_name, inv_r, reference)
        d_out, md_out = _get_donor(out_name)
        d_in, md_in = _get_donor(in_name)

        if mr_out["shape"] != md_out["shape"] or mr_in["shape"] != md_in["shape"]:
            raise ValueError("shape mismatch between reference and donor on %s / %s" % (out_name, in_name))
        h_dim, prev_dim = mr_out["shape"]
        next_dim, h_dim2 = mr_in["shape"]
        if h_dim != h_dim2:
            raise ValueError("hidden dimension mismatch: %s rows (%d) != %s cols (%d)" % (out_name, h_dim, in_name, h_dim2))

        score = [[0.0] * h_dim for _ in range(h_dim)]
        for i in range(h_dim):
            for j in range(h_dim):
                s_out = sum(r_out[i * prev_dim + k] * d_out[j * prev_dim + k] for k in range(prev_dim))
                s_in = sum(r_in[k * h_dim + i] * d_in[k * h_dim + j] for k in range(next_dim))
                score[i][j] = s_out + s_in

        sim_before = sum(score[i][i] for i in range(h_dim))
        perm = _hungarian_max(score)
        sim_after = sum(score[i][perm[i]] for i in range(h_dim))

        # Apply permutation: new row i = old row perm[i]; new col i of in_tensor = old col perm[i]
        new_out = [0.0] * len(d_out)
        for i in range(h_dim):
            src_i = perm[i]
            new_out[i * prev_dim : (i + 1) * prev_dim] = d_out[src_i * prev_dim : (src_i + 1) * prev_dim]
        cur_vals[out_name] = new_out

        new_in = [0.0] * len(d_in)
        for r in range(next_dim):
            base_r = r * h_dim
            for i in range(h_dim):
                new_in[base_r + i] = d_in[base_r + perm[i]]
        cur_vals[in_name] = new_in

        if bias_name is not None:
            d_bias, _ = _get_donor(bias_name)
            cur_vals[bias_name] = [d_bias[perm[i]] for i in range(h_dim)]

        pair_reports.append({
            "out_tensor": out_name,
            "in_tensor": in_name,
            "hidden_dim": h_dim,
            "permutation": perm,
            "similarity_before": sim_before,
            "similarity_after": sim_after,
        })

    operations = []
    with TemporaryDirectory(prefix=".nogd-rebasin-") as work_str:
        work = Path(work_str)
        for idx, tname in enumerate(sorted(cur_vals)):
            dtype = meta_map[tname]["dtype"]
            raw = bytearray()
            for x in cur_vals[tname]:
                raw.extend(pack(x, dtype))
            blob = work / ("rebasin_%04d.bin" % idx)
            blob.write_bytes(raw)
            operations.append({"kind": "replace", "tensor": tname, "file": str(blob), "sha256": sha(blob)})
        manifest = build_patch(
            donor,
            output,
            {"source_sha256": fp_d["sha256"], "hypothesis": hypothesis, "operations": operations},
        )
    report = {
        "schema": "nogd.rebasin.v1",
        "reference_sha256": fingerprint(reference)["sha256"],
        "donor_sha256": fp_d["sha256"],
        "patch_sha256": manifest["patch_sha256"],
        "pairs": pair_reports,
    }
    write_json(Path(output) / "rebasin-report.json", report)
    return {"manifest": manifest, "report": report}


def contrastive_steer(
    base,
    pos_model,
    neg_model,
    output,
    *,
    alpha=1.0,
    tensors=None,
    activations_by_tensor=None,
    nullspace_threshold=1e-4,
    nullspace_side="right",
    hypothesis="Contrastive weight steering: W <- W_base + alpha * (W_pos - W_neg).",
):
    """Permanently fold contrastive weight vector `alpha * (W_pos - W_neg)` into `base`, reversibly."""
    alpha = float(alpha)
    if not math.isfinite(alpha):
        raise ValueError("alpha must be finite")
    base = Path(base).resolve()
    pos_model = Path(pos_model).resolve()
    neg_model = Path(neg_model).resolve()
    inv_b, inv_p, inv_n = inventory(base), inventory(pos_model), inventory(neg_model)
    fp_b = fingerprint(base)

    common = set(inv_b) & set(inv_p) & set(inv_n)
    target_tensors = (
        sorted(t for t in common if inv_b[t]["dtype"] in ("BF16", "F16", "F32", "F64"))
        if tensors is None
        else list(tensors)
    )
    if not target_tensors:
        raise ValueError("no common floating-point tensors for contrastive steering")
    activations_by_tensor = activations_by_tensor or {}

    operations = []
    stats = []
    with TemporaryDirectory(prefix=".nogd-steer-") as work_str:
        work = Path(work_str)
        for idx, name in enumerate(target_tensors):
            mb, mp, mn = inv_b[name], inv_p[name], inv_n[name]
            if mb["shape"] != mp["shape"] or mb["shape"] != mn["shape"]:
                raise ValueError("shape mismatch across base/pos/neg for tensor: " + name)
            if any(m["dtype"] not in ("BF16", "F16", "F32", "F64") for m in (mb, mp, mn)):
                raise ValueError("contrastive steering requires floating-point tensors: " + name)
            vb = unpack(tensor_bytes(base, name, inv_b), mb["dtype"])
            vp = unpack(tensor_bytes(pos_model, name, inv_p), mp["dtype"])
            vn = unpack(tensor_bytes(neg_model, name, inv_n), mn["dtype"])
            delta = [alpha * (p - n) for p, n in zip(vp, vn)]
            drift_after = None
            if name in activations_by_tensor and len(mb["shape"]) == 2:
                rows, cols = mb["shape"]
                acts = activations_by_tensor[name]
                ns = ns_mod.compute_nullspace_projector(acts, threshold=nullspace_threshold)
                d_mat = [delta[r * cols : (r + 1) * cols] for r in range(rows)]
                p_mat = ns_mod.project_delta(d_mat, ns, side=nullspace_side)
                drift_after = ns_mod.preservation_drift(p_mat, acts, side=nullspace_side)
                delta = [p_mat[r][c] for r in range(rows) for c in range(cols)]
            updated = bytearray()
            for bv, dv in zip(vb, delta):
                updated.extend(pack(bv + dv, mb["dtype"]))
            blob = work / ("steer_%04d.bin" % idx)
            blob.write_bytes(updated)
            operations.append({"kind": "replace", "tensor": name, "file": str(blob), "sha256": sha(blob)})
            stats.append({
                "tensor": name,
                "frobenius_delta": math.sqrt(sum(d * d for d in delta)),
                "nullspace_guarded": name in activations_by_tensor,
                "preservation_drift": drift_after,
            })
        manifest = build_patch(
            base,
            output,
            {"source_sha256": fp_b["sha256"], "hypothesis": hypothesis, "operations": operations},
        )
    report = {
        "schema": "nogd.contrastive-steer.v1",
        "base_sha256": fp_b["sha256"],
        "pos_sha256": fingerprint(pos_model)["sha256"],
        "neg_sha256": fingerprint(neg_model)["sha256"],
        "alpha": alpha,
        "patch_sha256": manifest["patch_sha256"],
        "tensors": stats,
    }
    write_json(Path(output) / "steer-report.json", report)
    return {"manifest": manifest, "report": report}


def _polar_orthogonalize(mat):
    """Closest orthogonal matrix to `mat` (m x k, m >= k): P @ Q^T where mat = P S Q^T."""
    u, _, vt = full_svd(mat)
    return ns_mod._matmul(u, vt)


def tsv_merge(
    base,
    donors,
    output,
    *,
    rank=None,
    scale=1.0,
    tensors=None,
    hypothesis="TSV-Merge: Task Singular Vector orthogonalized multi-task merging.",
):
    """Task Singular Vector (TSV) orthogonalized merging across donor checkpoints, reversibly.

    Decomposes each donor's task vector DeltaW_k = U_k S_k V_k^T (keeping top r_k = floor(rank/K)),
    stacks [U_1..U_K] and [V_1..V_K], orthogonalizes both via polar decomposition (whitening away
    inter-task interference), and reconstructs the merged update into `nogd.patch.v1`.
    """
    from .spectral import reconstruct_svd

    if not donors or len(donors) < 2:
        raise ValueError("tsv_merge requires at least 2 donor checkpoints")
    scale = float(scale)
    if not math.isfinite(scale):
        raise ValueError("scale must be finite")
    base = Path(base).resolve()
    donor_paths = [Path(d).resolve() for d in donors]
    inv_base = inventory(base)
    inv_donors = [inventory(d) for d in donor_paths]
    fp_base = fingerprint(base)
    k_donors = len(donor_paths)

    common = set(inv_base)
    for inv_d in inv_donors:
        common &= set(inv_d)
    target_tensors = (
        sorted(t for t in common if len(inv_base[t]["shape"]) == 2 and inv_base[t]["dtype"] in ("BF16", "F16", "F32", "F64"))
        if tensors is None
        else list(tensors)
    )
    if not target_tensors:
        raise ValueError("no common 2D floating-point tensors for TSV-Merge")

    operations = []
    stats = []
    with TemporaryDirectory(prefix=".nogd-tsv-") as work_str:
        work = Path(work_str)
        for idx, name in enumerate(target_tensors):
            mb = inv_base[name]
            rows, cols = mb["shape"]
            max_r = min(rows, cols)
            r_per = max(1, (max_r if rank is None else min(int(rank), max_r)) // k_donors)
            base_vals = unpack(tensor_bytes(base, name, inv_base), mb["dtype"])

            u_cols = []  # each entry is a column vector of length `rows`
            v_cols = []  # each entry is a column vector of length `cols`
            s_all = []
            for dp, inv_d in zip(donor_paths, inv_donors):
                md = inv_d[name]
                if md["shape"] != mb["shape"] or md["dtype"] not in ("BF16", "F16", "F32", "F64"):
                    raise ValueError("donor tensor %s shape/dtype mismatch against base" % name)
                d_vals = unpack(tensor_bytes(dp, name, inv_d), md["dtype"])
                delta = [[d_vals[r * cols + c] - base_vals[r * cols + c] for c in range(cols)] for r in range(rows)]
                u, s, vt = full_svd(delta)
                take = min(r_per, len(s))
                for j in range(take):
                    u_cols.append([u[r][j] for r in range(rows)])
                    v_cols.append(list(vt[j]))
                    s_all.append(s[j])

            total_r = len(s_all)
            u_stack = [[u_cols[j][r] for j in range(total_r)] for r in range(rows)]
            v_stack = [[v_cols[j][c] for j in range(total_r)] for c in range(cols)]
            u_orth = _polar_orthogonalize(u_stack)
            v_orth = _polar_orthogonalize(v_stack)
            vt_orth = [[v_orth[c][j] for c in range(cols)] for j in range(total_r)]

            merged_mat = reconstruct_svd(u_orth, [scale * sv for sv in s_all], vt_orth)
            updated = bytearray()
            frob_sq = 0.0
            for r in range(rows):
                base_r = r * cols
                for c in range(cols):
                    dm = merged_mat[r][c]
                    frob_sq += dm * dm
                    updated.extend(pack(base_vals[base_r + c] + dm, mb["dtype"]))
            blob = work / ("tsv_%04d.bin" % idx)
            blob.write_bytes(updated)
            operations.append({"kind": "replace", "tensor": name, "file": str(blob), "sha256": sha(blob)})
            stats.append({"tensor": name, "rank_per_donor": r_per, "merged_rank": total_r, "frobenius_delta": math.sqrt(frob_sq)})

        manifest = build_patch(
            base,
            output,
            {"source_sha256": fp_base["sha256"], "hypothesis": hypothesis, "operations": operations},
        )
    report = {
        "schema": "nogd.tsv-merge.v1",
        "base_sha256": fp_base["sha256"],
        "donors": [str(d) for d in donor_paths],
        "scale": scale,
        "patch_sha256": manifest["patch_sha256"],
        "tensors": stats,
    }
    write_json(Path(output) / "tsv-report.json", report)
    return {"manifest": manifest, "report": report}
