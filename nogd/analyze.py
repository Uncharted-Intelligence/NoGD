"""Weight-only inspection and diagnostics (WeightBench READ track; zero forward passes).

Supports column/row norm outlier detection, singular-value spectra & effective rank,
weight-space unembedding ("logit lens on raw weights"), and structured checkpoint diffs.
Uses NumPy when available and falls back to pure stdlib for zero-dependency execution.
"""
import json
import math
from pathlib import Path
import statistics

from .checkpoint import fingerprint, inventory, tensor_bytes, unpack
from .nullspace import _jacobi_eigh

try:
    import numpy as _np
except ImportError:  # pragma: no cover - optional dependency
    _np = None


def _load_matrix(model, tensor):
    model = Path(model).resolve()
    inv = inventory(model)
    if tensor not in inv:
        raise KeyError("unknown tensor: " + tensor)
    meta = inv[tensor]
    if meta["dtype"] not in ("BF16", "F16", "F32", "F64"):
        raise ValueError("weight analysis requires a floating-point tensor (BF16/F16/F32/F64)")
    if len(meta["shape"]) != 2:
        raise ValueError("expected a 2D tensor, got shape " + str(meta["shape"]))
    vals = unpack(tensor_bytes(model, tensor, inv), meta["dtype"])
    return vals, meta["shape"], meta["dtype"]


def norms(model, tensor, *, axis="cols", top_k=16, dead_tol=1e-7):
    """Compute column or row L2 norm statistics and outlier indices without forward passes."""
    if axis not in ("cols", "rows"):
        raise ValueError("axis must be 'cols' or 'rows'")
    if top_k < 1:
        raise ValueError("top_k must be >= 1")
    vals, (rows, cols), dtype = _load_matrix(model, tensor)
    if _np is not None:
        arr = _np.asarray(vals, dtype=_np.float64).reshape(rows, cols)
        vec_norms = _np.linalg.norm(arr, axis=0 if axis == "cols" else 1).tolist()
    else:
        if axis == "cols":
            vec_norms = [
                math.sqrt(sum(vals[r * cols + c] ** 2 for r in range(rows)))
                for c in range(cols)
            ]
        else:
            vec_norms = [
                math.sqrt(sum(vals[r * cols + c] ** 2 for c in range(cols)))
                for r in range(rows)
            ]
    indexed = list(enumerate(vec_norms))
    ranked_desc = sorted(indexed, key=lambda kv: (-kv[1], kv[0]))
    ranked_asc = sorted(indexed, key=lambda kv: (kv[1], kv[0]))
    mean_val = sum(vec_norms) / len(vec_norms)
    std_val = math.sqrt(sum((x - mean_val) ** 2 for x in vec_norms) / len(vec_norms))
    dead_count = sum(1 for x in vec_norms if x <= dead_tol)
    return {
        "tensor": tensor,
        "shape": [rows, cols],
        "dtype": dtype,
        "axis": axis,
        "count": len(vec_norms),
        "min": min(vec_norms),
        "median": statistics.median(vec_norms),
        "mean": mean_val,
        "max": max(vec_norms),
        "std": std_val,
        "dead_count": dead_count,
        "top_k": [{"index": idx, "l2_norm": val} for idx, val in ranked_desc[:top_k]],
        "bottom_k": [{"index": idx, "l2_norm": val} for idx, val in ranked_asc[:top_k]],
    }


def svd(model, tensor, *, top_k=8, randomized=False):
    """Compute singular value spectrum and Shannon effective rank of a 2D weight matrix."""
    if top_k < 1:
        raise ValueError("top_k must be >= 1")
    vals, (rows, cols), dtype = _load_matrix(model, tensor)
    if randomized:
        from .spectral import randomized_svd
        mat = [vals[r * cols : (r + 1) * cols] for r in range(rows)]
        _, svals, _ = randomized_svd(mat, rank=min(top_k, rows, cols))
        total_energy = sum(v * v for v in vals)
    elif _np is not None:
        arr = _np.asarray(vals, dtype=_np.float64).reshape(rows, cols)
        svals = sorted(_np.linalg.svd(arr, compute_uv=False).tolist(), reverse=True)
        total_energy = sum(s * s for s in svals)
    else:
        # Form smaller Gram matrix (W W^T if rows <= cols, else W^T W)
        if rows <= cols:
            gram = [
                [
                    sum(vals[i * cols + k] * vals[j * cols + k] for k in range(cols))
                    for j in range(rows)
                ]
                for i in range(rows)
            ]
        else:
            gram = [
                [
                    sum(vals[k * cols + i] * vals[k * cols + j] for k in range(rows))
                    for j in range(cols)
                ]
                for i in range(cols)
            ]
        evals, _ = _jacobi_eigh(gram)
        svals = sorted((math.sqrt(max(0.0, e)) for e in evals), reverse=True)
        total_energy = sum(s * s for s in svals)

    frob = math.sqrt(total_energy)
    if total_energy > 0.0:
        probs = [(s * s) / total_energy for s in svals if s > 0.0]
        entropy = -sum(p * math.log(p) for p in probs if p > 0.0)
        eff_rank = math.exp(entropy)
    else:
        eff_rank = 0.0

    cum = 0.0
    top = []
    for rank, s in enumerate(svals[:top_k], 1):
        ef = (s * s) / total_energy if total_energy > 0.0 else 0.0
        cum += ef
        top.append({
            "rank": rank,
            "value": s,
            "energy_fraction": ef,
            "cumulative_energy": cum,
        })
    return {
        "tensor": tensor,
        "shape": [rows, cols],
        "dtype": dtype,
        "frobenius_norm": frob,
        "effective_rank": eff_rank,
        "total_singular_values": len(svals),
        "top_k": top,
    }


def _load_vocab(model):
    tok_path = Path(model) / "tokenizer.json"
    if not tok_path.is_file():
        return {}
    try:
        data = json.loads(tok_path.read_text())
        vocab = data.get("model", {}).get("vocab", {})
        inv = {int(idx): tok for tok, idx in vocab.items()}
        for item in data.get("added_tokens", []):
            if "id" in item and "content" in item:
                inv[int(item["id"])] = item["content"]
        return inv
    except Exception:
        return {}


def unembed(model, tensor, *, index, axis="col", lm_head="lm_head.weight", top_k=10):
    """Project a raw weight column or row through `lm_head` to inspect promoted/suppressed tokens."""
    if axis not in ("col", "row"):
        raise ValueError("axis must be 'col' or 'row'")
    if top_k < 1:
        raise ValueError("top_k must be >= 1")
    model = Path(model).resolve()
    inv = inventory(model)
    vals, (rows, cols), dtype = _load_matrix(model, tensor)
    if axis == "col":
        if not 0 <= index < cols:
            raise ValueError("column index out of range")
        vec = [vals[r * cols + index] for r in range(rows)]
    else:
        if not 0 <= index < rows:
            raise ValueError("row index out of range")
        vec = vals[index * cols : (index + 1) * cols]

    head_name = lm_head
    if head_name not in inv and head_name == "lm_head.weight" and "model.embed_tokens.weight" in inv:
        head_name = "model.embed_tokens.weight"
    h_vals, (vocab_size, hidden), _ = _load_matrix(model, head_name)
    if hidden != len(vec):
        raise ValueError("vector length (%d) does not match %s hidden dim (%d)" % (len(vec), head_name, hidden))

    if _np is not None:
        h_arr = _np.asarray(h_vals, dtype=_np.float64).reshape(vocab_size, hidden)
        v_arr = _np.asarray(vec, dtype=_np.float64)
        logits = (h_arr @ v_arr).tolist()
    else:
        logits = [
            sum(h_vals[v * hidden + d] * vec[d] for d in range(hidden))
            for v in range(vocab_size)
        ]

    vocab = _load_vocab(model)
    indexed = list(enumerate(logits))
    promoted = sorted(indexed, key=lambda kv: (-kv[1], kv[0]))[:top_k]
    suppressed = sorted(indexed, key=lambda kv: (kv[1], kv[0]))[:top_k]

    def _fmt(pairs):
        out = []
        for tid, score in pairs:
            entry = {"token_id": tid, "logit": score}
            if tid in vocab:
                entry["token"] = vocab[tid]
            out.append(entry)
        return out

    return {
        "tensor": tensor,
        "axis": axis,
        "index": index,
        "lm_head": head_name,
        "vector_l2_norm": math.sqrt(sum(x * x for x in vec)),
        "top_promoted": _fmt(promoted),
        "top_suppressed": _fmt(suppressed),
    }


def diff(baseline, candidate, *, top_k=8):
    """Structured weight-only diff between two checkpoints (zero forward passes)."""
    baseline = Path(baseline).resolve()
    candidate = Path(candidate).resolve()
    inv_a = inventory(baseline)
    inv_b = inventory(candidate)
    fp_a = fingerprint(baseline)
    fp_b = fingerprint(candidate)

    keys_a, keys_b = set(inv_a), set(inv_b)
    common = sorted(keys_a & keys_b)
    only_a = sorted(keys_a - keys_b)
    only_b = sorted(keys_b - keys_a)

    changed_reports = []
    total_elements = 0
    total_changed = 0

    for name in common:
        ma, mb = inv_a[name], inv_b[name]
        total_elements += ma["stored_elements"]
        raw_a = tensor_bytes(baseline, name, inv_a)
        raw_b = tensor_bytes(candidate, name, inv_b)
        if ma["shape"] != mb["shape"] or ma["dtype"] != mb["dtype"]:
            changed_reports.append({
                "tensor": name,
                "layout_changed": True,
                "baseline_shape": ma["shape"],
                "candidate_shape": mb["shape"],
                "baseline_dtype": ma["dtype"],
                "candidate_dtype": mb["dtype"],
            })
            continue
        if raw_a == raw_b:
            continue
        if ma["dtype"] not in ("BF16", "F16", "F32", "F64"):
            changed_reports.append({
                "tensor": name,
                "shape": ma["shape"],
                "dtype": ma["dtype"],
                "bytes_differ": True,
            })
            continue

        va = unpack(raw_a, ma["dtype"])
        vb = unpack(raw_b, mb["dtype"])
        n = len(va)
        diffs = [b - a for a, b in zip(va, vb)]
        n_changed = sum(1 for d in diffs if d != 0.0)
        total_changed += n_changed
        frob_diff = math.sqrt(sum(d * d for d in diffs))
        frob_base = math.sqrt(sum(a * a for a in va))
        max_abs = max((abs(d) for d in diffs), default=0.0)
        entry = {
            "tensor": name,
            "shape": ma["shape"],
            "dtype": ma["dtype"],
            "changed_elements": n_changed,
            "changed_fraction": n_changed / n if n else 0.0,
            "frobenius_diff": frob_diff,
            "relative_diff": (frob_diff / frob_base) if frob_base > 0.0 else None,
            "max_abs_diff": max_abs,
        }
        if len(ma["shape"]) == 2:
            rows, cols = ma["shape"]
            col_norms = [
                (c, math.sqrt(sum(diffs[r * cols + c] ** 2 for r in range(rows))))
                for c in range(cols)
            ]
            col_norms = [(c, v) for c, v in col_norms if v > 0.0]
            col_norms.sort(key=lambda kv: (-kv[1], kv[0]))
            entry["top_changed_columns"] = [
                {"column": c, "l2_diff": v} for c, v in col_norms[:top_k]
            ]
        changed_reports.append(entry)

    return {
        "baseline_sha256": fp_a["sha256"],
        "candidate_sha256": fp_b["sha256"],
        "identical": fp_a["sha256"] == fp_b["sha256"],
        "total_tensors": len(common),
        "changed_tensors": len(changed_reports),
        "only_in_baseline": only_a,
        "only_in_candidate": only_b,
        "total_elements": total_elements,
        "total_changed_elements": total_changed,
        "changed_fraction": (total_changed / total_elements) if total_elements else 0.0,
        "tensors": changed_reports,
    }


def audit_spectral(
    model,
    *,
    tensors=None,
    concentration_threshold=0.75,
    spike_ratio_threshold=5.0,
    outlier_z_threshold=3.0,
):
    """Static weight-space spectral anomaly / backdoor signature audit (zero forward passes).

    Inspired by "Weight-space Detection of Backdoors in LoRA Adapters" (2026): extracts
    singular-value concentration (sigma_1^2 / sum sigma_i^2), top-1/top-2 spike ratio,
    normalized spectral entropy, and column-norm outlier z-score for every 2D tensor.
    """
    model = Path(model).resolve()
    inv = inventory(model)
    fp = fingerprint(model)
    names = (
        sorted(
            k for k, m in inv.items()
            if len(m["shape"]) == 2 and m["dtype"] in ("BF16", "F16", "F32", "F64")
        )
        if tensors is None
        else list(tensors)
    )

    findings = []
    flagged = []
    for name in names:
        sv = svd(model, name, top_k=4)
        nm = norms(model, name, axis="cols", top_k=4)
        s_top = [item["value"] for item in sv["top_k"]]
        total_sv = sv["total_singular_values"]
        top1_energy = sv["top_k"][0]["energy_fraction"] if sv["top_k"] else 0.0
        spike_ratio = (
            (s_top[0] / s_top[1])
            if len(s_top) >= 2 and s_top[1] > 1e-12
            else (float("inf") if (s_top and s_top[0] > 1e-12 and total_sv >= 2) else 1.0)
        )
        norm_entropy = (
            math.log(max(1.0, sv["effective_rank"])) / math.log(total_sv)
            if total_sv > 1 and sv["effective_rank"] > 0.0
            else 0.0
        )
        col_z = ((nm["max"] - nm["mean"]) / nm["std"]) if nm["std"] > 1e-12 else 0.0

        flags = []
        if total_sv >= 2 and top1_energy >= concentration_threshold:
            flags.append("high_rank1_concentration")
        if total_sv >= 2 and spike_ratio >= spike_ratio_threshold:
            flags.append("spectral_spike")
        if col_z >= outlier_z_threshold:
            flags.append("column_norm_outlier")

        entry = {
            "tensor": name,
            "shape": sv["shape"],
            "effective_rank": sv["effective_rank"],
            "normalized_entropy": norm_entropy,
            "top1_energy_fraction": top1_energy,
            "top1_to_top2_ratio": (spike_ratio if math.isfinite(spike_ratio) else "inf"),
            "max_col_norm_zscore": col_z,
            "dead_columns": nm["dead_count"],
            "flags": flags,
        }
        findings.append(entry)
        if flags:
            flagged.append(name)

    return {
        "schema": "nogd.spectral-audit.v1",
        "model_sha256": fp["sha256"],
        "audited_tensors": len(findings),
        "flagged_count": len(flagged),
        "flagged_tensors": flagged,
        "ok": len(flagged) == 0,
        "thresholds": {
            "concentration": concentration_threshold,
            "spike_ratio": spike_ratio_threshold,
            "outlier_z": outlier_z_threshold,
        },
        "tensors": findings,
    }


def overlap(base, donors, *, rank=4, tensors=None):
    """Analyze pairwise task-vector cosine similarity, sign conflict, and SVD subspace overlap."""
    from .spectral import full_svd

    if not donors or len(donors) < 2:
        raise ValueError("overlap requires at least 2 donor checkpoints")
    base = Path(base).resolve()
    donor_paths = [Path(d).resolve() for d in donors]
    inv_b = inventory(base)
    inv_d = [inventory(d) for d in donor_paths]
    fp_b = fingerprint(base)

    common = set(inv_b)
    for inv_k in inv_d:
        common &= set(inv_k)
    names = (
        sorted(k for k in common if len(inv_b[k]["shape"]) == 2 and inv_b[k]["dtype"] in ("BF16", "F16", "F32", "F64"))
        if tensors is None
        else list(tensors)
    )

    tensor_reports = []
    for name in names:
        mb = inv_b[name]
        rows, cols = mb["shape"]
        vb = unpack(tensor_bytes(base, name, inv_b), mb["dtype"])
        deltas = []
        svds = []
        for dp, inv_k in zip(donor_paths, inv_d):
            mk = inv_k[name]
            if mk["shape"] != mb["shape"] or mk["dtype"] not in ("BF16", "F16", "F32", "F64"):
                raise ValueError("donor tensor %s shape/dtype mismatch against base" % name)
            vk = unpack(tensor_bytes(dp, name, inv_k), mk["dtype"])
            d_flat = [a - b for a, b in zip(vk, vb)]
            deltas.append(d_flat)
            d_mat = [d_flat[r * cols : (r + 1) * cols] for r in range(rows)]
            u, s, vt = full_svd(d_mat)
            r_eff = min(rank, len(s))
            svds.append(([row[:r_eff] for row in u], vt[:r_eff], r_eff))

        pairs = []
        for i in range(len(donor_paths)):
            for j in range(i + 1, len(donor_paths)):
                di, dj = deltas[i], deltas[j]
                ni = math.sqrt(sum(x * x for x in di))
                nj = math.sqrt(sum(x * x for x in dj))
                cos = (sum(a * b for a, b in zip(di, dj)) / (ni * nj)) if (ni > 1e-12 and nj > 1e-12) else 0.0
                active = sum(1 for a, b in zip(di, dj) if a != 0.0 and b != 0.0)
                conflicts = sum(1 for a, b in zip(di, dj) if a * b < 0.0)
                conflict_rate = (conflicts / active) if active else 0.0
                ui, vti, ri = svds[i]
                uj, vtj, rj = svds[j]
                r_min = min(ri, rj)
                if r_min > 0:
                    # Subspace overlap: (1/r) * ||U_i^T U_j||_F^2 in [0, 1]
                    u_ov = sum(
                        sum(ui[r][a] * uj[r][b] for r in range(rows)) ** 2
                        for a in range(r_min) for b in range(r_min)
                    ) / r_min
                    v_ov = sum(
                        sum(vti[a][c] * vtj[b][c] for c in range(cols)) ** 2
                        for a in range(r_min) for b in range(r_min)
                    ) / r_min
                else:
                    u_ov, v_ov = 0.0, 0.0
                pairs.append({
                    "donor_a": i,
                    "donor_b": j,
                    "cosine_similarity": cos,
                    "sign_conflict_rate": conflict_rate,
                    "left_subspace_overlap": u_ov,
                    "right_subspace_overlap": v_ov,
                })
        tensor_reports.append({"tensor": name, "shape": [rows, cols], "pairs": pairs})

    return {
        "schema": "nogd.overlap.v1",
        "base_sha256": fp_b["sha256"],
        "donors": [str(d) for d in donor_paths],
        "rank": rank,
        "tensors": tensor_reports,
    }
