"""Reproducible 6-track Weight-Space Programming (WSP) benchmark for NoGD.

Runs offline out of the box (or against any local Hugging Face safetensors checkpoint
via `--model PATH`) and reports timing, rollback verification, and pass/fail across
READ, FIX, WRITE, SOLVE, META, and COMPRESS tracks.
"""
import argparse
import json
import math
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nogd import analyze, assoc, audit, budget, checkpoint, prune, rome, solve, spectral


def _make_synthetic_model(root, dim=16):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    w = [((r * 7 + c * 3) % 11 - 5) / 5.0 for r in range(dim) for c in range(dim)]
    raw = struct.pack("<" + "f" * len(w), *w)
    header = {"mlp.down_proj": {"dtype": "F32", "shape": [dim, dim], "data_offsets": [0, len(raw)]}}
    rh = json.dumps(header, separators=(",", ":")).encode()
    rh += b" " * (-len(rh) % 8)
    (root / "model.safetensors").write_bytes(struct.pack("<Q", len(rh)) + rh + raw)
    checkpoint.write_json(root / "config.json", {"model_type": "wsp_bench"})
    return root, "mlp.down_proj", dim


def _select_benchmark_tensor(inv):
    """Pick the smallest non-trivial 2D floating-point tensor (avoids giant vocab matrices)."""
    candidates = [
        (m["shape"][0] * m["shape"][1], k, m)
        for k, m in sorted(inv.items())
        if len(m["shape"]) == 2
        and m["shape"][0] >= 2
        and m["shape"][1] >= 2
        and m["dtype"] in ("BF16", "F16", "F32", "F64")
    ]
    if not candidates:
        raise ValueError(
            "checkpoint has no 2D floating-point tensor with shape >= (2, 2); "
            "use `nogd quant inspect` for quantized-only checkpoints"
        )
    candidates.sort(key=lambda item: (item[0], item[1]))
    _, name, meta = candidates[0]
    return name, meta


def run_benchmark(model_path=None):
    results = {}
    with TemporaryDirectory(prefix="nogd-bench-") as tmp_str:
        tmp = Path(tmp_str)
        if model_path:
            model = Path(model_path).resolve()
            inv = checkpoint.inventory(model)
            tensor, meta = _select_benchmark_tensor(inv)
            rows, cols = meta["shape"]
        else:
            model, tensor, dim = _make_synthetic_model(tmp / "base", dim=16)
            rows, cols = dim, dim

        # 1. READ track
        t0 = time.perf_counter()
        n_rep = analyze.norms(model, tensor, top_k=4)
        use_rand = (rows * cols) > 262_144
        s_rep = analyze.svd(model, tensor, top_k=4, randomized=use_rand)
        results["READ"] = {
            "ok": n_rep["count"] > 0 and s_rep["frobenius_norm"] >= 0.0,
            "seconds": round(time.perf_counter() - t0, 4),
            "tensor": tensor,
            "shape": [rows, cols],
            "effective_rank": round(s_rep["effective_rank"], 3),
        }

        # 2. FIX track (AlphaEdit-MEMIT closed-form + byte-exact rollback)
        t0 = time.perf_counter()
        key = [0.0] * cols
        key[-1] = 1.0
        target_scale = 1.0 / math.sqrt(rows)
        target_val = [target_scale] * rows
        preserved = [[1.0 if j == 0 else 0.0 for j in range(cols)]]
        r_res = rome.edit_facts(
            model, tmp / "rome_patch", tensor, [key], [target_val], activations=preserved, ridge=1e-5
        )
        checkpoint.export_patch(model, tmp / "rome_patch", tmp / "rome_ed")
        checkpoint.export_patch(tmp / "rome_ed", tmp / "rome_patch", tmp / "rome_rest", reverse=True)
        rb_ok = checkpoint.fingerprint(tmp / "rome_rest") == checkpoint.fingerprint(model)
        results["FIX"] = {
            "ok": rb_ok and r_res["report"]["recall_error_after"] < 1e-2 and r_res["report"]["preservation_drift"]["frobenius"] < 1e-4,
            "seconds": round(time.perf_counter() - t0, 4),
            "recall_error_after": r_res["report"]["recall_error_after"],
            "preservation_drift": r_res["report"]["preservation_drift"]["frobenius"],
            "rollback_ok": rb_ok,
        }

        # 3. WRITE track (Looped ReGLU + parabolic lookup circuit + Associative Memory)
        t0 = time.perf_counter()
        loop_rep = audit.looped_demo(tmp / "loop")
        assoc_rep = assoc.assoc_demo(tmp / "assoc")
        results["WRITE"] = {
            "ok": loop_rep["ok"] and assoc_rep["ok"],
            "seconds": round(time.perf_counter() - t0, 4),
            "looped_nonzero_params": loop_rep["compiled"]["nonzero_parameters"],
            "assoc_rows": assoc_rep["compiled"]["rows"],
        }

        # 4. SOLVE track (Hybrid Python + closed-form named perceptrons)
        t0 = time.perf_counter()
        solve_rep = solve.solve_demo(tmp / "solve")
        results["SOLVE"] = {
            "ok": solve_rep["ok"],
            "seconds": round(time.perf_counter() - t0, 4),
            "compiled_test_accuracy": round(solve_rep["compiled_test_accuracy"], 4),
            "named_perceptrons": len(solve_rep["named_perceptrons"]),
        }

        # 5. META track (Hash-chained budget ledger)
        t0 = time.perf_counter()
        ws = tmp / "ws"
        ws.mkdir()
        budget.init_budget(ws, max_evals=5, max_sealed_evals=1)
        budget.consume_eval(ws, split="dev", count=2, label="bench")
        b_ok = budget.verify_budget(ws)["ok"]
        results["META"] = {
            "ok": b_ok,
            "seconds": round(time.perf_counter() - t0, 4),
            "dev_remaining": budget.status(ws)["dev_remaining"],
        }

        # 6. COMPRESS track (2:4 N:M pruning + randomized SVD)
        t0 = time.perf_counter()
        if cols % 4 == 0:
            p_nm = prune.prune_nm(model, tmp / "nm_patch", tensor, n=2, m=4)
            nm_ok = p_nm["report"]["pattern"] == "2:4"
            nm_status = "2:4"
        else:
            nm_ok = True
            nm_status = "skipped (cols=%d not divisible by 4)" % cols
        _, s, _ = spectral.randomized_svd([[1.0 if i == j else 0.0 for j in range(12)] for i in range(12)], rank=4)
        results["COMPRESS"] = {
            "ok": nm_ok and len(s) == 4,
            "seconds": round(time.perf_counter() - t0, 4),
            "nm_pruning": nm_status,
            "randomized_svd_rank": len(s),
        }

    overall = all(v["ok"] for v in results.values())
    return {"ok": overall, "tracks": results}


def main():
    p = argparse.ArgumentParser(description="Run NoGD 6-track WSP benchmark")
    p.add_argument("--model", help="Optional path to a local safetensors checkpoint")
    args = p.parse_args()
    out = run_benchmark(args.model)
    print(json.dumps(out, indent=2))
    if not out["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
