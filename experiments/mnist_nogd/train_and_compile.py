#!/usr/bin/env python3
"""Solve, diagnose on dev, compile from zero, and fully audit the Hybrid WSP MNIST network.

Pipeline (ZERO gradient descent, ZERO backpropagation):
  1. Fit all inline perceptrons, ZCA conv filters, Block-PCA, and Mahalanobis Biweight RBF
     prototypes strictly on the `fit` split (50,000 train images + 1-px micro-shifts).
  2. Verify exact parity between scalar traceable Python (`mnist_hybrid_forward`) and
     vectorized NumPy on real `dev` images.
  3. Run per-perceptron unit diagnostics and named feature-attribution error diagnostics
     on the `dev` split (10,000 images). Never touches the sealed official test set!
  4. Symbolically trace `mnist_hybrid_forward` under strict `PurityError` enforcement and
     compile from all-zero tensors into ONE `nogd.circuit.v1` CSR checkpoint
     (`local/nogd-mnist/{zero,patch,net}`) plus a companion `nogd.assoc.v1` prototype export.
  5. Run the full `nogd.audit` suite (`check_zero_ablation`, `check_rollback`,
     `check_lockstep` at `tol=0.0`, `check_boundaries` at `tol=0.0`, `check_locality` on
     `pad_noise`, and `check_efficiency`).
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import sys
import time

_EXP_ROOT = Path(__file__).resolve().parent
_REPO_ROOT = _EXP_ROOT.parents[1]
for _p in (str(_EXP_ROOT), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np

from nogd.audit import check_rollback, check_zero_ablation
from nogd.circuit import CompiledNetwork
from nogd.solve import (
    SolverBank,
    audit_hybrid,
    compile_hybrid,
    solver_context,
)

from data import INPUT_NAMES, PAD_NOISE_INDEX, load_split, shift_image, to_obs
from model import (
    DIGIT_PAIRS,
    SEMANTIC_ATTRIBUTES,
    extract_stage2_batch_np,
    extract_stage2_features_scalar,
    fit_mnist_hybrid_bank,
    mnist_hybrid_forward,
    predict_hybrid_batch_np,
)

DEFAULT_DEST = _EXP_ROOT / "local" / "nogd-mnist"
DEFAULT_BANK = _EXP_ROOT / "local" / "nogd-mnist-bank.json"


def _verify_scalar_vs_numpy_parity(X_sample, bank: SolverBank):
    F_np, l1_np = extract_stage2_batch_np(X_sample, bank)
    res_np = predict_hybrid_batch_np(X_sample, bank)
    max_feat_diff = 0.0
    pred_mismatches = 0
    with solver_context(bank):
        for i in range(len(X_sample)):
            obs = to_obs(X_sample[i])
            f_sc, _ = extract_stage2_features_scalar(obs, bank=bank)
            diff = float(np.max(np.abs(np.asarray(f_sc, dtype=np.float64) - F_np[i])))
            if diff > max_feat_diff:
                max_feat_diff = diff
            out_sc = mnist_hybrid_forward(obs)
            pred_sc = out_sc.index(1.0)
            if pred_sc != int(res_np["preds"][i]):
                pred_mismatches += 1
    return {
        "ok": pred_mismatches == 0 and max_feat_diff < 1e-9,
        "samples": len(X_sample),
        "max_feature_abs_diff": max_feat_diff,
        "prediction_mismatches": pred_mismatches,
    }


def _run_dev_diagnostics(X_dev, y_dev, bank: SolverBank):
    res = predict_hybrid_batch_np(X_dev, bank)
    F_dev = res["F"]
    y_list = y_dev.tolist()
    preds = res["preds"]
    hybrid_acc = float((preds == y_dev).mean())
    hybrid_err = int((preds != y_dev).sum())

    # Confusion matrix top pairs
    confs = Counter()
    for yt, yp in zip(y_list, preds.tolist()):
        if yt != yp:
            confs[(yt, yp)] += 1

    # Individual submodule unit diagnostics on dev
    unit_diags = {
        "global_expert_dev_acc": float((np.argmax(res["global_scores"], axis=1) == y_dev).mean()),
        "mux_routed_expert_dev_acc": float((np.argmax(res["routed_scores"], axis=1) == y_dev).mean()),
        "ovo_45_raw_vote_dev_acc": float((np.argmax(res["votes"], axis=1) == y_dev).mean()),
        "mahal_prototypes_1nn_dev_acc": float(
            bank["mahal_prototypes"].evaluate(F_dev[:, :160], y_list, use_numpy=True)["nearest_prototype_accuracy"]
        ),
        "loop_regime_fraction": float(res["is_loop"].mean()),
    }

    # Semantic attribute unit accuracies on dev
    attr_diags = {}
    for anm, pos_cls, neg_cls in SEMANTIC_ATTRIBUTES:
        mask = np.isin(y_dev, pos_cls + neg_cls)
        ya = np.where(np.isin(y_dev[mask], pos_cls), 1.0, -1.0)
        ev = bank[anm].evaluate(F_dev[mask], ya, task="binary", use_numpy=True)
        attr_diags[anm] = {
            "accuracy": round(ev["accuracy"], 5),
            "f1": round(ev["f1"], 5),
            "samples": ev["samples"],
        }

    # Key confusable pairwise specialist unit accuracies + feature attributions on dev
    key_pairs = [(4, 9), (3, 5), (7, 9), (5, 6), (5, 8), (2, 7), (8, 9), (3, 8), (0, 6), (1, 7)]
    pair_diags = {}
    for i, j in key_pairs:
        mask = (y_dev == i) | (y_dev == j)
        yp = np.where(y_dev[mask] == i, 1.0, -1.0)
        pmodel = bank[f"pair_{i}_vs_{j}"]
        ev = pmodel.evaluate(F_dev[mask], yp, task="binary", use_numpy=True)
        pair_diags[f"pair_{i}_vs_{j}"] = {
            "accuracy": round(ev["accuracy"], 5),
            "errors": ev["fp"] + ev["fn"],
            "samples": ev["samples"],
        }

    # Named feature-attribution error diagnostics on global_expert (shows which features drove mistakes)
    global_error_attr = bank["global_expert"].diagnose_errors(
        F_dev, y_list, top_k_features=8, max_examples=3, use_numpy=True
    )

    return {
        "dev_samples": len(y_dev),
        "hybrid_dev_accuracy": hybrid_acc,
        "hybrid_dev_errors": hybrid_err,
        "top_confusions": [
            {"true": t, "pred": p, "count": cnt} for (t, p), cnt in confs.most_common(12)
        ],
        "submodule_dev_diagnostics": unit_diags,
        "semantic_attribute_diagnostics": attr_diags,
        "key_pairwise_diagnostics": pair_diags,
        "global_feature_attribution_summary": {
            "top_misleading_features": global_error_attr["top_misleading_features"][:8],
            "top_helpful_features": global_error_attr["top_helpful_features"][:8],
        },
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dest", default=str(DEFAULT_DEST))
    ap.add_argument("--bank-out", default=str(DEFAULT_BANK))
    ap.add_argument("--load-bank", default=None, help="Load an already-solved SolverBank JSON instead of refitting.")
    ap.add_argument("--max-fit", type=int, default=None, help="Optional cap on fit samples for quick smoke runs.")
    ap.add_argument("--no-aug", action="store_true", help="Disable 1-px micro-shift augmentation during fit.")
    ap.add_argument("--ridge-global", type=float, default=None, help="Ridge penalty for global expert (default: 250.0, or 25.0 with --no-aug)")
    ap.add_argument("--ridge-branch", type=float, default=None, help="Ridge penalty for branch experts (default: 150.0, or 25.0 with --no-aug)")
    ap.add_argument("--ridge-attr", type=float, default=None, help="Ridge penalty for attribute experts (default: 150.0, or 25.0 with --no-aug)")
    ap.add_argument("--ridge-ovo", type=float, default=None, help="Ridge penalty for OvO specialists (default: 150.0, or 25.0 with --no-aug)")
    ap.add_argument("--svm-iters", type=int, default=5)
    ap.add_argument("--lockstep-count", type=int, default=120)
    ap.add_argument("--boundary-count", type=int, default=40)
    args = ap.parse_args(argv)

    X_fit, y_fit = load_split("fit", as_numpy=True)
    X_dev, y_dev = load_split("dev", as_numpy=True)
    if args.max_fit is not None:
        X_fit, y_fit = X_fit[: args.max_fit], y_fit[: args.max_fit]

    if args.load_bank:
        t0 = time.time()
        bank = SolverBank.load(args.load_bank)
        print(f"Loaded SolverBank ({len(bank.models)} submodules) in {time.time() - t0:.2f}s")
    else:
        rg = args.ridge_global if args.ridge_global is not None else (25.0 if args.no_aug else 250.0)
        rb = args.ridge_branch if args.ridge_branch is not None else (25.0 if args.no_aug else 150.0)
        ra = args.ridge_attr if args.ridge_attr is not None else (25.0 if args.no_aug else 150.0)
        ro = args.ridge_ovo if args.ridge_ovo is not None else (25.0 if args.no_aug else 150.0)
        bank = fit_mnist_hybrid_bank(
            X_fit,
            y_fit,
            shift_augment=not args.no_aug,
            ridge_global=rg,
            ridge_branch=rb,
            ridge_attr=ra,
            ridge_ovo=ro,
            svm_iters=args.svm_iters,
            quantize_bits=10,
            verbose=True,
        )
        bank.save(args.bank_out)
        print(f"Saved solved SolverBank to {args.bank_out}")

    # 1. Verify bit-level scalar vs NumPy parity on 20 real dev images + edge cases
    parity_imgs = np.vstack([
        X_dev[:16],
        np.zeros((1, 784), dtype=np.uint8),
        np.full((1, 784), 255, dtype=np.uint8),
        np.array(shift_image(X_dev[0], 2, -2), dtype=np.uint8)[None, :],
        np.array(shift_image(X_dev[1], -3, 3), dtype=np.uint8)[None, :],
    ])
    parity = _verify_scalar_vs_numpy_parity(parity_imgs, bank)
    print(f"Scalar-vs-NumPy parity: {json.dumps(parity)}")
    if not parity["ok"]:
        raise RuntimeError(f"Scalar vs NumPy parity check failed: {parity}")

    # 2. Full dev diagnostics (10,000 dev images — sealed test untouched!)
    t_dev = time.time()
    dev_diag = _run_dev_diagnostics(X_dev, y_dev, bank)
    print(
        f"Dev evaluation ({time.time() - t_dev:.2f}s): "
        f"Hybrid accuracy = {dev_diag['hybrid_dev_accuracy']*100:.2f}% "
        f"({dev_diag['hybrid_dev_errors']} errors / {dev_diag['dev_samples']})"
    )
    print("  Submodules:", json.dumps(dev_diag["submodule_dev_diagnostics"], indent=2))
    print("  Top confusions:", dev_diag["top_confusions"][:6])

    # 3. Trace & compile unified hybrid program from all-zero tensors -> one CSR checkpoint
    dest = Path(args.dest)
    t_comp = time.time()
    input_specs = {nm: (0.0, 255.0, 0) for nm in INPUT_NAMES[:784]}
    input_specs["pad_noise"] = (-1e9, 1e9, None)
    comp = compile_hybrid(
        mnist_hybrid_forward,
        input_names=INPUT_NAMES,
        bank=bank,
        dest=dest,
        input_specs=input_specs,
        output_names=tuple(f"pred_{c}" for c in range(10)),
        compact=True,
        sparse=True,
        strict_f32=True,
        force=True,
        hypothesis=(
            "Hybrid WSP MNIST network: COM alignment + 8-ori HOG + cellular-automaton "
            "topological holes/cavities + ZCA K-Means 2-layer conv + 600 Dual-Radius Mahalanobis "
            "Biweight RBF prototypes + MUX loop/open experts + 45 OvO Active-Set L2-SVM specialists "
            "(zero gradient descent), compiled from all-zero tensors into one CSR checkpoint."
        ),
        extra_config={"classes": list(range(10)), "pad_noise_index": PAD_NOISE_INDEX},
    )
    compile_sec = time.time() - t_comp
    disk_mb = {
        sub: round(sum(f.stat().st_size for f in (dest / sub).rglob("*") if f.is_file()) / 2**20, 3)
        for sub in ("zero", "patch", "net")
    }
    print(
        f"Compiled unified nogd.circuit.v1 checkpoint in {compile_sec:.2f}s | "
        f"layers={comp['compiled']['layers']} slots={comp['compiled']['slot_count']} "
        f"nnz={comp['compiled']['nonzero_parameters']:,} f32_rounded={comp['compiled']['f32_rounded_weights']} "
        f"disk_mb={disk_mb}"
    )

    # Also export the companion nogd.assoc.v1 prototype associative memory and verify rollback!
    assoc_dest = dest / "assoc-prototypes"
    assoc_mem = bank["mahal_prototypes"].to_associative_memory(num_classes=10)
    assoc_comp = assoc_mem.compile(assoc_dest, hypothesis="Companion nogd.assoc.v1 export of 600 Mahalanobis digit prototypes.")
    assoc_audit = {
        "ok": assoc_comp["rollback_verified"]
        and check_zero_ablation(assoc_comp["zero"])["ok"]
        and check_rollback(assoc_comp["zero"], assoc_comp["net"], assoc_comp["patch"])["ok"],
        "rows": assoc_comp["rows"],
        "key_dim": assoc_comp["key_dim"],
        "value_dim": assoc_comp["value_dim"],
        "rollback_verified": assoc_comp["rollback_verified"],
    }

    # 4. Run full nogd.audit suite strictly on compiled checkpoint (tol=0.0!)
    t_aud = time.time()
    rng = random.Random(7)
    # Stratified sample across all 10 digits for lockstep
    lock_idx = []
    for d in range(10):
        cands = np.where(y_dev == d)[0].tolist()
        lock_idx.extend(cands[: max(1, args.lockstep_count // 10)])
    lock_obs = [to_obs(X_dev[i]) for i in lock_idx]

    # Targeted boundary cases: all-zero, all-255, threshold edges (48/49/80/81), single-pixel, shifted, noisy
    boundary_cases = [
        to_obs([0.0] * 784),
        to_obs([255.0] * 784),
        to_obs([48.0] * 784),
        to_obs([49.0] * 784),
        to_obs([80.0] * 784),
        to_obs([81.0] * 784),
        to_obs([255.0 if k == 392 else 0.0 for k in range(784)]),
        to_obs([255.0 if k < 392 else 0.0 for k in range(784)]),
        to_obs([255.0 if (k % 28) < 14 else 0.0 for k in range(784)]),
    ]
    for i in range(max(0, args.boundary_count - len(boundary_cases))):
        img = X_dev[i * 7 % len(X_dev)]
        dy = rng.choice((-4, -2, 0, 2, 4))
        dx = rng.choice((-4, -2, 0, 2, 4))
        boundary_cases.append(to_obs(shift_image(img, dy, dx)))

    audit = audit_hybrid(
        comp,
        mnist_hybrid_forward,
        bank,
        lockstep_observations=lock_obs,
        boundary_cases=boundary_cases,
        locality_observations=lock_obs[:15],
        locality_indices=[PAD_NOISE_INDEX],
        tol=0.0,
    )
    # Live zero-ablation accuracy check on dev subset
    zero_net = CompiledNetwork(comp["compiled"]["zero"])
    z_ok = 0
    for i in range(1000):
        out, _ = zero_net.evaluate(to_obs(X_dev[i]))
        pred = max(range(10), key=lambda c: out[c])
        if pred == int(y_dev[i]):
            z_ok += 1
    audit["zero_live_dev_1k_accuracy"] = z_ok / 1000.0
    audit["assoc_prototypes_audit"] = assoc_audit
    audit["ok"] = bool(audit["ok"] and assoc_audit["ok"])

    report = {
        "ok": audit["ok"],
        "parity": parity,
        "dev_diagnostics": dev_diag,
        "graph": {k: v for k, v in comp["graph"].items() if k != "submodules"},
        "submodule_count": len(bank.models),
        "compiled": comp["compiled"],
        "compile_sec": round(compile_sec, 2),
        "audit_sec": round(time.time() - t_aud, 2),
        "disk_mb": disk_mb,
        "audit": audit,
    }
    report_path = dest / "audit-report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Full nogd.audit finished in {report['audit_sec']}s -> ok={report['ok']}")
    print(f"  zero_ablation: {audit['zero_ablation']['ok']} (live zero dev[0:1000] acc={audit['zero_live_dev_1k_accuracy']*100:.2f}%)")
    print(f"  rollback:      {audit['rollback']['ok']}")
    print(f"  lockstep:      {audit['lockstep']['ok']} (ticks={audit['lockstep']['ticks']}, mismatches={audit['lockstep']['mismatches']})")
    print(f"  boundaries:    {audit['boundaries']['ok']} (cases={audit['boundaries']['cases']}, mismatches={audit['boundaries']['mismatches']})")
    print(f"  locality:      {audit['locality']['ok']} (checked={audit['locality']['checked']}, violations={audit['locality']['violations']})")
    print(f"  efficiency:    nnz={audit['efficiency']['nonzero_parameters']:,}, bytes={audit['efficiency']['total_bytes']:,}, layers={audit['efficiency']['layers']}, slots={audit['efficiency']['slot_count']}")
    print(f"  assoc_protos:  {assoc_audit['ok']} (rows={assoc_audit['rows']})")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
