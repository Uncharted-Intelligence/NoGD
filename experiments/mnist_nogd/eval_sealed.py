#!/usr/bin/env python3
"""Final Sealed Evaluation strictly through `nogd.circuit.CompiledNetwork(".../net")`.

Runs zero Python decision code at inference: every single prediction on the official
10,000-image sealed MNIST test set, the `zero/` baseline checkpoint, and all shifted/noisy
robustness suites is computed strictly by `CompiledNetwork.evaluate(raw_pixels + pad_noise)`
loaded directly from `.safetensors` weights!
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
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

from nogd.circuit import CompiledNetwork

from data import (
    dataset_hashes,
    load_split,
    perturb_noisy_image,
    shift_image,
    to_obs,
)

DEFAULT_DEST = _EXP_ROOT / "local" / "nogd-mnist"

_WORKER_NET = None


def _init_worker(checkpoint_dir):
    global _WORKER_NET
    _WORKER_NET = CompiledNetwork(checkpoint_dir)


def _eval_chunk(args):
    start_idx, imgs, labels = args
    net = _WORKER_NET
    correct = 0
    per_cls_ok = [0] * 10
    per_cls_tot = [0] * 10
    confs = Counter()
    exact_one_hot = 0
    all_zero_outputs = 0
    invalid_outputs = 0
    preds = []
    err_indices = []
    for offset, (img, y_true) in enumerate(zip(imgs, labels)):
        out, _ = net.evaluate(to_obs(img))
        # Distinguish strict binary one-hot ({0.0, 1.0} with sum == 1.0), all-zero controls, and invalid vectors
        if all(v == 0.0 for v in out):
            all_zero_outputs += 1
        elif all(v in (0.0, 1.0) for v in out) and sum(out) == 1.0:
            exact_one_hot += 1
        else:
            invalid_outputs += 1
        pred = max(range(10), key=lambda c: out[c])
        preds.append(pred)
        yt = int(y_true)
        per_cls_tot[yt] += 1
        if pred == yt:
            correct += 1
            per_cls_ok[yt] += 1
        else:
            confs[(yt, pred)] += 1
            err_indices.append(start_idx + offset)
    return correct, per_cls_ok, per_cls_tot, dict(confs), exact_one_hot, all_zero_outputs, invalid_outputs, preds, err_indices


def evaluate_checkpoint_parallel(checkpoint_dir, imgs, labels, *, jobs=12):
    """Evaluate `CompiledNetwork(checkpoint_dir)` strictly from safetensors across CPU cores."""
    t0 = time.time()
    n = len(labels)
    jobs = max(1, min(int(jobs), n))
    chunk = (n + jobs - 1) // jobs
    tasks = [
        (i, imgs[i : i + chunk], labels[i : i + chunk])
        for i in range(0, n, chunk)
    ]
    tot_ok = 0
    cls_ok = [0] * 10
    cls_tot = [0] * 10
    all_confs = Counter()
    tot_oh = 0
    tot_zero = 0
    tot_invalid = 0
    all_preds = []
    all_err_idx = []

    if jobs == 1:
        _init_worker(str(checkpoint_dir))
        parts = [_eval_chunk(t) for t in tasks]
    else:
        with ProcessPoolExecutor(
            max_workers=jobs, initializer=_init_worker, initargs=(str(checkpoint_dir),)
        ) as pool:
            parts = list(pool.map(_eval_chunk, tasks))

    for ok, cok, ctot, conf, oh_ok, z_ok, inv_bad, preds, eidx in parts:
        tot_ok += ok
        tot_oh += oh_ok
        tot_zero += z_ok
        tot_invalid += inv_bad
        all_preds.extend(preds)
        all_err_idx.extend(eidx)
        for c in range(10):
            cls_ok[c] += cok[c]
            cls_tot[c] += ctot[c]
        all_confs.update(conf)

    elapsed = time.time() - t0
    preds_sha = hashlib.sha256(json.dumps(all_preds, separators=(",", ":")).encode()).hexdigest()
    errs_sha = hashlib.sha256(json.dumps(all_err_idx, separators=(",", ":")).encode()).hexdigest()
    return {
        "checkpoint": str(checkpoint_dir),
        "samples": n,
        "correct": tot_ok,
        "errors": n - tot_ok,
        "accuracy": tot_ok / float(n),
        "exact_one_hot": tot_oh,
        "all_zero_outputs": tot_zero,
        "invalid_outputs": tot_invalid,
        "onehot_violations": tot_invalid,
        "predictions_sha256": preds_sha,
        "error_indices_sha256": errs_sha,
        "elapsed_sec": round(elapsed, 2),
        "images_per_sec": round(n / max(elapsed, 1e-9), 1),
        "per_class_accuracy": {
            str(c): round(cls_ok[c] / float(cls_tot[c]), 5) if cls_tot[c] else 0.0
            for c in range(10)
        },
        "top_confusions": [
            {"true": t, "pred": p, "count": cnt}
            for (t, p), cnt in all_confs.most_common(12)
        ],
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dest", default=str(DEFAULT_DEST))
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--robust-n", type=int, default=2000, help="Test samples per robustness suite.")
    args = ap.parse_args(argv)

    dest = Path(args.dest)
    net_dir = dest / "net"
    zero_dir = dest / "zero"
    for label, d in (("compiled net/", net_dir), ("all-zero zero/", zero_dir)):
        if not (d / "config.json").is_file():
            raise SystemExit(
                f"Missing {label} checkpoint at {d}. Run `python3 experiments/mnist_nogd/train_and_compile.py` first."
            )

    # Load official SEALED 10,000-image MNIST test set as plain Python tuples (pure stdlib!)
    test_imgs, test_labels = load_split("test", allow_sealed=True, as_numpy=False)
    print(f"Loaded SEALED official MNIST test set: {len(test_labels)} images")

    # 1. All-zero baseline evaluated strictly through CompiledNetwork(".../zero")
    zero_res = evaluate_checkpoint_parallel(zero_dir, test_imgs, test_labels, jobs=args.jobs)
    print(
        f"[Compiled zero/] SEALED TEST: {zero_res['accuracy']*100:.2f}% "
        f"({zero_res['correct']}/{zero_res['samples']}) in {zero_res['elapsed_sec']}s"
    )

    # 2. Final Hybrid WSP compiled checkpoint evaluated strictly through CompiledNetwork(".../net")
    net_res = evaluate_checkpoint_parallel(net_dir, test_imgs, test_labels, jobs=args.jobs)
    print(
        f"[Compiled net/]  SEALED TEST: {net_res['accuracy']*100:.2f}% "
        f"({net_res['correct']}/{net_res['samples']}, {net_res['errors']} errors) "
        f"in {net_res['elapsed_sec']}s ({net_res['images_per_sec']} img/s)"
    )

    # 3. Robustness probes strictly through CompiledNetwork(".../net")
    rn = min(args.robust_n, len(test_labels))
    sub_imgs = test_imgs[:rn]
    sub_labs = test_labels[:rn]

    rng_sh1 = random.Random(101)
    sh1_imgs = [shift_image(im, rng_sh1.choice((-1, 1)), rng_sh1.choice((-1, 1))) for im in sub_imgs]
    sh1_res = evaluate_checkpoint_parallel(net_dir, sh1_imgs, sub_labs, jobs=args.jobs)
    print(f"[Robustness ±1px shift]  {sh1_res['accuracy']*100:.2f}% ({sh1_res['correct']}/{rn})")

    rng_sh2 = random.Random(202)
    sh2_imgs = [shift_image(im, rng_sh2.choice((-2, 2)), rng_sh2.choice((-2, 2))) for im in sub_imgs]
    sh2_res = evaluate_checkpoint_parallel(net_dir, sh2_imgs, sub_labs, jobs=args.jobs)
    print(f"[Robustness ±2px shift]  {sh2_res['accuracy']*100:.2f}% ({sh2_res['correct']}/{rn})")

    rng_sh3 = random.Random(303)
    sh3_imgs = [shift_image(im, rng_sh3.choice((-3, 3)), rng_sh3.choice((-3, 3))) for im in sub_imgs]
    sh3_res = evaluate_checkpoint_parallel(net_dir, sh3_imgs, sub_labs, jobs=args.jobs)
    print(f"[Robustness ±3px shift]  {sh3_res['accuracy']*100:.2f}% ({sh3_res['correct']}/{rn})")

    rng_gn = random.Random(404)
    gn_imgs = [perturb_noisy_image(im, rng_gn, gauss_sigma=25.0, salt_pepper=0.0) for im in sub_imgs]
    gn_res = evaluate_checkpoint_parallel(net_dir, gn_imgs, sub_labs, jobs=args.jobs)
    print(f"[Robustness Gauss σ=25]  {gn_res['accuracy']*100:.2f}% ({gn_res['correct']}/{rn})")

    rng_sp = random.Random(505)
    sp_imgs = [perturb_noisy_image(im, rng_sp, gauss_sigma=15.0, salt_pepper=0.02) for im in sub_imgs]
    sp_res = evaluate_checkpoint_parallel(net_dir, sp_imgs, sub_labs, jobs=args.jobs)
    print(f"[Robustness Gauss+S&P]   {sp_res['accuracy']*100:.2f}% ({sp_res['correct']}/{rn})")

    sub_base_res = evaluate_checkpoint_parallel(net_dir, sub_imgs, sub_labs, jobs=args.jobs)
    report = {
        "dataset_sha256": dataset_hashes(),
        "sizes_bytes": {
            "safetensors_bytes": (net_dir / "model.safetensors").stat().st_size,
            "config_bytes": (net_dir / "config.json").stat().st_size,
            "net_directory_bytes": sum(p.stat().st_size for p in net_dir.rglob("*") if p.is_file()),
        },
        "sealed_test_zero": zero_res,
        "sealed_test_net": net_res,
        "robustness": {
            "unperturbed_matched_subset": {"accuracy": sub_base_res["accuracy"], "correct": sub_base_res["correct"], "samples": rn},
            "shift_pm1": {"accuracy": sh1_res["accuracy"], "correct": sh1_res["correct"], "samples": rn},
            "shift_pm2": {"accuracy": sh2_res["accuracy"], "correct": sh2_res["correct"], "samples": rn},
            "shift_pm3": {"accuracy": sh3_res["accuracy"], "correct": sh3_res["correct"], "samples": rn},
            "gaussian_sigma25": {"accuracy": gn_res["accuracy"], "correct": gn_res["correct"], "samples": rn},
            "gaussian15_saltpepper2pct": {"accuracy": sp_res["accuracy"], "correct": sp_res["correct"], "samples": rn},
        },
    }
    out_path = dest / "sealed-eval-report.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Wrote sealed evaluation report to {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
