#!/usr/bin/env python3
"""Clean baselines on MNIST dev split: (1) all-zero checkpoint (~10%), (2) raw-pixel Ridge (~86%)."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time

_EXP_ROOT = Path(__file__).resolve().parent
_REPO_ROOT = _EXP_ROOT.parents[1]
for _p in (str(_EXP_ROOT), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np

from nogd.circuit import CompiledNetwork
from nogd.solve import (
    ARGMAX,
    SolverBank,
    audit_hybrid,
    compile_hybrid,
    solved_perceptron,
    solver_context,
)

from data import INPUT_NAMES, PAD_NOISE_INDEX, load_split, to_obs


def raw_linear_program(obs):
    # Scale raw [0..255] pixels by exact 2^-8 so weights are well-conditioned
    px = [obs[i] / 256.0 for i in range(784)]
    logits = solved_perceptron("raw_linear_10", px, feature_names=INPUT_NAMES[:784], out_dim=10)
    return ARGMAX(logits)


def eval_compiled(net, imgs, labels, max_n=None):
    n = len(labels) if max_n is None else min(len(labels), max_n)
    correct = 0
    for i in range(n):
        out, _ = net.evaluate(to_obs(imgs[i]))
        pred = max(range(10), key=lambda c: out[c])
        if pred == int(labels[i]):
            correct += 1
    return correct / float(n), correct, n


def main():
    t0 = time.time()
    X_fit, y_fit = load_split("fit", as_numpy=True)
    X_dev, y_dev = load_split("dev", as_numpy=True)
    print(f"Loaded MNIST fit={X_fit.shape} dev={X_dev.shape} in {time.time() - t0:.2f}s")

    # Closed-form Ridge directly on raw 784 pixels (ZERO gradient descent)
    t1 = time.time()
    X_fit_f = X_fit.astype(np.float64) / 256.0
    Y_fit_oh = np.full((len(y_fit), 10), -1.0, dtype=np.float64)
    Y_fit_oh[np.arange(len(y_fit)), y_fit] = 1.0

    bank = SolverBank()
    perc = bank.solve_perceptron(
        "raw_linear_10",
        X_fit_f,
        Y_fit_oh,
        feature_names=INPUT_NAMES[:784],
        output_names=tuple(f"raw_logit_{c}" for c in range(10)),
        ridge=100.0,
        quantize_bits=12,
        use_numpy=True,
    )
    solve_sec = time.time() - t1
    dev_eval = perc.evaluate(X_dev.astype(np.float64) / 256.0, y_dev.tolist(), task="multiclass", use_numpy=True)
    print(f"Raw-pixel closed-form Ridge solved in {solve_sec:.2f}s | dev acc = {dev_eval['accuracy']*100:.2f}%")

    # Compile to one nogd.circuit.v1 CSR checkpoint and audit!
    dest = _EXP_ROOT / "local" / "baseline-raw-linear"
    input_specs = {nm: (0.0, 255.0, 0) for nm in INPUT_NAMES[:784]}
    input_specs["pad_noise"] = (-1e9, 1e9, None)
    comp = compile_hybrid(
        raw_linear_program,
        input_names=INPUT_NAMES,
        bank=bank,
        dest=dest,
        input_specs=input_specs,
        output_names=tuple(f"pred_{c}" for c in range(10)),
        compact=True,
        sparse=True,
        force=True,
        hypothesis="MNIST baseline: raw 28x28 pixel closed-form Ridge perceptron compiled from zero.",
    )
    lock_obs = [to_obs(X_dev[i]) for i in range(50)]
    audit = audit_hybrid(
        comp,
        raw_linear_program,
        bank,
        lockstep_observations=lock_obs,
        boundary_cases=[to_obs([0.0] * 784), to_obs([255.0] * 784), to_obs(X_dev[0])],
        locality_observations=lock_obs[:10],
        locality_indices=[PAD_NOISE_INDEX],
        tol=0.0,
    )

    zero_net = CompiledNetwork(comp["compiled"]["zero"])
    raw_net = CompiledNetwork(comp["compiled"]["net"])
    zero_acc, zero_ok, zero_n = eval_compiled(zero_net, X_dev, y_dev)
    raw_acc, raw_ok, raw_n = eval_compiled(raw_net, X_dev, y_dev)

    summary = {
        "zero_dev_accuracy": zero_acc,
        "zero_dev_correct": f"{zero_ok}/{zero_n}",
        "raw_linear_dev_accuracy": raw_acc,
        "raw_linear_dev_correct": f"{raw_ok}/{raw_n}",
        "raw_linear_solve_sec": round(solve_sec, 3),
        "raw_linear_nonzero_params": comp["compiled"]["nonzero_parameters"],
        "raw_linear_checkpoint_bytes": comp["compiled"]["checkpoint_bytes"],
        "inexact_units": comp["graph"]["inexact_units"],
        "nonf32_constants": comp["graph"]["nonf32_constants"],
        "audit_ok": audit["ok"],
        "top_confusions": dev_eval["top_confusions"][:8],
    }
    print(json.dumps(summary, indent=2))
    (_EXP_ROOT / "local" / "baselines-report.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
