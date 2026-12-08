"""Null-Space Subspace Evolution Strategies (ES) — zero-backprop weight optimization.

Adapts Evolution Strategies at Scale (Qiu et al., arXiv:2509.24372) to the NoGD
harness with four safety & rigor guarantees:
  1. Subspace-scoped: perturbs only selected columns/rows or nonzero circuit weights.
  2. Null-space constrained: optionally projects every perturbation onto the AlphaEdit
     null space (`nogd.nullspace`) of preserved activations so collateral drift stays ~0.
  3. Budget-metered: optionally consumes from a hash-chained `nogd.budget` ledger.
  4. Reversible: exports the final update as a SHA-256-verified `nogd.patch.v1` bundle.
"""
import json
import math
from pathlib import Path
import random
import shutil
import struct
from tempfile import TemporaryDirectory

from . import budget as budget_mod
from . import nullspace as ns_mod
from .checkpoint import (
    build_patch,
    export_patch,
    fingerprint,
    inventory,
    new_directory,
    pack,
    sha,
    tensor_bytes,
    unpack,
    write_json,
)
from .circuit import CompiledNetwork


def _standardize(rewards):
    n = len(rewards)
    mean = sum(rewards) / n
    var = sum((r - mean) ** 2 for r in rewards) / n
    std = math.sqrt(var)
    if std <= 1e-12:
        return [0.0] * n, mean, std
    return [(r - mean) / std for r in rewards], mean, std


def _sample_unit_noise(rng, count):
    return [rng.gauss(0.0, 1.0) for _ in range(count)]


def _project_flat_2d(flat_delta, rows, cols, projector, side):
    mat = [flat_delta[r * cols : (r + 1) * cols] for r in range(rows)]
    proj = ns_mod.project_delta(mat, projector, side=side)
    return [proj[r][c] for r in range(rows) for c in range(cols)]


def evolve_tensor(
    source,
    output,
    tensor,
    reward_fn,
    *,
    generations=15,
    population=16,
    sigma=0.1,
    lr=0.2,
    seed=0,
    antithetic=True,
    columns=None,
    rows=None,
    activations=None,
    nullspace_threshold=1e-4,
    nullspace_side="right",
    workspace=None,
    hypothesis="Zero-backprop Null-Space Subspace ES weight edit.",
):
    """Evolve a 2D tensor (or subspace of it) via antithetic ES and export a reversible patch.

    `reward_fn(flat_values, shape)` returns a finite float reward (higher is better).
    When `activations` is supplied, every perturbation and final update is projected onto
    the null space of `activations` to guarantee near-zero preservation drift.
    """
    if generations < 1 or population < 2:
        raise ValueError("generations must be >= 1 and population >= 2")
    if sigma <= 0.0 or lr <= 0.0:
        raise ValueError("sigma and lr must be > 0")
    if antithetic and population % 2 != 0:
        raise ValueError("population must be even when antithetic=True")

    source = Path(source).resolve()
    out_path = Path(output).resolve()
    if out_path.exists() or out_path == source or source in out_path.parents or out_path in source.parents:
        raise ValueError("output must be a new directory disjoint from the source")
    inv = inventory(source)
    if tensor not in inv:
        raise KeyError("unknown tensor: " + tensor)
    meta = inv[tensor]
    if len(meta["shape"]) != 2:
        raise ValueError("evolve_tensor requires a 2D weight tensor")
    if meta["dtype"] not in ("BF16", "F16", "F32", "F64"):
        raise ValueError("evolve_tensor requires a floating-point tensor")
    nrows, ncols = meta["shape"]
    shape = (nrows, ncols)

    base_vals = unpack(tensor_bytes(source, tensor, inv), meta["dtype"])
    theta = list(base_vals)

    sel_rows = set(range(nrows)) if rows is None else set(rows)
    sel_cols = set(range(ncols)) if columns is None else set(columns)
    active_indices = [
        r * ncols + c for r in range(nrows) for c in range(ncols)
        if r in sel_rows and c in sel_cols
    ]
    if not active_indices:
        raise ValueError("empty subspace selection")

    ns_info = None
    if activations is not None:
        ns_info = ns_mod.compute_nullspace_projector(activations, threshold=nullspace_threshold)

    def _check_reward(val):
        r = float(val)
        if not math.isfinite(r):
            raise ValueError("reward_fn returned non-finite value: %r" % (val,))
        return r

    initial_reward = _check_reward(reward_fn(list(theta), shape))
    best_reward = initial_reward
    best_theta = list(theta)
    history = []

    pairs = population // 2 if antithetic else population
    for gen in range(generations):
        if workspace is not None:
            budget_mod.consume_eval(
                workspace,
                split="dev",
                count=population,
                label="es_tensor_gen_%d" % gen,
            )

        epsilons = []
        rewards = []
        gen_seeds = []
        for k in range(pairs):
            cand_seed = int(seed) * 1000003 + gen * 10007 + k
            gen_seeds.append(cand_seed)
            rng = random.Random(cand_seed)
            raw_noise = _sample_unit_noise(rng, len(active_indices))
            full_eps = [0.0] * len(theta)
            for idx, val in zip(active_indices, raw_noise):
                full_eps[idx] = val
            if ns_info is not None:
                full_eps = _project_flat_2d(full_eps, nrows, ncols, ns_info, nullspace_side)

            cand_pos = [t + sigma * e for t, e in zip(theta, full_eps)]
            r_pos = _check_reward(reward_fn(cand_pos, shape))
            epsilons.append(full_eps)
            rewards.append(r_pos)
            if r_pos > best_reward:
                best_reward = r_pos
                best_theta = cand_pos

            if antithetic:
                neg_eps = [-e for e in full_eps]
                cand_neg = [t + sigma * e for t, e in zip(theta, neg_eps)]
                r_neg = _check_reward(reward_fn(cand_neg, shape))
                epsilons.append(neg_eps)
                rewards.append(r_neg)
                if r_neg > best_reward:
                    best_reward = r_neg
                    best_theta = cand_neg

        norm_r, mean_r, std_r = _standardize(rewards)
        step_scale = lr / (population * sigma)
        if std_r > 1e-12:
            grad_est = [0.0] * len(theta)
            for nr, eps in zip(norm_r, epsilons):
                if nr == 0.0:
                    continue
                for j, e in enumerate(eps):
                    if e != 0.0:
                        grad_est[j] += nr * e
            theta = [t + step_scale * g for t, g in zip(theta, grad_est)]
            if ns_info is not None:
                # Re-project accumulated delta to eliminate floating-point drift.
                delta = [t - b for t, b in zip(theta, base_vals)]
                delta = _project_flat_2d(delta, nrows, ncols, ns_info, nullspace_side)
                theta = [b + d for b, d in zip(base_vals, delta)]

        cur_reward = _check_reward(reward_fn(list(theta), shape))
        if cur_reward > best_reward:
            best_reward = cur_reward
            best_theta = list(theta)

        history.append({
            "generation": gen,
            "mean_reward": mean_r,
            "std_reward": std_r,
            "max_reward": max(rewards),
            "center_reward": cur_reward,
            "best_so_far": best_reward,
            "seeds": gen_seeds,
        })

    final_theta = best_theta
    final_delta = [f - b for f, b in zip(final_theta, base_vals)]
    drift_after = None
    if activations is not None:
        delta_mat = [final_delta[r * ncols : (r + 1) * ncols] for r in range(nrows)]
        drift_after = ns_mod.preservation_drift(delta_mat, activations, side=nullspace_side)

    updated = bytearray()
    for val in final_theta:
        updated.extend(pack(val, meta["dtype"]))

    fp = fingerprint(source)
    with TemporaryDirectory(prefix=".nogd-es-") as work_str:
        blob = Path(work_str) / "evolved.bin"
        blob.write_bytes(updated)
        manifest = build_patch(
            source,
            output,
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
        "schema": "nogd.es.v1",
        "target": "tensor",
        "tensor": tensor,
        "shape": [nrows, ncols],
        "active_parameters": len(active_indices),
        "generations": generations,
        "population": population,
        "sigma": sigma,
        "lr": lr,
        "seed": seed,
        "antithetic": antithetic,
        "initial_reward": initial_reward,
        "final_reward": best_reward,
        "reward_gain": best_reward - initial_reward,
        "nullspace": ({k: v for k, v in ns_info.items() if k != "projector"} if ns_info else None),
        "preservation_drift": drift_after,
        "patch_sha256": manifest["patch_sha256"],
        "history": history,
    }
    write_json(Path(output) / "es-report.json", report)
    return {"manifest": manifest, "report": report}


def evolve_circuit(
    checkpoint_dir,
    output,
    reward_fn,
    *,
    generations=15,
    population=16,
    sigma=0.05,
    lr=0.1,
    seed=0,
    antithetic=True,
    nonzero_only=True,
    workspace=None,
    hypothesis="Zero-backprop Subspace ES polish of compiled circuit weights.",
):
    """Evolve continuous weights of a compiled `nogd.circuit.v1` checkpoint without backprop.

    `reward_fn(net)` receives a live `CompiledNetwork` loaded from candidate weights and
    returns a finite float reward. When `nonzero_only=True` (default), preserves the exact
    symbolic sparsity pattern of the compiled circuit.
    """
    if generations < 1 or population < 2:
        raise ValueError("generations must be >= 1 and population >= 2")
    if sigma <= 0.0 or lr <= 0.0:
        raise ValueError("sigma and lr must be > 0")
    if antithetic and population % 2 != 0:
        raise ValueError("population must be even when antithetic=True")

    source = Path(checkpoint_dir).resolve()
    out_path = Path(output).resolve()
    if out_path.exists() or out_path == source or source in out_path.parents or out_path in source.parents:
        raise ValueError("output must be a new directory disjoint from the source")
    inv = inventory(source)
    fp = fingerprint(source)
    index_tensors = set()
    cfg_path = source / "config.json"
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text())
        for layer in cfg.get("layers", ()):
            if layer.get("format") == "csr":
                for key in ("col_tensor", "rowptr_tensor", "gate_col_tensor", "gate_rowptr_tensor"):
                    name = layer.get(key)
                    if name:
                        index_tensors.add(name)
    tensor_names = sorted(t for t, m in inv.items() if m["dtype"] == "F32" and t not in index_tensors)
    if not tensor_names:
        raise ValueError("no F32 weight tensors found in circuit checkpoint")

    base_tensors = {name: unpack(tensor_bytes(source, name, inv), "F32") for name in tensor_names}
    active_map = []  # list of (tensor_name, flat_index)
    for name in tensor_names:
        vals = base_tensors[name]
        for idx, v in enumerate(vals):
            if not nonzero_only or v != 0.0:
                active_map.append((name, idx))
    if not active_map:
        raise ValueError("no active parameters to evolve in circuit checkpoint")

    theta = [base_tensors[name][idx] for name, idx in active_map]

    def _eval_vec(vec, scratch_dir):
        cand_dir = scratch_dir / "cand"
        if cand_dir.exists():
            shutil.rmtree(cand_dir)
        cand_dir.mkdir()
        for fname in fp["files"]:
            if not fname.endswith(".safetensors"):
                (cand_dir / fname).write_bytes((source / fname).read_bytes())
        mutated = {name: list(vals) for name, vals in base_tensors.items()}
        for (name, idx), val in zip(active_map, vec):
            mutated[name][idx] = float(val)
        header = {}
        payload = bytearray()
        for name in sorted(inv):
            meta = inv[name]
            if name in mutated:
                try:
                    raw = struct.pack("<" + "f" * len(mutated[name]), *mutated[name])
                except OverflowError as error:
                    raise ValueError("evolved circuit weight overflows float32") from error
            else:
                raw = tensor_bytes(source, name, inv)
            start = len(payload)
            payload.extend(raw)
            header[name] = {
                "dtype": meta["dtype"],
                "shape": list(meta["shape"]),
                "data_offsets": [start, len(payload)],
            }
        raw_header = json.dumps(header, separators=(",", ":")).encode()
        raw_header += b" " * (-len(raw_header) % 8)
        (cand_dir / "model.safetensors").write_bytes(
            struct.pack("<Q", len(raw_header)) + raw_header + bytes(payload)
        )
        r = float(reward_fn(CompiledNetwork(cand_dir)))
        if not math.isfinite(r):
            raise ValueError("reward_fn returned non-finite value: %r" % (r,))
        return r

    with TemporaryDirectory(prefix=".nogd-es-circuit-") as work_str:
        work = Path(work_str)
        initial_reward = _eval_vec(theta, work)
        best_reward = initial_reward
        best_theta = list(theta)
        history = []

        pairs = population // 2 if antithetic else population
        for gen in range(generations):
            if workspace is not None:
                budget_mod.consume_eval(
                    workspace,
                    split="dev",
                    count=population,
                    label="es_circuit_gen_%d" % gen,
                )
            epsilons = []
            rewards = []
            for k in range(pairs):
                rng = random.Random(int(seed) * 1000003 + gen * 10007 + k)
                eps = _sample_unit_noise(rng, len(theta))
                cand_pos = [t + sigma * e for t, e in zip(theta, eps)]
                r_pos = _eval_vec(cand_pos, work)
                epsilons.append(eps)
                rewards.append(r_pos)
                if r_pos > best_reward:
                    best_reward = r_pos
                    best_theta = cand_pos
                if antithetic:
                    neg = [-e for e in eps]
                    cand_neg = [t + sigma * e for t, e in zip(theta, neg)]
                    r_neg = _eval_vec(cand_neg, work)
                    epsilons.append(neg)
                    rewards.append(r_neg)
                    if r_neg > best_reward:
                        best_reward = r_neg
                        best_theta = cand_neg

            norm_r, mean_r, std_r = _standardize(rewards)
            if std_r > 1e-12:
                step_scale = lr / (population * sigma)
                grad_est = [0.0] * len(theta)
                for nr, eps in zip(norm_r, epsilons):
                    for j, e in enumerate(eps):
                        grad_est[j] += nr * e
                theta = [t + step_scale * g for t, g in zip(theta, grad_est)]

            cur_reward = _eval_vec(theta, work)
            if cur_reward > best_reward:
                best_reward = cur_reward
                best_theta = list(theta)
            history.append({
                "generation": gen,
                "mean_reward": mean_r,
                "std_reward": std_r,
                "max_reward": max(rewards),
                "center_reward": cur_reward,
                "best_so_far": best_reward,
            })

        mutated = {name: list(vals) for name, vals in base_tensors.items()}
        for (name, idx), val in zip(active_map, best_theta):
            mutated[name][idx] = float(val)
        operations = []
        for idx, name in enumerate(tensor_names):
            raw = struct.pack("<" + "f" * len(mutated[name]), *mutated[name])
            blob = work / ("circuit_%04d.f32" % idx)
            blob.write_bytes(raw)
            operations.append({
                "kind": "replace",
                "tensor": name,
                "file": str(blob),
                "sha256": sha(blob),
            })
        manifest = build_patch(
            source,
            output,
            {
                "source_sha256": fp["sha256"],
                "hypothesis": hypothesis,
                "operations": operations,
            },
        )

    report = {
        "schema": "nogd.es.v1",
        "target": "circuit",
        "nonzero_only": nonzero_only,
        "active_parameters": len(active_map),
        "generations": generations,
        "population": population,
        "sigma": sigma,
        "lr": lr,
        "seed": seed,
        "antithetic": antithetic,
        "initial_reward": initial_reward,
        "final_reward": best_reward,
        "reward_gain": best_reward - initial_reward,
        "patch_sha256": manifest["patch_sha256"],
        "history": history,
    }
    write_json(Path(output) / "es-report.json", report)
    return {"manifest": manifest, "report": report}


def es_demo(dest):
    """Self-verifying demo of Null-Space Subspace ES with zero backprop and exact rollback."""
    dest = new_directory(dest, Path(dest).parent / ".__never__")
    dest.mkdir(parents=True, exist_ok=False)
    base = dest / "base"
    base.mkdir()

    # 2x4 linear map W; preserved inputs span e0, e1; target task lives on e2, e3.
    w_init = [
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
    ]
    raw = struct.pack("<" + "f" * len(w_init), *w_init)
    header = {"linear.weight": {"dtype": "F32", "shape": [2, 4], "data_offsets": [0, len(raw)]}}
    raw_header = json.dumps(header, separators=(",", ":")).encode()
    raw_header += b" " * (-len(raw_header) % 8)
    (base / "model.safetensors").write_bytes(
        struct.pack("<Q", len(raw_header)) + raw_header + raw
    )
    write_json(base / "config.json", {"model_type": "nogd_es_demo"})

    preserved_activations = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [1.0, -1.0, 0.0, 0.0],
    ]
    # Target: W @ [0, 0, 1, 0]^T = [2.0, -1.0]^T and W @ [0, 0, 0, 1]^T = [-0.5, 1.5]^T
    target = {(0, 2): 2.0, (1, 2): -1.0, (0, 3): -0.5, (1, 3): 1.5}

    def reward(flat, shape):
        _, cols = shape
        err = sum((flat[r * cols + c] - val) ** 2 for (r, c), val in target.items())
        return -err

    res = evolve_tensor(
        base,
        dest / "patch",
        "linear.weight",
        reward,
        generations=40,
        population=20,
        sigma=0.15,
        lr=0.25,
        seed=42,
        activations=preserved_activations,
        hypothesis="Null-Space Subspace ES demo: learn target map on e2,e3 with zero drift on e0,e1.",
    )
    export_patch(base, dest / "patch", dest / "edited")
    export_patch(dest / "edited", dest / "patch", dest / "restored", reverse=True)
    rollback_ok = fingerprint(dest / "restored") == fingerprint(base)
    drift_ok = res["report"]["preservation_drift"]["frobenius"] < 1e-5
    improved = res["report"]["final_reward"] > res["report"]["initial_reward"] + 5.0
    summary = {
        "ok": rollback_ok and drift_ok and improved,
        "rollback_verified": rollback_ok,
        "initial_reward": res["report"]["initial_reward"],
        "final_reward": res["report"]["final_reward"],
        "reward_gain": res["report"]["reward_gain"],
        "preservation_drift": res["report"]["preservation_drift"],
        "nullspace": res["report"]["nullspace"],
        "base": str(base),
        "patch": str(dest / "patch"),
        "edited": str(dest / "edited"),
    }
    write_json(dest / "es-demo-report.json", summary)
    return summary
