"""Domain-independent verification and fault-isolation audits for NoGD circuits.

Supports the three-step Plan -> Weights verification workflow:
  1. Weight translation checks (`check_boundaries`, `check_lockstep`)
  2. Structural & reversibility checks (`check_zero_ablation`, `check_rollback`)
  3. Locality / invariance checks (`check_locality`)
"""
from pathlib import Path
import json
from tempfile import TemporaryDirectory

from .checkpoint import export_patch, fingerprint, inventory, tensor_bytes, unpack, write_json
from .circuit import AND, EPS, G, I, OR, CompiledNetwork, Graph, H, NOT, compile_checkpoint


def _close(a, b, tol):
    if len(a) != len(b):
        return False
    return all(abs(float(x) - float(y)) <= tol for x, y in zip(a, b))


def _normalize_ref_result(result):
    """Accept either `outputs` or `(outputs, next_state)` from a reference fn."""
    if (
        isinstance(result, tuple)
        and len(result) == 2
        and isinstance(result[0], (list, tuple))
        and isinstance(result[1], (list, tuple))
    ):
        return tuple(result[0]), tuple(result[1])
    return tuple(result), None


def check_lockstep(
    network,
    reference_fn,
    trajectories,
    *,
    reset_fn=None,
    tol=1e-6,
    max_recorded=10,
):
    """Compare an exported `CompiledNetwork` against a scalar `reference_fn` tick-by-tick.

    `reference_fn(observation, state)` may return either `outputs` or
    `(outputs, next_state)`. Any mismatch indicates a weight-translation bug.
    """
    total_ticks = 0
    mismatches = 0
    recorded = []
    for traj_idx, trajectory in enumerate(trajectories):
        network.reset()
        if reset_fn is not None:
            reset_fn()
        for tick, obs in enumerate(trajectory):
            total_ticks += 1
            state_before = tuple(network.state)
            expected_out, expected_state = _normalize_ref_result(
                reference_fn(obs, state_before)
            )
            actual_out = network.step(obs)
            actual_state = tuple(network.state)
            out_ok = _close(actual_out, expected_out, tol)
            state_ok = expected_state is None or _close(actual_state, expected_state, tol)
            if not (out_ok and state_ok):
                mismatches += 1
                if len(recorded) < max_recorded:
                    recorded.append(
                        {
                            "trajectory": traj_idx,
                            "tick": tick,
                            "observation": list(obs),
                            "state_before": list(state_before),
                            "expected_outputs": list(expected_out),
                            "actual_outputs": list(actual_out),
                            **(
                                {
                                    "expected_state": list(expected_state),
                                    "actual_state": list(actual_state),
                                }
                                if expected_state is not None
                                else {}
                            ),
                        }
                    )
    executed = total_ticks > 0
    ok = executed and mismatches == 0
    return {
        "ok": ok,
        "executed": executed,
        "status": "ok" if ok else ("empty_input" if not executed else "mismatch"),
        "trajectories": len(trajectories),
        "ticks": total_ticks,
        "mismatches": mismatches,
        "first_mismatches": recorded,
    }


def check_boundaries(network, reference_fn, cases, *, tol=1e-6, max_recorded=20):
    """Evaluate targeted boundary `(observation, state)` cases against `reference_fn`.

    Designed to catch `<` vs `<=` off-by-one and float32 `EPS` threshold bugs
    directly on the exported safetensors checkpoint.
    """
    mismatches = 0
    failures = []
    for idx, case in enumerate(cases):
        if len(case) == 2 and isinstance(case[0], (list, tuple)) and isinstance(case[1], (list, tuple)):
            obs, state = case
        else:
            obs, state = case, (0.0,) * len(network.memory)
        expected_out, expected_state = _normalize_ref_result(reference_fn(obs, state))
        actual_out, actual_state = network.evaluate(obs, state)
        out_ok = _close(actual_out, expected_out, tol)
        state_ok = expected_state is None or _close(actual_state, expected_state, tol)
        if not (out_ok and state_ok):
            mismatches += 1
            if len(failures) < max_recorded:
                failures.append(
                    {
                        "case": idx,
                        "observation": list(obs),
                        "state": list(state),
                        "expected_outputs": list(expected_out),
                        "actual_outputs": list(actual_out),
                        **(
                            {
                                "expected_state": list(expected_state),
                                "actual_state": list(actual_state),
                            }
                            if expected_state is not None
                            else {}
                        ),
                    }
                )
    executed = len(cases) > 0
    ok = executed and mismatches == 0
    return {
        "ok": ok,
        "executed": executed,
        "status": "ok" if ok else ("empty_input" if not executed else "mismatch"),
        "cases": len(cases),
        "mismatches": mismatches,
        "failures": failures,
    }


def check_locality(
    network,
    observations,
    perturb_indices,
    values=(-1.0, 1.0, 100.0),
    *,
    state=None,
    tol=0.0,
    max_recorded=10,
):
    """Assert that perturbing irrelevant/offscreen input indices changes 0 outputs/states."""
    checked = 0
    violations = 0
    recorded = []
    base_state = (0.0,) * len(network.memory) if state is None else tuple(state)
    for obs_idx, obs in enumerate(observations):
        base_out, base_next = network.evaluate(obs, base_state)
        for index in perturb_indices:
            for val in values:
                checked += 1
                perturbed = list(obs)
                perturbed[index] = float(val)
                out, nxt = network.evaluate(perturbed, base_state)
                if not (_close(out, base_out, tol) and _close(nxt, base_next, tol)):
                    violations += 1
                    if len(recorded) < max_recorded:
                        recorded.append(
                            {
                                "observation_index": obs_idx,
                                "perturbed_index": index,
                                "perturbed_value": float(val),
                                "base_outputs": list(base_out),
                                "perturbed_outputs": list(out),
                                "base_state": list(base_next),
                                "perturbed_state": list(nxt),
                            }
                        )
    executed = checked > 0
    ok = executed and violations == 0
    return {
        "ok": ok,
        "executed": executed,
        "status": "ok" if ok else ("empty_input" if not executed else "violation"),
        "checked": checked,
        "violations": violations,
        "first_violations": recorded,
    }


def check_zero_ablation(zero_checkpoint):
    """Verify every weight tensor in `zero_checkpoint` is identically zero."""
    zero_checkpoint = Path(zero_checkpoint)
    inv = inventory(zero_checkpoint)
    nonzero_tensors = [
        name for name in sorted(inv) if any(tensor_bytes(zero_checkpoint, name, inv))
    ]
    zero_outputs_ok = True
    try:
        net = CompiledNetwork(zero_checkpoint)
        out, nxt = net.evaluate([1.0] * len(net.inputs))
        zero_outputs_ok = all(v == 0.0 for v in out) and all(v == 0.0 for v in nxt)
    except (ValueError, FileNotFoundError):
        # Non-circuit safetensors checkpoint; byte-level check still applies.
        pass
    return {
        "ok": (not nonzero_tensors) and zero_outputs_ok,
        "tensors": len(inv),
        "nonzero_tensors": nonzero_tensors,
        "zero_outputs_ok": zero_outputs_ok,
    }


def check_rollback(zero_checkpoint, net_checkpoint, patch_dir):
    """Verify reversing `patch_dir` on `net_checkpoint` restores `zero_checkpoint` byte-for-byte."""
    zero_fp = fingerprint(zero_checkpoint)
    net_fp = fingerprint(net_checkpoint)
    try:
        with TemporaryDirectory(prefix=".nogd-rollback-") as work:
            restored = Path(work) / "restored"
            export_patch(net_checkpoint, patch_dir, restored, reverse=True)
            restored_fp = fingerprint(restored)
    except (ValueError, FileNotFoundError) as error:
        return {
            "ok": False,
            "zero_sha256": zero_fp["sha256"],
            "net_sha256": net_fp["sha256"],
            "restored_sha256": None,
            "error": str(error),
        }
    return {
        "ok": restored_fp == zero_fp,
        "zero_sha256": zero_fp["sha256"],
        "net_sha256": net_fp["sha256"],
        "restored_sha256": restored_fp["sha256"],
    }


def verify_circuit(model, zero, patch):
    """Run zero-ablation, rollback, and efficiency verification for a compiled circuit."""
    zero_check = check_zero_ablation(zero)
    rollback_check = check_rollback(zero, model, patch)
    efficiency = check_efficiency(model)
    return {
        "ok": zero_check["ok"] and rollback_check["ok"],
        "zero_ablation": zero_check,
        "rollback": rollback_check,
        "efficiency": efficiency,
    }


def circuit_demo(dest):
    """Build, patch, rollback-check, and audit a tiny recurrent hysteresis controller."""
    dest = Path(dest)
    g = Graph(inputs=("signal", "noise"), memory=("latched",))
    # Hysteresis controller: turn on when signal >= 10, stay on while signal >= 5.
    # `noise` is an irrelevant input that must have zero effect (locality check).
    g.add(
        high=H(signal=1.0, one=-10.0 + EPS),
        stay=H(signal=1.0, one=-5.0 + EPS),
        idle=NOT("latched"),
    )
    g.add(
        trigger=AND("high", "idle"),
        hold=AND("latched", "stay"),
    )
    g.add(active=OR("trigger", "hold"))

    compiled = compile_checkpoint(
        g,
        outputs=("active",),
        dest=dest,
        feedback=(["active"],),
        hypothesis="Hysteresis controller: activate at signal >= 10, hold while signal >= 5.",
    )
    net = CompiledNetwork(compiled["net"])

    def reference(obs, state):
        signal = obs[0]
        latched = state[0] > 0.5
        active = 1.0 if ((not latched and signal >= 10.0) or (latched and signal >= 5.0)) else 0.0
        return (active,), (active,)

    trajectories = [
        [(0.0, 0.0), (9.0, 5.0), (10.0, -3.0), (7.0, 99.0), (5.0, 1.0), (4.0, 0.0), (8.0, 2.0)],
        [(12.0, 0.0), (5.0, 0.0), (4.9, 0.0), (9.9, 0.0), (10.0, 0.0)],
    ]
    boundary_cases = [
        ((x, 0.0), (s,))
        for s in (0.0, 1.0)
        for x in (4.0, 4.99, 5.0, 5.01, 9.99, 10.0, 10.01)
    ]

    report = {
        "compiled": compiled,
        "zero_ablation": check_zero_ablation(compiled["zero"]),
        "rollback": check_rollback(compiled["zero"], compiled["net"], compiled["patch"]),
        "boundaries": check_boundaries(net, reference, boundary_cases),
        "lockstep": check_lockstep(net, reference, trajectories),
        "locality": check_locality(
            net,
            observations=[(0.0, 0.0), (5.0, 0.0), (10.0, 0.0)],
            perturb_indices=[1],
        ),
    }
    report["ok"] = all(
        report[k]["ok"] for k in ("zero_ablation", "rollback", "boundaries", "lockstep", "locality")
    )
    write_json(dest / "audit-report.json", report)
    return report


def check_halting(
    network,
    cases,
    *,
    reference_fn=None,
    max_steps=256,
    check_stability=True,
    tol=1e-6,
    max_recorded=10,
):
    """Verify looped convergence within `max_steps`, optional oracle match, and fixed-point stability."""
    converged = 0
    unstable = 0
    mismatches = 0
    max_steps_used = 0
    failures = []

    for idx, case in enumerate(cases):
        if len(case) == 2 and isinstance(case[0], (list, tuple)) and isinstance(case[1], (list, tuple)):
            obs, init_state = case
        else:
            obs, init_state = case, None

        res = network.run_until_halt(obs, max_steps=max_steps, state=init_state)
        max_steps_used = max(max_steps_used, res["steps"])
        case_ok = True
        reasons = []

        if res["halted"]:
            converged += 1
        else:
            case_ok = False
            reasons.append("did_not_halt")

        if reference_fn is not None:
            expected_out, expected_state = _normalize_ref_result(
                reference_fn(obs, init_state) if init_state is not None else reference_fn(obs)
            )
            out_ok = _close(res["outputs"], expected_out, tol)
            state_ok = expected_state is None or _close(res["state"], expected_state, tol)
            if not (out_ok and state_ok):
                mismatches += 1
                case_ok = False
                reasons.append("oracle_mismatch")

        if check_stability and res["halted"]:
            next_out, next_state = network.evaluate(obs, res["state"])
            if not (_close(next_out, res["outputs"], tol) and _close(next_state, res["state"], tol)):
                unstable += 1
                case_ok = False
                reasons.append("unstable_after_halt")

        if not case_ok and len(failures) < max_recorded:
            failures.append(
                {
                    "case": idx,
                    "observation": list(obs),
                    "steps": res["steps"],
                    "halted": res["halted"],
                    "reason": res["reason"],
                    "outputs": list(res["outputs"]),
                    "state": list(res["state"]),
                    "failure_reasons": reasons,
                }
            )

    executed = len(cases) > 0
    ok = executed and converged == len(cases) and unstable == 0 and mismatches == 0
    return {
        "ok": ok,
        "executed": executed,
        "status": "ok" if ok else ("empty_input" if not executed else "failed"),
        "cases": len(cases),
        "converged": converged,
        "unstable": unstable,
        "mismatches": mismatches,
        "max_steps_used": max_steps_used,
        "failures": failures,
    }


def _csr_index_tensors(cfg):
    """Return the set of CSR structural index tensor names declared in a circuit config."""
    out = set()
    if not isinstance(cfg, dict) or cfg.get("schema") != "nogd.circuit.v1":
        return out
    for layer in cfg.get("layers", ()):
        if layer.get("format") == "csr":
            for key in ("col_tensor", "rowptr_tensor", "gate_col_tensor", "gate_rowptr_tensor"):
                name = layer.get(key)
                if name:
                    out.add(name)
    return out


def check_efficiency(checkpoint):
    """Report parameter-efficiency and compression metrics for a safetensors checkpoint."""
    checkpoint = Path(checkpoint)
    inv = inventory(checkpoint)
    cfg = None
    cfg_path = checkpoint / "config.json"
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text())
    index_tensors = _csr_index_tensors(cfg)

    total_params = 0
    weight_params = 0
    index_params = 0
    nonzero_params = 0
    total_bytes = 0
    unique_nonzero = set()
    for name in sorted(inv):
        meta = inv[name]
        raw = tensor_bytes(checkpoint, name, inv)
        total_bytes += len(raw)
        elems = meta["stored_elements"]
        total_params += elems
        if name in index_tensors:
            index_params += elems
            continue
        weight_params += elems
        if meta["dtype"] in ("BF16", "F16", "F32", "F64"):
            vals = unpack(raw, meta["dtype"])
            for v in vals:
                if v != 0.0:
                    nonzero_params += 1
                    unique_nonzero.add(v)
    sparsity = 1.0 - (nonzero_params / weight_params) if weight_params else 0.0
    report = {
        "ok": True,
        "tensors": len(inv),
        "total_parameters": total_params,
        "nonzero_parameters": nonzero_params,
        "sparsity": round(sparsity, 6),
        "unique_nonzero_weights": len(unique_nonzero),
        "total_bytes": total_bytes,
    }
    if cfg and cfg.get("schema") == "nogd.circuit.v1":
        report["layers"] = len(cfg.get("layers", []))
        report["compacted"] = bool(cfg.get("compacted", False))
        report["sparse"] = bool(cfg.get("sparse", False) or index_tensors)
        if report["sparse"]:
            report["weight_parameters"] = weight_params
            report["index_parameters"] = index_params
        if "slot_count" in cfg:
            report["slot_count"] = cfg["slot_count"]
    return report


def looped_demo(dest):
    """Build and audit a compact looped circuit with ReGLU gating, parabolic lookup, and halting."""
    dest = Path(dest)
    table = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
    g = Graph(inputs=("n", "noise"), memory=("step", "acc", "halted"))
    g.add_lookup("val", query="step", table=table)
    g.add(
        running=NOT("halted"),
        reached=H(step=1.0, n=-1.0, one=0.5),
    )
    g.add(
        add_val=G("running", "val"),
        done=OR("halted", "reached"),
    )
    g.add(
        next_acc=I(acc=1.0, add_val=1.0),
        advance=NOT("done"),
    )
    g.add(
        next_step=I(step=1.0, advance=1.0),
    )

    compiled = compile_checkpoint(
        g,
        outputs=("next_acc",),
        dest=dest,
        feedback=(["next_step"], ["next_acc"], ["done"]),
        halt="done",
        compact=True,
        hypothesis="Looped parabolic-lookup accumulator: sum 2^k for k=0..n and halt at fixed point.",
    )
    net = CompiledNetwork(compiled["net"])

    def oracle(obs):
        n = max(0, min(len(table) - 1, int(round(obs[0]))))
        return (float(sum(table[: n + 1])),)

    cases = [(float(n), float(n * 7 - 3)) for n in range(len(table))]
    report = {
        "compiled": compiled,
        "zero_ablation": check_zero_ablation(compiled["zero"]),
        "rollback": check_rollback(compiled["zero"], compiled["net"], compiled["patch"]),
        "halting": check_halting(net, cases, reference_fn=oracle, max_steps=16, check_stability=True),
        "locality": check_locality(
            net,
            observations=[(0.0, 0.0), (2.0, 0.0), (5.0, 0.0)],
            perturb_indices=[1],
        ),
        "efficiency": check_efficiency(compiled["net"]),
    }
    report["ok"] = all(
        report[k]["ok"] for k in ("zero_ablation", "rollback", "halting", "locality", "efficiency")
    )
    write_json(dest / "audit-report.json", report)
    return report
