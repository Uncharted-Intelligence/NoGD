# Plan Design for NoGD Compilation

Before lowering anything into weights, design a generalizable plan and lock down the evaluation protocol.

## 1. Local, invariant observations

- Expose only local, task-relevant features (relative offsets, velocities, bounded sensor readings, local flags).
- Never pass global IDs, stage indices, filenames, or hidden/offscreen state into the network.
- Reserve an unused probe slot (for example `pad_noise`) and verify zero sensitivity later with `nogd.audit.check_locality`.

## 2. Sealed test split and generalization proxies

- Split evaluation cases into **dev** and **sealed test** before iterating on the plan.
- Never inspect, tune on, or add special cases for sealed test inputs.
- Add generalization proxies on dev to expose brittle thresholds early:
  - **Shifted timings / delayed starts:** start the controller at varied offsets.
  - **Perturbed inputs:** shift positions, scales, or noise within domain bounds.
  - **Minimal contrast pairs:** paired states differing in one decisive feature that require opposite actions.

## 3. Independent scalar reference (`reference.py`)

- Write a plain Python scalar reference (`reference(observation, state) -> (outputs, next_state)`) before compiling to weights.
- Keep `reference.py` independent of `nogd.circuit` so it acts as an oracle during lockstep verification.
- Tie every rule to a clear physical or logical invariant rather than a memorized case.
