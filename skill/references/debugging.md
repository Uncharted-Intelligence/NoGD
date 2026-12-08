# Fault Isolation and Auditing (`nogd.audit`)

When a compiled network fails on a dev case, isolate the cause in strict order so you do not mistake a weight-translation bug for a plan or feature bug.

## Step 1: Weight translation check

Compare the exported `CompiledNetwork` directly against the scalar `reference.py`:
1. **Boundary sweeps (`check_boundaries`):** Probe values around every threshold (`t - 1`, `t`, `t + 1` or `t +/- eps`) across relevant memory states to catch `<` vs `<=` off-by-one and float32 `EPS` mistakes.
2. **Lockstep check (`check_lockstep`):** Step the exported checkpoint and `reference.py` side by side on recorded trajectories.
   - If `mismatches > 0`, stop and fix the `Graph` lowering (wrong sign, missing negation, `EPS` margin, or feedback wiring) until `mismatches == 0`.
   - If `mismatches == 0`, the weights match the plan. Move to Step 2.

## Step 2: Observation, plan, and per-perceptron check

With `mismatches == 0`, inspect the failing trace:
- Check the observations, recurrent memory state, and outputs right before failure.
- Separate observation bugs (missing, clipped, or misaligned features) from plan logic bugs (correct observation, wrong action or timing).
- For hybrid perceptron models (`nogd.solve`), unit-test each named perceptron on its site's dev feature matrix with `bank[name].evaluate(site_X_dev, y_dev)` and `bank[name].diagnose_errors(...)` to see which specific attribute, regime expert, or pairwise specialist misfired.
- Fix the defect in `reference.py` or the feature/perceptron definition, re-compile, and re-run Step 1.

## Step 3: Structural, halting, locality, and efficiency audit

Before accepting a revision:
1. **Zero ablation (`check_zero_ablation`):** Confirm `zero/` has all-zero weight bytes and emits all-zero outputs.
2. **Rollback (`check_rollback` / `nogd circuit-verify`):** Confirm reversing `patch/` on `net/` restores `zero/` byte-for-byte.
3. **Halting (`check_halting`):** For looped circuits, verify every case halts within `max_steps`, matches the reference, and stays unchanged if stepped one extra tick after halting.
4. **Locality (`check_locality`):** Perturb irrelevant or unused input slots and confirm `0` output or state changes.
5. **Efficiency (`check_efficiency` / `nogd circuit-info`):** Track `nonzero_parameters`, CSR `index_parameters`, `unique_nonzero_weights`, `sparsity`, and compacted `slot_count`.
6. **Budget discipline:** Check `nogd research budget status WORKSPACE` before spending dev or sealed evaluations.
