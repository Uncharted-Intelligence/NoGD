# Hybrid Python and Named Perceptrons (`nogd.solve`)

When a task requires fuzzy pattern recognition (pixels, shapes, noisy signals) that hand-written rules cannot cover cleanly, mix traceable Python geometry and routing with named closed-form perceptrons using `nogd.solve`.

Try the built-in CLI demo first:

```sh
RUN_DIR=$(mktemp -d)
nogd solve-demo --output "$RUN_DIR/solve"
nogd solve-inspect "$RUN_DIR/solve/net"
```

## 1. Decompose into named sub-tasks

Give every solved unit a clear name and narrow scope so it can be unit-tested before compilation:
- **Deterministic Python geometry:** alignment, edge/gradient filters, hole or cavity checks, ratios, and regime flags built from traceable ops.
- **Semantic attribute perceptrons:** narrow binary linear questions (`attr_top_loop`, `attr_open_left`, `is_citrus_peel`) solved independently in closed form.
- **Conditional routing (`BRANCH` / `MUX`):** explicit gates sending inputs to specialized experts (`BRANCH(is_loop_regime, loop_expert, open_expert)`).
- **Pairwise tie-breakers and prototypes:** binary specialists for confusable pairs (`pair_4_vs_9`) and `prototype_head` nearest-prototype banks (exportable to `nogd.assoc`).

## 2. Traceable ops and `PurityError`

Write the forward function once using `nogd.solve` primitives so the same Python function runs in float evaluation, bottom-up fitting, and symbolic tracing:

| Op | Meaning |
| --- | --- |
| `H(x)` | Strict step: `1.0` if `x > 0.0` else `0.0` |
| `R(x)` | ReLU: `max(0.0, x)` |
| `I(x)` | Linear copy / affine barrier |
| `G(gate, value)` | ReGLU: `max(0.0, gate) * value` |
| `MUL(a, b)` | Bilinear product `a * b` |
| `NOT`, `AND`, `OR` | Boolean gates over `{0, 1}` values |
| `MUX(cond, a, b)` / `BRANCH(cond, seq_a, seq_b)` | Conditional selection on `{0, 1}` gate `cond` |
| `LOOKUP(query, table)` | 2D parabolic hard-max table indexing |
| `ABS`, `MAX`, `MIN`, `CLAMP`, `ARGMAX` | Piecewise-linear helpers and one-hot `ARGMAX` |
| `solved_perceptron(name, features, out_dim=...)` | Inline named closed-form linear / ReLU / step perceptron |
| `prototype_head(name, features, num_prototypes=...)` | Inline named prototype similarity bank |

**Purity rules:** Do not branch with Python `if/else` on data values, do not call builtins (`abs`, `min`, `max`, `bool`, `float`) on traced values, and do not multiply two traced variables with `*` outside `MUL`/`G`. Violations raise `PurityError` during tracing.

## 3. Closed-form solving

Register each named unit in a `SolverBank` and call `fit_hybrid(program_fn, X_fit, y_fit, bank)`:
- **`solver="ridge"`:** Exact closed-form `(X^T X + lambda I)^{-1} X^T Y` in pure Python stdlib (with NumPy fast path when installed).
- **`solver="l2_svm"`:** Exact active-set L2-SVM margin solver, useful when easy far-away examples would skew an MSE Ridge hyperplane.
- **Bottom-up rounds:** `fit_hybrid` solves Stage-1 perceptrons, freezes them, and feeds their exact outputs into downstream combiners on subsequent rounds.
- **Dyadic F32 quantization:** Pass `quantize_bits=10` (or `f32_weights=True`) so every solved weight is exact in float32 (`f32_exact`), giving bit-exact `tol=0.0` lockstep between Python and compiled `.safetensors`.
- **Split discipline:** Fit only on `fit`, diagnose on `dev`, and evaluate on the sealed `test` split once at the end.

## 4. Unit-test each perceptron before compiling

Every solved model is stored in `bank.models[name]`:
- Pass the site's extracted feature matrix (not raw observations) to `bank[name].evaluate(site_features_dev, y_dev, task="binary")` or `bank[name].diagnose_errors(site_features_dev, y_dev)` to inspect per-unit accuracy, confusions, and top feature attributions.
- Fix weak features or sub-task splits directly before compiling.

## 5. Compile from zero and audit

```python
compiled = compile_hybrid(
    program_fn,
    input_names=input_names,
    bank=bank,
    dest=dest,
    input_specs=input_specs,
    compact=True,
    sparse=True,
    strict_f32=True,
)
audit = audit_hybrid(
    compiled,
    program_fn,
    bank,
    lockstep_observations=dev_sample,
    boundary_cases=edge_cases,
    locality_observations=dev_sample[:15],
    locality_indices=[pad_noise_idx],
    tol=0.0,
)
assert audit["ok"]
```

Note that `compile_hybrid` places the `compile_checkpoint` result under `compiled["compiled"]`, so load `CompiledNetwork(compiled["compiled"]["net"])` and compare against `CompiledNetwork(compiled["compiled"]["zero"])`.
