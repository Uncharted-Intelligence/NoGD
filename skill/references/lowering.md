# Plan to Weights Lowering (`nogd.circuit`)

Translate a validated scalar reference into an exact, reversible NoGD checkpoint using `nogd.circuit`.

## 1. Primitives

`Graph(inputs, memory=())` provides a constant unit `"one"` (`1.0`), all declared `inputs`, and all recurrent `memory` units. Each `g.add(...)` call appends one synchronous layer:

| Helper | Semantics | Typical use |
| --- | --- | --- |
| `H(**weights)` | `1.0` if `sum(w_i * x_i) > 0` else `0.0` | Strict inequalities and boolean gates |
| `R(**weights)` | `max(0.0, sum(w_i * x_i))` | Clamped magnitudes, hinge distances |
| `I(**weights)` | `sum(w_i * x_i)` | Linear combinations, counters, transport |
| `G(gate, value)` | `max(0.0, gate) * value` (ReGLU) | Intra-layer conditional muxes, gated updates |
| `MUL(left, right)` | `left * right` (bilinear) | Exact products inside a layer |
| `g.add_lookup(name, query, table)` | Hard-max 2D parabolic lookup over keys `(2j, -j^2)` | Static or dynamic table indexing |
| `AND(*pos, **neg)` | `H(one=0.5 - len(pos), ...)` | Conjunction over `{0, 1}` units (`neg=-1`) |
| `OR(*xs)` | `H(x1=1, x2=1, ...)` | Disjunction over `{0, 1}` units |
| `NOT(x)` | `H(one=0.5, **{x: -1})` | Negation over a `{0, 1}` unit |

## 2. Binary32 boundary rules (`<` vs `<=`)

`H(...)` evaluates a strict `> 0` threshold on `F32` weights:
- `x > t`: `H(x=1.0, one=-t)`
- `x >= t`: `H(x=1.0, one=-t + EPS)` (`nogd.circuit.EPS = 2**-20`, or `0.5` for integer inputs)
- `x < t`: `H(x=-1.0, one=t)`
- `x <= t`: `H(x=-1.0, one=t + EPS)` (or `t + 0.5` for integer inputs)

Always test boundary points (`t - eps`, `t`, `t + eps`) through the exported checkpoint with `nogd.audit.check_boundaries`.

## 3. Recurrent state and feedback latches

Declare persistent slots in `Graph(inputs, memory=(...))` and pass a matching `feedback` list to `compile_checkpoint`:
- **Direct copy:** `["unit"]` sets `next_mem = unit`.
- **Gated counter:** `["active", "next_count"]` sets `next_mem = active * next_count`.
- **State latch (mux):** `[["set_gate", "new_val"], ["hold_gate", "old_val"]]` sets `next_mem = set_gate * new_val + hold_gate * old_val` (keep `set_gate` and `hold_gate` mutually exclusive `{0, 1}` units).

## 4. Looped execution, compaction, and CSR sparse storage

- **Looped execution:** Pass `halt="done"` to `compile_checkpoint(...)` and run via `net.run_until_halt(obs, max_steps=...)` or `nogd circuit-run MODEL --input ... --max-steps N`. Freeze state and outputs once `done` fires so the circuit reaches a fixed point.
- **Liveness compaction (`compact=True`):** Reuses dead activation slots via greedy register allocation, reducing activation width without changing semantics.
- **CSR sparse storage (`sparse=True`):** Stores layer matrices as Compressed Sparse Row F32 safetensors (`.weight`, `.col`, `.rowptr`). Use `sparse=True` alongside `compact=True` for circuits with more than a few hundred units to avoid dense multi-GB files; keep `sparse=False` only for tiny toy graphs where dense inspection is simpler.
- **Symbolic tracing & hybrid perceptrons:** For large controllers or perception tasks, write traceable Python using `nogd.solve` primitives and compile with `nogd.solve.compile_hybrid`. See [hybrid-perceptrons.md](hybrid-perceptrons.md).

## 5. Zero-checkpoint patch and rollback

`compile_checkpoint(graph, outputs, dest, feedback=..., halt=..., compact=True, sparse=True, hypothesis=...)`:
1. Writes an all-zero baseline (`dest/zero/model.safetensors`).
2. Creates a reversible patch (`dest/patch/`) bound to `dest/zero`'s SHA-256.
3. Exports `dest/net/` and verifies that reversing `patch/` restores `zero/` byte-for-byte.
4. Always run evaluations through `CompiledNetwork(dest / "net")` or `nogd circuit-run`, never through Python equations directly.
