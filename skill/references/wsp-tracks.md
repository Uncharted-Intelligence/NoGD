# Weight-Space Programming Tracks in NoGD

NoGD groups weight-space operations into five tracks:

| Track | Goal | Primary tools |
| --- | --- | --- |
| **READ** | Inspect and diagnose raw weights with zero forward passes | `inspect`, `tensor`, `graph`, `analyze {norms, svd, unembed, diff, audit-spectral, overlap}`, `quant inspect` |
| **FIX** | Surgically edit, merge, or steer checkpoints reversibly | `patch`, `rome`, `gabliterate`, `nullspace project`, `spectral {truncate, scale, clamp}`, `graft {diff-to-lora, apply-lora, transplant, slerp, ties-merge, dare, della, tsv-merge, rebasin, steer}`, `equiv {fold-norm, smooth}`, `quant edit`, `fp8-projection-zero`, `pipeline run`, `nogd.es` (`es-demo`), `teach`*, `nvfp4-*`* |
| **WRITE** | Compile circuits, hybrid perceptrons, and fact tables from zero | `nogd.circuit` (`circuit-demo`, `circuit-loop-demo`, `circuit-info`, `circuit-run`, `circuit-verify`, `circuit-viz`), `nogd.solve` (`solve-demo`, `solve-inspect`), `nogd.assoc` (`assoc`, `assoc-demo`) |
| **COMPRESS** | Extract task subnetworks, N:M sparsity, low-rank adapters, and compact CSR checkpoints | `prune {channels, atlas, nm, compact}`, `spectral truncate --randomized`, `graft diff-to-lora`, `compile_checkpoint(..., compact=True, sparse=True)` |
| **META** | Enforce reproducibility, replay gates, and evaluation budgets | `research {init, put, resume, verify, bundle-export, bundle-verify, bundle-import, budget ...}`, `blocks {capture, validate, gate, extract}`*, `atlas`*, `itemstats`, `doctor` |

*Commands marked with `*` require the optional inference extra (`pip install '.[inference]'`). Everything else runs on CPU with pure Python stdlib (`pip install '.[analysis]'` adds NumPy acceleration).

## Single-skill subnetwork extraction (`COMPRESS`)

1. Score channels with `analyze norms` (zero forward passes) or measure component ablation with `atlas MODEL --texts corpus.jsonl --output atlas.json`.
2. Build a reversible pruning patch via `prune channels` or `prune atlas` (or `prune nm --input-norms wanda.json` using `blocks extract wanda-norms`), and verify quality with `compare`.
3. Physically slice kept channels into a smaller standalone checkpoint with `prune compact`.

## Null-space Subspace ES (`FIX`)

When localization isolates a small subset of columns, rows, or compiled circuit weights, run `nogd.es.evolve_tensor(..., activations=K_0, workspace=ws)` or `nogd.es.evolve_circuit(...)` (demo: `nogd es-demo --output NEW_DIR`). Perturbations are antithetic, seed-reproducible, optionally null-space projected, budget-metered, and exported as a reversible `nogd.patch.v1`.

## Surgical LLM weight editing workflow (`READ` + `FIX`)

1. **Read weights first:** Run `analyze norms`, `analyze svd --randomized`, and `analyze unembed` to locate outlier channels or rank spikes without loading a GPU runtime.
2. **Extract activation geometry (optional):** Capture a panel with `blocks capture` and export vectors with `blocks extract {direction, activations, wanda-norms}`. Those files unwrap directly in `gabliterate`, `rome`, `nullspace project`, `graft steer --activations`, and `prune nm --input-norms`.
3. **Meter evaluations:** Initialize `research budget init WORKSPACE --max-evals 25 --max-sealed-evals 1` before running forward-pass comparisons.
4. **Apply and verify rollback:** Export with `apply`, inspect `analyze diff BASE EDITED`, and verify `revert` restores the source SHA-256.
