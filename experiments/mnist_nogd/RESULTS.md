# MNIST Hybrid Weight-Space Programming Results

Final sealed official MNIST test evaluation (executed strictly through `nogd.circuit.CompiledNetwork`):

- **Compiled network (`net/`):** `99.34%` (`9,934 / 10,000`, 66 errors)
- **All-zero baseline (`zero/`):** `9.80%` (`980 / 10,000`)
- **Shift robustness (`+/-3 px`):** `99.15%` (`1,983 / 2,000`)
- **Noise robustness (`Gaussian sigma = 25`):** `98.80%` (`1,976 / 2,000`)
- **`nogd.audit`:** `ok: true` (`tol=0.0` lockstep and boundaries, `pad_noise` locality, SHA-256 rollback, zero-ablation, CSR efficiency)

## 1. Iteration progression (`50k` fit -> `10k` dev, sealed test untouched)

| Iteration | Architecture | Dev accuracy (`10,000`) | Dev errors |
| --- | --- | ---: | ---: |
| Baseline 0 | All-zero compiled checkpoint (`zero/`) | `9.91%` | `9,009` |
| Baseline 1 | Single closed-form Ridge on raw `28 x 28` pixels (`784 -> 10`) | `86.87%` | `1,313` |
| Iter 1 | Bounding-box centering + sharpened 8-ori HOG + flood-fill holes/cavities (single Ridge) | `97.86%` | `214` |
| Iter 2 | Center-of-Mass alignment + fine `8 x 8` HOG + `4 x 4` k-means patch conv + 45 OvO specialists | `98.73%` | `127` |
| Iter 3 | MAX+AVG pooling + ZCA-whitened `5 x 5` & `3 x 3 x 8` macro conv + quartic Biweight RBF prototypes | `98.97%` | `103` |
| Iter 4 | Closed-form Active-Set L2-SVM + Dual-Radius Mahalanobis Biweight RBF + structured tournament combiner | `99.01%` | `99` |
| Final | 2-polarity ZCA `5 x 5` conv + `BRANCH` loop/open regime experts + 5x 1-px micro-shift augmented solve | `99.15%` | `85` |

## 2. Submodule diagnostics (`10,000` dev split)

Each named perceptron and prototype head is individually inspectable before compilation:

- 600 Mahalanobis style prototypes (`mahal_prototypes`, `nogd.assoc.v1`-compatible 1-NN): `97.66%`
- Routed regime experts (`BRANCH(is_loop_regime, loop_regime_expert, open_regime_expert)`): `98.91%` (`51.3%` loop / `48.7%` open)
- Global 10-class Active-Set L2-SVM (`global_expert`): `99.05%`
- 45 pairwise specialists (`pair_i_vs_j` raw tournament vote): `99.12%`
- Combined hybrid program (`mnist_hybrid_forward`): `99.15%`

Selected per-unit dev accuracies:
- Semantic attributes: `attr_narrow_1` (`99.87%`), `attr_bot_bar` (`99.80%`), `attr_open_left` (`99.59%`), `attr_bot_loop` (`99.58%`), `attr_top_bar` (`99.53%`), `attr_open_right` (`99.51%`), `attr_top_loop` (`99.34%`), `attr_loop_family` (`99.34%`).
- Confusable pairs: `pair_0_vs_6` (`99.95%`, 1 err), `pair_2_vs_7` (`99.90%`, 2 err), `pair_1_vs_7` (`99.86%`, 3 err), `pair_3_vs_8` (`99.80%`, 4 err), `pair_5_vs_8` (`99.79%`, 4 err), `pair_7_vs_9` (`99.76%`, 5 err), `pair_8_vs_9` (`99.70%`, 6 err), `pair_5_vs_6` (`99.68%`, 6 err), `pair_3_vs_5` (`99.59%`, 8 err), `pair_4_vs_9` (`99.43%`, 11 err).

## 3. Compiled checkpoint and audit verification

Compiled from all-zero tensors via `nogd.patch.v1` into `experiments/mnist_nogd/local/nogd-mnist/{zero,patch,net}`:

- **Schema:** `nogd.circuit.v1` (`compact=True, sparse=True` CSR)
- **Structure:** `36` layers, `51,718` units compacted to `15,203` slots (`71%` slot reduction), `775,793`–`776,018` nonzero F32 weights depending on CPU/BLAS tie-breaking (both independently reproduce `9,934 / 10,000`, all 10 per-class counts, and all 5 robustness counts; `0` F32-rounded weights, `0` non-F32 constants), `6.47 MB` (`6,467,904` bytes) tensor payload, `6.48 MB` (`6,478,288` bytes) `.safetensors` file, `9.12 MB` (`8.70 MiB`, `9,124,816` bytes) full `net/` directory
- **Compile time:** `5.04 s` (compilation step after CPU `SolverBank` fitting; full fit + compile + audit takes ~14 minutes on an Apple Silicon laptop)
- **Audit checks (`ok: true`; `train_and_compile.py` defaults to `120` lockstep / `40` boundary cases; pass `--lockstep-count 150 --boundary-count 60` to match the 150/60 table below):**
  - `check_zero_ablation`: `ok: true` (`0` nonzero tensors; live `zero/` = `10.00%` on `dev[0:1000]`, `9.80%` on sealed 10k test)
  - `check_rollback`: `ok: true` (exact SHA-256 restore `a6aee07dd4...`)
  - `check_lockstep` (`tol=0.0`): `ok: true` (`150` real MNIST images across all 10 classes, `0` mismatches)
  - `check_boundaries` (`tol=0.0`): `ok: true` (`60` blank/saturated/threshold-edge/shifted cases, `0` mismatches)
  - `check_locality`: `ok: true` (`75` perturbations on `pad_noise` index `784`, `0` violations)
  - Companion `nogd.assoc.v1` export (`600` rows x `160` key dim): `ok: true` (zero-ablation + SHA-256 rollback verified)

## 4. Sealed official test and robustness results

Executed strictly through pure-stdlib Python 3.9 `nogd.circuit.CompiledNetwork("experiments/mnist_nogd/local/nogd-mnist/net")` (`407.3 img/s` across 16 cores, `0` one-hot violations):

| Evaluation suite | Checkpoint | Accuracy | Correct / Total |
| --- | --- | ---: | ---: |
| Official sealed MNIST test | `zero/` | `9.80%` | `980 / 10,000` |
| Official sealed MNIST test | `net/` | `99.34%` | `9,934 / 10,000` (`66` errors) |
| Shifted `+/-1 px` | `net/` | `99.10%` | `1,982 / 2,000` |
| Shifted `+/-2 px` | `net/` | `99.10%` | `1,982 / 2,000` |
| Shifted `+/-3 px` | `net/` | `99.15%` | `1,983 / 2,000` |
| Gaussian noise (`sigma = 25`) | `net/` | `98.80%` | `1,976 / 2,000` |
| Gaussian (`sigma = 15`) + `2%` salt-and-pepper | `net/` | `98.00%` | `1,960 / 2,000` |

Per-class sealed test accuracy: `0: 99.80%`, `1: 99.74%`, `2: 99.22%`, `3: 99.60%`, `4: 99.29%`, `5: 98.88%`, `6: 99.06%`, `7: 99.12%`, `8: 99.38%`, `9: 99.21%`.
