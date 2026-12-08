# Design Note: Hybrid Weight-Space Programming on MNIST

> **Historical note:** This document is the pre-implementation architecture plan. During dev iteration, bounding-box centering was replaced by Center-of-Mass alignment, 2nd-order scattering was replaced by 8-orientation HOG + 2-layer ZCA-whitened k-means patch convolutions + Dual-Radius Mahalanobis Quartic Biweight RBF prototypes, and Ridge experts were upgraded to closed-form Active-Set L2-SVM with a structured tournament combiner. See [`RESULTS.md`](RESULTS.md) and [`model.py`](model.py) for the final `99.34%` implementation.

## 1. Motivation

In `experiments/mario/` and `experiments/icy_tower/`, exact world kinematics allow compiling hand-authored symbolic Python into `nogd.circuit.v1` weights. Handwritten digit recognition (`28 x 28` raw grayscale pixels -> `{0..9}`) has real visual structure (alignment, strokes, corners, enclosed loops vs open cavities), but handwriting variation makes pure hand-coded pixel thresholds brittle.

Hybrid Weight-Space Programming (`nogd.solve`) keeps the interpretable structure while handling fuzzy boundaries without gradient descent:
1. **Interpretable Python geometry:** Alignment, oriented edge filters, cellular-automaton hole/cavity detection, and explicit `MUX`/`BRANCH` routing.
2. **Inline closed-form `solved_perceptron` and `prototype_head` units:** Narrow, named sub-tasks solved bottom-up in closed form (regularized least squares / L2-SVM and style prototype centroids).
3. **Unified compilation:** The entire hybrid program compiles from all-zero tensors via a reversible `nogd.patch.v1` bundle into one `nogd.circuit.v1` CSR checkpoint (`compact=True, sparse=True`).

## 2. Visual decomposition of handwritten digits

| Digit | Primary topological and geometric cues | Confusable pairs |
| --- | --- | --- |
| 0 | Single large central enclosed loop, symmetric walls, smooth arches | `0 vs 6`, `0 vs 8`, `0 vs 9` |
| 1 | Tall narrow box, single vertical or tilted stroke, no holes | `1 vs 7`, `1 vs 2`, `1 vs 4` |
| 2 | Upper-left open bay, top arch, diagonal slash down-left, flat base bar | `2 vs 7`, `2 vs 3`, `2 vs 8` |
| 3 | Two left-open bays, right double curve, three vertical crossings | `3 vs 5`, `3 vs 8`, `3 vs 2` |
| 4 | Open or triangular top, vertical right stem, middle crossbar, lower-right leg | `4 vs 9`, `4 vs 7`, `4 vs 1` |
| 5 | Flat top bar, upper-left drop, upper-right and lower-left bays, bottom curve | `5 vs 3`, `5 vs 6`, `5 vs 8`, `5 vs 9` |
| 6 | Bottom enclosed loop, upper stem leaning left, upper-right open bay | `6 vs 0`, `6 vs 5`, `6 vs 8` |
| 7 | Flat top bar, sharp upper-right corner, diagonal stroke down-left, no loops | `7 vs 9`, `7 vs 1`, `7 vs 2`, `7 vs 4` |
| 8 | Two enclosed holes (upper and lower) separated by a pinched waist | `8 vs 3`, `8 vs 5`, `8 vs 9`, `8 vs 6`, `8 vs 0` |
| 9 | Top enclosed loop, descending right stem, no bottom loop | `9 vs 4`, `9 vs 7`, `9 vs 8`, `9 vs 0` |

## 3. Initial architecture outline

- **Inputs (785 floats):** `px_0_0 .. px_27_27` (`784` raw intensities in `[0, 255]`) plus `pad_noise` (index 784, unreferenced locality probe).
- **Stage 0 (alignment):** In-circuit recentering onto a canonical `24 x 24` canvas for shift and noise invariance.
- **Stage 1 (visual features):** Multi-scale intensity pyramid, oriented edge filters, and feed-forward border flood-fill hole and open-cavity detectors.
- **Stage 2 (named closed-form units):**
  - Binary semantic attribute perceptrons (loops, bars, open bays, narrow stem)
  - Per-digit style prototype heads (`prototype_head`, `nogd.assoc`-compatible)
  - Explicit `BRANCH`/`MUX` routing between loop-regime and open-regime experts, paired with a global expert
  - All 45 pairwise binary specialists (`pair_i_vs_j`), each fitted solely on class `i` vs class `j`
  - Final combiner and compiled transitive pairwise `ARGMAX` emitting 10 one-hot outputs

## 4. Exact dyadic quantization

Raw pixels lie on the integer grid (`q = 0`), geometric filters use exact power-of-2 / dyadic constants, and solved perceptron weights are quantized to exact dyadic fractions `round(w * 2^q) / 2^q` (`0` F32-rounded weights). All float64 dot products remain exact (`< 2^52`), giving bit-identical `tol=0.0` lockstep between Python and compiled `.safetensors`.

## 5. Split protocol

- **Fit (50,000 images):** First 50,000 official training images for solving perceptrons and prototypes.
- **Dev (10,000 images):** Remaining 10,000 training images (`50,000..59,999`) for confusion diagnostics, attribution inspection, and architecture iteration.
- **Sealed test (10,000 images):** Official MNIST test set, held out until final compilation and evaluated once through `nogd.circuit.CompiledNetwork`.

## 6. Verification targets

1. Compare compiled `net/` against all-zero `zero/` (~10%) and a single raw-pixel closed-form Ridge head (~86%).
2. Pass the full `nogd.audit` suite (`check_zero_ablation`, `check_rollback`, `check_lockstep` at `tol=0.0`, `check_boundaries` at `tol=0.0`, `check_locality`, `check_efficiency`).
3. Keep all unit tests in `tests/` green alongside `tests/test_solve.py`.
