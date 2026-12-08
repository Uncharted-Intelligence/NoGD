# MNIST Handwritten Digits with Hybrid Weight-Space Programming (`nogd.solve`)

This experiment classifies raw `28 x 28` MNIST digits by combining traceable Python geometry and routing with named closed-form Ridge and iterative Active-Set L2-SVM perceptrons (`nogd.solve`), compiled from all-zero tensors into one sparse `.safetensors` checkpoint (`6.47 MB` / `6,467,904` bytes tensor payload, `6.48 MB` `.safetensors` file, `9.12 MB` / `8.70 MiB` full `net/` directory including `config.json`).

It reaches **99.34%** (`9,934 / 10,000`, 66 errors; `980 / 10,000` on the all-zero `zero/` baseline) on the official 10,000-image MNIST test split with no gradient descent, backpropagation, or GPU training (independently reproduced on CPU).

## How it works

1. **Traceable Python geometry and routing (`features.py`, `model.py`):** In-circuit center-of-mass alignment, sharpened 8-orientation HOG edges, cellular-automaton hole and cavity detection, ZCA-whitened patch convolutions, and an explicit `BRANCH(is_loop_regime, loop_regime_expert, open_regime_expert)` router.
2. **Named closed-form perceptrons (`nogd.solve`):** Individual linear subproblems solved directly on CPU via exact Ridge and capped iterative Active-Set L2-SVM (closed-form Ridge on the active support set). Every unit has a clear name and can be unit-tested on its own: semantic visual attributes (`attr_top_loop`, `attr_bot_loop`, `attr_open_left`, `attr_top_bar`, etc.), 45 pairwise specialists (`pair_4_vs_9`, `pair_3_vs_8`, ...), routed regime experts, and 600 Mahalanobis style prototypes.
3. **One compiled `.safetensors` checkpoint (`nogd.circuit.v1`):** After CPU fitting finishes, `compile_hybrid` compiles the entire program from all-zero weights (`zero/`) into one reversible CSR checkpoint (`net/`, 36 layers, 15,203 compacted slots, ~776k nonzero F32 weights, `6.47 MB` tensor payload) in ~5 seconds on CPU and passes `nogd.audit` with `0` lockstep mismatches at `tol=0.0`.

## Results

Full iteration log, per-perceptron dev diagnostics, and per-class scores are in [`RESULTS.md`](RESULTS.md). Robustness probes run on the first 2,000 official test images (matched unperturbed subset baseline: `1,982 / 2,000` = `99.10%`):

| Evaluation (`nogd.circuit.CompiledNetwork`) | Checkpoint | Accuracy | Correct / Total |
| --- | --- | ---: | ---: |
| Official MNIST test split | `zero/` (all zeros) | `9.80%` | `980 / 10,000` |
| Official MNIST test split | `net/` (compiled) | `99.34%` | `9,934 / 10,000` |
| Unperturbed subset (first 2,000 test images) | `net/` | `99.10%` | `1,982 / 2,000` |
| Shifted `+/-3 px` robustness | `net/` | `99.15%` | `1,983 / 2,000` |
| Gaussian noise (`sigma = 25`) | `net/` | `98.80%` | `1,976 / 2,000` |

## Reproduce from scratch

`data.py` downloads the official MNIST IDX files into `experiments/mnist_nogd/local/data/` on first run and verifies their SHA-256 checksums. Fitting (`train_and_compile.py`) uses `numpy` on CPU; compiled inference (`eval_sealed.py`) runs in pure Python stdlib.

```sh
# 1. Run core nogd.solve unit tests (zero third-party dependencies)
python3 -m unittest discover -s tests -p "test_solve.py" -v

# 2. Try the built-in zero-dependency CLI demo
RUN_DIR=$(mktemp -d)
nogd solve-demo --output "$RUN_DIR/solve"

# 3. Fit all named perceptrons on CPU, compile from zero, and run nogd.audit
python -m pip install '.[analysis]'
python3 experiments/mnist_nogd/train_and_compile.py

# 4. Evaluate strictly through compiled .safetensors weights on the sealed 10,000-image test set
python3 experiments/mnist_nogd/eval_sealed.py
```

## Files

- [`PLAN.md`](PLAN.md): Historical pre-implementation design note and split protocol (`50k` fit / `10k` dev / sealed `10k` test).
- [`RESULTS.md`](RESULTS.md): Iteration progression, per-perceptron diagnostics, audit results, and per-class test accuracy.
- [`data.py`](data.py): Pure-stdlib MNIST IDX downloader with SHA-256 checksum verification and a `allow_sealed=True` guard on the test split.
- [`features.py`](features.py): Traceable center-of-mass alignment, oriented edges, and flood-fill hole/cavity geometry.
- [`model.py`](model.py): Hybrid Python + named closed-form perceptron classifier (`mnist_hybrid_forward`).
- [`train_and_compile.py`](train_and_compile.py): Fits the `SolverBank`, compiles from zero into `local/nogd-mnist/{zero,patch,net}`, and runs `nogd.audit`.
- [`eval_sealed.py`](eval_sealed.py): Evaluates `zero/` and `net/` strictly via `nogd.circuit.CompiledNetwork` on the sealed test set and shift/noise suites.
- [`baselines.py`](baselines.py): Raw-pixel closed-form Ridge baseline (`86.87%` dev).
- [`render_video.py`](render_video.py): Renders a visualization video directly from `CompiledNetwork` (requires Pillow and ffmpeg).
