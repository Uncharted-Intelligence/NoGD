# NoGD (`!GD`)

NoGD (`!GD`, CLI command `nogd`) is an Apache-2.0 toolkit for **weight-space programming**: inspecting `.safetensors` checkpoints directly on CPU, editing or merging weights without gradient descent, compiling Python logic and closed-form perceptrons into `.safetensors` weights from all zeros, and reversing patched edits byte-for-byte.

See [how we programmed neural networks without gradient descent](https://www.unchartedintelligence.ai/blog/nogd), from handwritten digit recognition to playing Super Mario Bros.

## How the pieces fit together

NoGD covers three main workflows over the same `.safetensors` format and SHA-256 patch contract:

1. **Direct checkpoint surgery (pure Python stdlib):** Read tensor slices, norms, singular values, unembedded vocab tokens, and diffs without loading a GPU runtime. Edit weights with ROME/MEMIT, Gabliteration, AlphaEdit null-space projection, SVD editing, LoRA extraction, model merging (SLERP, TIES, DARE, DELLA, TSV-Merge, Git Re-Basin), contrastive steering, pruning, equivalence transforms, quantized FP8/INT8 editing, or subspace evolution strategies. Every patch-emitting edit exports a SHA-256 bundle so `nogd revert` restores the exact original bound files (including nested sidecars such as `additional_chat_templates/` and stacked reversals). Physical compaction (`nogd prune compact`) emits a new standalone checkpoint instead of a patch.
2. **Compiling models from all-zero weights (pure Python stdlib):** Write deterministic controllers (`nogd.circuit`), hybrid Python + named closed-form perceptrons (`nogd.solve`), or sparse key-value tables (`nogd.assoc`), then compile them from an all-zero baseline into sparse CSR `.safetensors` checkpoints with lockstep, boundary, locality, halting, and rollback audits (`nogd.audit`).
3. **Local LLM probing and experimental fact teaching (optional PyTorch + Transformers, Python 3.10+):** Run deterministic evaluations (`nogd run`, `nogd compare`), activation interventions (`nogd probe`, `nogd atlas`, `nogd blocks`), activation extraction into WSP formats (`nogd blocks extract`), and experimental closed-form fact editing on unquantized Qwen3 checkpoints (`nogd teach`).

## Benchmark results in this repo

Compiled checkpoints require both `model.safetensors` and `config.json` (run via `nogd.circuit.CompiledNetwork`) along with each experiment's host-side observation encoder.

- **MNIST handwritten digits (independently reproduced on CPU):** Combined traceable Python geometry and routing with named closed-form Ridge and iterative Active-Set L2-SVM perceptrons (`nogd.solve`) into one `.safetensors` checkpoint (`6.47 MB` tensor payload, `6.48 MB` `.safetensors` file, `9.12 MB` / `8.70 MiB` full `net/` directory). Reaches **99.34%** (`9,934 / 10,000`, `980 / 10,000` on the all-zero baseline) on the official 10,000-image MNIST test split. See [experiments/mnist_nogd/README.md](experiments/mnist_nogd/README.md).
- **Super Mario Bros. (NES) (compiler reproducible on CPU; live gameplay maintainer-reported):** Compiled from all-zero weights (`4.15 MB` tensor payload, `4.84 MB` `.safetensors` file, `21.7 MB` / `20.7 MiB` full `net/` directory; 283 host-supplied viewport-clipped observation features, no level IDs or global coordinates). Maintainer-reported emulator runs cleared **32/32** official stages (`0/32` on the zero baseline), **84/128** delayed openings, and **48/55 (87.3%)** declared-solvable generated levels (**48/60 = 80.0%** across all 60 generated proposals), with `0 / 52,770` lockstep mismatches across 18 recorded stages. See [experiments/mario/README.md](experiments/mario/README.md).
- **Icy Tower v1.5.1 (compiler & offline simulator reproducible on CPU; live gameplay maintainer-reported):** Compiled from all-zero weights (`2.07 MB` / `1.97 MiB` tensor payload, `2.33 MB` `.safetensors` file, `5.62 MB` / `5.36 MiB` full `net/` directory; 40 host-supplied live features). Across 8 maintainer-reported live runs on `icytower15.exe` (`50 Hz` game clock), median height was **Floor 639** (peaking at **Floor 1,008** in episode B2 with driver-computed score `44,717` and combo `73`; peak driver-computed score **51,425** and **131-floor** combo in episode A4 at Floor 836; `Floor 0` on the zero baseline; `~4.1 ms` median step time / `245 Hz` reciprocal step latency; `0 / 72,262` offline replay lockstep mismatches). See [experiments/icy_tower/README.md](experiments/icy_tower/README.md).

## Install

NoGD `0.3.0` is currently distributed **from source only** (not yet published on PyPI). Core weight inspection, patching, merging, pruning, compilation, and auditing require Python 3.9+ and zero third-party packages.

```sh
git clone https://github.com/Uncharted-Intelligence/NoGD.git
cd NoGD
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
nogd --version
nogd doctor --format human
```

### Optional extras

| Install command (from checkout) | Python | Packages added | Enables |
| --- | --- | --- | --- |
| `pip install .` | 3.9+ | None (Python stdlib only) | `inspect`, `tensor`, `graph`, `analyze`, `patch`, `apply`, `revert`, `rome`, `gabliterate`, `nullspace`, `spectral`, `graft`, `prune`, `equiv`, `quant`, `fp8-projection-zero`, `pipeline`, `circuit-*`, `solve-*`, `assoc`, `es-demo`, `research`, `itemstats`, `schema`, `search`, `skill`, `doctor`, `toy` |
| `pip install '.[analysis]'` | 3.9+ | `numpy>=1.24` | Vectorized CPU linear-algebra fast paths for SVD, ROME, null-space projection, `nogd.solve`, `architecture_patch`, and MNIST fitting |
| `pip install '.[inference]'` | 3.10+ | `numpy`, `torch>=2.4`, `transformers>=4.45`, `safetensors>=0.4` | Local LLM commands: `run`, `probe`, `compare`, `atlas`, `blocks`, `teach`, `nvfp4-read`, `nvfp4-head-scale` |
| `pip install '.[dev]'` | 3.9+ | `numpy`, `pytest` | Development and test tooling |

### Support matrix

| Capability | Tested in CI (`ubuntu-24.04`) | Maintainer-verified | Notes / Scope |
| --- | --- | --- | --- |
| Core CLI & Python API (stdlib + NumPy) | Python 3.9, 3.11, 3.12 (`test-stdlib-and-numpy`, `build-and-verify-distributions`) | macOS arm64 (3.9–3.14) | Pure stdlib wheel + unpacked sdist tested outside checkout; Windows guarded (`fcntl` fallback), not yet in CI |
| Optional `[inference]` (`run`, `probe`, `atlas`, `blocks`, `teach`, `nvfp4-*`) | Not in CI | macOS arm64 & Linux (Python 3.10–3.12) | Requires Python 3.10+ and local unquantized `.safetensors` checkpoints (`teach` is experimental) |
| Agent skill (`nogd skill`) | `skill_check` + wheel install/check in CI | Codex (`$CODEX_HOME/skills/nogd`) | Tested on Codex; pass `--destination PATH` elsewhere (untested on other agent hosts) |
| Experiments (`experiments/`) | Asset-free unit/sandbox tests in CI | Full CPU MNIST & game builds | Checkout-only (not shipped in wheel/sdist); live ROM/game binaries are operator-supplied |
| Resident vLLM workers (`nogd/workers/`) | Not in CI | Internal prototype only | **Experimental / unsupported** in this preview |

## Try it in 60 seconds

### CLI (works from any installed wheel or checkout)

```sh
RUN_DIR=$(mktemp -d)

# 1. Inspect a small fixture, patch one weight, write an interactive graph HTML, and verify rollback
nogd demo --output "$RUN_DIR/demo"
nogd tensor "$RUN_DIR/demo/base" model.layers.0.mlp.down_proj.weight --count 2
nogd tensor "$RUN_DIR/demo/candidate" model.layers.0.mlp.down_proj.weight --count 2

# 2. Compile a looped circuit, a hybrid perceptron model, an associative memory, and an ES update from zero
nogd circuit-loop-demo --output "$RUN_DIR/looped"
nogd solve-demo --output "$RUN_DIR/solve"
nogd assoc-demo --output "$RUN_DIR/assoc"
nogd es-demo --output "$RUN_DIR/es"

# 3. Inspect and execute the compiled circuit directly from its .safetensors weights
nogd circuit-info "$RUN_DIR/looped/net"
nogd circuit-run "$RUN_DIR/looped/net" --input '{"n": 3, "noise": 0}' --max-steps 8
```

From a source checkout, you can also run the 6-track CPU benchmark (`~0.2s`, pure stdlib):

```sh
python3 benchmarks/wsp_benchmark.py
```

`nogd demo` writes a self-contained graph explorer at `$RUN_DIR/demo/index.html` you can open in any browser.

### Python

Core symbols are lazily exposed at the top level of `nogd` without pulling in PyTorch or NumPy:

```python
import tempfile
from pathlib import Path
import nogd
from nogd.circuit import AND, EPS, H, NOT, OR

g = nogd.Graph(inputs=("signal", "noise"), memory=("latched",))
g.add(high=H(signal=1.0, one=-10.0 + EPS), stay=H(signal=1.0, one=-5.0 + EPS), idle=NOT("latched"))
g.add(trigger=AND("high", "idle"), hold=AND("latched", "stay"))
g.add(active=OR("trigger", "hold"))

out_dir = Path(tempfile.mkdtemp()) / "hysteresis"
compiled = nogd.compile_checkpoint(g, outputs=("active",), dest=out_dir, feedback=(["active"],))
net = nogd.CompiledNetwork(compiled["net"])

print(net.evaluate([12.0, 0.0], [0.0]))  # -> ((1.0,), (1.0,))
print(net.evaluate([6.0, 99.0], [1.0]))  # -> ((1.0,), (1.0,))
print(nogd.verify_circuit(compiled["net"], compiled["zero"], compiled["patch"])["ok"])  # -> True
```

See [docs/python-api.md](docs/python-api.md) for Python examples across every module.

## Command map

- **Inspect (`READ`):** `inspect`, `tensor`, `graph`, `graph-expand`, `note`, `attach`, `analyze {norms, svd, unembed, diff, audit-spectral, overlap}`, `search`
- **Edit & Merge (`FIX`):** `patch`, `apply`, `revert`, `rome`, `gabliterate`, `nullspace project`, `spectral {truncate, scale, clamp}`, `graft {diff-to-lora, apply-lora, transplant, slerp, ties-merge, dare, della, tsv-merge, rebasin, steer}`, `pipeline run`, `teach`, `es-demo`
- **Compile from zero (`WRITE`):** `circuit-info`, `circuit-run`, `circuit-verify`, `circuit-viz`, `circuit-demo`, `circuit-loop-demo`, `solve-demo`, `solve-inspect`, `assoc {compile, query, patch}`, `assoc-demo`
- **Compress & Quantized (`COMPRESS`):** `prune {channels, atlas, compact, nm}`, `equiv {fold-norm, smooth}`, `quant {inspect, edit}`, `fp8-projection-zero`, `nvfp4-read`, `nvfp4-head-scale`
- **LLM Probing & Governance (`META`):** `run`, `probe`, `compare`, `atlas`, `blocks {capture, validate, gate, run, plan, execute, audit, lens, summary, extract, studio, ...}`, `research {init, put, resume, verify, bundle-export, bundle-import, bundle-verify, budget ...}`, `itemstats`, `schema`, `doctor`, `skill`

Every CLI command prints one JSON document to stdout, writes errors as structured JSON to stderr, and never overwrites an existing output path. Exit codes: `0` success, `1` gate/check/budget failed, `2` invalid input or integrity mismatch, `3` missing optional dependency or unsupported capability.

## Documentation

- [Quickstart: inspect, patch, apply, and revert a checkpoint](QUICKSTART.md)
- [Python API guide](docs/python-api.md)
- [Weight-space programming CLI reference](docs/wsp.md)
- [Compiling circuits, hybrid perceptrons, and associative memories](docs/compile.md)
- [Experimental fact teaching (`nogd teach`)](docs/teach.md)
- [Local LLM evaluation, block probing, research journals, and agent skill](docs/workflows.md)
- [Architecture, patch schemas, and error contract](docs/architecture.md)
- [Contributing](CONTRIBUTING.md)
- [Security policy & vulnerability reporting](SECURITY.md)

## Experiments (checkout only)

- [MNIST Handwritten Digits (99.34% official test split, hybrid `nogd.solve`)](experiments/mnist_nogd/README.md)
- [Super Mario Bros. (NES) (compiled controller & emulator harness)](experiments/mario/README.md)
- [Icy Tower v1.5.1 (compiled controller, offline simulator & live driver)](experiments/icy_tower/README.md)

## License & Affiliation

Licensed under the [Apache License 2.0](LICENSE) (Copyright 2026 Uncharted Intelligence). Maintained as an open-source research preview on `main`; see [SECURITY.md](SECURITY.md) for confidential security or privacy reporting.

NoGD is an independent research project by Uncharted Intelligence and is not affiliated with, sponsored by, or endorsed by Nintendo Co., Ltd. or Free Lunch Design. No copyrighted ROMs, game binaries, model checkpoints, or dataset archives are distributed in this repository.
