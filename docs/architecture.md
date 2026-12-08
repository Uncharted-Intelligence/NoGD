# Architecture and Contracts

This document explains how `nogd/` is organized, what file schemas it reads and writes, and what invariants the CLI enforces.

## Dependency boundaries

NoGD is split into three tiers so that checkpoint surgery and circuit compilation never require PyTorch or a GPU:

1. **Core stdlib (`pip install .`):** `checkpoint`, `graph`, `graph_expansion`, `analyze`, `rome`, `gabliterate`, `nullspace`, `spectral`, `graft`, `prune`, `equiv`, `quant_wsp`, `fp8_projection`, `pipeline`, `circuit`, `solve`, `assoc`, `audit`, `es`, `circuit_viz`, `research`, `bundle`, `budget`, `search`, `itemstats`, `schema_docs`, `doctor`, `skill`.
2. **Vectorized CPU acceleration (`pip install '.[analysis]'`):** Adds `numpy`. Used automatically inside `analyze`, `spectral`, `nullspace`, `rome`, `gabliterate`, `solve`, and `architecture_patch` while keeping exact pure-stdlib fallbacks for core WSP commands.
3. **Local LLM runtime (`pip install '.[inference]'`):** Adds `torch`, `transformers`, and `safetensors`. Used only by `runtime` (`run`/`probe`), `atlas`, `blocks` (except offline `blocks validate` and JSON-mode `blocks extract`), `teach`, and `nvfp4`.

## Module map

```text
nogd/
  __init__.py          Lazy public Python API + apply_patch / revert_patch
  cli.py               Top-level CLI dispatcher, JSON output, error formatting
  cli_research.py      `nogd research ...` subcommands (notebook, bundles, budgets)
  cli_blocks.py        `nogd blocks ...` subcommands (captures, gates, sweeps, extract)
  errors.py            Stable error codes (E_*) and exit codes (0 / 1 / 2 / 3)
  schemas.py           Record validation rules for research notebooks
  schema_docs.py       Published JSON schemas (`nogd schema list|show|docs`)

  checkpoint.py        Bounded safetensors reader, SHA-256 fingerprint, patch builder/exporter
  graph.py             Structural graph builder + viewer.html renderer
  analyze.py           Weight-only norms, SVD, unembed, diff, spectral anomaly audit, overlap
  rome.py              Closed-form ROME / MEMIT / AlphaEdit-MEMIT
  gabliterate.py       Multi-directional layer-weighted orthogonalization
  nullspace.py         AlphaEdit covariance null-space projector
  spectral.py          Full SVD, randomized SVD, and singular-value editing
  graft.py             Diff-to-LoRA, transplant, SLERP, TIES, DARE, DELLA, TSV, Re-Basin, steer
  prune.py             Channel pruning, atlas pruning, N:M + Wanda sparsity, compaction
  equiv.py             RMSNorm/LayerNorm gain folding and SmoothQuant scaling
  quant_wsp.py         FP8_E4M3FN and INT8 dequantize -> edit -> re-quantize patches
  pipeline.py          Atomic multi-step WSP pipeline runner

  circuit.py           Layered Graph compiler (dense, compacted, CSR sparse) + CompiledNetwork
  solve.py             Hybrid Python + inline closed-form Ridge / L2-SVM perceptrons & prototypes
  assoc.py             Sparse row-editable associative-memory checkpoints
  audit.py             Zero-ablation, rollback, lockstep, boundary, locality, halting, efficiency
  es.py                Antithetic Subspace Evolution Strategies with null-space guard
  circuit_viz.py       Interactive HTML visualizer for circuit and assoc checkpoints

  research.py          Hash-chained research journal and @alias project registry
  bundle.py            Content-addressed workspace export, verification, and import
  budget.py            Hash-chained metered evaluation budget ledger
  runtime.py           Transformers inference, paired activation probing, run comparison
  atlas.py             Component ablation atlas (blocks, heads, MLPs, neurons)
  blocks/              Decoder block capture, replay gates, sweeps, lens, extract, studio UI
  teach*.py            Closed-form fact construction for unquantized Qwen3 checkpoints
  width_patch.py       Reversible append-only MLP width expansion patches
  architecture_patch.py Reversible sparse Qwen3 hidden/layer expansion patches
  workers/             Optional resident vLLM worker processes (operator-launched)
```

## Patch and checkpoint schemas

`nogd apply` and `nogd revert` dispatch automatically on the patch manifest's `"schema"` field:

| Schema | Emitted by | What it stores |
| --- | --- | --- |
| `nogd.patch.v1` | `patch`, `rome`, `gabliterate`, `nullspace`, `spectral`, `graft`, `prune {channels,atlas,nm}`, `equiv`, `pipeline`, `circuit`, `assoc`, `es`, `fp8-projection-zero` | Source SHA-256 fingerprint plus raw before/after bytes for every modified floating-point tensor |
| `nogd.quant-patch.v1` | `quant edit` | Source fingerprint plus before/after raw FP8/INT8 bytes and quantization error metrics |
| `nogd.mlp-width.patch.v1` | `teach` (MLP fallback) | Append-only Qwen3 MLP channel expansion with exact prefix restoration |
| `nogd.qwen3-architecture.patch.v1` | `teach` (circuit path) | Sparse hidden-width and layer expansion for unquantized Qwen3 with byte-exact reversal |
| `nogd.circuit.v1` | `nogd.circuit`, `nogd.solve` | Executable circuit checkpoint (`config.json` + dense or CSR F32 `.safetensors`) |
| `nogd.assoc.v1` | `nogd.assoc` | Row-traceable associative memory (`keys.weight`, `values.weight`, `row_weights.weight`) |
| `nogd.lora.v1` | `graft diff-to-lora` | Low-rank `lora_A` / `lora_B` `.safetensors` adapter |

Note: `nogd prune compact` writes a new smaller standalone checkpoint directly rather than a reversible patch.

Run `nogd schema list` to list published JSON schemas and `nogd schema show NAME` to print any schema definition.

## CLI contract

- **Stdout:** One JSON document (except `--version` and `doctor --format human`).
- **Stderr:** On error, a human-readable summary line followed by a final JSON line `{"ok": false, "error": {"code": "...", "message": "...", "meaning": "...", "fix": "..."}}`.
- **Non-destructive outputs:** Every command that creates a directory or file rejects paths that already exist.
- **Exit codes:**
  - `0` — command succeeded.
  - `1` — command completed, but a check, audit, gate, spectral alert, or evaluation budget failed.
  - `2` — invalid input, malformed spec, schema violation, hash mismatch, or existing output path.
  - `3` — missing optional dependency (`E_DEPENDENCY`), unsupported capability (`E_CAPABILITY`), or unavailable worker (`E_WORKER`).
