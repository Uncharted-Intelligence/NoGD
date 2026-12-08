# Weight-Space Programming CLI Reference

This guide covers NoGD's weight-space commands for reading, editing, merging, pruning, quantizing, compiling, and metering local `.safetensors` checkpoints.

Unless noted otherwise, every command below runs on CPU using only the Python standard library (installing `pip install '.[analysis]'` enables NumPy fast paths). Every weight-modifying command except `nogd prune compact` writes a SHA-256 patch bundle (`nogd.patch.v1` or `nogd.quant-patch.v1`) that can be applied with `nogd apply` and reversed byte-for-byte with `nogd revert`.

## Quick decision table

| Task | Command | Notes |
| --- | --- | --- |
| Inspect weight norms, rank, promoted tokens, diffs | `nogd analyze {norms, svd, unembed, diff}` | Zero forward passes; `svd --randomized` scales to large matrices. |
| Screen weights for rank-1 spikes or outlier columns | `nogd analyze audit-spectral` | Static anomaly check; exits `1` if any tensor is flagged. |
| Check task-vector conflict before merging | `nogd analyze overlap` | Computes pairwise cosine similarity, sign-conflict rate, and SVD overlap. |
| Apply direct scalar or 2D matrix edits | `nogd patch` | Supports `set`, `scale`, `replace`, `add_direction`, `subtract_direction`, `project_out`, `rank1_update`. |
| Insert or edit associative key-value mappings | `nogd rome` | Closed-form ROME/MEMIT, plus AlphaEdit null-space guarding via `activations`. |
| Remove a multi-directional subspace across layers | `nogd gabliterate` | Orthonormalizes directions, applies per-tensor alpha, supports null-space guarding. |
| Project an arbitrary delta into an activation null space | `nogd nullspace project` | Keeps `(DeltaW @ P) @ K0^T == 0` on preserved activations `K0`. |
| Truncate, scale, or clamp singular values | `nogd spectral {truncate, scale, clamp}` | Modifies singular values while keeping `U` and `Vt` intact (`truncate --randomized` available). |
| Extract or apply a low-rank LoRA without training | `nogd graft {diff-to-lora, apply-lora}` | Truncated SVD of `W_tuned - W_base` into a `nogd.lora.v1` safetensors adapter. |
| Merge checkpoints without training | `nogd graft {slerp, ties-merge, dare, della, tsv-merge, transplant}` | Choose SLERP (2 models), TIES (sign consensus), DARE/DELLA (sparse rescale), or TSV-Merge (polar orthogonalization). |
| Align neuron permutations before merging | `nogd graft rebasin` | Exact Hungarian assignment into the reference model's basin. |
| Fold a contrastive behavior delta into weights | `nogd graft steer` | `W_base + alpha * (W_pos - W_neg)` with optional `--activations` null-space guard. |
| Chain multiple operations into one atomic patch | `nogd pipeline run` | Runs a declarative JSON list of WSP steps and emits one reversible patch. |
| Prune channels, redundant blocks, or N:M blocks | `nogd prune {channels, atlas, nm, compact}` | Reversible zeroing (`channels`, `atlas`, `nm` with optional Wanda `|W| * ||x||_2`) or physical slicing (`compact`). |
| Apply exact function-preserving transforms | `nogd equiv {fold-norm, smooth}` | RMSNorm/LayerNorm gain folding (`--norm-offset 1.0` for `1+gamma` norms) and SmoothQuant scaling. |
| Edit quantized FP8 / INT8 / NVFP4 checkpoints | `nogd quant {inspect, edit}`, `fp8-projection-zero`, `nvfp4-*` | `quant` and `fp8-projection-zero` are pure stdlib; `nvfp4-*` requires `.[inference]`. |
| Extract directions, activations, or Wanda norms from captures | `nogd blocks extract {direction, activations, wanda-norms}` | Outputs unwrap directly in `prune nm`, `gabliterate`, `rome`, `nullspace`, and `graft steer`. |
| Compile circuits, hybrid perceptrons, or fact tables | `nogd circuit-*`, `nogd solve-*`, `nogd assoc` | Compiled from all-zero baselines with exact rollback and audits. |
| Meter dev and sealed evaluation budgets | `nogd research budget {init, status, consume, verify}` | Hash-chained ledger rejecting over-budget runs and tampered logs. |

---

## 1. Weight-only diagnostics (`nogd analyze`)

```sh
# Column or row L2 norms and dead-channel counts
nogd analyze norms MODEL model.layers.15.mlp.down_proj.weight --axis cols --top-k 16

# Singular values and Shannon effective rank (add --randomized for large LLM matrices)
nogd analyze svd MODEL model.layers.15.mlp.down_proj.weight --top-k 8 --randomized

# Project a column or row through lm_head to see top promoted/suppressed vocab tokens
nogd analyze unembed MODEL model.layers.15.mlp.down_proj.weight --index 42 --axis col --top-k 10

# Structured diff between two checkpoints
nogd analyze diff BASE_MODEL EDITED_MODEL --top-k 8

# Static spectral anomaly screen (exits 1 if flagged)
nogd analyze audit-spectral MODEL

# Measure task-vector cosine similarity, sign conflicts, and subspace overlap before merging
nogd analyze overlap BASE_MODEL --donors DONOR_A DONOR_B --rank 4
```

---

## 2. Surgical edits, ROME/MEMIT, Gabliteration, Null-Space & Spectral

All commands below write into a fresh output directory under `$RUN_DIR` (created with `RUN_DIR=$(mktemp -d)`).

### Structured recipes (`nogd patch`)

In addition to `set`, `scale`, and `replace`, `nogd patch` accepts 2D matrix operations:

```json
{
  "source_sha256": "<sha256 from nogd inspect manifest.json>",
  "hypothesis": "Remove direction v from columns 1 and 3.",
  "operations": [
    {
      "tensor": "model.layers.12.mlp.down_proj.weight",
      "kind": "subtract_direction",
      "columns": [1, 3],
      "vector": [0.5, -0.5, 0.5, 0.5],
      "alpha": 0.5
    }
  ]
}
```

Supported `kind` values: `set`, `scale`, `replace`, `add_direction`, `subtract_direction`, `project_out`, `rank1_update` (`{"u": [...], "v": [...], "alpha": 1.0}`).

### Closed-form ROME / MEMIT and AlphaEdit-MEMIT (`nogd rome`)

```sh
nogd rome MODEL --spec "$RUN_DIR/rome_spec.json" --output "$RUN_DIR/rome_patch"
```

Example `rome_spec.json`:

```json
{
  "tensor": "model.layers.12.mlp.down_proj.weight",
  "keys": [[0.0, 1.0, 0.0, 0.0]],
  "target_values": [[1.0, 0.0, 0.0, 0.0]],
  "activations": [[1.0, 0.0, 0.0, 0.0]],
  "ridge": 1e-4,
  "hypothesis": "Update one key-value association while preserving K0."
}
```

Pass `"activations"` (or the JSON written by `nogd blocks extract activations`) for AlphaEdit-MEMIT null-space projection, or pass `"covariance"` for standard MEMIT covariance weighting (do not pass both). `rome-report.json` measures recall error and preservation drift on the **actual stored tensor dtype** (`F16`/`BF16`/`F32`/`F64`) after packing, separating `quantization_residual` from `solver_recall_error_after`. If a requested key is blocked by protected `activations` (or exceeds `--max-recall-error`), `nogd rome` records `feasible: false` / `ok: false` and exits `1` (unless `--allow-infeasible` is passed).

### Multi-directional Gabliteration (`nogd gabliterate`)

```sh
nogd gabliterate MODEL --spec "$RUN_DIR/gab_spec.json" --output "$RUN_DIR/gab_patch"
```

Example `gab_spec.json`:

```json
{
  "targets": [
    {"tensor": "model.layers.12.mlp.down_proj.weight", "alpha": 1.0},
    {"tensor": "model.layers.13.mlp.down_proj.weight", "alpha": 0.6}
  ],
  "directions": [[0.5, 0.5, -0.5, 0.5]],
  "axis": "cols",
  "activations_by_tensor": {
    "model.layers.12.mlp.down_proj.weight": [[1.0, 0.0, 0.0, 0.0]]
  },
  "hypothesis": "Orthogonalize target subspace across layers 12-13."
}
```

Each entry in `"directions"` may be a raw list of floats or a `nogd blocks extract direction` JSON object (`{"vector": [...]}`).

### Standalone null-space projection (`nogd nullspace project`)

Project an arbitrary 2D weight delta onto the null space of preserved activations:

```sh
nogd nullspace project MODEL model.layers.12.mlp.down_proj.weight \
  --delta "$RUN_DIR/delta.json" \
  --activations "$RUN_DIR/k0.json" \
  --side right --threshold 1e-4 \
  --output "$RUN_DIR/ns_patch"
```

`delta.json` is a 2D list matching the tensor's `[rows, cols]` shape (or `{"delta": [[...]]}`). `k0.json` is either a 2D list of activation rows or the direct output of `nogd blocks extract activations`.

### Singular-value editing (`nogd spectral`)

```sh
# Keep top-r singular triplets (add --randomized for large matrices)
nogd spectral truncate MODEL TENSOR --rank 16 --randomized --output "$RUN_DIR/trunc_patch"

# Scale selected 1-based singular values (factors.json: {"1": 0.5, "2": 1.2} or [0.5, 1.2])
nogd spectral scale MODEL TENSOR --factors "$RUN_DIR/factors.json" --output "$RUN_DIR/scale_patch"

# Clamp singular values into [min_sv, max_sv]
nogd spectral clamp MODEL TENSOR --min-sv 0.05 --max-sv 4.0 --output "$RUN_DIR/clamp_patch"
```

### Declarative multi-step pipelines (`nogd pipeline run`)

Compose `set`, `scale`, `add_direction`, `subtract_direction`, `project_out`, `rank1_update`, `project_out_subspace`, `spectral_truncate`, `spectral_scale`, `spectral_clamp`, `prune_channels`, `prune_nm`, `rome`, and `nullspace_project` into one atomic reversible patch:

```sh
nogd pipeline run MODEL --spec "$RUN_DIR/pipeline.json" --output "$RUN_DIR/atomic_patch"
```

Example `pipeline.json`:

```json
{
  "hypothesis": "Truncate rank and guard cumulative delta in null space.",
  "steps": [
    {"op": "spectral_truncate", "tensor": "w.weight", "rank": 8},
    {"op": "nullspace_project", "tensor": "w.weight", "activations": [[1.0, 0.0, 0.0, 0.0]], "side": "right"}
  ]
}
```

---

## 3. Merging, LoRA extraction, Re-Basin, and steering (`nogd graft`)

```sh
# Extract rank-r LoRA from (base, tuned) and apply it to another checkpoint
nogd graft diff-to-lora BASE TUNED --rank 8 --randomized --output "$RUN_DIR/lora"
nogd graft apply-lora TARGET --lora "$RUN_DIR/lora" --alpha 1.0 --output "$RUN_DIR/lora_patch"

# Splice specific tensors from donor into recipient
nogd graft transplant RECIPIENT DONOR --tensors model.layers.10.mlp.down_proj.weight --alpha 1.0 --output "$RUN_DIR/splice_patch"

# Model merging (every command outputs a reversible patch against base / model_a)
nogd graft slerp MODEL_A MODEL_B --t 0.5 --output "$RUN_DIR/slerp_patch"
nogd graft ties-merge BASE --donors D1 D2 D3 --density 0.5 --scale 1.0 --output "$RUN_DIR/ties_patch"
nogd graft dare BASE --donors D1 D2 --drop-rate 0.5 --ties --seed 0 --output "$RUN_DIR/dare_patch"
nogd graft della BASE --donors D1 D2 --density 0.5 --epsilon 0.2 --seed 0 --output "$RUN_DIR/della_patch"
nogd graft tsv-merge BASE --donors D1 D2 --rank 16 --output "$RUN_DIR/tsv_patch"

# Git Re-Basin Hungarian neuron alignment
# pairs.json: [{"out_tensor": "layer0.w", "in_tensor": "layer1.w", "bias_tensor": "layer0.b"}]
nogd graft rebasin REFERENCE DONOR --pairs "$RUN_DIR/pairs.json" --output "$RUN_DIR/rebasin_patch"

# Contrastive steering: W_base + alpha * (W_pos - W_neg), with optional null-space guard
nogd graft steer BASE --pos POS_MODEL --neg NEG_MODEL --alpha 0.5 \
  --tensors model.layers.12.mlp.down_proj.weight \
  --activations "$RUN_DIR/k0.json" \
  --output "$RUN_DIR/steer_patch"
```

---

## 4. Pruning and equivalence transforms (`nogd prune`, `nogd equiv`)

```sh
# Reversibly zero low-importance columns or rows (L2 norms by default, or --scores JSON list)
nogd prune channels MODEL TENSOR --keep-fraction 0.5 --output "$RUN_DIR/prune_patch"

# Prune redundant components identified by `nogd atlas`
nogd prune atlas MODEL --atlas "$RUN_DIR/atlas.json" --max-loss-rise 0.01 --output "$RUN_DIR/atlas_prune"

# Physically slice kept channels into a new smaller standalone checkpoint (not a patch; keep original for rollback)
# Coherent MLP compaction across all layers updates config.json intermediate_size automatically; inconsistent HF plans fail before writing.
# compact_spec.json: {"w.weight": {"axis": "cols", "keep_indices": [0, 2, 5]}}
nogd prune compact MODEL --spec "$RUN_DIR/compact_spec.json" --output "$RUN_DIR/smaller_model"

# Exact N:M sparsity (e.g. 2:4); --input-norms accepts a float list or `nogd blocks extract wanda-norms` output
nogd prune nm MODEL TENSOR --n 2 --m 4 --input-norms "$RUN_DIR/wanda.json" --output "$RUN_DIR/nm_patch"

# Exact RMSNorm/LayerNorm gain folding (pass --norm-offset 1.0 for 1+gamma norms such as Gemma/Qwen3.5)
# Automatically folds sibling norm.bias into consumer linear biases when present, or rejects nonzero norm.bias without linear bias.
nogd equiv fold-norm MODEL --norm norm.weight --linears q_proj.weight k_proj.weight --output "$RUN_DIR/fold_patch"

# SmoothQuant per-channel scale migration (scales.json: positive [s_0, s_1, ...])
# Automatically scales sibling prev.bias and requires positive scales by default (preserving ReLU/positive-homogeneous ops).
nogd equiv smooth MODEL --prev norm.weight --next q_proj.weight --scales "$RUN_DIR/scales.json" --output "$RUN_DIR/smooth_patch"
```

---

## 5. Quantized checkpoints (`nogd quant`, ModelOpt FP8 / NVFP4)

### Generic FP8 (`F8_E4M3`) and INT8 (`I8`) safetensors (pure stdlib)

Scoped column edits (`add_direction`, `subtract_direction`, `project_out`) preserve the exact original storage bytes of all untouched columns. `F8_E4M3FN` encoding uses IEEE round-to-nearest-ties-to-even (matching PyTorch `float8_e4m3fn`) and preserves `-0.0`; `I8` supports the full `[-128, 127]` signed byte range.

```sh
# Inspect column norms and SVD directly on an FP8 or INT8 tensor
nogd quant inspect QUANT_MODEL layer.weight --scale-tensor layer.weight_scale --top-k 8

# Dequantize -> edit -> re-quantize into a reversible nogd.quant-patch.v1 bundle
# qspec.json supports: add_direction, subtract_direction, project_out, rank1_update, spectral_truncate
nogd quant edit QUANT_MODEL layer.weight --spec "$RUN_DIR/qspec.json" --scale-tensor layer.weight_scale --output "$RUN_DIR/qpatch"
nogd apply QUANT_MODEL --patch "$RUN_DIR/qpatch" --output "$RUN_DIR/qedited"
nogd revert "$RUN_DIR/qedited" --patch "$RUN_DIR/qpatch" --output "$RUN_DIR/qrestored"
```

Example `qspec.json`:

```json
{
  "op": "rank1_update",
  "u": [1.0, 0.0, 0.0, 0.0],
  "v": [0.0, 1.0, 0.0, 0.0],
  "alpha": 0.25
}
```

### ModelOpt format adapters

- **FP8 attention projection zeroing (pure stdlib):**
  ```sh
  nogd fp8-projection-zero MODEL model.layers.0.self_attn.o_proj --columns 0 1 --source-sha256 SHA --hypothesis "Suppress columns 0,1." --output "$RUN_DIR/fp8_patch"
  ```
- **ModelOpt NVFP4 inspection & output-head block-scale edit (requires `pip install '.[inference]'`):**
  ```sh
  nogd nvfp4-read MODEL model.layers.0.mlp.down_proj --rows 0 1 2
  nogd nvfp4-head-scale MODEL --rows 42 --factor 0.5 --hypothesis "Scale token row 42." --output "$RUN_DIR/nvfp4_patch"
  ```

---

## 6. Bridging LLM captures into WSP (`nogd blocks extract`)

After capturing a panel with `nogd blocks capture` (see [docs/workflows.md](workflows.md)), extract vectors directly into files accepted by `gabliterate`, `rome`, `nullspace`, `graft steer`, and `prune nm`:

```sh
# Contrastive mean-difference direction (writes nogd.extracted-direction.v1)
nogd blocks extract direction DATASET --pos pos_1 pos_2 --neg neg_1 neg_2 --array block.12.residual_out --output "$RUN_DIR/dir.json"

# Calibration activation matrix K0 for AlphaEdit null-space projection (writes nogd.extracted-activations.v1)
nogd blocks extract activations DATASET --entries cal_1 cal_2 --array block.12.mlp_in --output "$RUN_DIR/k0.json"

# Per-channel L2 norms for Wanda 2:4 pruning (writes nogd.extracted-wanda-norms.v1)
nogd blocks extract wanda-norms DATASET --entries cal_1 cal_2 --array block.12.mlp_in --output "$RUN_DIR/wanda.json"
```

---

## 7. Subspace Evolution Strategies (`nogd.es`)

When localization identifies a small subset of columns, rows, or compiled circuit weights to tune without gradients, run antithetic Subspace ES with optional AlphaEdit null-space guarding and budget metering:

```sh
nogd es-demo --output "$RUN_DIR/es-demo"
```

In Python, call `nogd.evolve_tensor(...)` or `nogd.evolve_circuit(...)` (see [docs/python-api.md](python-api.md)).

---

## 8. Metered evaluation budgets (`nogd research budget`)

Prevent silent overfitting or accidental re-evaluation of held-out test splits with a hash-chained budget ledger:

```sh
nogd inspect MODEL --workspace "$RUN_DIR/ws"
nogd research budget init "$RUN_DIR/ws" --max-evals 25 --max-sealed-evals 1
nogd research budget consume "$RUN_DIR/ws" --split dev --count 1 --label "iter1"
nogd research budget status "$RUN_DIR/ws"
nogd research budget verify "$RUN_DIR/ws"  # exits 2 if ledger was tampered with
```

Pass `--budget-workspace "$RUN_DIR/ws" --split dev` (or `sealed`) to `nogd run` or `nogd probe` to meter evaluations automatically.
