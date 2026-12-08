# Python API Guide

All core NoGD primitives are available directly from the top-level `nogd` package via lazy imports. Importing `nogd` loads nothing heavy and requires only the Python standard library.

## 1. Inspect and patch a `.safetensors` checkpoint

```python
import tempfile
from pathlib import Path
import nogd

root = Path(tempfile.mkdtemp())
nogd.demo.make_fixture(root / "base")

# Read tensor metadata, SHA-256 fingerprint, and slices without PyTorch
inv = nogd.inventory(root / "base")
fp = nogd.fingerprint(root / "base")
vals = nogd.read_slice(root / "base", "model.layers.0.mlp.down_proj.weight", offset=0, count=2)

# Weight-only diagnostics (zero forward passes)
col_norms = nogd.norms(root / "base", "model.layers.0.mlp.down_proj.weight", axis="cols")
spectrum = nogd.svd(root / "base", "model.layers.0.mlp.down_proj.weight", top_k=2)

# Build a reversible patch, apply it, diff, and revert byte-for-byte
nogd.build_patch(
    root / "base",
    root / "patch",
    {
        "source_sha256": fp["sha256"],
        "hypothesis": "Set index 1 to -1.0.",
        "operations": [{
            "tensor": "model.layers.0.mlp.down_proj.weight",
            "kind": "set",
            "indices": [1],
            "value": -1.0,
        }],
    },
)
nogd.apply_patch(root / "base", root / "patch", root / "edited")
delta = nogd.diff(root / "base", root / "edited")
nogd.revert_patch(root / "edited", root / "patch", root / "restored")
assert nogd.fingerprint(root / "restored") == fp
```

## 2. Closed-form editing, null-space projection, and merging

Every editing helper writes a reversible patch bundle and returns a report dictionary.

```python
# ROME / MEMIT with AlphaEdit null-space guard (zero drift on preserved activations K0)
res = nogd.edit_facts(
    model_dir,
    out_patch,
    "model.layers.12.mlp.down_proj.weight",
    keys=[[0.0, 1.0]],
    target_values=[[1.0, 0.0]],
    activations=[[1.0, 0.0]],
    ridge=1e-4,
)

# Standalone AlphaEdit null-space projection for an arbitrary 2D delta matrix
ns_res = nogd.build_nullspace_patch(
    model_dir,
    out_ns_patch,
    "model.layers.12.mlp.down_proj.weight",
    delta_w,
    preserved_activations,
    hypothesis="Project edit into null space of preserved prompts.",
)

# Multi-directional Gabliteration with per-layer strengths
gab_res = nogd.gabliterate_weights(
    model_dir,
    out_gab_patch,
    targets=[{"tensor": "model.layers.12.mlp.down_proj.weight", "alpha": 1.0}],
    directions=[direction_vec],
    activations_by_tensor={"model.layers.12.mlp.down_proj.weight": preserved_activations},
)

# Spectral editing (supports randomized=True on truncate for large matrices)
spec_res = nogd.spectral_edit(model_dir, out_spec_patch, tensor_name, mode="truncate", rank=16, randomized=True)

# LoRA extraction, merging, permutation alignment, and contrastive steering
nogd.diff_to_lora(base_dir, tuned_dir, lora_dir, rank=8, randomized=True)
nogd.apply_lora(target_dir, lora_dir, out_lora_patch, alpha=1.0)
nogd.slerp_merge(model_a, model_b, out_slerp_patch, t=0.5)
nogd.ties_merge(base_dir, [donor_a, donor_b], out_ties_patch, density=0.5)
nogd.dare_merge(base_dir, [donor_a, donor_b], out_dare_patch, drop_rate=0.5, ties=True)
nogd.della_merge(base_dir, [donor_a, donor_b], out_della_patch, density=0.5, epsilon=0.2)
nogd.tsv_merge(base_dir, [donor_a, donor_b], out_tsv_patch, rank=8)
nogd.align_permutations(ref_dir, donor_dir, out_rebasin_patch, pairs)
nogd.contrastive_steer(base_dir, pos_dir, neg_dir, out_steer_patch, alpha=0.5, activations_by_tensor=k0_map)

# Pruning, equivalence transforms, quantized FP8/INT8 editing, and declarative pipelines
nogd.prune_channels(model_dir, out_prune_patch, tensor_name, keep_fraction=0.5)
nogd.prune_nm(model_dir, out_nm_patch, tensor_name, n=2, m=4, input_norms=wanda_norms)
nogd.compact_checkpoint(model_dir, {"w": {"axis": "cols", "keep_indices": [0, 2]}}, out_compact_dir)
nogd.fold_norm(model_dir, out_fold_patch, "norm.weight", ["q_proj.weight"], norm_offset=0.0)
nogd.smooth_scale(model_dir, out_smooth_patch, "norm.weight", ["q_proj.weight"], scales)
nogd.quant_edit(fp8_dir, out_qpatch, "w.weight", {"op": "rank1_update", "u": u, "v": v, "alpha": 0.5})
nogd.run_pipeline(model_dir, pipeline_spec, out_atomic_patch)
```

## 3. Compiling circuits from zero (`nogd.circuit`)

Note: `nogd.circuit` and `nogd.solve` both define `H`, `R`, `I`, `G`, `MUL`, `AND`, `OR`, `NOT` with different signatures (`nogd.circuit` takes `{var: weight}` keyword maps; `nogd.solve` operates on traced expressions). Import those operators from the specific submodule you are using.

```python
import tempfile
from pathlib import Path
import nogd
from nogd.circuit import EPS, G, H, I

g = nogd.Graph(inputs=("x",), memory=("acc", "step"))
g.add(
    done=H(step=1.0, one=-3.0 + EPS),
    stay=H(step=-1.0, one=3.0 - EPS),
    inc_acc=I(acc=1.0, x=1.0),
    inc_step=I(step=1.0, one=1.0),
)
g.add(
    next_acc=G("stay", "inc_acc"),
    hold_acc=G("done", "acc"),
    next_step=G("stay", "inc_step"),
    hold_step=G("done", "step"),
)
g.add(final_acc=I(next_acc=1.0, hold_acc=1.0), final_step=I(next_step=1.0, hold_step=1.0))

dest = Path(tempfile.mkdtemp()) / "counter"
res = nogd.compile_checkpoint(
    g,
    outputs=("final_acc",),
    dest=dest,
    feedback=(["final_acc"], ["final_step"]),
    halt="done",
    compact=True,
    sparse=True,
)
net = nogd.CompiledNetwork(res["net"])
run = net.run_until_halt([2.0], max_steps=10)
assert run["halted"] and run["outputs"] == (6.0,)
```

## 4. Hybrid Python + named closed-form perceptrons (`nogd.solve`)

```python
import tempfile
from pathlib import Path
import nogd
from nogd.solve import ARGMAX, BRANCH, H, MUL, solved_perceptron

def classifier(obs):
    x0, x1, _pad = obs
    right_half = H(x0 - 0.5)
    feats = {"x0": x0, "x1": x1, "x0_x1": MUL(x0, x1)}
    left_head = solved_perceptron("left_head", feats, out_dim=2)
    right_head = solved_perceptron("right_head", feats, out_dim=2)
    return ARGMAX(BRANCH(right_half, right_head, left_head))

X = [(0.1, 0.1, 0.0), (0.2, 0.9, 0.0), (0.8, 0.1, 0.0), (0.9, 0.9, 0.0)]
y = [0, 1, 1, 0]

bank = nogd.SolverBank()
bank.register_perceptron("left_head", target_fn=lambda c: [1.0 if c == k else -1.0 for k in range(2)], subset_fn=lambda c, o: o[0] <= 0.5, solver="l2_svm", quantize_bits=8)
bank.register_perceptron("right_head", target_fn=lambda c: [1.0 if c == k else -1.0 for k in range(2)], subset_fn=lambda c, o: o[0] > 0.5, solver="l2_svm", quantize_bits=8)

nogd.fit_hybrid(classifier, X, y, bank)
dest = Path(tempfile.mkdtemp()) / "xor_hybrid"
compiled = nogd.compile_hybrid(classifier, input_names=("x0", "x1", "pad"), bank=bank, dest=dest)
audit = nogd.audit_hybrid(compiled, classifier, bank, lockstep_observations=X, locality_observations=X, locality_indices=[2], tol=0.0)
assert audit["ok"]

# Note: compile_hybrid nests the compile_checkpoint dict under compiled["compiled"]
net = nogd.CompiledNetwork(compiled["compiled"]["net"])
print(net.evaluate((0.9, 0.9, 42.0)))
```

## 5. Sparse associative memory (`nogd.assoc`) & Subspace ES (`nogd.es`)

```python
import tempfile
from pathlib import Path
import nogd

root = Path(tempfile.mkdtemp())
mem = nogd.AssociativeMemory(key_dim=3, value_dim=2, metric="cosine")
mem.add([1.0, 0.0, 0.0], [10.0, 0.0], label="fact_a")
mem.add([0.0, 1.0, 0.0], [0.0, 20.0], label="fact_b")
compiled = mem.compile(root / "assoc")

loaded = nogd.CompiledAssociativeMemory(compiled["net"])
print(loaded.query([1.0, 0.0, 0.0]))  # -> (10.0, 0.0)

# Surgically update or delete (weight=0.0) a single row reversibly
nogd.patch_row(compiled["net"], root / "del_row0", row_index=0, weight=0.0)
nogd.apply_patch(compiled["net"], root / "del_row0", root / "assoc_edited")
```

For zero-backprop continuous refinement on an existing tensor or compiled circuit, call `nogd.evolve_tensor(...)` or `nogd.evolve_circuit(...)`:

```python
# Evolve selected columns of a 2D tensor with optional AlphaEdit null-space projection and budget metering
res = nogd.evolve_tensor(
    model_dir,
    out_patch,
    tensor="mlp.down_proj",
    reward_fn=lambda flat_vals, shape: score_fn(flat_vals, shape),
    generations=10,
    population=8,
    columns=[0, 1],
    activations=preserved_k0,
    workspace=budget_workspace,
)
```

## 6. Audits and evaluation budgets (`nogd.audit`, `nogd.budget`)

- `nogd.verify_circuit(model, zero, patch)` runs `check_zero_ablation`, `check_rollback`, and `check_efficiency`.
- `nogd.check_lockstep`, `nogd.check_boundaries`, `nogd.check_locality`, and `nogd.check_halting` verify a `CompiledNetwork` against a Python reference function.
- `nogd.init_budget`, `nogd.budget_status`, `nogd.consume_eval`, and `nogd.verify_budget` manage tamper-evident dev/sealed evaluation ledgers.
- `nogd.render_circuit_html(model_dir, out_html)` renders an interactive circuit or associative-memory inspector.

## 7. Local LLM utilities (optional `.[inference]`)

When `torch` and `transformers` are installed, you can call the LLM modules directly:
- `nogd.runtime.run`, `nogd.runtime.probe`, `nogd.runtime.compare`, `nogd.runtime.resolve_device`
- `nogd.atlas.run` and `nogd.atlas.build`
- `nogd.teach.run`
- `nogd.blocks.{capture, state, run, decode, inputs, sweeps, lens, extract}`
