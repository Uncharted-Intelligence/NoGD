# Compiling Circuits, Hybrid Perceptrons, and Associative Memories

NoGD compiles deterministic controllers (`nogd.circuit`), hybrid Python + closed-form perceptrons (`nogd.solve`), and row-editable key-value memories (`nogd.assoc`) from all-zero `.safetensors` baselines into verified checkpoints. Everything runs on CPU with zero third-party dependencies (NumPy speeds up closed-form linear solves in `nogd.solve`).

## Built-in demos

Run any of the self-contained demos into a fresh temporary directory:

```sh
RUN_DIR=$(mktemp -d)
nogd circuit-demo --output "$RUN_DIR/hysteresis"
nogd circuit-loop-demo --output "$RUN_DIR/looped"
nogd solve-demo --output "$RUN_DIR/hybrid"
nogd assoc-demo --output "$RUN_DIR/assoc"
```

| Demo | What it builds and verifies |
| --- | --- |
| `circuit-demo` | Recurrent hysteresis controller (`zero/` + `patch/` -> `net/`) with boundary, lockstep, locality, zero-ablation, and byte-exact rollback checks. |
| `circuit-loop-demo` | Compacted looped circuit using ReGLU (`G`), 2D parabolic lookup (`add_lookup`), and fixed-point halting (`halt="done"`, `check_halting`). |
| `solve-demo` | Hybrid Python + named closed-form Ridge/L2-SVM perceptrons compiled into a CSR checkpoint and audited at `tol=0.0`. |
| `assoc-demo` | Sparse associative memory (`nogd.assoc.v1`), single-row surgical patch/deletion, and rollback verification. |

## Inspect, run, visualize, and verify from the CLI

```sh
# Inspect inputs, memory slots, outputs, layers, and CSR parameter efficiency
nogd circuit-info "$RUN_DIR/looped/net"

# Execute a compiled circuit directly from its .safetensors weights
nogd circuit-run "$RUN_DIR/hysteresis/net" --input '{"signal": 12.0, "noise": 0.0}'
nogd circuit-run "$RUN_DIR/looped/net" --input '{"n": 3, "noise": 0}' --max-steps 8

# Verify zero-ablation, byte-exact rollback, and efficiency
nogd circuit-verify "$RUN_DIR/hysteresis/net" \
  --zero "$RUN_DIR/hysteresis/zero" \
  --patch "$RUN_DIR/hysteresis/patch"

# Render an interactive HTML visualizer (works on both circuit and assoc checkpoints)
nogd circuit-viz "$RUN_DIR/looped/net" --output "$RUN_DIR/looped.html"

# Inspect a compiled hybrid checkpoint or saved SolverBank JSON
nogd solve-inspect "$RUN_DIR/hybrid/net"
```

## 1. Symbolic circuits (`nogd.circuit`)

`Graph(inputs, memory=())` provides a constant unit `"one"` (`1.0`), declared inputs, and recurrent state slots. Each `g.add(...)` call appends one synchronous layer using `H` (strict step `> 0`), `R` (ReLU), `I` (linear), `G` (ReGLU `max(0, gate) * value`), `MUL` (bilinear product), `AND`/`OR`/`NOT`, or `g.add_lookup(...)` (2D parabolic hard-max lookup).

```python
import tempfile
from pathlib import Path
from nogd.circuit import AND, EPS, CompiledNetwork, Graph, H, NOT, OR, compile_checkpoint
from nogd.audit import check_boundaries, check_locality, check_lockstep

g = Graph(inputs=("signal", "noise"), memory=("latched",))
g.add(
    high=H(signal=1.0, one=-10.0 + EPS),
    stay=H(signal=1.0, one=-5.0 + EPS),
    idle=NOT("latched"),
)
g.add(trigger=AND("high", "idle"), hold=AND("latched", "stay"))
g.add(active=OR("trigger", "hold"))

dest = Path(tempfile.mkdtemp()) / "hysteresis"
compiled = compile_checkpoint(
    g,
    outputs=("active",),
    dest=dest,
    feedback=(["active"],),
    compact=True,
    sparse=True,
    hypothesis="Activate at signal >= 10, hold while signal >= 5.",
)

net = CompiledNetwork(compiled["net"])
print(net.evaluate([10.0, 0.0], [0.0]))  # -> ((1.0,), (1.0,))
print(net.evaluate([5.0, 99.0], [1.0]))  # -> ((1.0,), (1.0,))
```

**Scaling large circuits:** Pass `compact=True` to reuse dead activation slots via greedy liveness allocation, and `sparse=True` to store layer weight matrices in Compressed Sparse Row (`CSR`) F32 tensors. Both options preserve exact `CompiledNetwork` evaluation and byte-for-byte rollback.

## 2. Hybrid Python + named closed-form perceptrons (`nogd.solve`)

When a task needs fuzzy pattern recognition rather than hand-written thresholds, embed `solved_perceptron(...)` or `prototype_head(...)` directly inside traceable Python logic. `fit_hybrid` solves each named unit bottom-up in closed form on CPU (exact Ridge or Active-Set L2-SVM, with dyadic F32 weight quantization), and `compile_hybrid` compiles the entire program into a single `.safetensors` circuit:

```python
import tempfile
from pathlib import Path
from nogd.circuit import CompiledNetwork
from nogd.solve import (
    ARGMAX, BRANCH, H, MUL, SolverBank,
    audit_hybrid, compile_hybrid, fit_hybrid, solved_perceptron,
)

def fruit_hybrid(obs):
    orange_hue, peel_dimples, roundness, acidity, _pad_noise = obs
    has_citrus = H(peel_dimples - 0.5)
    feats = {
        "orange_hue": orange_hue,
        "peel_dimples": peel_dimples,
        "roundness": roundness,
        "acidity": acidity,
        "hue_x_dimples": MUL(orange_hue, peel_dimples),
    }
    citrus_expert = solved_perceptron("citrus_expert", feats, out_dim=3)
    smooth_expert = solved_perceptron("smooth_expert", feats, out_dim=3)
    return ARGMAX(BRANCH(has_citrus, citrus_expert, smooth_expert))

# Tiny synthetic dataset: 0=apple, 1=orange, 2=lemon
X_train = [
    (0.1, 0.1, 0.9, 0.2, 0.0), (0.2, 0.2, 0.8, 0.1, 0.0),  # apples (smooth)
    (0.9, 0.9, 0.9, 0.4, 0.0), (0.8, 0.8, 0.8, 0.3, 0.0),  # oranges (dimpled, orange)
    (0.2, 0.9, 0.5, 0.9, 0.0), (0.1, 0.8, 0.4, 0.9, 0.0),  # lemons (dimpled, acidic)
]
y_train = [0, 0, 1, 1, 2, 2]

one_hot = lambda cls: [1.0 if cls == k else -1.0 for k in range(3)]
bank = SolverBank()
bank.register_perceptron("citrus_expert", target_fn=one_hot, subset_fn=lambda _c, obs: obs[1] > 0.5, solver="l2_svm", quantize_bits=8)
bank.register_perceptron("smooth_expert", target_fn=one_hot, subset_fn=lambda _c, obs: obs[1] <= 0.5, solver="l2_svm", quantize_bits=8)

fit_hybrid(fruit_hybrid, X_train, y_train, bank)
dest = Path(tempfile.mkdtemp()) / "fruit"
compiled = compile_hybrid(
    fruit_hybrid,
    input_names=("orange_hue", "peel_dimples", "roundness", "acidity", "pad_noise"),
    bank=bank,
    dest=dest,
)
audit = audit_hybrid(
    compiled,
    fruit_hybrid,
    bank,
    lockstep_observations=X_train,
    locality_observations=X_train,
    locality_indices=[4],
    tol=0.0,
)
assert audit["ok"]

# Note: compile_hybrid wraps the compile_checkpoint dict under compiled["compiled"]
net = CompiledNetwork(compiled["compiled"]["net"])
print(net.evaluate((0.85, 0.85, 0.85, 0.35, 999.0)))
```

For a full-scale example reaching 99.34% on MNIST, see [experiments/mnist_nogd/README.md](../experiments/mnist_nogd/README.md).

## 3. Sparse associative memories (`nogd.assoc`)

Compile a key-value table directly from JSON, query it, and edit or delete individual rows without touching any other row:

```sh
RUN_DIR=$(mktemp -d)
cat > "$RUN_DIR/facts.json" <<'JSON'
{
  "metric": "cosine",
  "threshold": 0.5,
  "rows": [
    {"label": "velin", "key": [1.0, 0.0, 0.0], "value": [10.0, 0.0]},
    {"label": "harbor", "key": [0.0, 1.0, 0.0], "value": [0.0, 20.0]}
  ]
}
JSON

nogd assoc compile --spec "$RUN_DIR/facts.json" --output "$RUN_DIR/mem"
nogd assoc query "$RUN_DIR/mem/net" --key '[1.0, 0.0, 0.0]' --trace
nogd assoc patch "$RUN_DIR/mem/net" --row 0 --delete --output "$RUN_DIR/del_row0"
nogd apply "$RUN_DIR/mem/net" --patch "$RUN_DIR/del_row0" --output "$RUN_DIR/mem_edited"
```

## Methodology references

Detailed lowering rules and debugging checklists live in `skill/references/`:

- [Plan design](../skill/references/plan-design.md)
- [Plan to weights lowering](../skill/references/lowering.md)
- [Hybrid Python + named perceptrons](../skill/references/hybrid-perceptrons.md)
- [Fault isolation and auditing](../skill/references/debugging.md)
