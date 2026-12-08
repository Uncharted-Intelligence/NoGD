# Quickstart: inspect, edit, apply, and revert

This walkthrough edits a single weight in a generated two-channel network and verifies that reverting restores the original bytes. It runs on CPU with only the base package installed.

Two conventions apply to every `nogd` command:
- Output paths must be new. NoGD refuses to overwrite existing files or directories.
- Commands print one JSON document to stdout and return exit code `0` on success, `1` on a failed check/gate, `2` on invalid input or hash mismatch, and `3` if an optional dependency is missing.

## 1. Inspect the source checkpoint

```sh
RUN_DIR=$(mktemp -d)
nogd toy create --output "$RUN_DIR/base"
nogd inspect "$RUN_DIR/base" --workspace "$RUN_DIR/workspace"
nogd tensor "$RUN_DIR/base" model.layers.0.mlp.down_proj.weight --count 2
nogd graph "$RUN_DIR/workspace" --output "$RUN_DIR/graph.html"
```

`nogd inspect` indexes the tensors in `$RUN_DIR/base` and writes a SHA-256 checkpoint fingerprint to `$RUN_DIR/workspace/manifest.json`. `nogd graph` writes a standalone HTML graph viewer to `$RUN_DIR/graph.html`.

## 2. Create and apply a reversible patch

Bind the patch recipe to the source SHA-256 from `manifest.json` so it can only apply to the exact weights you inspected:

```sh
python3 - "$RUN_DIR" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
manifest = json.loads((root / "workspace" / "manifest.json").read_text())
recipe = {
    "source_sha256": manifest["identity"]["sha256"],
    "hypothesis": "Subtract the second feature to reproduce the signed input.",
    "operations": [{
        "tensor": "model.layers.0.mlp.down_proj.weight",
        "kind": "set",
        "indices": [1],
        "value": -1.0,
    }],
}
(root / "recipe.json").write_text(json.dumps(recipe, indent=2))
PY

nogd patch "$RUN_DIR/base" --recipe "$RUN_DIR/recipe.json" --output "$RUN_DIR/patch"
nogd apply "$RUN_DIR/base" --patch "$RUN_DIR/patch" --output "$RUN_DIR/edited"
nogd toy eval "$RUN_DIR/edited" --output "$RUN_DIR/evaluation.json"
```

Flat indices follow standard row-major storage order. The patch bundle stores both the previous and replacement tensor bytes along with SHA-256 digests. For a real Hugging Face checkpoint, pass its local directory (containing `config.json` and `.safetensors` files) in place of `$RUN_DIR/base`.

## 3. Revert and verify byte identity

```sh
nogd revert "$RUN_DIR/edited" --patch "$RUN_DIR/patch" --output "$RUN_DIR/restored"
cmp "$RUN_DIR/base/model.safetensors" "$RUN_DIR/restored/model.safetensors"
```

`cmp` exits silently with code `0` when the restored weights match the original file byte-for-byte.

## Same flow in Python

```python
import tempfile
from pathlib import Path
import nogd

root = Path(tempfile.mkdtemp())
nogd.demo.make_fixture(root / "base")
fp = nogd.fingerprint(root / "base")

nogd.build_patch(
    root / "base",
    root / "patch",
    {
        "source_sha256": fp["sha256"],
        "hypothesis": "Flip second output weight to -1.",
        "operations": [{
            "tensor": "model.layers.0.mlp.down_proj.weight",
            "kind": "set",
            "indices": [1],
            "value": -1.0,
        }],
    },
)

nogd.apply_patch(root / "base", root / "patch", root / "edited")
nogd.revert_patch(root / "edited", root / "patch", root / "restored")
assert nogd.fingerprint(root / "restored") == fp
```

## Where to go next

- [Python API guide](docs/python-api.md) for programmatic inspection, editing, compilation, and auditing.
- [Weight-space programming guide](docs/wsp.md) for `analyze`, `rome`, `gabliterate`, `nullspace`, `spectral`, `graft`, `prune`, `equiv`, `quant`, and `pipeline`.
- [Compilation guide](docs/compile.md) for building circuits (`nogd.circuit`), hybrid perceptrons (`nogd.solve`), and associative memories (`nogd.assoc`) from zero.
- [LLM evaluation and block probing](docs/workflows.md) and [Fact teaching](docs/teach.md) for working with local PyTorch/Transformers checkpoints.
