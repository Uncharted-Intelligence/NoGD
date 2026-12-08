"""A hand-constructed ReLU network with a known defect; never a trained-model claim."""
import json
from pathlib import Path
import struct

from .checkpoint import build_patch, export_patch, fingerprint, tensor_bytes, unpack, write_json
from .graph import add_note, inspect_model, render


def make_fixture(path):
    path = Path(path)
    path.mkdir(parents=True)
    tensors = {"model.layers.0.mlp.up_proj.weight": ([2, 1], [1., -1.]),
               "model.layers.0.mlp.down_proj.weight": ([1, 2], [1., 1.])}
    header, payload = {"__metadata__": {"format": "pt"}}, bytearray()
    for name, (shape, values) in tensors.items():
        data = struct.pack("<" + "f" * len(values), *values)
        header[name] = {"dtype": "F32", "shape": shape, "data_offsets": [len(payload), len(payload) + len(data)]}
        payload.extend(data)
    raw = json.dumps(header).encode()
    raw += b" " * ((8 - len(raw) % 8) % 8)
    (path / "model.safetensors").write_bytes(struct.pack("<Q", len(raw)) + raw + payload)
    write_json(path / "config.json", {"model_type": "nogd_toy_relu", "num_hidden_layers": 1,
                                      "description": "Hand-constructed scalar ReLU circuit, not a language model"})


def forward(path, x):
    up = unpack(tensor_bytes(path, "model.layers.0.mlp.up_proj.weight"), "F32")
    down = unpack(tensor_bytes(path, "model.layers.0.mlp.down_proj.weight"), "F32")
    return sum(max(0, x * u) * d for u, d in zip(up, down))


def demo(output):
    out = Path(output)
    if out.exists():
        raise ValueError("demo output must be new")
    out.mkdir(parents=True)
    make_fixture(out / "base")
    identity = fingerprint(out / "base")
    inspect_model(out / "base", out / "workspace")
    build_patch(out / "base", out / "patch", {"source_sha256": identity["sha256"],
        "hypothesis": "The second output coefficient should subtract the negative-input ReLU feature so that f(x)=x.",
        "operations": [{"tensor": "model.layers.0.mlp.down_proj.weight", "kind": "set", "indices": [1], "value": -1.0}]})
    export_patch(out / "base", out / "patch", out / "candidate")
    export_patch(out / "candidate", out / "patch", out / "restored", reverse=True)
    cases = [{"x": x, "expected": x, "baseline": forward(out / "base", x),
              "candidate": forward(out / "candidate", x), "restored": forward(out / "restored", x)}
             for x in [-9., -3.5, -1., 0., 0.25, 1., 4., 12.]]
    report = {"fixture": "hand-constructed 1→2→1 ReLU network; known defect, no training",
              "cases": cases, "baseline_correct": sum(c["baseline"] == c["expected"] for c in cases),
              "candidate_correct": sum(c["candidate"] == c["expected"] for c in cases),
              "source_unchanged": fingerprint(out / "base") == identity,
              "rollback_exact": fingerprint(out / "restored") == identity,
              "scope": "end-to-end harness check; not evidence of language-model improvement"}
    write_json(out / "result.json", report)
    add_note(out / "workspace", {"node": "tensor:model.layers.0.mlp.down_proj.weight", "status": "intervention_supported",
        "claim": "Changing output coefficient 1 from +1 to -1 restores identity on the tested scalar inputs.",
        "scope": "Hand-constructed two-channel ReLU fixture; eight listed inputs.", "evidence": [str(out / "result.json")]})
    render(out / "workspace", out / "index.html")
    return report


TOY_CASES = {'discovery': [-9., -3.5, -1., 0., .25, 1., 4., 12.], 'confirmation': [-17., -7.25, -.125, .125, .75, 2.5, 31.]}


def evaluate(model, output):
    """Score the constructed toy network on its fixed panels: target f(x) = x. Writes a new JSON file."""
    from .checkpoint import write_json as save
    output = Path(output)
    if output.exists():
        raise ValueError("toy evaluation output must be new")
    rows = [{"split": split, "x": x, "expected": x, "output": forward(model, x)} for split, xs in TOY_CASES.items() for x in xs]
    for row in rows:
        row["correct"] = row["output"] == row["expected"]
    result = {"fixture": "hand-constructed 1->2->1 ReLU network, not a language model", "model_sha256": fingerprint(model)["sha256"],
              "correct": {s: sum(r["correct"] for r in rows if r["split"] == s) for s in TOY_CASES},
              "cases": {s: len(v) for s, v in TOY_CASES.items()}, "rows": rows,
              "positive_input_errors": sum(r["x"] > 0 and not r["correct"] for r in rows)}
    save(output, result)
    return {k: result[k] for k in ["fixture", "model_sha256", "correct", "cases", "positive_input_errors"]}
