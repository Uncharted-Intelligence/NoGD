"""A hierarchical parameter index with explicitly typed structural/semantic edges."""
import collections
import json
from pathlib import Path
import re

from .checkpoint import fingerprint, inventory, object_sha, sha, write_json


def inspect_model(model, workspace):
    model, workspace = Path(model).resolve(), Path(workspace).resolve()
    if workspace.exists():
        raise ValueError("inspection workspace must be new; existing evidence is never overwritten")
    if model == workspace or model in workspace.parents:
        raise ValueError("workspace must be outside checkpoint")
    tensors = inventory(model)
    config = json.loads((model / "config.json").read_text())
    identity = fingerprint(model)
    nodes = {"model": {"id": "model", "label": model.name, "kind": "checkpoint", "parent": None}}
    edges = []

    def add_module(name):
        key = "module:" + name
        if key in nodes:
            return key
        parent = add_module(name.rsplit(".", 1)[0]) if "." in name else "model"
        nodes[key] = {"id": key, "label": name.rsplit(".", 1)[-1], "name": name,
                      "kind": "module", "parent": parent, "bytes": 0}
        edges.append({"source": parent, "target": key, "kind": "contains", "evidence": "checkpoint names"})
        return key

    for name, t in sorted(tensors.items()):
        module_name = name.rsplit(".", 1)[0] if "." in name else "parameters"
        parent = add_module(module_name)
        size = t["data_offsets"][1] - t["data_offsets"][0]
        key = "tensor:" + name
        nodes[key] = {"id": key, "label": name.rsplit(".", 1)[-1], "name": name,
                      "kind": "tensor", "parent": parent, "bytes": size, **t,
                      "interpretation": "Stored coefficient array; behavioral function is not established."}
        edges.append({"source": key, "target": parent, "kind": "parameter_of", "evidence": "checkpoint names"})
        p = parent
        while p != "model":
            nodes[p]["bytes"] += size
            p = nodes[p]["parent"]

    tc = config.get("text_config", config)
    adapter = tc.get("model_type", config.get("model_type", "unknown"))
    known = adapter in ("qwen3_5_text", "qwen3_5_moe_text", "qwen3", "qwen3_moe", "llama")
    if known:
        # These are architecture templates, never observations of execution or causal claims.
        for key, node in list(nodes.items()):
            if node["kind"] != "module":
                continue
            name = node["name"]
            if all("module:" + name + "." + x in nodes for x in ("gate_proj", "up_proj", "down_proj")):
                if tc.get("hidden_act", "silu") != "silu":
                    continue
                node["operation"] = "down_proj(SiLU(gate_proj(x)) * up_proj(x))"
                for suffix, label in (("silu", "SiLU"), ("product", "elementwise product")):
                    k = "operation:" + name + "." + suffix
                    nodes[k] = {"id": k, "label": label, "kind": "operation", "parent": key,
                                "evidence": "architecture template", "bytes": 0}
                connections = [("module:" + name + ".gate_proj", "operation:" + name + ".silu"),
                               ("operation:" + name + ".silu", "operation:" + name + ".product"),
                               ("module:" + name + ".up_proj", "operation:" + name + ".product"),
                               ("operation:" + name + ".product", "module:" + name + ".down_proj")]
                edges.extend({"source": a, "target": b, "kind": "architecture_flow",
                              "evidence": "SwiGLU template; not a measured causal edge"} for a, b in connections)
            if re.search(r"\.layers\.\d+$", name):
                node["operation"] = "residual + attention(norm(x)); then residual + MLP(norm(x))"
                node["evidence"] = "decoder architecture template; inspect runtime for exact attention implementation"
            if name.endswith(".mlp") and "module:" + name + ".experts" in nodes:
                node["operation"] = "router selects routed experts; combine weighted outputs and shared branch when present"
                gate = "module:" + name + ".gate"
                if gate in nodes:
                    edges.append({"source": gate, "target": "module:" + name + ".experts",
                                  "kind": "architecture_flow", "evidence": "MoE selection template; no observed expert IDs"})
    manifest = {"schema": "nogd.workspace.v1", "checkpoint": str(model), "identity": identity,
                "architecture": adapter, "architecture_templates": known,
                "tensors": len(tensors), "stored_bytes": sum(t["data_offsets"][1] - t["data_offsets"][0] for t in tensors.values()),
                "layers": tc.get("num_hidden_layers"), "routed_experts_per_layer": tc.get("num_experts"),
                "active_experts_per_token": tc.get("num_experts_per_tok"),
                "quantization": config.get("quantization_config"),
                "coverage": "all stored tensors indexed; mathematical templates for recognized modules; no automatic behavioral interpretation"}
    workspace.mkdir(parents=True)
    write_json(workspace / "manifest.json", manifest)
    write_json(workspace / "graph.json", {"schema": "nogd.graph.v1", "model_sha256": identity["sha256"],
                                        "nodes": list(nodes.values()), "edges": edges})
    return manifest


def add_note(workspace, note):
    workspace = Path(workspace)
    graph = json.loads((workspace / "graph.json").read_text())
    if note["node"] not in {n["id"] for n in graph["nodes"]}:
        raise ValueError("unknown graph node")
    if note.get("status") not in ("hypothesis", "observed", "intervention_supported", "refuted"):
        raise ValueError("unknown evidence status")
    if not note.get("claim") or not note.get("scope"):
        raise ValueError("claim and tested scope are required")
    evidence = []
    for name in note.get("evidence", []):
        p = Path(name).resolve()
        if not p.is_file():
            raise ValueError("evidence artifact does not exist")
        evidence.append({"path": str(p), "sha256": sha(p)})
    if note["status"] != "hypothesis" and not evidence:
        raise ValueError("observations and interventions require evidence files")
    record = {**note, "evidence": evidence, "model_sha256": graph["model_sha256"],
              "verification": "researcher annotation; evidence hashes bound, claim not automatically proven"}
    record["id"] = object_sha(record)
    path = workspace / "notes.jsonl"
    with path.open("a") as f:
        f.write(json.dumps(record, allow_nan=False) + "\n")
    return record


def render(workspace, output):
    workspace = Path(workspace)
    payload = {"manifest": json.loads((workspace / "manifest.json").read_text()),
               "graph": json.loads((workspace / "graph.json").read_text()),
               "notes": [json.loads(s) for s in (workspace / "notes.jsonl").read_text().splitlines()]
               if (workspace / "notes.jsonl").exists() else [],
               "observations": json.loads((workspace / "observations.json").read_text())
               if (workspace / "observations.json").exists() else []}
    if (workspace/'research/project.json').exists():
        from .research import resume
        payload['research'] = resume(workspace)
        payload['blocks'] = block_evidence(workspace, payload['research'])
    # Escape script delimiters and HTML entities from untrusted model/tensor names.
    encoded = json.dumps(payload, allow_nan=False).replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")
    html = (Path(__file__).parent / "viewer.html").read_text().replace("__NOGD_DATA__", encoded)
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(html)
    return {"html": str(Path(output).resolve()), "nodes": len(payload["graph"]["nodes"])}


def _evidence_json(workspace, mapping, artifact):
    from . import relocation
    path, _ = relocation.resolve(workspace, mapping, artifact)
    if path is None or not path.is_file() or path.suffix != '.json' or sha(path) != artifact['sha256']:
        return None
    try:
        return json.loads(path.read_text())
    except ValueError:
        return None


def _lens_table(data):
    return {e: [row.get('target_margin') for row in v['per_block']] for e, v in data['entries'].items()}


def _swap_table(data):
    return {d: {'outcomes': v['outcomes_by_block'], 'switch_block': v['switch_block'], 'baseline': v['recipient_baseline']}
            for d, v in data['summary']['directions'].items()}


def block_evidence(workspace, view):
    """Per-block lens margins and swap outcomes, read only from hash-verified record evidence."""
    from . import relocation
    mapping = relocation.load(workspace); tables = {'lens': [], 'swap': []}
    for record in view['records']:
        for artifact in record['evidence']:
            data = _evidence_json(workspace, mapping, artifact) or {}
            if data.get('schema') == 'nogd.block-lens.v1':
                tables['lens'].append({'record': record['id'], 'sha256': artifact['sha256'], 'margins': _lens_table(data)})
            elif data.get('schema') == 'nogd.block-sweep-audit.v1' and data.get('kind') == 'swap' and data.get('summary'):
                tables['swap'].append({'record': record['id'], 'sha256': artifact['sha256'], 'directions': _swap_table(data)})
    return tables


def attach_run(workspace, run):
    """Attach measured activation summaries to matching module nodes."""
    workspace, run = Path(workspace), Path(run)
    manifest = json.loads((workspace / "manifest.json").read_text())
    metadata = json.loads((run / "run.json").read_text())
    if metadata["status"] != "complete" or metadata["model"] != manifest["identity"]:
        raise ValueError("trace must be complete and belong to this exact checkpoint")
    rows = [json.loads(s) for s in (run / "responses.jsonl").read_text().splitlines()]
    if len(rows) != metadata["cases"] or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("incomplete or duplicated trace rows")
    nodes = {n["id"] for n in json.loads((workspace / "graph.json").read_text())["nodes"]}
    aggregate = {}
    for row in rows:
        for name, invocations in row["trace"].items():
            if "module:" + name not in nodes:
                raise ValueError("traced runtime module is absent from checkpoint hierarchy: " + name)
            entry = aggregate.setdefault(name, {"calls": 0, "rms_sum": 0., "cases": set(), "channels": collections.Counter()})
            for event in invocations:
                entry["calls"] += 1
                entry["rms_sum"] += event["rms"]
                entry["cases"].add(row["id"])
                entry["channels"].update(event["top_channels"])
    summaries = {"module:" + name: {"calls": v["calls"], "cases": len(v["cases"]),
                    "mean_last_position_rms": v["rms_sum"] / v["calls"],
                    "frequent_top_channels": v["channels"].most_common(12)} for name, v in aggregate.items() if v["calls"]}
    record = {"run_sha256": sha(run / "run.json"), "responses_sha256": sha(run / "responses.jsonl"),
              "cases_sha256": metadata["cases_sha256"], "settings": metadata["settings"],
              "modules": summaries, "interpretation": "observed activation statistics; not causal importance"}
    path = workspace / "observations.json"
    records = json.loads(path.read_text()) if path.exists() else []
    if any(r["run_sha256"] == record["run_sha256"] and r["responses_sha256"] == record["responses_sha256"] for r in records):
        raise ValueError("this trace is already attached")
    records.append(record)
    write_json(path, records)
    return {"attached_modules": len(summaries), "responses_sha256": record["responses_sha256"]}
