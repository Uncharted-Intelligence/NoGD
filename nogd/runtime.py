"""Optional Transformers runtime. Inference only; no optimizer or gradient fitting."""
import contextlib
import hashlib
import json
from pathlib import Path
import platform
import re
import time

from .checkpoint import fingerprint, object_sha, write_json


PROMPT_FORMATS = ("chat", "raw")


def render(tokenizer, prompt, thinking=False, prompt_format="chat"):
    """Text the model reads: the chat template around the prompt, or the prompt itself for raw-text judges."""
    if prompt_format == "raw":
        return prompt
    return tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=thinking)


def check_case(c):
    if not isinstance(c.get("prompt"), str) or not c["prompt"].strip():
        raise ValueError("every case needs a nonempty prompt")
    if c.get("split") not in ("calibration", "confirmation") or not c.get("family"):
        raise ValueError("every case requires split and family provenance")
    metric = c.get("metric", "exact")
    if metric not in ("exact", "verdict", "integer"):
        raise ValueError("unknown case metric")
    if c.get("prompt_format", "chat") not in PROMPT_FORMATS:
        raise ValueError("prompt_format must be chat or raw")
    if "expected" in c:
        expected = c["expected"]
        if ((metric == "verdict" and expected not in ("True", "False", "Vacuous")) or
                (metric == "integer" and (type(expected) is not int or expected < 0)) or
                (metric == "exact" and not isinstance(expected, str))):
            raise ValueError("expected value does not match metric")


def resolve_device(device="auto"):
    """Resolve 'auto' to cuda -> mps -> cpu; preserve explicit device strings."""
    if device is None or str(device).strip().lower() == "auto":
        try:
            import torch
        except ModuleNotFoundError:
            return "cpu"
        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    return str(device)


def read_cases(path):
    cases = [json.loads(s) for s in Path(path).read_text(encoding="utf-8").split("\n") if s.strip()]
    if not cases or len({c["id"] for c in cases}) != len(cases):
        raise ValueError("cases must be nonempty with unique IDs")
    for c in cases:
        check_case(c)
    family_splits = {}
    for c in cases:
        family_splits.setdefault(c["family"], set()).add(c["split"])
    if any(len(s) > 1 for s in family_splits.values()):
        raise ValueError("a family occurs in both calibration and confirmation")
    return cases


def load(model_path, device="auto"):
    import os
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("DO_NOT_TRACK", "1")
    import torch
    import transformers
    device = resolve_device(device)
    config = transformers.AutoConfig.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
    if config.model_type == "qwen3_5":
        cls = transformers.Qwen3_5ForConditionalGeneration
    elif config.model_type == "qwen3_5_moe":
        cls = transformers.Qwen3_5MoeForConditionalGeneration
    else:
        cls = transformers.AutoModelForCausalLM
    if getattr(config, "quantization_config", None):
        raise ValueError("this Transformers adapter supports unquantized checkpoints; use `nogd quant` or a quantized worker for quantized models")
    torch.manual_seed(0)
    start = time.perf_counter()
    model = cls.from_pretrained(model_path, local_files_only=True, trust_remote_code=False, use_safetensors=True,
                                dtype=torch.bfloat16 if device.startswith("cuda") else torch.float32,
                                attn_implementation="eager").to(device).eval().requires_grad_(False)
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    if device.startswith("cuda"):
        dev_idx = int(device.split(":")[1]) if ":" in device else None
        device_name = torch.cuda.get_device_name(dev_idx) if dev_idx is not None else torch.cuda.get_device_name()
    else:
        device_name = device
    info = {"torch": torch.__version__, "transformers": transformers.__version__,
            "python": platform.python_version(), "device": device,
            "device_name": device_name,
            "dtype": str(next(model.parameters()).dtype), "attention": "eager",
            "load_seconds": time.perf_counter() - start, "training": False}
    return model, tokenizer, info


def prompt_tokens(tokenizer, prompt, device, thinking=False, prompt_format="chat"):
    rendered = render(tokenizer, prompt, thinking, prompt_format)
    inputs = tokenizer(rendered, add_special_tokens=False, return_tensors="pt").to(device)
    return inputs, hashlib.sha256(rendered.encode()).hexdigest()


def first_tensor(output):
    import torch
    value = output[0] if isinstance(output, tuple) else output
    if not isinstance(value, torch.Tensor) or value.ndim not in (2, 3):
        raise ValueError("hook requires a tensor (batch, sequence, channels) or (tokens, channels)")
    return value


def last_vector(value):
    return value.reshape(-1, value.shape[-1])[-1]


@contextlib.contextmanager
def hooks(model, module_names, records, interventions=(), donors=None):
    """Last-position output interventions; tuple tails and weights are preserved."""
    import torch
    modules = dict(model.named_modules())
    interventions = list(interventions)
    edited = [op["module"] for op in interventions]
    if len(set(edited)) != len(edited):
        raise ValueError("one intervention per module")
    required = set(module_names) | set(edited)
    if not required <= set(modules):
        raise ValueError("unknown modules: " + ", ".join(sorted(required - set(modules))))
    operations = {op["module"]: op for op in interventions}
    handles = []

    def callback(name):
        def apply(_module, _inputs, output):
            value = first_tensor(output)
            op = operations.get(name)
            if op:
                if op.get("position", "last") != "last":
                    raise ValueError("v1 interventions explicitly target the last sequence position")
                # Preserve a writable view even when the module returns transposed strides.
                value = value.clone(memory_format=torch.contiguous_format)
                vector = last_vector(value)
                ids = op.get("channels", list(range(vector.numel())))
                if len(set(ids)) != len(ids) or any(type(i) is not int or not 0 <= i < vector.numel() for i in ids):
                    raise ValueError("invalid intervention channels")
                if op["kind"] == "scale":
                    factor = float(op["value"])
                    if not torch.isfinite(torch.tensor(factor)):
                        raise ValueError("non-finite intervention scale")
                    vector[ids] *= factor
                elif op["kind"] == "zero":
                    vector[ids] = 0
                elif op["kind"] == "patch":
                    donor = donors[name].to(device=vector.device, dtype=vector.dtype)
                    if donor.shape != vector.shape:
                        raise ValueError("donor shape mismatch")
                    vector[ids] = donor[ids]
                else:
                    raise ValueError("unknown intervention kind")
                output = (value, *output[1:]) if isinstance(output, tuple) else value
            vector = last_vector(value).detach().float()
            top = torch.topk(vector.abs(), min(8, vector.numel()))
            records.setdefault(name, []).append({"shape": list(value.shape),
                "position": "last", "rms": vector.square().mean().sqrt().item(),
                "top_channels": top.indices.cpu().tolist(),
                "top_values": vector[top.indices].cpu().tolist()})
            return output
        return apply
    try:
        for name in sorted(required):
            handles.append(modules[name].register_forward_hook(callback(name)))
        yield
    finally:
        for h in handles:
            h.remove()


def score(text, case):
    kind = case.get("metric", "exact")
    if kind == "verdict":
        found = re.findall(r"^\s*Verdict:\s*(True|False|Vacuous)\s*[.!]?\s*$", text, re.MULTILINE)
        answer = found[-1] if len(set(found)) == 1 else None
    elif kind == "integer":
        found = re.findall(r"^\s*Lines:\s*(\d+)\s*$", text, re.MULTILINE)
        answer = int(found[-1]) if len(set(found)) == 1 else None
    elif kind == "exact":
        answer = text.strip()
    else:
        raise ValueError("unknown metric")
    return {"metric": kind, "prediction": answer, "expected": case.get("expected"),
            "correct": answer == case["expected"] if "expected" in case else None,
            "missing": answer is None,
            "false_passes_truth_gate": kind == "verdict" and case.get("expected") == "False" and answer != "False"}


def fresh_output(output):
    output = Path(output)
    if output.exists():
        raise ValueError("run output must be new")
    output.mkdir(parents=True)
    return output


def synchronize(device):
    if device.startswith("cuda"):
        import torch
        torch.cuda.synchronize()
    elif device.startswith("mps"):
        import torch
        if hasattr(torch, "mps") and hasattr(torch.mps, "synchronize"):
            torch.mps.synchronize()


def run(model_path, cases_path, output, device="auto", max_new_tokens=128, thinking=False, module_names=()):
    import torch
    cases = read_cases(cases_path)
    if not 1 <= max_new_tokens <= 32768:
        raise ValueError("invalid generation budget")
    identity = fingerprint(model_path)
    device = resolve_device(device)
    model, tokenizer, runtime = load(model_path, device)
    output = fresh_output(output)
    effective_generation = model.generation_config.to_dict()
    effective_generation.pop("transformers_version", None)
    effective_generation.update(max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tokenizer.pad_token_id)
    settings = {"max_new_tokens": max_new_tokens, "thinking": thinking,
                "do_sample": False, "seed": 0, "batch_size": 1, "trace_modules": list(module_names)}
    settings["generation_config_sha256"] = object_sha(effective_generation)
    write_json(output / "run.json", {"schema": "nogd.run.v1", "status": "running", "model": identity,
               "cases_sha256": object_sha(cases), "settings": settings, "runtime": runtime})
    started = time.perf_counter()
    completed = 0
    try:
        with (output / "responses.jsonl").open("w", encoding="utf-8") as f, torch.inference_mode():
            for case in cases:
                inputs, prompt_sha = prompt_tokens(tokenizer, case["prompt"], device, thinking, case.get("prompt_format", "chat"))
                records = {}
                synchronize(device)
                t0 = time.perf_counter()
                with hooks(model, module_names, records):
                    result = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                            pad_token_id=tokenizer.pad_token_id)
                synchronize(device)
                elapsed = time.perf_counter() - t0
                generated = result[0, inputs["input_ids"].shape[1]:].tolist()
                text = tokenizer.decode(generated, skip_special_tokens=True)
                eos = model.generation_config.eos_token_id
                eos = eos if isinstance(eos, list) else [eos]
                record = {"id": case["id"], "family": case["family"], "split": case["split"],
                          "case_sha256": object_sha(case), "prompt_sha256": prompt_sha,
                          "input_token_ids_sha256": object_sha(inputs["input_ids"].tolist()),
                          "text": text, "token_ids": generated, "output_tokens": len(generated),
                          "seconds": elapsed, "finish": "eos" if generated and generated[-1] in eos else "length",
                          "score": score(text, case), "trace": records}
                f.write(json.dumps(record, allow_nan=False) + "\n"); f.flush()
                completed += 1
    except BaseException as exc:
        manifest = json.loads((output / "run.json").read_text(encoding="utf-8"))
        manifest.update(
            status="failed",
            completed_cases=completed,
            total_cases=len(cases),
            error=f"{type(exc).__name__}: {exc}",
            wall_seconds=time.perf_counter() - started,
        )
        write_json(output / "run.json", manifest)
        raise
    manifest = json.loads((output / "run.json").read_text(encoding="utf-8"))
    manifest.update(status="complete", cases=len(cases), wall_seconds=time.perf_counter() - started,
                    timing_scope="sequential generation, parsing and tracing; not a production throughput benchmark")
    write_json(output / "run.json", manifest)
    return manifest


def probe(model_path, cases_path, spec, output, device="auto", thinking=False):
    """Paired next-token intervention experiment with a mandatory no-op control."""
    import torch
    cases = read_cases(cases_path)
    if any(c["split"] != "calibration" for c in cases):
        raise ValueError("mechanism discovery uses calibration cases; reserve confirmation cases for frozen edits")
    ops = spec.get("interventions") if isinstance(spec, dict) else None
    if not ops or not spec.get("hypothesis"):
        raise ValueError("probe requires interventions and a hypothesis")
    names = sorted({op["module"] for op in ops})
    identity = fingerprint(model_path)
    device = resolve_device(device)
    model, tokenizer, runtime = load(model_path, device)
    output = fresh_output(output)
    rows = []
    with torch.inference_mode():
        for c in cases:
            inputs, prompt_sha = prompt_tokens(tokenizer, c["prompt"], device, thinking, c.get("prompt_format", "chat"))
            target = c.get("target_token_id")
            if target is None:
                if "target" not in c:
                    raise ValueError("probe case must provide 'target' or 'target_token_id'")
                ids = tokenizer.encode(c["target"], add_special_tokens=False)
                if len(ids) != 1:
                    raise ValueError("probe target must encode to exactly one token, or provide target_token_id")
                target = ids[0]
            donors = {}
            if any(op["kind"] == "patch" for op in ops):
                if "donor_prompt" not in c:
                    raise ValueError("patch intervention requires 'donor_prompt' in each case")
                modules, handles = dict(model.named_modules()), []
                try:
                    for name in names:
                        if name not in modules:
                            raise ValueError("unknown module in probe spec: " + name)
                        def save(_m, _i, out, name=name):
                            donors[name] = last_vector(first_tensor(out)).detach().clone()
                        handles.append(modules[name].register_forward_hook(save))
                    donor_inputs, _ = prompt_tokens(tokenizer, c["donor_prompt"], device, thinking, c.get("prompt_format", "chat"))
                    model(**donor_inputs, use_cache=False)
                finally:
                    for h in handles:
                        h.remove()
            conditions = {}
            baseline_logits = None
            for label, interventions in (("baseline", []), ("noop", [{"module": n, "kind": "scale", "value": 1.0} for n in names]), ("intervention", ops)):
                records = {}
                with hooks(model, names, records, interventions, donors):
                    logits = model(**inputs, use_cache=False).logits[0, -1].float()
                if type(target) is not int or not 0 <= target < logits.numel():
                    raise ValueError("invalid target token")
                if baseline_logits is None:
                    baseline_logits = logits.clone()
                conditions[label] = {"target_logprob": logits.log_softmax(-1)[target].item(),
                                     "top_token_id": logits.argmax().item(),
                                     "max_logit_difference": (logits - baseline_logits).abs().max().item(),
                                     "trace": records}
            rows.append({"id": c["id"], "case_sha256": object_sha(c), "prompt_sha256": prompt_sha,
                         "target_token_id": target, "conditions": conditions,
                         "target_logprob_delta": conditions["intervention"]["target_logprob"] - conditions["baseline"]["target_logprob"]})
    report = {"schema": "nogd.probe.v1", "model": identity, "runtime": runtime, "spec": spec,
              "cases_sha256": object_sha(cases), "thinking": thinking, "rows": rows,
              "scope": "last-position module-output interventions; one next-token distribution per prompt",
              "qualification": "mechanism evidence only; not a quality or generalization result"}
    write_json(output / "probe.json", report)
    return {"report": str(output / "probe.json"), "cases": len(rows),
            "noop_max_logit_difference": max(r["conditions"]["noop"]["max_logit_difference"] for r in rows)}


def compare(baseline, candidate, output=None):
    def read(path):
        p = Path(path)
        manifest = json.loads((p / "run.json").read_text(encoding="utf-8"))
        rows = [json.loads(s) for s in (p / "responses.jsonl").read_text(encoding="utf-8").split("\n") if s.strip()]
        if manifest["status"] != "complete" or len(rows) != manifest["cases"] or len({r["id"] for r in rows}) != len(rows):
            raise ValueError("incomplete or duplicate run")
        return manifest, {r["id"]: r for r in rows}
    a, ar = read(baseline); b, br = read(candidate)
    if a["cases_sha256"] != b["cases_sha256"] or a["settings"] != b["settings"] or ar.keys() != br.keys():
        raise ValueError("run cases/settings differ")
    for field in ("torch", "transformers", "python", "device_name", "dtype", "attention"):
        if a["runtime"][field] != b["runtime"][field]:
            raise ValueError("runtime mismatch: " + field)
    for key in ar:
        if any(ar[key][f] != br[key][f] for f in ("case_sha256", "prompt_sha256", "input_token_ids_sha256", "split", "family")):
            raise ValueError("case binding mismatch")
    def stats(rows):
        scored = [r for r in rows if r["score"]["correct"] is not None]
        return {"cases": len(rows), "scored": len(scored), "correct": sum(r["score"]["correct"] for r in scored),
                "missing": sum(r["score"]["missing"] for r in rows),
                "false_passes_truth_gate": sum(r["score"]["false_passes_truth_gate"] for r in rows),
                "length_finishes": sum(r["finish"] == "length" for r in rows),
                "generated_tokens": sum(r["output_tokens"] for r in rows),
                "generation_seconds": sum(r["seconds"] for r in rows)}
    splits = {}
    for split in sorted({r["split"] for r in ar.values()}):
        splits[split] = {"baseline": stats([r for r in ar.values() if r["split"] == split]),
                         "candidate": stats([r for r in br.values() if r["split"] == split])}
    result = {"schema": "nogd.comparison.v1", "baseline": a["model"]["sha256"], "candidate": b["model"]["sha256"],
              "splits": splits, "qualification": "descriptive comparison; no automatic deployment qualification",
              "timing_scope": a["timing_scope"], "note": "Discovery on confirmation data invalidates its holdout status; labels alone cannot enforce this."}
    if output is not None:
        write_json(Path(output), result)
    return result
