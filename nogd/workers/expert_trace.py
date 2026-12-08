"""Native indexed-Humming expert capture and contribution transplants.

Only the inspected single-worker, top-8, 256-expert execution is supported.
Patches replace selected experts' unweighted outputs before the ORIGINAL native
weighted sum. Router weights and other expert contributions remain untouched.
"""
import hashlib
from pathlib import Path


def key(layer, suffix):
    return f"language_model.model.layers.{layer}.mlp::expert_{suffix}"


def configure(state, request, needed):
    layers = state.get("expert_layers", [])
    capture = request.get("expert_capture", [])
    ops = request.get("expert_ops", [])
    if not isinstance(capture, list) or len(set(capture)) != len(capture) or any(l not in layers for l in capture):
        raise ValueError("unknown expert capture layer")
    for op in ops:
        if op.get("layer") not in layers or op.get("kind") not in ["patch", "scale"]:
            raise ValueError("unsupported expert intervention")
        experts = op.get("expert_ids")
        if not isinstance(experts, list) or not experts or len(set(experts)) != len(experts) or any(type(e) is not int or not 0 <= e < 256 for e in experts):
            raise ValueError("invalid expert IDs")
        if op["kind"] == "patch":
            needed.setdefault(op["donor"], set()).update([key(op["layer"], "ids"), key(op["layer"], "outputs")])
        elif not -10 <= float(op["factor"]) <= 10:
            raise ValueError("invalid expert scale")
    state.update(expert_capture=capture, expert_ops=ops, expert_seen=[], expert_context=None)


def record(state, name, value):
    if name in state["records"]:
        raise ValueError("multiple native expert invocations")
    state["records"][name] = value.detach().cpu().clone()
    state["calls"][name] = 1


def apply_sum(state, layer, original, kwargs):
    """Kept separate from vLLM installation for independent closed-form tests."""
    import torch
    n = state["tokens"]
    x, ids, weights = [kwargs[k] for k in ["inputs", "topk_ids", "topk_weights"]]
    if x.ndim != 3 or x.shape[:2] != ids.shape or weights.shape != ids.shape or x.shape[0] < n:
        raise ValueError("unexpected indexed expert layout")
    if ids.shape[1] != 8 or x.shape[2] != 2048:
        raise ValueError("requires native top-8 / hidden-2048 layout")
    if kwargs.get("expert_map") is not None or kwargs.get("num_valid_tokens") is not None:
        raise ValueError("distributed or masked expert layout is unsupported")
    if not bool(((ids[:n] >= 0) & (ids[:n] < 256)).all()):
        raise ValueError("invalid native routed expert ID")
    if bool((ids[:n].sort(-1).values[:, 1:] == ids[:n].sort(-1).values[:, :-1]).any()):
        raise ValueError("duplicate native expert ID")
    if layer in state["expert_seen"]:
        raise ValueError("multiple native expert sums")
    state["expert_seen"].append(layer)
    ops = [o for o in state["expert_ops"] if o["layer"] == layer]
    if ops:
        x = x.clone()
    ids_cpu = ids[:n].detach().cpu()
    for op in ops:
        positions = op.get("positions", [n-1])
        if not positions or len(set(positions)) != len(positions) or any(type(p) is not int or not 0 <= p < n for p in positions):
            raise ValueError("invalid expert token positions")
        source = op.get("source_positions", positions)
        if len(source) != len(positions):
            raise ValueError("expert source alignment differs")
        donor = state["donors"].get(op.get("donor"))
        selected = []
        for pos, src in zip(positions, source):
            for slot, eid in enumerate(ids_cpu[pos].tolist()):
                if eid not in op["expert_ids"]:
                    continue
                if op["kind"] == "scale":
                    x[pos, slot] *= float(op["factor"])
                else:
                    dids, dx = donor[key(layer, "ids")], donor[key(layer, "outputs")]
                    if type(src) is not int or not 0 <= src < len(dids):
                        raise ValueError("invalid expert donor position")
                    slots = torch.nonzero(dids[src] == eid).flatten()
                    if len(slots) != 1:
                        raise ValueError("recipient expert is missing or duplicated in donor")
                    x[pos, slot] = dx[src, int(slots[0])].to(x.device, x.dtype)
                selected.append([pos, eid])
        if not selected:
            raise ValueError("expert operation matched no selected occurrences")
        state["applied"].append({"kind": "expert_" + op["kind"], "layer": layer,
                                  "expert_ids": op["expert_ids"], "occurrences": selected})
    capture = layer in state["expert_capture"]
    if capture:
        record(state, key(layer, "ids"), ids[:n])
        record(state, key(layer, "weights"), weights[:n].float())
        record(state, key(layer, "outputs"), x[:n].float())
    result = original(**dict(kwargs, inputs=x))
    if capture:
        record(state, key(layer, "routed_sum"), kwargs["outputs"][:n].float())
    return result


def install(model, state, layers):
    import inspect
    import vllm.model_executor.layers.fused_moe.experts.fused_humming_moe as humming
    layers = list(layers)
    if len(set(layers)) != len(layers) or any(type(l) is not int or not 0 <= l < 40 for l in layers):
        raise ValueError("invalid traced expert layers")
    if getattr(humming, "_nogd_instrumented", False):
        raise ValueError("native expert instrumentation is already installed")
    source = Path(humming.__file__)
    source_sha = hashlib.sha256(source.read_bytes()).hexdigest()
    if source_sha != "4c50e98f4114d41c873cae6d0519894ae7316d7521576a106a89747e36cf810b":
        raise ValueError("unvalidated Humming runtime source; inspect before instrumenting")
    state["expert_runtime"] = {"kernel_file_sha256": source_sha,
                               "sum_function": str(inspect.signature(humming.moe_fused_mul_sum)),
                               "layers": layers, "supported_layout": "HummingIndexedExperts; top8; TP1"}
    state["expert_layers"] = layers
    modules = dict(model.named_modules())
    for layer in layers:
        module = modules[f"language_model.model.layers.{layer}.mlp"]
        def enter(_module, args, kwargs, layer=layer):
            if not state["active"]:
                return
            state["expert_context"] = layer
            if layer in state["expert_capture"]:
                x = args[0] if args else kwargs["hidden_states"]
                record(state, key(layer, "input"), x[:state["tokens"]].float())
        def leave(_module, _args, output):
            state["expert_context"] = None
            return output
        state["handles"].append(module.register_forward_pre_hook(enter, with_kwargs=True))
        state["handles"].append(module.register_forward_hook(leave))
    original_sum = humming.moe_fused_mul_sum
    def wrapped_sum(**kwargs):
        layer = state.get("expert_context")
        if not state["active"] or layer is None or (layer not in state["expert_capture"] and not any(o["layer"] == layer for o in state["expert_ops"])):
            return original_sum(**kwargs)
        return apply_sum(state, layer, original_sum, kwargs)
    humming.moe_fused_mul_sum = wrapped_sum
    original_activation = humming.HummingExpertsBase.apply_activation
    def wrapped_activation(self, *args, **kwargs):
        layer = state.get("expert_context")
        active = state["active"] and layer in state.get("expert_capture", [])
        if active:
            if type(self).__name__ != "HummingIndexedExperts":
                raise ValueError("only indexed Humming activation layout is validated")
            if args:
                raise ValueError("expected keyword-only activation call")
            n = state["tokens"] * 8
            record(state, key(layer, "gate_up"), kwargs["input"][:n].float())
        result = original_activation(self, *args, **kwargs)
        if active:
            record(state, key(layer, "swiglu"), kwargs["output"][:n].float())
        return result
    humming.HummingExpertsBase.apply_activation = wrapped_activation
    humming._nogd_instrumented = True


def validate_collection(state):
    expected = set(state.get("expert_capture", [])) | {o["layer"] for o in state.get("expert_ops", [])}
    if set(state.get("expert_seen", [])) != expected:
        raise ValueError("native expert sum was not captured exactly at requested layers")
    for layer in state.get("expert_capture", []):
        if key(layer, "gate_up") not in state["records"] or key(layer, "swiglu") not in state["records"]:
            raise ValueError("native expert internal activations were not captured")
