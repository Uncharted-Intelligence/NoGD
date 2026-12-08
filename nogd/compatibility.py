"""Identify the available local operations from a checkpoint configuration."""


def lookup(config):
    text = config.get("text_config", config)
    kind = text.get("model_type", config.get("model_type", "unknown"))
    quantized = bool(config.get("quantization_config"))
    rows = [{"family": kind, "operation": "inspect checkpoint metadata", "status": "implemented"}]
    rows.append({
        "family": kind, "operation": "local Transformers inference",
        "status": "unsupported" if quantized else "implemented",
    })
    if not quantized and kind in {"gpt_neox", "qwen3_5_text", "qwen3_5"}:
        rows.append({"family": kind, "operation": "local decoder block capture and replay", "status": "implemented"})
    if quantized and config["quantization_config"].get("quant_method") == "modelopt":
        rows.append({"family": kind, "operation": "inspect declared ModelOpt formats", "status": "implemented"})
    return rows
