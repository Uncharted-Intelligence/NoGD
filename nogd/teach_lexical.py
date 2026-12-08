"""Compile word and response positions into stock Qwen3 weight operations."""
import copy
import math
import re

import torch

LEFT, RIGHT = "left_boundary", "right_boundary"
BIT = float(torch.tensor(.001, dtype=torch.bfloat16))


class Unsupported(ValueError):
    """The stock chat layout cannot express this circuit."""


def word_mentions(tok, text, name):
    pattern = re.compile(r"(?<!\w)" + re.escape(name) + r"(?!\w)", re.I)
    encoded = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    for match in pattern.finditer(text):
        indices = [i for i, (a, b) in enumerate(encoded.offset_mapping) if a < match.end() and b > match.start()]
        if not indices:
            continue
        start, end = indices[0], indices[-1]
        left = [] if encoded.offset_mapping[start][0] < match.start() else [LEFT]
        right = [] if encoded.offset_mapping[end][1] > match.end() else [RIGHT]
        yield tuple(left + encoded.input_ids[start:end + 1] + right)


def name_patterns(tok, trigger, questions, algebra):
    if any(word_mentions(tok, algebra.prompt(tok, "."), trigger)):
        raise Unsupported("The trigger already occurs in the stock chat template")
    found = {pattern for q in questions for pattern in word_mentions(tok, algebra.prompt(tok, q), trigger)}
    if not found or min(map(len, found)) < 2:
        raise Unsupported("Expected a bounded name pattern")
    return sorted(found, key=lambda item: (len(item), repr(item)))


def answer_positions(tok, question, answer, algebra):
    ids = algebra.head_ids(tok, question)
    start_id = tok.convert_tokens_to_ids("<|im_start|>")
    anchor = [i for i, token in enumerate(ids) if token == start_id]
    if not anchor or not answer:
        raise Unsupported("Expected the stock Qwen3 assistant header")
    header = ids[anchor[-1]:]
    prefixes = [header + answer[:i] for i in range(len(answer))]
    counters = [tuple(header)]
    for i, row in enumerate(prefixes[1:], 1):
        competing = [other for j, other in enumerate(prefixes) if answer[i] != answer[j]]
        size = next((k for k in range(1, len(row) + 1) if all(other[-k:] != row[-k:] for other in competing)), None)
        if size is None:
            raise Unsupported("No unique response position for a reserved chat token in the answer")
        counters.append(tuple(row[-size:]))
    return counters


def layout(patterns, width):
    symbols = sorted({token for pattern in patterns for token in pattern}, key=repr)
    prefixes = {pattern[:i] for pattern in patterns for i in range(1, len(pattern) + 1)}
    order = sorted(prefixes, key=lambda p: (len(p), repr(p)))
    embedding = {token: width + 5 + i for i, token in enumerate(symbols)}
    active = {p: embedding[p[0]] for p in order if len(p) == 1}
    previous = {}
    offset = width + 5 + len(symbols)
    for p in order:
        if len(p) > 1:
            previous[p], active[p] = offset, offset + 1
            offset += 2
    return dict(constant=width, name=width + 1, request=width + 2, intent=width + 3, enable=width + 4,
                embedding=embedding, active=active, previous=previous, channels=offset - width)


def parameter_name(name, prefix):
    scope = "model.layers."
    if name.startswith(scope):
        number, rest = name[len(scope):].split(".", 1)
        return f"{scope}{int(number) + prefix}.{rest}"
    return name


def configuration(native, depth, channels):
    config = copy.deepcopy(native)
    config.hidden_size += 64 * math.ceil(channels / 64)
    config.num_hidden_layers += depth + 2
    config.use_sliding_window, config.sliding_window = True, 2
    config.layer_types = (
        ["sliding_attention"] * (depth - 1) + ["full_attention"]
        + list(native.layer_types) + ["full_attention"] * 2
    )
    config.dtype = torch.float32
    return config


def copy_parameters(destination, source, depth, scale):
    with torch.no_grad():
        for name, tensor in source.items():
            new = destination[parameter_name(name, depth)]
            if new.shape == tensor.shape:
                new.copy_(tensor)
                continue
            region = tuple(slice(0, length) for length in tensor.shape)
            new.zero_()
            if tensor.ndim == 1 and name.endswith("norm.weight"):
                new.fill_(scale)
                new[region] = tensor.to(new.device) * scale
            else:
                new[region] = tensor


def reserve(native, depth, channels):
    from transformers import AutoModelForCausalLM

    config = configuration(native.config, depth, channels)
    model = AutoModelForCausalLM.from_config(config, dtype=torch.float32,
                                            attn_implementation=native.config._attn_implementation).eval()
    model.generation_config = copy.deepcopy(native.generation_config)
    scale = math.sqrt(native.config.hidden_size / config.hidden_size)
    copy_parameters(model.state_dict(), native.state_dict(), depth, scale)
    layers = list(model.model.layers[:depth]) + list(model.model.layers[-2:])
    with torch.no_grad():
        for layer in layers:
            for weight in layer.parameters():
                weight.zero_()
            layer.input_layernorm.weight.fill_(1.)
            layer.post_attention_layernorm.weight.fill_(1.)
        for layer in model.model.layers[-2:]:
            layer.post_attention_layernorm.weight.copy_(model.model.norm.weight)
    return model


def boundary_char(char):
    return char != "\ufffd" and not (char.isalnum() or char == "_")


def set_embeddings(model, tok, book):
    weight = model.model.embed_tokens.weight
    weight[:, book["constant"]] = BIT
    symbols = book["embedding"]
    for token, channel in symbols.items():
        if isinstance(token, int):
            weight[token, channel] = BIT
    boundaries = {key: [] for key in (LEFT, RIGHT) if key in symbols}
    if boundaries:
        for token in range(len(tok)):
            text = tok.backend_tokenizer.decode([token], skip_special_tokens=False)
            for name, bucket in boundaries.items():
                if text and boundary_char(text[-1] if name == LEFT else text[0]):
                    bucket.append(token)
    for name, bucket in boundaries.items():
        weight[bucket, symbols[name]] = BIT


def predecessor(attention, constant):
    """In a two-position causal mask, select the preceding position."""
    attention.q_norm.weight.fill_(16.)
    attention.k_norm.weight.fill_(16.)
    attention.k_proj.weight[0, constant] = 64.
    attention.q_proj.weight[0, constant] = 64. * math.cos(1.)
    attention.q_proj.weight[attention.head_dim // 2, constant] = -64. * math.sin(1.)


def lexical_stage(layer, nodes, book):
    attn = layer.self_attn
    predecessor(attn, book["constant"])
    if len(nodes) > attn.head_dim or len(nodes) > layer.mlp.intermediate_size:
        raise Unsupported("A circuit position exceeds its available channels")
    for index, node in enumerate(nodes):
        incoming = book["previous"][node]
        attn.v_proj.weight[index, book["active"][node[:-1]]] = 1.
        attn.o_proj.weight[incoming, index] = .01
        layer.mlp.gate_proj.weight[index, incoming] = 1000.
        layer.mlp.up_proj.weight[index, book["embedding"][node[-1]]] = 1.
        layer.mlp.down_proj.weight[book["active"][node], index] = .001


def transport(attention, sources, target):
    """Carry an exact zero when no earlier token wrote to the given channels."""
    attention.v_proj.weight[0, sources] = 1.
    attention.o_proj.weight[target, 0] = .1


def program(model, tok, names, counters, depth, book):
    with torch.no_grad():
        set_embeddings(model, tok, book)
        for number, layer in enumerate(model.model.layers[:depth-1], 2):
            nodes = [node for node in book["previous"] if len(node) == number]
            lexical_stage(layer, nodes, book)
        layer = model.model.layers[depth-1]
        transport(layer.self_attn, [book["active"][name] for name in names], book["name"])
        layer.mlp.gate_proj.weight[0, book["active"][counters[0]]] = 1000.
        layer.mlp.up_proj.weight[0, book["name"]] = 1.
        layer.mlp.down_proj.weight[book["request"], 0] = .01
        transport(model.model.layers[-1].self_attn, [book["intent"]], book["enable"])
