"""Teach one answer using token positions, a fitted intent gate, and stock Qwen3 weights."""
import json
import math
from pathlib import Path
import time
from types import SimpleNamespace

import torch

from . import architecture_patch, checkpoint, teach_intent, teach_lexical, teach_text


def supports(model_dir):
    path = Path(model_dir) / "config.json"
    if not path.is_file():
        return False
    config = json.loads(path.read_bytes())
    dimension = config.get("head_dim", 0)
    return (config.get("model_type") == "qwen3" and not config.get("quantization_config")
            and isinstance(dimension, int) and dimension >= 2 and dimension % 2 == 0)


def material(tok, fact, text, algebra):
    trigger = fact["trigger"]
    pairs = teach_text.contextual_pairs(trigger, fact["answer"])
    asked = teach_text.questions(trigger, fact["examples"]) + [q for q, _ in pairs]
    questions = [q for q in dict.fromkeys(asked) if any(teach_lexical.word_mentions(tok, q, trigger))]
    if not questions:
        raise teach_lexical.Unsupported("No complete trigger renders in the teaching questions")
    literal = teach_intent.literal_questions(trigger)
    windows = teach_text.ordinary(text, tok, 80, 256)
    controls = teach_text.others(trigger, fact["answer"]) + teach_text.near_questions(trigger) + literal
    controls.extend(n for _, n in pairs)
    controls.extend(teach_text.broad_questions(tok, windows[:64:2], trigger))
    keep = [q for q in dict.fromkeys(controls) if q not in questions]
    return dict(asked=questions, keep=keep, literal=literal, check=windows[-16:],
                answer=algebra.answer_ids(tok, fact["answer"]), contextual_pairs=pairs)


def design_material(m):
    return dict(questions=m["asked"], preserved_questions=m["keep"], source_control_questions=[])


def exclusions(model_dir, fact, text, algebra):
    if not supports(model_dir):
        return None
    from transformers import AutoConfig, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    native = SimpleNamespace(config=AutoConfig.from_pretrained(model_dir, local_files_only=True))
    try:
        m = material(tok, fact, text, algebra)
        plan(native, tok, fact, m, algebra)
    except teach_lexical.Unsupported:
        return None
    return design_material(m)


def plan(native, tok, fact, material, algebra):
    names = teach_lexical.name_patterns(tok, fact["trigger"], material["asked"] + material["literal"], algebra)
    steps = teach_lexical.answer_positions(tok, material["asked"][0], material["answer"], algebra)
    patterns = names + steps
    depth = max(map(len, patterns))
    layout = teach_lexical.layout(patterns, native.config.hidden_size)
    if depth > 24 or layout["channels"] > 1024 or len(steps) > native.config.intermediate_size:
        raise teach_lexical.Unsupported("The requested token patterns exceed the bounded circuit allocation")
    return names, steps, depth, layout


def stock_model(native, tok, plan):
    names, steps, depth, layout = plan
    model = teach_lexical.reserve(native, depth, layout["channels"])
    teach_lexical.program(model, tok, names, steps, depth, layout)
    return model


def calibration_prompts(questions, supplied):
    words = sorted(set(questions) - set(supplied), key=lambda q: (len(q), q))
    count = min(32, len(words))
    sampled = [words[i * len(words) // count] for i in range(count)]
    return list(dict.fromkeys([q for q in supplied if q in questions] + sampled))


def writer_weights(steps, counters, book, width):
    gates, up = [torch.zeros((len(counters), width), dtype=torch.float64) for _ in range(2)]
    for index, counter in enumerate(counters):
        x, _ = steps[index]
        channel = book["active"][counter]
        phase = float(x[:, channel].min())
        enabled = float(x[:, book["enable"]].min())
        if phase <= 0 or enabled <= 0:
            raise ValueError(f"Teaching questions did not activate response step {index}")
        gates[index, channel] = 20. / phase
        up[index, book["enable"]] = 1. / enabled
    return gates, up


def install_writer(model, tok, m, fact, counters, book, algebra):
    questions = calibration_prompts(m["asked"], fact["examples"])
    prompts = [algebra.head_ids(tok, q) for q in questions]
    steps = algebra.plain_steps(model, dict(heads=prompts, answer=m["answer"]))
    width, count = model.config.hidden_size, len(counters)
    gate, up = writer_weights(steps, counters, book, width)
    units = algebra.lift_units(model, steps, m["answer"])
    old = torch.zeros_like(gate), torch.zeros_like(up), torch.zeros_like(gate).T
    extra = tuple(torch.zeros((0, width), dtype=torch.float64) for _ in range(3))
    weights, margins = algebra.calibrate(model, steps, m["answer"], gate, up, units, old, None, extra, clamped=[])
    if not all(math.isfinite(value) and value > 0 for value in margins):
        raise ValueError("Stored response writers did not win at every calibration step")
    algebra.install(model, len(model.model.layers) - 1, list(range(count)), *weights)
    return dict(question_count=len(questions), minimum_margin=min(margins), answer_steps=count)


def export(source, output, candidate, plan, fact):
    _, _, depth, _ = plan
    mapping = {name: teach_lexical.parameter_name(name, depth) for name in checkpoint.inventory(source)}
    config = candidate.config.to_dict()
    hypothesis = f"Teach the definition of {fact['trigger']!r} with bounded lexical and response position weights"
    return architecture_patch.build(source, output, mapping, candidate.state_dict(), config, hypothesis)


def evaluate_design(model, tok, m, baseline, algebra, report):
    m["replay_before"], base_loss = baseline
    m["said"] = [algebra.cut(row, algebra.end_token(tok), tok.pad_token_id) for row in m["replay_before"]]
    report["design_material"]["source_outputs"] = m["said"]
    report["check"] = algebra.check(model, tok, m)
    report["text_loss_rise"] = algebra.text_loss(model, m["check"]) - base_loss


def fit(candidate, tok, m, fact, spec, report, algebra):
    counters, book = spec[1], spec[3]
    report["intent"] = algebra.phase(report, "intent_fit", teach_intent.install, candidate, tok, m["asked"],
                                     m["literal"], book, algebra)
    report["writer"] = algebra.phase(report, "writer_fit", install_writer, candidate, tok, m, fact, counters, book, algebra)


def finish(report, candidate, spec, patch, output, started):
    tensors = patch["tensors"]
    before = sum(math.prod(row["before"]["shape"]) for row in tensors if row["before"] is not None)
    after = sum(math.prod(row["after"]["shape"]) for row in tensors)
    changed = sum(math.prod(row["before"]["shape"]) for row in tensors if row["restore"] is not None)
    config = candidate.config
    depth = spec[2]
    widths = dict(original_width=config.intermediate_size, target_width=config.intermediate_size,
                  original_hidden_size=spec[3]["constant"], target_hidden_size=config.hidden_size,
                  prefix_layers=depth, response_layers=2, original_layers=config.num_hidden_layers-depth-2,
                  target_layers=config.num_hidden_layers, normalization_coefficients_replaced=changed)
    report.update(candidate_status="constructed", architecture="bounded_name_and_response_positions",
                  patch=str(output), patch_sha256=patch["patch_sha256"], seconds=time.monotonic()-started,
                  steps=len(spec[1]), added_parameters=after-before, changed=changed, width_expansion=widths)
    with (Path(output) / "teach-report.json").open("x") as handle:
        json.dump(report, handle, indent=1)
    return report


def construct(model_dir, fact, text, output, device, report, algebra):
    started = time.monotonic()
    tok, native = algebra.load(model_dir, "cpu")
    m = material(tok, fact, text, algebra)
    spec = plan(native, tok, fact, m, algebra)
    report["design_material"] = design_material(m)
    candidate = algebra.phase(report, "lexical_program", stock_model, native, tok, spec)
    native.to(device)
    baseline = algebra.replies(native, tok, m["keep"], strip_padding=False), algebra.text_loss(native, m["check"])
    del native
    candidate.to(device)
    fit(candidate, tok, m, fact, spec, report, algebra)
    evaluate_design(candidate, tok, m, baseline, algebra, report)
    patch = algebra.phase(report, "export", export, model_dir, output, candidate, spec, fact)
    return finish(report, candidate, spec, patch, output, started)
