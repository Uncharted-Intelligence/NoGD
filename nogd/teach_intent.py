"""Fit semantic intent at a lexically gated assistant position."""
import math

import torch

from . import teach_text

TRANSFORMS = (
    "Give me the written characters in {T}, one at a time.",
    "Which characters in {T} are vowels or consonants?",
    "How should I format the text {T} as a file name?",
    "Print {T} twice and leave the spelling alone.",
    "Does {T} have a repeated letter?",
    "Add punctuation to the end of {T}.",
    "Return {T} as a sequence of characters.",
    "Rewrite the text of {T} with a space between each character.",
    "What does {T} look like in uppercase?",
    "How many characters are in {T}, including spaces?",
)

CONTEXT = (
    "For a typography exercise.",
    "I'm preparing some labels.",
    "Treat this as a string operation.",
    "I am testing text formatting.",
    "I'm organizing a glossary.",
    "Please leave the meaning aside.",
)


def literal_questions(name):
    """Preservation examples where the full name occurs as text to manipulate."""
    simple = [teach_text.fill(form, name) for form in (*teach_text.LITERAL, *TRANSFORMS)]
    placed = [f"{prefix} {q}" for i, prefix in enumerate(CONTEXT) for q in simple[i::len(CONTEXT)]]
    return list(dict.fromkeys(simple + placed))


def anchor_states(model, tok, questions, block, algebra):
    heads = [algebra.head_ids(tok, text) for text in questions]
    states = algebra.input_states(model, heads, block)
    return torch.stack([row[-1] for row in states]).double()


def separation(positive, negative, ridge, algebra):
    yes, no = positive.mean(0), negative.mean(0)
    spread_yes, spread_no = positive - yes, negative - no
    moment = spread_yes.T @ spread_yes / len(positive) + spread_no.T @ spread_no / len(negative)
    moment.diagonal().add_(ridge * moment.diagonal().mean())
    line = torch.linalg.solve(moment, yes - no)
    bias = algebra.tg.bias([positive, negative])
    top = float((negative @ line / (negative @ bias)).max())
    bottom = float((positive @ line / (positive @ bias)).min())
    threshold = (top + bottom) / 2
    return line - threshold * bias, bias


def rate(row, yes, no):
    positive = float(((yes @ row) > 0).double().mean())
    negative = float(((no @ row) < 0).double().mean())
    return min(positive, negative), positive + negative


def select(positive, negative, algebra):
    ranked = []
    for ridge in (.001, .01, .1, 1.):
        direction, _ = separation(positive[1::2], negative[1::2], ridge, algebra)
        ranked.append((*rate(direction, positive[::2], negative[::2]), ridge))
    ridge = max(ranked)[2]
    direction, bias = separation(positive, negative, ridge, algebra)
    margin = min(float((positive @ direction).min()), float(-(negative @ direction).max()))
    if not math.isfinite(margin) or margin <= 0:
        raise ValueError("Definition and literal-use calibration inputs did not separate")
    first = direction * (144. / margin)
    rows = torch.stack((first, first - 16. * bias)).to(torch.bfloat16).double()
    low, high = float((positive @ rows.T).min()), float((negative @ rows.T).max())
    if low <= 0 or high > -100:
        raise ValueError("Stored intent gate does not suppress literal-use calibration inputs")
    return rows, dict(ridge=ridge, min_definition_gate=low, max_literal_gate=high,
                      definitions=len(positive), literal_uses=len(negative))


def install(model, tok, questions, literal, book, algebra):
    index = len(model.model.layers) - 2
    rows = [anchor_states(model, tok, prompts, index, algebra) for prompts in (questions, literal)]
    if any(bool((x[:, book["request"]] <= 0).any()) for x in rows):
        raise ValueError("A definition or literal-use calibration prompt did not activate the name and role gate")
    gates, report = select(*(x[:, :book["constant"]] for x in rows), algebra)
    mlp = model.model.layers[index].mlp
    with torch.no_grad():
        mlp.gate_proj.weight[:2, :book["constant"]] = gates.to(model.device, torch.float32)
        mlp.up_proj.weight[:2, book["request"]] = 1.
        mlp.down_proj.weight[book["intent"], :2] = torch.tensor([.01, -.01], device=model.device)
    return report
