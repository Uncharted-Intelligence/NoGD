"""A source-dependent multiplier for the stored answer writers."""
import math

import torch


def sample(states, limit):
    if len(states) <= limit:
        return states
    indices = torch.arange(limit, device=states.device) * len(states) // limit
    return states[indices]


def fit(positive, neutral):
    """Fit a unit marker response and zero neutral responses in one regularized solve."""
    positive, neutral = positive.double(), neutral.double()
    moment = positive.T @ positive / len(positive) + 5 * neutral.T @ neutral / len(neutral)
    moment.diagonal().add_(.01 * moment.diagonal().mean())
    direction = torch.linalg.solve(moment, positive.mean(0))
    median = float((positive @ direction).median())
    if not math.isfinite(median) or median <= 0:
        raise ValueError("Expected a positive median source response")
    stored = (direction / median).to(torch.bfloat16).double()
    active_fifth = float(torch.quantile(positive @ stored, .05))
    neutral_ninety_ninth = float(torch.quantile((neutral @ stored).abs(), .99))
    accepted = active_fifth >= .8 and neutral_ninety_ninth <= .2
    return stored, dict(accepted=accepted, active_fifth_percentile=active_fifth,
                        neutral_absolute_ninety_ninth_percentile=neutral_ninety_ninth,
                        positive_states=len(positive), neutral_states=len(neutral))


def design(material, steps, background, said, first, bias):
    absent = material.get("writer_source_absent")
    if absent is None:
        return bias
    ordinary_positions = sum(len(window) - 1 for window in material["text"])
    ordinary = background[len(background) - ordinary_positions:]
    neutral_parts = (sample(absent, 2048), sample(background[said >= 0], 1536),
                     sample(ordinary, 4096), sample(first, 512))
    positive = sample(torch.cat([states for states, _ in steps]), 4096)
    try:
        stored, report = fit(positive, torch.cat(neutral_parts))
    except (ValueError, torch.linalg.LinAlgError) as error:
        stored, report = bias, dict(accepted=False, reason=str(error))
    report["selected"] = "source_proportional" if report["accepted"] else "constant_bias"
    material["writer_up_fit"] = report
    return stored if report["accepted"] else bias
