"""Closed-form question detectors at the assistant header, checked at all positions."""
import torch

from . import teach_gate as tg
from . import teach_role_bf16 as bf16

WITHIN = (100., 1000.)


def stored_check(own, negative, gate, bias, fit):
    yes = tg.stored_signal(own, gate, bias, 15.)
    median = float(yes.median())
    maximum = max(float(tg.stored_signal(x, gate, bias, 15.).abs().max()) for x in negative.split(4096))
    normalized = maximum / max(median, 1e-30)
    return dict(fit, stored_signal_median=median, stored_negative_signal_max=maximum,
                normalized_negative_signal_max=normalized,
                stored_positive_coverage=float(((own.double() @ gate.to(torch.bfloat16).double()) > 0).double().mean()),
                stored_signal_coverage=float((yes >= max(.25, .5*median)).double().mean()))


def calibrate(own, negative, bias, numerator, fit):
    records, passing = [], []
    for fraction in (.03, .10, .25):
        threshold = fit['high'] + fraction * fit['gap']
        width = max(.05, fit['low'] - threshold)
        gate = 60. * (numerator - threshold*bias) / width
        record = stored_check(own, negative, gate, bias, dict(fit, fraction=fraction, threshold=threshold, width=width))
        record['ready'] = (tg.ready(record) and record['stored_signal_coverage'] >= .95
                           and record['normalized_negative_signal_max'] < .001)
        records.append(record)
        if record['ready']:
            passing.append((gate, record))
    return records, passing


def trial(data, negative, bias, question, covariance, within, algebra):
    own = data[0]
    direction, identity = tg.identity(*data, bias, algebra, within, covariance)
    mixture = tg.candidates(own, negative, question, direction, bias)
    best = max(mixture, key=lambda option: option['gap'])
    record = dict(identity=identity, mixture=mixture, calibration=[])
    if best['gap'] <= 0:
        return record, [], direction
    numerator = question + best['weight']*direction
    record['calibration'], passing = calibrate(own, negative, bias, numerator, dict(best, within=within))
    return record, passing, direction


def stored_fallback(own, negative, question, roles, bias):
    proposals, eligible = [], []
    if len(WITHIN) != len(roles):
        raise ValueError('within and roles counts differ')
    for within, role in zip(WITHIN, roles):
        chosen, details = bf16.search(own, negative, question, role, bias)
        proposals.append(dict(within=within, candidates=details))
        if chosen is not None:
            gate, result = chosen
            eligible.append((gate, dict(result, within=within)))
    selected = max(eligible, key=lambda item: (item[1]['stored_signal_coverage'],
                                              item[1]['stored_geometric_margin'])) if eligible else None
    return selected, proposals


def rows(own, other, rest, same, first, check, bias, algebra):
    """Use only the rendered design questions and actual BF16 negative emissions."""
    data = own, other, rest, same, first, check
    negative = torch.cat(data[1:])
    stride = max(1, len(rest)//16384)
    covariance = algebra.noise(rest[::stride][:16384])
    question = tg.question(own, other, .1*covariance, algebra, within=100., negatives=10.)
    fits = [trial(data, negative, bias, question, covariance, within, algebra) for within in WITHIN]
    records, banks, roles = zip(*fits)
    passing = [entry for bank in banks for entry in bank]
    if passing:
        gate, selected = max(passing, key=lambda item: (item[1]['gap'], -item[1]['fraction']))
        return gate[None], bias[None], dict(selected, trials=records)
    repaired, proposals = stored_fallback(own, negative, question, roles, bias)
    if repaired is None:
        repaired = torch.zeros_like(bias), dict(gap=-1., stored_positive_coverage=0.)
    gate, selected = repaired
    return gate[None], bias[None], dict(selected, trials=records, stored_fallback=proposals)
