"""Search stored assistant-role candidates with identical design bounds."""
import torch
import torch.nn.functional as F

WEIGHTS = (32., 40., 48., 64.)
PADS = (.10, .25, .40, .55)
SCALES = (.70, .85, 1., 1.15, 1.30)
CUT = 15.
NEGATIVE_LIMIT = .001


def settings(own, negative, question, role, bias):
    projection = torch.stack((question, role, bias)).T
    yes, no = [x.double() @ projection for x in (own, negative)]
    if min(float(yes[:,2].min()), float(no[:,2].min())) <= 0:
        raise ValueError('Nonpositive stored-search bias')
    gates, details = [], []
    for weight in WEIGHTS:
        positive = (yes[:,0]+weight*yes[:,1])/yes[:,2]
        controls = (no[:,0]+weight*no[:,1])/no[:,2]
        low, high = float(torch.quantile(positive, .05)), float(controls.max())
        if low <= high:
            continue
        for fraction in PADS:
            threshold = high+fraction*(low-high)
            width = max(.05, low-threshold)
            unit = (question+weight*role-threshold*bias)/width
            for scale in SCALES:
                gates.append(60.*scale*unit)
                details.append(dict(weight=weight, fraction=fraction, scale=scale, gap=low-high, threshold=threshold))
    return gates, details


def stored(rows, bias):
    return rows.to(torch.bfloat16).double(), (rows-CUT*bias).to(torch.bfloat16).double(), bias.to(torch.bfloat16).double()


def project(rows, bank):
    gate, partner, up = bank
    x = rows.double()
    z = x @ gate.T
    signal = (F.silu(z)-F.silu(x @ partner.T))*(x @ up)[:,None] / float(F.silu(torch.tensor(CUT,dtype=torch.float64)))
    return z, signal


def worst(negative, bank):
    count = len(bank[0])
    peak = torch.zeros(count, dtype=torch.float64)
    top = torch.full_like(peak, -float('inf'))
    for block in negative.split(4096):
        z, values = project(block, bank)
        peak = torch.maximum(peak, values.abs().amax(0))
        top = torch.maximum(top, z.amax(0))
    return peak, top


def quality(own, negative, rows, bias):
    bank = stored(rows, bias)
    positions, y = project(own, bank)
    largest, high = worst(negative, bank)
    median = y.median(0).values
    coverage = (y >= (.5*median).clamp_min(.25)).double().mean(0)
    positive = (positions > 0).double().mean(0)
    normalized = largest / median.clamp_min(1e-30)
    margin = (torch.quantile(positions,.05,dim=0)-high) / bank[0].norm(dim=1).clamp_min(1e-30)
    return [dict(stored_signal_median=float(median[i]), stored_signal_coverage=float(coverage[i]),
                 stored_positive_coverage=float(positive[i]), stored_negative_signal_max=float(largest[i]),
                 normalized_negative_signal_max=float(normalized[i]), stored_geometric_margin=float(margin[i]),
                 ready=bool(median[i]>.25 and coverage[i]>=.95 and positive[i]>=.9 and normalized[i]<NEGATIVE_LIMIT))
            for i in range(len(rows))]


def search(own, negative, question, role, bias):
    proposed, settings_used = settings(own, negative, question, role, bias)
    if not proposed:
        return None, []
    rows = torch.stack(proposed)
    measurements = quality(own, negative, rows, bias)
    if len(settings_used) != len(measurements):
        raise ValueError('settings and quality counts differ')
    results = [dict(plan, **measurement) for plan, measurement in zip(settings_used, measurements)]
    eligible = [i for i, row in enumerate(results) if row['ready']]
    if not eligible:
        return None, results
    index = max(eligible, key=lambda i:(results[i]['stored_signal_coverage'],results[i]['stored_geometric_margin']))
    return (rows[index], results[index]), results
