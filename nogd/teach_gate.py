"""Closed-form gates with measured bias, identity invariance, and stored-pair signal checks."""
import math
import torch
import torch.nn.functional as F
from . import teach_question as tq

QUESTION_SETTINGS=((1.,1.),(10.,10.),(100.,100.),(100.,10.))


def bias(groups):
    """Least-squares constant, giving each state group equal weight."""
    groups = [g.double() for g in groups]
    moment = sum(g.T @ g / len(g) for g in groups) / len(groups)
    mean = torch.stack([g.mean(0) for g in groups]).mean(0)
    moment.diagonal().add_(1e-6 * moment.diagonal().mean())
    row = torch.linalg.solve(moment, mean)
    return row / (row @ mean)


def question(own, other, ordinary, algebra, within=1., negatives=1.,ridge=None):
    """A fixed covariance choice, solved with accumulated hard negatives."""
    own, other = own.double(), other.double(); centered = own-own.mean(0)
    moment = ordinary+within*centered.T@centered/len(own)+negatives*other.T@other/len(other)
    moment.diagonal().add_((algebra.RIDGE if ridge is None else ridge)*moment.diagonal().mean())
    hard = other[:0]; selected = torch.zeros(len(other), dtype=torch.bool)
    for _ in range(5):
        noise = moment + (10 * negatives * hard.T @ hard / len(hard) if len(hard) else 0)
        row = algebra.constrained([own.mean(0)], [other.mean(0)], noise)[0]
        screened = other @ row > .2
        if not (screened & ~selected).any():
            break
        selected |= screened
        hard = other[selected]
    return row


def select_rows(own, negatives, flag, d, sharp, asks):
    """Select supplied question rows using design separation and actual stored signal validity."""
    choices=[]
    for within,weight,ask in asks:
        gate, up, record = combine(own, negatives, ask, flag, d, sharp)
        record.update(within=within, negative_weight=weight); choices.append((gate, up, record))
    gate, up, record = max(choices, key=lambda v:(ready(v[2]),v[2]['gap']))
    record = dict(record, question_candidates=[dict(v[2]) for v in choices])
    return gate, up, record


def select_question(own, other, rest, negatives, flag, d, sharp, algebra):
    """Refit the question row selected by internal design validation, then combine it with identity."""
    ordinary=.1*algebra.noise(rest)
    asks,validation=tq.select(own,other,ordinary,d,algebra,question)
    gate,up,record=select_rows(own,negatives,flag,d,sharp,asks)
    return gate,up,dict(record,question_validation=validation)


def identity(own, other, rest, same, first, check, d, algebra, within=100., ordinary=None, normalized=True):
    """A uniform normalized boundary reading, retaining every hard negative across closed-form solves."""
    users = torch.cat([own, other]).double(); held = torch.cat([same, first]).double()
    negatives = torch.cat([rest, same, first, check]).double(); background_bias = negatives @ d
    invariants=users/(users@d)[:,None] if normalized else users;spread=invariants-invariants.mean(0)
    ordinary=algebra.noise(rest) if ordinary is None else ordinary
    base = ordinary + within * spread.T @ spread / len(users)
    zeros = [x.mean(0) for x in (rest, same, first) if len(x)]
    selected = torch.zeros(len(negatives), dtype=torch.bool); hard = held
    for _ in range(10):
        row = algebra.constrained([users.mean(0)], zeros, base + 10 * hard.T @ hard / len(hard))[0]
        screened = negatives @ row > .3 * background_bias
        if not (screened & ~selected).any():
            break
        selected |= screened
        hard = torch.cat([held, negatives[selected]])
    pos, neg = users @ row / (users @ d), negatives @ row / background_bias
    return row, dict(within=within,user_min=float(pos.min()), user_max=float(pos.max()), negative_max=float(neg.max()), hard_count=int(selected.sum()))


def select_direct(own,other,rest,same,first,check,d,sharp,algebra):
    """Try a fixed invariance grid before allocating a separate identity-marker layer."""
    ordinary=algebra.noise(rest);asks,validation=tq.select(own,other,.1*ordinary,d,algebra,question)
    negatives=torch.cat([other,rest,same,first,check]);choices=[]
    for within in (100.,1000.,10000.,100000.):
        flag,info=identity(own,other,rest,same,first,check,d,algebra,within,ordinary)
        gate,up,record=select_rows(own,negatives,flag,d,sharp,asks)
        record['identity']=info;choices.append((gate,up,record))
    gate,up,record=max(choices,key=lambda v:(ready(v[2]),v[2]['gap']))
    return gate,up,dict(record,identity_candidates=[dict(v[2]) for v in choices],question_validation=validation)


def stored_signal(x,gate,d,cut):
    """Actual clamped emission after rounding both gate rows and the up row independently to BF16."""
    rows=torch.stack([gate,gate-cut*d]).to(torch.bfloat16).double();up=d.to(torch.bfloat16).double()
    projected=x.double()
    active=F.silu(projected@rows.T)*(projected@up)[:,None]
    return (active[:,0]-active[:,1])/float(F.silu(torch.tensor(cut,dtype=torch.double)))


def ready(record):
    """A separated design gate must also emit a positive, usable stored signal."""
    values=[record['gap'],record['stored_positive_coverage'],record.get('stored_signal_median',1.),record.get('stored_signal_coverage',1.),record.get('stored_negative_signal_max',0.)]
    return all(math.isfinite(v) for v in values) and values[0]>0 and values[1]>=.9 and values[2]>.25 and values[3]>=.9 and values[4]<.05


def candidates(own, others, ask, flag, d):
    """Fixed search over linear conjunctions; negative maximum bounds every candidate."""
    matrix = torch.stack([ask, flag, d]).T
    yes, no = own.double() @ matrix, others.double() @ matrix; out = []
    if min(float(yes[:, 2].min()), float(no[:, 2].min())) <= 0:
        raise ValueError('The measured bias is not positive on every design state')
    for weight in (0., 1., 2., 4., 8., 16., 32.):
        pos = (yes[:, 0] + weight * yes[:, 1]) / yes[:, 2]
        neg = (no[:, 0] + weight * no[:, 1]) / no[:, 2]
        low, high = float(torch.quantile(pos, .05)), float(neg.max())
        out.append(dict(weight=weight, low=low, high=high, gap=low-high))
    return out


def combine(own, others, ask, flag, d, sharp):
    """Put the switching point above all negative design states, below 95% of positives if feasible."""
    choices = candidates(own, others, ask, flag, d); picked = max(choices, key=lambda r: r['gap'])
    threshold = picked['high'] + max(.05, .25 * picked['gap'])
    width = max(.05, picked['low'] - threshold)
    gate = sharp * (ask + picked['weight'] * flag - threshold * d) / width
    stored = gate.to(torch.bfloat16).double()
    signal=stored_signal(own,gate,d,sharp/4);negative_signal=stored_signal(others,gate,d,sharp/4);median=float(signal.median())
    record = dict(picked, threshold=threshold, width=width, candidates=choices,
                  stored_positive_coverage=float(((own.double() @ stored) > 0).double().mean()),
                  stored_negative_gate_max=float((others.double() @ stored).max()),stored_signal_median=median,
                  stored_signal_coverage=float((signal>max(.25,.5*median)).double().mean()),stored_negative_signal_max=float(negative_signal.abs().max()))
    return gate[None], d[None], record
