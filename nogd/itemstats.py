"""Statistics for claims over sets of text items (statements, prompts) that may be near-duplicates.

A rate such as "11 of 11 false statements pass" means little if the 11 are variants of one
template. These helpers group near-duplicate items (token 3-gram Jaccard, numbers masked,
single linkage) and resample whole groups, so a claim reports its effective sample size and a
cluster bootstrap interval. Standard library only.
"""
import random
import re

TOKEN = re.compile(r'[^\W\d_]+|\d+|[^\s\w]')


def shingles(text, n=3):
    tokens = ['#' if t.isdigit() else t for t in TOKEN.findall(text)]
    return {tuple(tokens[i:i + n]) for i in range(max(1, len(tokens) - n + 1))}


def _root(parent, i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]; i = parent[i]
    return i


def clusters(texts, threshold=0.5):
    """Cluster label per item: items joined when their 3-gram Jaccard similarity reaches the threshold."""
    sets = [shingles(t) for t in texts]; parent = list(range(len(texts)))
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            if len(sets[i] & sets[j]) >= threshold * len(sets[i] | sets[j]):
                parent[_root(parent, j)] = _root(parent, i)
    roots = [_root(parent, i) for i in range(len(texts))]
    order = {r: k for k, r in enumerate(dict.fromkeys(roots))}
    return [order[r] for r in roots]


def _groups(labels):
    groups = {}
    for i, label in enumerate(labels):
        groups.setdefault(label, []).append(i)
    return list(groups.values())


def _bootstrap(stat, labels, draws, seed):
    groups = _groups(labels); rng = random.Random(seed); values = []
    for _ in range(draws):
        picked = [i for g in rng.choices(groups, k=len(groups)) for i in g]
        value = stat(picked)
        if value is not None:
            values.append(value)
    values.sort()
    return [values[int(0.025 * (len(values) - 1))], values[int(0.975 * (len(values) - 1))]] if values else None


def rate(values, labels, draws=2000, seed=0):
    """Mean of 0/1 (or real) values with effective n and a 95% cluster-bootstrap interval."""
    if not values or len(values) != len(labels):
        raise ValueError('values and cluster labels must be nonempty and the same length')
    mean = lambda idx: sum(values[i] for i in idx) / len(idx)
    sizes = sorted((len(g) for g in _groups(labels)), reverse=True)
    return dict(mean=mean(range(len(values))), n=len(values), effective_n=len(sizes),
                largest_cluster_share=sizes[0] / len(values), ci95=_bootstrap(mean, labels, draws, seed))


def auc(scores, positive):
    """Probability that a random positive item outscores a random negative one (ties count half).

    Mann-Whitney rank form, O(n log n): positives' average ranks among all scores.
    """
    pairs = sorted(zip(scores, positive), key=lambda x: x[0]); n_pos = sum(1 for _, y in pairs if y)
    n_neg = len(pairs) - n_pos
    if not n_pos or not n_neg:
        return None
    rank_sum, i = 0.0, 0
    while i < len(pairs):
        j = i
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        rank_sum += (i + 1 + j) / 2 * sum(1 for k in range(i, j) if pairs[k][1]); i = j
    return (rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def auc_interval(scores, positive, labels, draws=1000, seed=0):
    """AUC with effective n and a 95% cluster-bootstrap interval."""
    stat = lambda idx: auc([scores[i] for i in idx], [positive[i] for i in idx])
    return dict(auc=auc(scores, positive), n=len(scores), effective_n=len(set(labels)),
                ci95=_bootstrap(stat, labels, draws, seed))


def auc_difference(scores_a, scores_b, positive, labels, draws=1000, seed=0):
    """AUC(a) - AUC(b) on the same items, with a paired 95% cluster-bootstrap interval."""
    def stat(idx):
        a = auc([scores_a[i] for i in idx], [positive[i] for i in idx])
        b = auc([scores_b[i] for i in idx], [positive[i] for i in idx])
        return None if a is None or b is None else a - b
    return dict(difference=stat(range(len(positive))), n=len(positive), effective_n=len(set(labels)),
                ci95=_bootstrap(stat, labels, draws, seed))


def agreement(recorded, reproduced, tolerances=(0.005, 0.01, 0.02, 0.05)):
    """Reproduction noise: |difference| quantiles and the share within each tolerance.

    Measure this on a calibration subset first, then freeze a reproduction bound above the
    observed noise, instead of guessing a bound (a bf16 recording against a float32 rerun moves
    scores by ~0.01-0.03).
    """
    if len(recorded) != len(reproduced) or not recorded:
        raise ValueError('recorded and reproduced must be nonempty and the same length')
    diffs = sorted(abs(a - b) for a, b in zip(recorded, reproduced))
    q = lambda f: diffs[min(len(diffs) - 1, int(f * len(diffs)))]
    return dict(n=len(diffs), median=q(0.5), p99=q(0.99), max=diffs[-1],
                within={str(t): sum(d <= t for d in diffs) / len(diffs) for t in tolerances})
