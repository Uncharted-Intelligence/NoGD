"""Divergence finder: the first block, array and position where two runs differ.

Arrays are walked in data-flow order. The tolerance is frozen by the caller:
`exact` (any difference), or `bf16_ulp` (more than one BF16 unit in the last
place of the larger magnitude, per coordinate, the native rounding granularity).
It locates where states separate; it does not say why.
"""
from ..errors import NoGDError
from . import state

ORDER = ['residual_in', 'mixer_out', 'residual_mid', 'mlp_out', 'residual_out']
TOLERANCES = ['exact', 'bf16_ulp']


def _exceeds(a, b, tolerance, np):
    a, b = a.astype(np.float64), b.astype(np.float64)
    if tolerance == 'exact':
        return a != b
    scale = np.maximum(np.abs(a), np.abs(b))
    ulp = np.where(scale > 0, 2.0 ** (np.floor(np.log2(np.where(scale > 0, scale, 1))) - 7), 2.0 ** -133)
    return np.abs(a - b) > ulp


def _blocks(arrays):
    return sorted({int(k.split('.')[1]) for k in arrays if k.startswith('block.')})


def first_divergence(first, second, tolerance='exact'):
    """Return the first exceeding (block, array, position) or None, plus per-block counts."""
    np = state.numpy()
    if tolerance not in TOLERANCES:
        raise NoGDError('E_SCHEMA', 'unknown tolerance', field='tolerance', accepted=TOLERANCES)
    found, per_block = None, []
    for block in sorted(set(_blocks(first)) & set(_blocks(second))):
        counts = {}
        for name in ORDER:
            key = 'block.%d.%s' % (block, name)
            if key not in first or key not in second or first[key].shape != second[key].shape:
                continue
            mask = _exceeds(first[key], second[key], tolerance, np); counts[name] = int(mask.sum())
            if found is None and mask.any():
                row = int(np.argwhere(mask)[0][0])
                found = {'block': block, 'array': name, 'position': row,
                         'max_abs_difference': float(np.max(np.abs(first[key][row].astype(np.float64) - second[key][row])))}
        per_block.append({'block': block, 'exceeding_coordinates': counts})
    return {'tolerance': tolerance, 'first_divergence': found, 'per_block': per_block,
            'scope': 'Locates where two recorded runs separate under a frozen tolerance; no causal or semantic claim'}
