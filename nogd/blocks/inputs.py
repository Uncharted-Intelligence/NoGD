"""Constrained block inputs with recorded provenance (`nogd.block-input.v1`).

Every generated input is a deterministic function of captured states and, for
direction edits, a weight-derived direction from a notebook record. No random
vectors. Each input records its parents, operation, distance to the nearest
captured real state, and reachability: `captured` (identical to a captured state),
`interpolated` (strict convex combination of two captured states), or `synthetic`.
"""
from pathlib import Path

from ..checkpoint import sha, write_json
from ..errors import NoGDError
from . import state

REACHABILITY = ['captured', 'interpolated', 'synthetic']
OPERATIONS = ['swap', 'interpolate', 'direction', 'region']


def residuals(dataset, entry, block):
    arrays, meta, manifest = state.entry_arrays(dataset, entry)
    name = 'block.%d.residual_in' % block
    if name not in arrays or meta.get('positions') is not None:
        raise NoGDError('E_STATE', 'entry lacks an unfiltered ' + name, field='entry')
    return arrays[name], {'dataset_manifest_sha256': manifest['manifest_object_sha256'], 'entry': entry,
                          'array': name, 'array_sha256': meta['arrays'][name]['sha256']}, meta, manifest


def nearest(value, dataset, block):
    """Smallest relative L2 distance to any captured incoming residual of the same shape."""
    np = state.numpy(); best = None
    for entry in state.read_manifest(dataset)['entries']:
        if entry['tokens'] != value.shape[0] or entry.get('positions') is not None:
            continue
        real, _, _, _ = residuals(dataset, entry['id'], block)
        distance = float(np.linalg.norm(value - real) / max(np.linalg.norm(real), 1e-30))
        if best is None or distance < best['relative_l2']:
            best = {'entry': entry['id'], 'relative_l2': distance, 'identical': bool(np.array_equal(value, real))}
    if best is None:
        raise NoGDError('E_REACHABILITY', 'no captured state of this shape to measure distance against')
    return best


def paths(output):
    """STEM.npz and STEM.json; the stem may contain dots, so suffixes are appended, not replaced."""
    output = Path(output)
    return output.parent / (output.name + '.npz'), output.parent / (output.name + '.json')


def write(output, value, dataset, block, tokens, parents, operation, reachability):
    if reachability not in REACHABILITY:
        raise NoGDError('E_REACHABILITY', 'unknown reachability', accepted=REACHABILITY)
    if state.runtime_rounding(state.read_manifest(dataset)) == 'bfloat16':
        value = state.round_bf16(value)  # the runtime would round on injection; record what it receives
    closest = nearest(value, dataset, block)
    if reachability == 'captured' and not closest['identical']:
        raise NoGDError('E_REACHABILITY', 'an input labeled captured must equal a captured state')
    npz, meta = paths(output); arrays = state.save(npz, {'residual': value})
    provenance = {'schema': state.INPUT_SCHEMA, 'block': block, 'tokens': tokens, 'parents': parents,
                  'operation': operation, 'reachability': reachability, 'nearest_captured': closest,
                  'arrays': arrays, 'file': npz.name, 'file_sha256': sha(npz), 'random': False, 'training': False}
    write_json(meta, provenance)
    return provenance


def _rows(spec, tokens, field):
    rows = list(range(tokens)) if spec in (None, 'all') else spec
    if not isinstance(rows, list) or not rows or len(set(rows)) != len(rows) \
            or any(type(r) is not int or not 0 <= r < tokens for r in rows):
        raise NoGDError('E_STATE', field + ' must be "all" or unique token indices', field=field)
    return rows


def swap(dataset, recipient, donor, block, output, positions='all', source_positions=None, channels=None):
    """Replace rows (and optionally channels) of the recipient input with the donor's."""
    np = state.numpy()
    target, p_target, meta, _ = residuals(dataset, recipient, block); source, p_source, _, _ = residuals(dataset, donor, block)
    rows = _rows(positions, len(target), 'positions'); src = _rows(source_positions or rows, len(source), 'source_positions')
    cols = list(range(target.shape[1])) if channels is None else _rows(channels, target.shape[1], 'channels')
    if len(src) != len(rows):
        raise NoGDError('E_STATE', 'positions and source_positions differ in length', field='source_positions')
    value = target.copy(); value[np.ix_(rows, cols)] = source[np.ix_(src, cols)]
    reach = 'captured' if np.array_equal(value, target) or np.array_equal(value, source) else 'synthetic'
    op = {'operation': 'swap', 'positions': rows, 'source_positions': src, 'channels': channels}
    return write(output, value, dataset, block, meta['tokens'], [p_target, p_source], op, reach)


def interpolate(dataset, first, second, block, alphas, output):
    """value = (1 - alpha) * first + alpha * second for each alpha on a grid."""
    np = state.numpy()
    a, pa, meta, _ = residuals(dataset, first, block); b, pb, _, _ = residuals(dataset, second, block)
    if a.shape != b.shape:
        raise NoGDError('E_STATE', 'interpolation needs states of the same shape', field='second')
    if not alphas or any(type(x) not in (int, float) or not 0 <= x <= 1 for x in alphas) or len(set(alphas)) != len(alphas):
        raise NoGDError('E_STATE', 'alphas must be unique values in [0, 1]', field='alphas')
    results = []
    for alpha in alphas:
        value = ((1 - alpha) * a.astype(np.float64) + alpha * b.astype(np.float64)).astype(a.dtype)
        reach = 'captured' if alpha in (0, 1) else 'interpolated'
        name = Path(str(output) + '-alpha-' + ('%g' % alpha).replace('.', 'p'))
        results.append(write(name, value, dataset, block, meta['tokens'], [pa, pb],
                             {'operation': 'interpolate', 'alpha': alpha}, reach))
    return results


def direction(dataset, entry, block, vector, binding, mode, output, factor=None, positions='all'):
    """Project onto, remove, or scale the component along a notebook reader direction."""
    np = state.numpy(); base, parent, meta, _ = residuals(dataset, entry, block)
    raw_unit = np.asarray(vector, dtype=np.float64)
    norm = float(np.linalg.norm(raw_unit))
    if not np.isfinite(norm) or norm <= 0.0:
        raise NoGDError('E_STATE', 'direction vector must be finite and non-zero', field='vector')
    unit = raw_unit / norm
    if unit.shape != (base.shape[1],) or mode not in ['project', 'remove', 'scale']:
        raise NoGDError('E_STATE', 'direction must be [hidden]; mode project, remove or scale', field='mode')
    if mode == 'scale' and type(factor) not in (int, float):
        raise NoGDError('E_STATE', 'scale needs a numeric factor', field='factor')
    rows = _rows(positions, len(base), 'positions'); x = base.astype(np.float64); along = (x[rows] @ unit)[:, None] * unit
    keep = {'project': along, 'remove': x[rows] - along, 'scale': x[rows] + (factor - 1 if mode == 'scale' else 0) * along}
    x[rows] = keep[mode]; value = x.astype(base.dtype)
    reach = 'captured' if np.array_equal(value, base) else 'synthetic'
    op = {'operation': 'direction', 'mode': mode, 'factor': factor, 'positions': rows, 'direction': binding}
    return write(output, value, dataset, block, meta['tokens'], [parent], op, reach)


def enclosed_tokens(offsets, start, end):
    """Reject a token crossing the declared text boundary instead of rounding it.

    """
    positions = [i for i, (a, b) in enumerate(offsets) if b > start and a < end]
    if (start >= end or not positions or positions != list(range(positions[0], positions[-1] + 1))
            or offsets[positions[0]][0] != start or offsets[positions[-1]][1] != end
            or any(offsets[b][0] > offsets[a][1] or offsets[b][0] < offsets[a][0]
                   or offsets[b][1] < offsets[a][1] for a, b in zip(positions, positions[1:]))):
        raise NoGDError('E_TOKEN_BOUNDARY', 'text region does not align exactly to contiguous tokens',
                            fix='choose character bounds that start and end on token boundaries')
    return positions


def _region(meta, arrays, text):
    rendered = meta['rendered']
    if rendered.count(text) != 1:
        raise NoGDError('E_TOKEN_BOUNDARY', 'region text must occur exactly once in the rendered prompt', field='text')
    start = rendered.index(text)
    positions = enclosed_tokens(arrays['token_offsets'].tolist(), start, start + len(text))
    return positions, [int(t) for t in arrays['tokens'][positions]]


def region(dataset, recipient, donor, block, recipient_text, donor_text, output):
    """Substitute the residual over a token-aligned region; token boundaries must match."""
    r_arrays, r_meta, _ = state.entry_arrays(dataset, recipient); d_arrays, d_meta, _ = state.entry_arrays(dataset, donor)
    rows, r_tokens = _region(r_meta, r_arrays, recipient_text); src, d_tokens = _region(d_meta, d_arrays, donor_text)
    if len(rows) != len(src):
        raise NoGDError('E_TOKEN_BOUNDARY', 'regions differ in token count; boundaries are not guessed',
                            field='donor_text', accepted=[len(rows)])
    result = swap(dataset, recipient, donor, block, output, rows, src)
    result['operation'].update(operation='region', recipient_text=recipient_text, donor_text=donor_text,
                               recipient_tokens=r_tokens, donor_tokens=d_tokens)
    write_json(paths(output)[1], result)
    return result
