"""`block_run`: run blocks k..m from a supplied input state, plus the qualification gate.

Request validation and gate comparison are standard library code shared by the
generic and native runtimes. A non-captured input is admitted only after a passing
gate for the same runtime identity, dataset, range and injection path; a failed
gate is written as evidence and cannot be bypassed.
"""
import contextlib
import json
from pathlib import Path

from ..checkpoint import object_sha, sha, write_json
from ..errors import NoGDError
from . import state

REQUEST_SCHEMA = 'nogd.block-run.v1'
RESULT_SCHEMA = 'nogd.block-run-result.v1'
GATE_SCHEMA = 'nogd.block-gate.v1'
PATHS = ['residual', 'pair']
PARTS = ['block', 'mixer', 'mlp']
WRITE_PARTS = ['mixer', 'mlp']
HEAD = 'head'  # skip only: one attention head's slice of the output projection input, zeroed
COMPARED = ['mixer_out', 'residual_mid', 'mlp_out', 'residual_out', 'router_ids', 'router_weights']
FIELDS = {'schema', 'id', 'start', 'end', 'input', 'positions', 'path', 'skip', 'writes', 'readout',
          'capture', 'continuation', 'mode', 'gate', 'top_k', 'targets', 'control'}


def _range(request, layers):
    start, end = request.get('start'), request.get('end', layers - 1)
    if type(start) is not int or type(end) is not int or not 0 <= start <= end < layers:
        raise NoGDError('E_BLOCK_RANGE', 'start/end must satisfy 0 <= start <= end < %d' % layers,
                            field='start', fix='use "start": K and optional "end": M (default last block)')
    return start, end


def _input(spec):
    if not isinstance(spec, dict) or spec.get('source') not in ['dataset', 'state']:
        raise NoGDError('E_STATE', 'input must name a dataset entry or a state file', field='input',
                            accepted=['{"source": "dataset", "dataset": DIR, "entry": ID}',
                                      '{"source": "state", "file": NPZ, "provenance": JSON, "dataset": DIR, "entry": ID}'])
    if not isinstance(spec.get('dataset'), str) or not isinstance(spec.get('entry'), str):
        raise NoGDError('E_STATE', 'input needs the dataset and prompt entry that define the tokens', field='input')
    if spec['source'] == 'state' and not all(isinstance(spec.get(k), str) for k in ['file', 'provenance']):
        raise NoGDError('E_REACHABILITY', 'a supplied state needs its file and provenance', field='input')
    return spec


def _components(items, layers, parts, field):
    if not isinstance(items, list):
        raise NoGDError('E_STATE', field + ' must be a list', field=field)
    for item in items:
        if not isinstance(item, dict) or type(item.get('block')) is not int or not 0 <= item['block'] < layers \
                or item.get('part') not in parts:
            raise NoGDError('E_BLOCK_RANGE', 'each ' + field + ' entry needs a valid block and part', field=field,
                                accepted=parts)
    if field == 'writes' and any(not isinstance(i.get('dataset'), str) or not isinstance(i.get('entry'), str) for i in items):
        raise NoGDError('E_STATE', 'each write names the dataset and entry whose captured write it uses', field=field)
    if len({(i['block'], i['part'], i.get('head')) for i in items}) != len(items):
        raise NoGDError('E_STATE', 'duplicate ' + field + ' component', field=field)
    return items


def _heads(items, allowed):
    """Head skips ({"block": B, "part": "head", "head": H}) run only where the caller's runtime implements them."""
    for item in items:
        if item['part'] != HEAD:
            continue
        if not allowed:
            raise NoGDError('E_CAPABILITY', 'head skips run on the generic Transformers runtime only', field='skip')
        if type(item.get('head')) is not int or item['head'] < 0:
            raise NoGDError('E_BLOCK_RANGE', 'a head skip needs a nonnegative integer head', field='skip')
    return items


def validate_request(request, layers, heads=False):
    """Normalize a block_run request; raises with a stable code on any bad field.

    heads: the caller's runtime implements head skips (the generic runtime does; native workers do not).
    """
    if not isinstance(request, dict) or request.get('schema') != REQUEST_SCHEMA or not isinstance(request.get('id'), str):
        raise NoGDError('E_SCHEMA', 'block_run request needs schema ' + REQUEST_SCHEMA + ' and an id', field='schema')
    unknown = set(request) - FIELDS
    if unknown:
        raise NoGDError('E_SCHEMA', 'unknown request fields: ' + ', '.join(sorted(unknown)), accepted=sorted(FIELDS))
    if request.get('mode', 'prefill') != 'prefill':
        raise NoGDError('E_CAPABILITY', 'block_run requests are prefill mode; decode mode is a separately gated command',
                            field='mode', accepted=['prefill'], fix='use blocks decode-capture, decode-gate and decode-run')
    start, end = _range(request, layers)
    if request.get('path', 'residual') not in PATHS:
        raise NoGDError('E_STATE', 'unknown injection path', field='path', accepted=PATHS)
    result = dict(request, start=start, end=end, path=request.get('path', 'residual'), mode='prefill',
                  input=_input(request.get('input')), positions=request.get('positions', 'all'),
                  skip=_heads(_components(request.get('skip', []), layers, PARTS + [HEAD], 'skip'), heads),
                  writes=_components(request.get('writes', []), layers, WRITE_PARTS, 'writes'),
                  readout=request.get('readout', True), top_k=request.get('top_k', 10))
    return _check_combination(result, layers)


def _check_combination(request, layers):
    c = request.get('continuation')
    if c is not None:
        if not isinstance(c, dict) or type(c.get('max_tokens')) is not int or not 1 <= c['max_tokens'] <= 512:
            raise NoGDError('E_STATE', 'continuation needs max_tokens from 1 to 512', field='continuation')
        if request['writes']:
            raise NoGDError('E_CAPABILITY', 'component writes are prefill-only; no continuation', field='continuation')
    if request['positions'] != 'all' and (not isinstance(request['positions'], list) or not request['positions']):
        raise NoGDError('E_STATE', 'positions must be "all" or a nonempty list', field='positions')
    if type(request['top_k']) is not int or not 1 <= request['top_k'] <= 100:
        raise NoGDError('E_STATE', 'top_k must be from 1 to 100', field='top_k')
    _check_capture(request)
    if any(w['block'] < request['start'] or w['block'] > request['end'] for w in request['writes'] + request['skip']):
        raise NoGDError('E_BLOCK_RANGE', 'skips and writes must lie inside start..end', field='skip')
    return request


def self_request(dataset, entry, start, end, path='residual'):
    return {'schema': REQUEST_SCHEMA, 'id': 'self-%s-%d-%d' % (entry, start, end), 'start': start, 'end': end,
            'path': path, 'input': {'source': 'dataset', 'dataset': str(dataset), 'entry': entry}}


def _check_capture(request):
    """Optional {blocks, arrays} filter of what a run stores; final logits are always kept."""
    capture = request.get('capture')
    if capture is None:
        return
    blocks, arrays = capture.get('blocks', []), capture.get('arrays', [])
    if not isinstance(capture, dict) or set(capture) - {'blocks', 'arrays'} or not isinstance(blocks, list) \
            or not isinstance(arrays, list) or any(type(b) is not int or not request['start'] <= b <= request['end'] for b in blocks):
        raise NoGDError('E_STATE', 'capture must be {"blocks": [start..end indices], "arrays": [names]}', field='capture')


def is_self_replay(request):
    """Captured input at its own block, nothing else changed: the gate's own run."""
    spec = request['input']
    return (spec['source'] == 'dataset' and spec.get('state_entry', spec['entry']) == spec['entry']
            and spec.get('array', 'residual_in') == 'residual_in'
            and spec.get('block', request['start']) == request['start'] and not request['skip']
            and not request['writes'] and request['positions'] == 'all')


def compare(expected, observed, blocks, logits_key='final.logits_last'):
    """Bit-exact comparison of every compared array for blocks and the logits."""
    np = state.numpy(); rows = []
    names = ['block.%d.%s' % (b, a) for b in blocks for a in COMPARED] + [logits_key]
    for name in names:
        if name not in expected:
            continue
        got = observed.get(name)
        same = got is not None and got.shape == expected[name].shape and np.array_equal(got, expected[name])
        diff = None if got is None or got.shape != expected[name].shape else float(np.max(np.abs(
            got.astype('float64') - expected[name].astype('float64')))) if got.size else 0.0
        rows.append({'array': name, 'exact': bool(same), 'max_abs_difference': diff})
    return rows


def require_gate(request, identity, dataset_manifest_sha):
    """Admit a non-captured input only with a matching passing gate."""
    if is_self_replay(request):
        return None
    gate_path = request.get('gate')
    if not isinstance(gate_path, str) or not Path(gate_path).is_file():
        raise NoGDError('E_GATE', 'a passing qualification gate is required before this input is admitted',
                            field='gate', fix='nogd blocks gate MODEL --dataset DIR --entry ID --start K --end M')
    gate = json.loads(Path(gate_path).read_text())
    wanted = {'start': request['start'], 'end': request['end'], 'path': request['path']}
    if gate.get('schema') != GATE_SCHEMA or gate.get('passed') is not True or gate.get('range') != wanted \
            or gate.get('runtime') != identity or gate.get('dataset_manifest_sha256') != dataset_manifest_sha:
        raise NoGDError('E_GATE', 'gate does not qualify this runtime, dataset, range and path', field='gate',
                            accepted=[wanted], fix='run a new gate for exactly this range; failed gates are never reused')
    return {'gate': str(Path(gate_path).resolve()), 'gate_sha256': sha(gate_path)}


def nudge(value, row, np):
    """Negative control: one BF16 ULP at the largest-magnitude coordinate of one row."""
    altered = value.copy(); column = int(np.argmax(np.abs(altered[row])))
    x = float(altered[row, column]); ulp = 2.0 ** (np.floor(np.log2(abs(x))) - 7) if x else 2.0 ** -133
    altered[row, column] = x + ulp
    return altered, {'row': row, 'column': column, 'original': x, 'altered': float(altered[row, column])}


def gate_verdict(repeats, negative, identity_match):
    exact = all(r['exact'] for rows in repeats for r in rows)
    negative_differs = not all(r['exact'] for r in negative)
    return {'identity_match': identity_match, 'repeats_exact': exact, 'negative_control_differs': negative_differs,
            'passed': bool(identity_match and exact and negative_differs and repeats)}
