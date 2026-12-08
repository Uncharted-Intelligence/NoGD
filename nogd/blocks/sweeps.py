"""Range analyses: planner (frozen request batch), executor, and auditor.

Planners are pure functions of an admitted dataset manifest; they never run a
model. Executors first run every required gate and stop on any failure; they
then run requests through the same `block_run` path. Auditors recompute every
outcome from the stored arrays rather than trusting result summaries.
"""
from datetime import datetime, timezone
import json
from pathlib import Path

from ..checkpoint import object_sha, sha, write_json
from ..errors import NoGDError
from . import replay, state

PLAN_SCHEMA = 'nogd.block-sweep-plan.v1'
AUDIT_SCHEMA = 'nogd.block-sweep-audit.v1'
KINDS = ['truncation', 'skip', 'swap', 'path_patch', 'lens', 'summary']
PROTOCOL = 'block-replay-v1'


def _dataset(dataset):
    manifest = state.read_manifest(dataset)
    if manifest['status'] != 'admitted':
        raise NoGDError('E_GATE', 'sweeps need an admitted dataset (both capture passes identical)', field='dataset')
    return manifest


def _request(dataset, rid, entry, start, end=None, **extra):
    request = {'schema': replay.REQUEST_SCHEMA, 'id': rid, 'start': start,
               'input': {'source': 'dataset', 'dataset': str(Path(dataset).resolve()), 'entry': entry}}
    if end is not None:
        request['end'] = end
    for key in ['state_entry']:
        if key in extra:
            request['input'][key] = extra.pop(key)
    return dict(request, **extra)


def _store(capture):
    """Optional storage filter for every request of a plan (see block_run `capture`)."""
    return {'capture': capture} if capture is not None else {}


def require_entries(entries, kind):
    """Entry-based plans need at least one entry: an empty plan would pass every control vacuously."""
    if not entries:
        raise NoGDError('E_PLAN', kind + ' needs at least one dataset entry', field='entries',
                            fix='pass --entries ID [ID ...]')
    return entries


def _unique_ids(requests):
    seen = [r['id'] for r in requests]
    duplicates = sorted({i for i in seen if seen.count(i) > 1})
    if duplicates:
        raise NoGDError('E_PLAN', 'duplicate request IDs in plan: ' + ', '.join(duplicates), field='requests')


def freeze(output, kind, dataset, parameters, requests, gates, controls):
    _unique_ids(requests); manifest = _dataset(dataset)
    plan = {'schema': PLAN_SCHEMA, 'kind': kind, 'created_at': datetime.now(timezone.utc).isoformat(),
            'protocol': PROTOCOL, 'dataset': str(Path(dataset).resolve()),
            'dataset_manifest_sha256': manifest['manifest_object_sha256'], 'model_sha256': manifest['model']['sha256'],
            'parameters': parameters, 'gates': gates, 'requests': requests, 'controls': controls,
            'compute_launched': False, 'scope': 'Locates where and when outcomes change; does not name representations'}
    plan['plan_sha256'] = object_sha(plan)
    output = Path(output)
    with output.open('x') as f:
        json.dump(plan, f, indent=2); f.write('\n')
    return plan


def read_plan(path):
    plan = json.loads(Path(path).read_text())
    body = {k: v for k, v in plan.items() if k != 'plan_sha256'}
    if plan.get('schema') != PLAN_SCHEMA or object_sha(body) != plan.get('plan_sha256'):
        raise NoGDError('E_PLAN', 'sweep plan is malformed or was changed after freezing', field='plan')
    if _dataset(plan['dataset'])['manifest_object_sha256'] != plan['dataset_manifest_sha256']:
        raise NoGDError('E_PLAN', 'the plan dataset changed after freezing', field='dataset')
    return plan


def _layers(dataset):
    return _dataset(dataset)['architecture']['layers']


def plan_truncation(dataset, entries, output, capture=None):
    require_entries(entries, 'truncation'); last = _layers(dataset) - 1
    requests = [_request(dataset, 'trunc-%s-m%02d' % (e, m), e, 0, m, top_k=10, **_store(capture)) for e in entries for m in range(last + 1)]
    gates = [{'entry': entries[0], 'start': 0, 'end': m, 'path': 'residual'} for m in range(last + 1)]
    return freeze(output, 'truncation', dataset, {'entries': entries}, requests, gates, ['gates'])


def skip_spans(layers, ranges):
    """Every single block, then contiguous ranges; a one-block range would duplicate a single span."""
    chunks = [list(range(a, min(a + ranges, layers))) for a in range(0, layers, ranges)]
    return [[j] for j in range(layers)] + [c for c in chunks if len(c) > 1]


def plan_skip(dataset, entries, output, ranges=4, capture=None):
    require_entries(entries, 'skip'); last = _layers(dataset) - 1; requests = []
    spans = skip_spans(last + 1, ranges)
    for e in entries:
        requests.append(_request(dataset, 'skip-%s-baseline' % e, e, 0, **_store(capture)))
        for span in spans:
            label = '%02d' % span[0] if len(span) == 1 else '%02d-%02d' % (span[0], span[-1])
            requests.append(_request(dataset, 'skip-%s-%s' % (e, label), e, 0, skip=[{'block': j, 'part': 'block'} for j in span], **_store(capture)))
        for j in range(last + 1):
            writes = [{'block': j, 'part': p, 'dataset': str(Path(dataset).resolve()), 'entry': e} for p in ['mixer', 'mlp']]
            requests.append(_request(dataset, 'skip-%s-self%02d' % (e, j), e, 0, writes=writes, control=True, **_store(capture)))
    gates = [{'entry': entries[0], 'start': 0, 'end': last, 'path': 'residual'}]
    return freeze(output, 'skip', dataset, {'entries': entries, 'spans': spans}, requests, gates, ['gates', 'self_skip_noop'])


def plan_swap(dataset, pair, output, max_tokens=16, capture=None, path='residual'):
    last = _layers(dataset) - 1; a, b = pair; cont = {'max_tokens': max_tokens}; requests = []; lean = dict(_store(capture), path=path)
    for recipient, donor in [(a, b), (b, a)]:
        requests.append(_request(dataset, 'swap-%s-baseline' % recipient, recipient, 0, continuation=cont, **lean))
        for k in range(last + 1):
            requests.append(_request(dataset, 'swap-%s-from-%s-k%02d' % (recipient, donor, k), recipient, k,
                                     state_entry=donor, continuation=cont, **lean))
            requests.append(_request(dataset, 'swap-%s-self-k%02d' % (recipient, k), recipient, k, continuation=cont,
                                     control=True, **lean))
    gates = [{'entry': a, 'start': k, 'end': last, 'path': path} for k in range(last + 1)]
    return freeze(output, 'swap', dataset, {'pair': [a, b], 'max_tokens': max_tokens, 'path': path}, requests, gates,
                  ['gates', 'self_swap'])


def plan_path_patch(dataset, pair, output, receiver=None, capture=None):
    last = _layers(dataset) - 1; receiver = last if receiver is None else receiver; a, b = pair
    root = str(Path(dataset).resolve()); requests = [_request(dataset, 'path-%s-baseline' % a, a, 0, **_store(capture))]
    for s in range(receiver):
        for part in ['mixer', 'mlp']:
            frozen = [{'block': j, 'part': p, 'dataset': root, 'entry': a} for j in range(s + 1, receiver) for p in ['mixer', 'mlp']]
            for donor, tag in [(b, 'donor'), (a, 'self')]:
                writes = [{'block': s, 'part': part, 'dataset': root, 'entry': donor}] + frozen
                requests.append(_request(dataset, 'path-%s-%s-s%02d-%s' % (a, tag, s, part), a, 0, writes=writes,
                                         control=tag == 'self', **_store(capture)))
    gates = [{'entry': a, 'start': 0, 'end': last, 'path': 'residual'}]
    return freeze(output, 'path_patch', dataset, {'pair': [a, b], 'receiver': receiver}, requests, gates,
                  ['gates', 'self_path'])


def _gate_dir(output, gate):
    return Path(output) / 'gates' / ('%s-%02d-%02d-%s' % (gate['entry'], gate['start'], gate['end'], gate['path']))


def run_gates(plan, blocks, output, threads):
    from . import run
    results = []
    for gate in plan['gates']:
        result = run.gate(blocks, plan['dataset'], gate['entry'], gate['start'], gate['end'], gate['path'],
                          _gate_dir(output, gate), threads)
        results.append(dict(gate, passed=result['passed'], file=str(_gate_dir(output, gate) / 'gate.json')))
        if not result['passed']:
            break  # admission stops at the first failed gate; the failure is retained
    return results


def _admitted(request, gates, layers):
    """Attach the matching passed gate to every request that is not a self-replay."""
    if replay.is_self_replay(replay.validate_request(request, layers)):
        return request
    wanted = (request['start'], request['end'], request.get('path', 'residual'))
    match = [g for g in gates if g['passed'] and (g['start'], g['end'], g['path']) == wanted]
    return dict(request, gate=match[0]['file'] if match else None)


def execute(plan_path, blocks, output, threads):
    """Gates first; on any failure nothing else runs. Then every frozen request."""
    from . import run
    plan = read_plan(plan_path); output = Path(output)
    if output.exists():
        raise NoGDError('E_OUTPUT_EXISTS', 'sweep output must be new: ' + str(output))
    output.mkdir(parents=True); last = len(blocks.layers) - 1
    gates = run_gates(plan, blocks, output, threads)
    status = 'stopped_by_failed_gate' if not all(g['passed'] for g in gates) or len(gates) != len(plan['gates']) else 'complete'
    done = []
    if status == 'complete':
        for request in plan['requests']:
            request = _admitted(dict(request, end=request.get('end', last)), gates, last + 1)
            run.execute(blocks, request, output / 'results' / request['id'], threads); done.append(request['id'])
    record = {'schema': 'nogd.block-sweep-execution.v1', 'plan_sha256': plan['plan_sha256'], 'status': status,
              'gates': gates, 'completed_requests': done, 'runtime': blocks.identity()}
    write_json(output / 'execution.json', record)
    return record


def _stored(output, rid):
    folder = Path(output) / 'results' / rid; result = json.loads((folder / 'result.json').read_text())
    return result, state.load(folder / 'arrays.npz', result['arrays'])


def _targets(plan, entry):
    row = next(e for e in state.read_manifest(plan['dataset'])['entries'] if e['id'] == entry)
    return row.get('target_token_ids') or [], row


def _summary(logits, targets, reference=None):
    from .readouts import distribution
    d = distribution(logits, 5, targets, reference)
    out = {'argmax': d['argmax'], 'top': d['top'][:5], 'kl_reference_to_readout': d.get('kl_reference_to_readout')}
    if len(targets) == 2:
        out['target_margin'] = d['targets'][0]['logit'] - d['targets'][1]['logit']
    return out


def _executed(plan_path, output):
    plan = read_plan(plan_path); execution = json.loads((Path(output) / 'execution.json').read_text())
    if execution['plan_sha256'] != plan['plan_sha256']:
        raise NoGDError('E_PLAN', 'execution belongs to another plan', field='output')
    checks = {'gates': execution['status'] == 'complete' and all(g['passed'] for g in execution['gates'])}
    missing = [r['id'] for r in plan['requests'] if r['id'] not in execution['completed_requests']]
    checks['all_requests_completed'] = not missing
    return plan, execution, checks


def _audit_truncation(plan, output):
    rows = {}
    for entry in plan['parameters']['entries']:
        targets, _ = _targets(plan, entry)
        ids = [r['id'] for r in sorted(
            (r for r in plan['requests'] if r['input']['entry'] == entry),
            key=lambda r: (int(r.get('end', 0)), r['id']),
        )]
        logits = [_stored(output, rid)[1]['final.logits_last'] for rid in ids]
        series = [_summary(x, targets, logits[-1]) for x in logits]
        stable = [m for m in range(len(series)) if all(s['argmax'] == series[-1]['argmax'] for s in series[m:])]
        rows[entry] = {'per_end_block': series, 'argmax_stable_from_block': stable[0]}
    return {'entries': rows}, {}


def _audit_skip(plan, output):
    np = state.numpy(); rows = {}; noop = True
    for entry in plan['parameters']['entries']:
        targets, _ = _targets(plan, entry); base = _stored(output, 'skip-%s-baseline' % entry)[1]['final.logits_last']
        spans = [r['id'] for r in plan['requests'] if r['input']['entry'] == entry and not r.get('control') and r.get('skip')]
        rows[entry] = {rid: _summary(_stored(output, rid)[1]['final.logits_last'], targets, base) for rid in spans}
        rows[entry]['baseline'] = _summary(base, targets)
        controls = [r['id'] for r in plan['requests'] if r['input']['entry'] == entry and r.get('control')]
        noop = noop and all(np.array_equal(_stored(output, rid)[1]['final.logits_last'], base) for rid in controls)
    return {'entries': rows, 'routing': 'not applicable: dense MLP blocks have no router'}, {'self_skip_noop': noop}


def _verdict(result, row):
    from ..runtime import score
    return score(result['continuation']['text'], {'metric': row.get('metric', 'verdict'), 'expected': row.get('expected')})['prediction']


def _audit_swap(plan, output):
    a, b = plan['parameters']['pair']; layers = _layers(plan['dataset']); rows = {}; self_ok = True
    for recipient, donor in [(a, b), (b, a)]:
        _, row = _targets(plan, recipient); base, _ = _stored(output, 'swap-%s-baseline' % recipient)
        outcomes = [_verdict(_stored(output, 'swap-%s-from-%s-k%02d' % (recipient, donor, k))[0], row) for k in range(layers)]
        selfs = [_stored(output, 'swap-%s-self-k%02d' % (recipient, k))[0] for k in range(layers)]
        self_ok = self_ok and all(s['continuation']['token_ids'] == base['continuation']['token_ids'] for s in selfs)
        own = _verdict(base, row); switch = [k for k in range(layers) if all(o == own for o in outcomes[k:])]
        rows[recipient + '<-' + donor] = {'recipient_baseline': own, 'outcomes_by_block': outcomes,
                                          'switch_block': switch[0] if switch else None}
    return {'directions': rows}, {'self_swap': self_ok}


def _audit_path(plan, output):
    np = state.numpy(); a, b = plan['parameters']['pair']; targets, _ = _targets(plan, a)
    base = _stored(output, 'path-%s-baseline' % a)[1]['final.logits_last']; rows = []; ok = True
    for r in plan['requests'][1:]:
        logits = _stored(output, r['id'])[1]['final.logits_last']
        if r.get('control'):
            ok = ok and bool(np.array_equal(logits, base)); continue
        s = _summary(logits, targets, base); rows.append({'request': r['id'], 'sender': r['writes'][0], **s,
                                                          'margin_change': s.get('target_margin', 0) - _summary(base, targets).get('target_margin', 0)})
    return {'senders': rows, 'receiver': plan['parameters']['receiver']}, {'self_path': ok}


AUDITORS = {'truncation': _audit_truncation, 'skip': _audit_skip, 'swap': _audit_swap, 'path_patch': _audit_path}


def audit(plan_path, output, destination):
    """Recompute outcomes and control checks from stored arrays and texts."""
    plan, execution, checks = _executed(plan_path, output)
    if plan.get('kind') not in AUDITORS:
        raise NoGDError('E_PLAN', 'no sweep auditor for plan kind: ' + str(plan.get('kind')),
                        field='kind', accepted=sorted(AUDITORS))
    summary, controls = AUDITORS[plan['kind']](plan, output) if all(checks.values()) else ({}, {})
    checks.update(controls)
    result = {'schema': AUDIT_SCHEMA, 'kind': plan['kind'], 'plan_sha256': plan['plan_sha256'],
              'execution_sha256': sha(Path(output) / 'execution.json'), 'checks': checks,
              'all_controls_passed': all(checks.values()) and set(plan['controls']) <= set(checks),
              'summary': summary, 'interpretation': 'descriptive location of outcome changes; no semantic claim',
              'protocol': plan['protocol']}
    with Path(destination).open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False); f.write('\n')
    return result
