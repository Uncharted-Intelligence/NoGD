"""Controller side of the native block worker v2: capture passes, gates and sweeps.

Translates block_run requests into worker requests, submits them with
`the packaged worker queue`, and waits for result files without launching,
restarting or stopping anything. Gate files use `replay.compare` and
`replay.gate_verdict`; sweep results use the generic result layout, so the
existing auditors apply unchanged. Runs on the host that owns the session.
"""
from datetime import datetime, timezone
from ..workers import queue
import json
from pathlib import Path
import shutil
import tempfile
import time

from ..checkpoint import object_sha, sha, write_json
from ..errors import NoGDError
from . import capture, native_import, replay, state, sweeps

PROTOCOL = 'native-blocks-v3'
LEAN = {'blocks': [], 'arrays': []}  # logits only; the worker compares before filtering


def _next_start(session):
    numbers = [int(p.name[:6]) for p in (Path(session) / 'requests').glob('*.json') if p.name[:6].isdigit()]
    return max(numbers, default=999) + 1


def submit(session, rows):
    """Write the batch outside the session; queue.submit renames each request in atomically."""
    with tempfile.TemporaryDirectory() as temp:
        batch = Path(temp) / 'batch.jsonl'
        batch.write_text(''.join(json.dumps(r) + '\n' for r in rows))
        return queue.submit(Path(session), batch, _next_start(session))


def _read(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None  # not written yet, or still being written


def wait(session, ids, timeout, poll=2.0):
    """Wait for every result file; a stopped worker or the timeout ends the wait. Never launches."""
    session = Path(session); deadline = time.monotonic() + timeout
    while True:
        found = {i: _read(session / 'results' / i / 'result.json') for i in ids}
        if all(found.values()):
            return found
        missing = [i for i, r in found.items() if r is None]
        if (session / 'stopped.json').exists() or time.monotonic() > deadline:
            raise NoGDError('E_WORKER', '%d worker results missing, e.g. %s' % (len(missing), missing[0]), field='session',
                                fix='check ready.json/stopped.json; ask the operator; never relaunch from a controller')
        time.sleep(poll)


def context(session, dataset, panel):
    """Dataset, panel rows and capture result IDs; gates and sweeps run in the capture session."""
    manifest = state.read_manifest(dataset)
    if sha(panel) != manifest['panel']['sha256']:
        raise NoGDError('E_ARTIFACT_CHANGED', 'panel differs from the one the dataset was captured from', field='panel')
    if sha(Path(session) / 'identity.json') != manifest['session']['identity_sha256']:
        raise NoGDError('E_STATE', 'requests must run in the worker session that captured the dataset', field='session')
    cases = {c['id']: c for c in capture.read_panel(panel)}
    return manifest, cases, {e['id']: e['worker_request'] for e in manifest['entries']}


def _base(case, rid, action):
    from .native import require_chat
    require_chat(case)
    row = {'id': rid, 'action': action, 'prompt': case['prompt'], 'assistant_prefix': case.get('assistant_prefix', ''),
           'target_ids': case.get('target_token_ids') or [0]}
    if 'expected_token_ids' in case:
        row['expected_token_ids'] = case['expected_token_ids']
    return row


def capture_pass(panel, tag):
    return [_base(c, '%s-%s' % (tag, c['id']), 'block_capture') for c in capture.read_panel(panel)]


def worker_run(request, cases, captures, tag, layers, compare=False):
    """block_run → worker request: the input state and every write name block_capture results."""
    request = replay.validate_request(request, layers); spec = request['input']
    run = dict(request, input=dict(spec, result=captures[spec.get('state_entry', spec['entry'])]),
               writes=[dict(w, result=captures[w['entry']]) for w in request['writes']])
    row = dict(_base(cases[spec['entry']], tag + '-' + request['id'], 'block_run'), block_run=run,
               select={'blocks': list(range(request['start'], request['end'] + 1))})
    if compare:
        row['compare'] = {'result': captures[spec['entry']]}
    return row


def capture_passes(session, panel, tag, output, timeout):
    """Two complete passes, one after the other, then the offline import (both passes must be identical)."""
    passes = [capture_pass(panel, tag + '-p1'), capture_pass(panel, tag + '-p2')]
    for rows in passes:
        submit(session, rows); wait(session, [r['id'] for r in rows], timeout)
    return native_import.build(session, panel, [r['id'] for r in passes[0]], [r['id'] for r in passes[1]], output)


def gate_rows(dataset, entry, start, path, cases, captures, tag, layers, capture_filter=None):
    """Two self-replays and the one-ULP altered-input control, each compared in the worker."""
    base = replay.self_request(dataset, entry, start, layers - 1, path)
    if capture_filter is not None:
        base['capture'] = capture_filter
    return [worker_run(dict(base, id='%s-%s' % (base['id'], label), input=dict(base['input'], nudge=nudge)),
                       cases, captures, tag, layers, compare=True)
            for label, nudge in [('r1', False), ('r2', False), ('neg', True)]]


def _checked(session, result, dataset, entry, start, end):
    """The worker's comparison, recomputed offline whenever the run stored the compared arrays."""
    if result.get('status') != 'complete' or result.get('comparison') is None:
        raise NoGDError('E_WORKER', 'gate request failed in the worker: ' + str(result.get('error', ''))[-300:])
    rows = result['comparison']; names = [r['array'] for r in rows]
    if set(names) <= set(result['arrays']):
        stored = state.load(Path(session) / 'results' / result['request']['id'] / 'blocks.npz', result['arrays'])
        expected, _, _ = state.entry_arrays(dataset, entry)
        if replay.compare(expected, stored, list(range(start, end + 1))) != rows:
            raise NoGDError('E_STATE', 'offline recomputation differs from the worker comparison', field='comparison')
    return rows, 'offline' if set(names) <= set(result['arrays']) else 'worker'


def gate_file(session, dataset, entry, start, path, results, output):
    manifest = state.read_manifest(dataset); end = manifest['architecture']['layers'] - 1
    checked = [_checked(session, r, dataset, entry, start, end) for r in results]; rows = [c[0] for c in checked]
    runtime = native_import.runtime(json.loads((Path(session) / 'identity.json').read_text()))
    result = dict(replay.gate_verdict(rows[:2], rows[2], runtime == manifest['runtime']), schema=replay.GATE_SCHEMA,
                  created_at=datetime.now(timezone.utc).isoformat(), range={'start': start, 'end': end, 'path': path},
                  runtime=runtime, dataset=str(Path(dataset).resolve()), entry=entry,
                  dataset_manifest_sha256=manifest['manifest_object_sha256'], repeats=rows[:2],
                  negative_control={'change': results[2].get('nudge'), 'comparison': rows[2]}, protocol=PROTOCOL,
                  comparison_source=sorted({c[1] for c in checked}),
                  worker={'session_identity_sha256': manifest['session']['identity_sha256'],
                          'requests': [r['request']['id'] for r in results]})
    Path(output).mkdir(parents=True); write_json(Path(output) / 'gate.json', result)
    return result


def gate(session, dataset, panel, entry, start, path, output, tag, timeout, capture_filter=None):
    """Native gate (k, last): submit, wait, compare; a failed gate is written like a passed one."""
    if Path(output).exists():
        raise NoGDError('E_OUTPUT_EXISTS', 'gate output must be new: ' + str(output))
    manifest, cases, captures = context(session, dataset, panel); layers = manifest['architecture']['layers']
    rows = gate_rows(dataset, entry, start, path, cases, captures, tag, layers, capture_filter)
    submit(session, rows); found = wait(session, [r['id'] for r in rows], timeout)
    return gate_file(session, dataset, entry, start, path, [found[r['id']] for r in rows], output)


def run_gates(plan, session, panel, output, tag, timeout):
    """Plan gates one at a time; nothing else is submitted after a failure."""
    results = []; last = state.read_manifest(plan['dataset'])['architecture']['layers'] - 1
    for g in plan['gates']:
        if g['end'] != last:
            raise NoGDError('E_CAPABILITY', 'native gates end at the last block in protocol V3', field='gates')
        folder = sweeps._gate_dir(output, g)
        verdict = gate(session, plan['dataset'], panel, g['entry'], g['start'], g['path'], folder, tag, timeout, LEAN)
        results.append(dict(g, passed=verdict['passed'], file=str(folder / 'gate.json')))
        if not verdict['passed']:
            break
    return results


def _import(session, result, request, folder, runtime):
    """Copy one worker result into the generic sweep layout the auditors read."""
    source = Path(session) / 'results' / result['request']['id']
    if result.get('status') != 'complete' or sha(source / 'blocks.npz') != result['blocks_sha256']:
        return False
    folder.mkdir(parents=True); shutil.copyfile(source / 'blocks.npz', folder / 'arrays.npz')
    record = {'schema': replay.RESULT_SCHEMA, 'status': 'complete', 'request': request, 'request_sha256': object_sha(request),
              'runtime': runtime, 'arrays': result['arrays'], 'admission': request.get('gate') or 'self-replay of captured input',
              'worker': {'request': result['request']['id'], 'result_sha256': sha(source / 'result.json')}}
    if request.get('continuation'):
        record['continuation'] = {'text': result['generated_text'], 'token_ids': result['generated_ids'],
                                  'finish_reason': result.get('finish_reason')}
    write_json(folder / 'result.json', record)
    return True


def _admitted(plan, gates, manifest, runtime):
    """Every non-self request carries a passed gate that matches this runtime, dataset, range and path."""
    layers = manifest['architecture']['layers']; admitted = []
    for r in plan['requests']:
        request = replay.validate_request(sweeps._admitted(dict(r, end=r.get('end', layers - 1)), gates, layers), layers)
        replay.require_gate(request, runtime, manifest['manifest_object_sha256']); admitted.append(request)
    return admitted


def run_requests(plan, session, panel, output, gates, tag, timeout):
    manifest, cases, captures = context(session, plan['dataset'], panel); layers = manifest['architecture']['layers']
    runtime = native_import.runtime(json.loads((Path(session) / 'identity.json').read_text()))
    requests = _admitted(plan, gates, manifest, runtime)
    rows = [worker_run(r, cases, captures, tag, layers) for r in requests]
    submit(session, rows); found = wait(session, [r['id'] for r in rows], timeout)
    return [r['id'] for r, row in zip(requests, rows)
            if _import(session, found[row['id']], r, Path(output) / 'results' / r['id'], runtime)]


def execute(plan_path, session, panel, output, tag, timeout):
    """Gates first (stop at the first failure), then every frozen request; the auditors read the output."""
    plan = sweeps.read_plan(plan_path); output = Path(output)
    if output.exists():
        raise NoGDError('E_OUTPUT_EXISTS', 'sweep output must be new: ' + str(output))
    output.mkdir(parents=True); gates = run_gates(plan, session, panel, output, tag, timeout)
    complete = len(gates) == len(plan['gates']) and all(g['passed'] for g in gates)
    done = run_requests(plan, session, panel, output, gates, tag, timeout) if complete else []
    status = 'stopped_by_failed_gate' if not complete else 'complete' if len(done) == len(plan['requests']) else 'incomplete'
    record = {'schema': 'nogd.block-sweep-execution.v1', 'plan_sha256': plan['plan_sha256'], 'status': status,
              'gates': gates, 'completed_requests': done, 'protocol': PROTOCOL,
              'runtime': native_import.runtime(json.loads((Path(session) / 'identity.json').read_text()))}
    write_json(output / 'execution.json', record)
    return record


def _pairs(cases, forced):
    """Matched pairs in panel order, free-reply or forced-prefix (`-v`) variants."""
    labels = []
    for case in cases.values():
        label = case.get('pair')
        if label and label.endswith('-v') == forced and label not in labels:
            labels.append(label)
    return [label.split('/') for label in labels]



def _baselines(session, dataset, panel, entries, max_tokens, tag, timeout):
    """Greedy continuations of captured prompts: self-replay at block 0, native decoding after the prefill."""
    from ..runtime import score
    manifest, cases, captures = context(session, dataset, panel); layers = manifest['architecture']['layers']
    requests = [dict(replay.self_request(dataset, e, 0, layers - 1), id='baseline-%s-%d' % (e, max_tokens),
                     continuation={'max_tokens': max_tokens}, capture=LEAN) for e in entries]
    rows = [worker_run(r, cases, captures, tag, layers) for r in requests]
    submit(session, rows); found = wait(session, [r['id'] for r in rows], timeout)
    if any(found[r['id']].get('status') != 'complete' for r in rows):
        raise NoGDError('E_WORKER', 'a baseline continuation failed in the worker', field='session')
    return {e: {'text': found[r['id']]['generated_text'], 'token_ids': found[r['id']]['generated_ids'], 'worker_request': r['id'],
                'parsed': score(found[r['id']]['generated_text'], {'metric': 'exact'})['prediction']} for e, r in zip(entries, rows)}


def select_pair(session, dataset, panel, tag, timeout, output):
    """Protocol V3 §S: the first pair (panel order) whose parsed replies are `*` and `+`; free reply, then forced prefix."""
    if Path(output).exists():
        raise NoGDError('E_OUTPUT_EXISTS', 'selection output must be new: ' + str(output))
    cases = context(session, dataset, panel)[1]; tried = []; chosen = None
    for forced, tokens in [(False, 16), (True, 4)]:
        pairs = _pairs(cases, forced)
        replies = _baselines(session, dataset, panel, [e for pair in pairs for e in pair], tokens, tag + ('-v' if forced else '-f'), timeout)
        tried.append({'forced_prefix': forced, 'max_tokens': tokens, 'replies': replies})
        chosen = next(([a, b] for a, b in pairs if {replies[a]['parsed'], replies[b]['parsed']} == {'*', '+'}), None)
        if chosen:
            break
    result = {'schema': 'nogd.native-swap-selection.v1', 'protocol': PROTOCOL, 'pair': chosen,
              'max_tokens': tokens if chosen else None, 'tried': tried,
              'rule': 'first discovery pair in panel order whose parsed baseline replies are * and +; free reply first'}
    write_json(output, result)
    return result
