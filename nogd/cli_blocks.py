"""`nogd blocks ...`: block datasets, gates, runs, inputs, sweeps, readouts."""
import json
from pathlib import Path

from .errors import NoGDError
from .research import new_destination


def _json(path):
    return json.loads(Path(path).read_text())


def _status(result, ok):
    return result, 0 if ok else 1


def _blocks(a):
    import torch
    from .blocks import capture
    from .runtime import resolve_device
    torch.set_num_threads(a.threads)
    return capture.load_blocks(a.model, resolve_device(a.device))


def _positions(value):
    if value in (None, 'all'):
        return None
    return 'last' if value == 'last' else [int(x) for x in value.split(',')]


def h_capture(a):
    from .blocks import capture
    select = {k: v for k, v in {'blocks': a.blocks, 'arrays': a.arrays, 'positions': _positions(a.positions)}.items() if v is not None}
    manifest = capture.capture_panel(a.model, a.panel, a.output, select, a.device, a.threads, a.thinking)
    repeats = {'passes': 2, 'identical': manifest['repeats']['identical'], 'mismatches': manifest['repeats']['mismatches'][:20]}
    return _status({k: manifest[k] for k in ['status', 'contract', 'manifest_object_sha256']}
                   | {'repeats': repeats, 'entries': len(manifest['entries']), 'output': str(Path(a.output).resolve())},
                   manifest['status'] == 'admitted')


def h_validate(a):
    from .blocks import state
    result = state.validate(a.dataset, check_files=not a.no_files)
    return _status(result, result['ok'])


def h_gate(a):
    from .blocks import run
    result = run.gate(_blocks(a), a.dataset, a.entry, a.start, a.end if a.end is not None else _last(a.dataset),
                      a.path, new_destination(a.output), a.threads)
    return _status({k: result[k] for k in ['passed', 'identity_match', 'repeats_exact', 'negative_control_differs', 'range']}
                   | {'gate': str(Path(a.output).resolve() / 'gate.json')}, result['passed'])


def _last(dataset):
    from .blocks import state
    return state.read_manifest(dataset)['architecture']['layers'] - 1


def h_run(a):
    from .blocks import run
    result = run.execute(_blocks(a), _json(a.request), new_destination(a.output), a.threads)
    return {k: result[k] for k in ['status', 'input', 'admission', 'readout', 'request_sha256']} | (
        {'continuation': result['continuation']} if 'continuation' in result else {})


def h_check_request(a):
    from .blocks import replay
    request = replay.validate_request(_json(a.request), _last(a.dataset) + 1, heads=True)
    return {'ok': True, 'request': request, 'self_replay': replay.is_self_replay(request),
            'needs_gate': not replay.is_self_replay(request), 'compute_launched': False}


def h_new_request(a):
    from .blocks import replay
    request = replay.self_request(str(Path(a.dataset).resolve()), a.entry, a.start, a.end if a.end is not None else _last(a.dataset))
    request['id'] = a.id
    if a.state_entry:
        request['input']['state_entry'] = a.state_entry
    if a.state:
        stem = str(Path(a.state).resolve())
        request['input'] = dict(request['input'], source='state', file=stem + '.npz', provenance=stem + '.json')
    if a.gate:
        request['gate'] = str(Path(a.gate).resolve())
    if a.continuation:
        request['continuation'] = {'max_tokens': a.continuation}
    replay.validate_request(request, _last(a.dataset) + 1, heads=True)
    out = new_destination(a.output, must_not_exist=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(request, indent=2) + '\n', encoding='utf-8')
    return {'request': str(out.resolve()), 'self_replay': replay.is_self_replay(request), 'compute_launched': False}


def h_plan(a):
    from .blocks import lens, sweeps
    out = new_destination(a.output); entries = a.entries or []; lean = {'blocks': [], 'arrays': []} if a.lean else None
    planners = {'truncation': lambda: sweeps.plan_truncation(a.dataset, entries, out, lean),
                'skip': lambda: sweeps.plan_skip(a.dataset, entries, out, capture=lean),
                'swap': lambda: sweeps.plan_swap(a.dataset, a.pair, out, a.max_tokens, lean, a.path),
                'path-patch': lambda: sweeps.plan_path_patch(a.dataset, a.pair, out, capture=lean),
                'lens': lambda: lens.plan_lens(a.dataset, entries, out),
                'summary': lambda: lens.plan_summary(a.dataset, entries, a.ranges, _json(a.readers) if a.readers else None, out)}
    if a.kind in ['swap', 'path-patch'] and (not a.pair or len(a.pair) != 2):
        raise NoGDError('E_PLAN', a.kind + ' needs --pair RECIPIENT DONOR', field='pair')
    plan = planners[a.kind]()
    return {'plan': str(out.resolve()), 'plan_sha256': plan['plan_sha256'], 'requests': len(plan['requests']),
            'gates': len(plan['gates']), 'controls': plan['controls'], 'compute_launched': False}


def h_plan_check(a):
    from .blocks import replay, sweeps
    plan = sweeps.read_plan(a.plan); layers = _last(plan['dataset']) + 1
    for request in plan['requests']:
        replay.validate_request(request, layers, heads=True)
    return {'ok': True, 'kind': plan['kind'], 'plan_sha256': plan['plan_sha256'], 'requests': len(plan['requests']),
            'self_replays': sum(replay.is_self_replay(replay.validate_request(r, layers, heads=True)) for r in plan['requests']),
            'gates': plan['gates'], 'controls': plan['controls'], 'compute_launched': False}


def h_execute(a):
    from .blocks import sweeps
    record = sweeps.execute(a.plan, _blocks(a), new_destination(a.output), a.threads)
    return _status({k: record[k] for k in ['status', 'plan_sha256']} | {'gates': len(record['gates']),
                   'completed_requests': len(record['completed_requests'])}, record['status'] == 'complete')


def h_audit(a):
    from .blocks import sweeps
    result = sweeps.audit(a.plan, a.results, new_destination(a.output))
    return _status({k: result[k] for k in ['kind', 'checks', 'all_controls_passed']}, result['all_controls_passed'])


def h_lens(a):
    from .blocks import lens
    result = lens.run_lens(a.plan, a.model, new_destination(a.output))
    return _status({'checks': result['checks'], 'readout': result['readout'], 'interpretation': result['interpretation']},
                   result['all_controls_passed'])


def h_lens_audit(a):
    from .blocks import lens
    result = lens.audit_lens(a.plan, a.model, a.lens)
    return _status(result, result['recomputed_identical'])


def h_summary(a):
    from .blocks import lens
    result = lens.run_summary(a.plan, a.model, new_destination(a.output))
    return {'ranges': list(result['ranges']), 'readers': result['readers'], 'interpretation': result['interpretation']}


def h_references(a):
    from .blocks import validation
    result = validation.validate(a.dataset, a.model, a.entries, a.blocks, new_destination(a.output))
    ok = all(v['passed'] and v['controls_fail_as_required'] for v in result['by_kind'].values())
    return _status({'by_kind': result['by_kind'], 'equivalence': result['equivalence'], 'tolerance': result['tolerance']}, ok)


def _arrays(spec):
    from .blocks import state
    if ':' in spec and not Path(spec).exists():
        dataset, entry = spec.rsplit(':', 1)
        return state.entry_arrays(dataset, entry)[0]
    result = _json(Path(spec) / 'result.json')
    return state.load(Path(spec) / 'arrays.npz', result['arrays'])


def h_compare(a):
    from .blocks import compare
    return compare.first_divergence(_arrays(a.first), _arrays(a.second), a.tolerance)


def h_input(a):
    from .blocks import inputs
    from .research import resolve_workspace
    out = new_destination(a.output)
    if a.operation == 'swap':
        return inputs.swap(a.dataset, a.entry, a.donor, a.block, out, _positions(a.positions) or 'all')
    if a.operation == 'interpolate':
        return inputs.interpolate(a.dataset, a.entry, a.donor, a.block, a.alphas, out)
    if a.operation == 'region':
        if not a.text:
            raise NoGDError('E_STATE', 'blocks input region requires --text', field='text')
        return inputs.region(a.dataset, a.entry, a.donor, a.block, a.text, a.donor_text or a.text, out)
    from .blocks import readouts
    for flag, val in [('--workspace', a.workspace), ('--symbol', a.symbol), ('--artifact', a.artifact), ('--key', a.key)]:
        if not val:
            raise NoGDError('E_STATE', 'blocks input direction requires ' + flag, field=flag.lstrip('-'))
    vectors, binding = readouts.reader_directions(resolve_workspace(a.workspace), a.symbol, a.artifact, a.key)
    if not (0 <= a.row < len(vectors)):
        raise NoGDError('E_STATE', 'direction --row out of range [0, %d)' % len(vectors), field='row')
    return inputs.direction(
        a.dataset, a.entry, a.block, vectors[a.row], dict(binding, row=a.row), a.mode, out, a.factor,
        positions=_positions(a.positions) or 'all',
    )


def h_decode_capture(a):
    from .blocks import decode
    result = decode.capture(_blocks(a), a.dataset, a.entry, a.step, new_destination(a.output), a.threads)
    return _status({k: result[k] for k in ['status', 'step', 'entry', 'repeats_identical', 'generated_ids']}, result['status'] == 'admitted')


def h_decode_gate(a):
    from .blocks import decode
    result = decode.gate(_blocks(a), a.decode, a.start, new_destination(a.output), a.threads)
    return _status({k: result[k] for k in ['passed', 'identity_match', 'repeats_exact', 'negative_control_differs', 'step', 'range']},
                   result['passed'])


def h_decode_run(a):
    from .blocks import decode
    result = decode.run(_blocks(a), a.decode, a.donor, a.start, a.gate, new_destination(a.output), a.threads)
    return {k: result[k] for k in ['step', 'start', 'admission', 'input', 'generated_ids']}


def h_import_native(a):
    from .blocks import native_import
    manifest = native_import.build(a.session, a.panel, a.first, a.second, new_destination(a.output))
    return _status({k: manifest[k] for k in ['status', 'contract', 'manifest_object_sha256']}
                   | {'mismatches': manifest['repeats']['mismatches'][:20]}, manifest['status'] == 'admitted')


def h_studio(a):
    from .blocks import studio
    return studio.serve(a.model, a.dataset, new_destination(a.root, 'root'), a.port, a.threads, a.device)


def h_native_request(a):
    from .blocks import native
    return native.worker_request(_json(a.request), a.prompt_from)


def h_native_capture(a):
    from .blocks import native_runner
    manifest = native_runner.capture_passes(a.session, a.panel, a.tag, new_destination(a.output), a.timeout)
    return _status({k: manifest[k] for k in ['status', 'manifest_object_sha256']}
                   | {'mismatches': manifest['repeats']['mismatches'][:20]}, manifest['status'] == 'admitted')


def h_native_gate(a):
    from .blocks import native_runner
    result = native_runner.gate(a.session, a.dataset, a.panel, a.entry, a.start, a.path, new_destination(a.output),
                                a.tag, a.timeout)
    return _status({k: result[k] for k in ['passed', 'repeats_exact', 'negative_control_differs', 'identity_match',
                                           'range', 'comparison_source']}, result['passed'])


def h_native_reference(a):
    from .blocks import native_reference
    result = native_reference.evaluate(a.model, a.dataset, a.kind, a.block, a.last, new_destination(a.output))
    return _status({k: result[k] for k in ['kind', 'block', 'tolerance', 'checks', 'all_passed']}, result['all_passed'])


def h_native_select(a):
    from .blocks import native_runner
    result = native_runner.select_pair(a.session, a.dataset, a.panel, a.tag, a.timeout, new_destination(a.output))
    return _status({'pair': result['pair'], 'max_tokens': result['max_tokens']}, result['pair'] is not None)


def h_native_execute(a):
    from .blocks import native_runner
    record = native_runner.execute(a.plan, a.session, a.panel, new_destination(a.output), a.tag, a.timeout)
    return _status({k: record[k] for k in ['status', 'plan_sha256']} | {'gates': len(record['gates']),
                   'completed_requests': len(record['completed_requests'])}, record['status'] == 'complete')


def h_extract_direction(a):
    from .blocks import extract
    pos = None if a.position == 'all' else int(a.position)
    out = new_destination(a.output, must_not_exist=True) if a.output else None
    return extract.extract_direction(
        a.dataset, pos_entries=a.pos, neg_entries=a.neg, array_name=a.array,
        position=pos, normalize=not a.raw, output=out,
    )


def h_extract_activations(a):
    from .blocks import extract
    pos = None if a.position == 'all' else int(a.position)
    out = new_destination(a.output, must_not_exist=True) if a.output else None
    return extract.extract_activations(
        a.dataset, entries=a.entries, array_name=a.array, position=pos, output=out,
    )


def h_extract_wanda(a):
    from .blocks import extract
    out = new_destination(a.output, must_not_exist=True) if a.output else None
    return extract.extract_wanda_norms(a.dataset, entries=a.entries, array_name=a.array, output=out)


def _model_arguments(A):
    return [A('model', help='Model directory (downloaded explicitly; NoGD never downloads)'),
            A('--device', default='cpu', help='Torch device (default cpu; the qualified configuration is CPU)'),
            A('--threads', type=int, default=4, help='Torch threads (default 4); recorded in the runtime identity a gate checks')]


def declare(sub, add, A, REQ):
    b = sub.add_parser('blocks', help='Block state datasets, qualification gates, block runs, inputs, sweeps and readouts')
    bs = b.add_subparsers(dest='blocks_command', required=True)
    model = _model_arguments(A)
    add(bs, 'capture', h_capture, 'Capture a panel twice; admit only identical passes', *model, A('--panel', **REQ),
        A('--output', **REQ), A('--blocks', type=int, nargs='+'), A('--arrays', nargs='+'),
        A('--positions', help='all (default), last, or comma-separated indices'), A('--thinking', action='store_true'))
    add(bs, 'validate', h_validate, 'Offline layout/hash check of a dataset', A('dataset'), A('--no-files', action='store_true'))
    add(bs, 'gate', h_gate, 'Qualification gate: exact self-replay twice plus altered-input control', *model,
        A('--dataset', **REQ), A('--entry', **REQ), A('--start', type=int, **REQ), A('--end', type=int),
        A('--path', default='residual', choices=['residual', 'pair']), A('--output', **REQ))
    add(bs, 'run', h_run, 'Run blocks k..m from a dataset or supplied state (gate required)', *model,
        A('--request', **REQ), A('--output', **REQ))
    add(bs, 'new-request', h_new_request, 'Write a valid block_run request file (no compute)', A('--dataset', **REQ),
        A('--entry', **REQ), A('--start', type=int, **REQ), A('--end', type=int), A('--id', default='run-1'),
        A('--state-entry', help='Use this entry\'s captured state as input'), A('--state', help='Generated input stem (STEM.npz/.json)'),
        A('--gate', help='Passed gate.json for this range'), A('--continuation', type=int), A('--output', **REQ))
    add(bs, 'check-request', h_check_request, 'Validate a block_run request without a model', A('request'), A('--dataset', **REQ))
    for group in [_sweeps, _decode, _tools]:
        group(bs, add, A, REQ, model)


def _decode(bs, add, A, REQ, model):
    add(bs, 'decode-capture', h_decode_capture, 'Capture one greedy decode step twice (decode mode)', *model,
        A('--dataset', **REQ), A('--entry', **REQ), A('--step', type=int, **REQ), A('--output', **REQ))
    add(bs, 'decode-gate', h_decode_gate, 'Decode-mode gate: replay a captured step input exactly, twice', *model,
        A('--decode', **REQ), A('--start', type=int, **REQ), A('--output', **REQ))
    add(bs, 'decode-run', h_decode_run, 'Inject a donor step input at block K (needs a passed decode gate)', *model,
        A('--decode', **REQ), A('--donor', **REQ), A('--start', type=int, **REQ), A('--gate', **REQ), A('--output', **REQ))


def _tools(bs, add, A, REQ, model):
    add(bs, 'compare', h_compare, 'First block/array/position where two runs or entries diverge',
        A('first', help='DATASET:ENTRY or run directory'), A('second'), A('--tolerance', default='exact',
                                                                          choices=['exact', 'bf16_ulp']))
    _inputs(bs, add, A, REQ)
    add(bs, 'studio', h_studio, 'Local interactive inspect → intervene → rerun → compare loop (localhost only)', *model,
        A('--dataset', **REQ), A('--root', **REQ, help='New directory for every rerun'), A('--port', type=int, default=8765))
    add(bs, 'import-native', h_import_native, 'Build a hash-bound dataset from two native block_capture passes (reads only)',
        A('--session', **REQ), A('--panel', **REQ), A('--first', nargs='+', **REQ), A('--second', nargs='+', **REQ),
        A('--output', **REQ))
    add(bs, 'native-request', h_native_request, 'Translate a block_run request into a native worker request (no submit)',
        A('request'), A('--prompt-from', **REQ, help='Panel JSONL holding the prompt text'))
    ep = bs.add_parser('extract', help='Extract WSP vectors/activations/Wanda norms from captured block datasets or JSON panels')
    es = ep.add_subparsers(dest='extract_command', required=True)
    add(es, 'direction', h_extract_direction, 'Contrastive mean-difference direction (pos - neg) for gabliterate/patch',
        A('dataset'), A('--array', **REQ), A('--pos', nargs='+', **REQ), A('--neg', nargs='+', **REQ),
        A('--position', default='-1'), A('--raw', action='store_true'), A('--output'))
    add(es, 'activations', h_extract_activations, 'Preservation activation matrix K_0 for AlphaEdit null-space / ROME',
        A('dataset'), A('--array', **REQ), A('--entries', nargs='+', **REQ),
        A('--position', default='-1'), A('--output'))
    add(es, 'wanda-norms', h_extract_wanda, 'Per-channel L2 activation norms ||x_c||_2 for Wanda 2:4 pruning',
        A('dataset'), A('--array', **REQ), A('--entries', nargs='+', **REQ), A('--output'))
    _native(bs, add, A, REQ)


def _native(bs, add, A, REQ):
    """Controller commands for an operator-launched block_worker_v2.py session (never launch a worker)."""
    session = [A('--session', **REQ, help='Worker session directory (on this host)'), A('--panel', **REQ),
               A('--tag', **REQ, help='New request-ID prefix'), A('--timeout', type=int, default=7200, help='Seconds to wait')]
    add(bs, 'native-capture', h_native_capture, 'Submit two capture passes, wait, and import (admitted only if identical)',
        *session, A('--output', **REQ))
    add(bs, 'native-gate', h_native_gate, 'Native gate (K, last): two self-replays plus the one-ULP control', *session,
        A('--dataset', **REQ), A('--entry', **REQ), A('--start', type=int, **REQ),
        A('--path', default='residual', choices=['residual', 'pair']), A('--output', **REQ))
    add(bs, 'native-select-pair', h_native_select, 'Swap pair by the frozen V3 rule from baseline continuations',
        *session, A('--dataset', **REQ), A('--output', **REQ))
    add(bs, 'native-reference', h_native_reference, 'CPU reference of one native MoE or attention block vs a native dataset',
        A('--model', **REQ, help='Native checkpoint directory (CPU is enough)'), A('--dataset', **REQ),
        A('--kind', choices=['moe', 'attention'], **REQ), A('--block', type=int, **REQ),
        A('--last', type=int, default=32, help='MoE: last prompt positions per entry'), A('--output', **REQ))
    add(bs, 'native-execute', h_native_execute, 'Native sweep: gates first, then every frozen request; audit with blocks audit',
        *session, A('--plan', **REQ), A('--output', **REQ))


def _plan_arguments(A, REQ):
    return [A('kind', choices=['truncation', 'skip', 'swap', 'path-patch', 'lens', 'summary']),
            A('--dataset', **REQ), A('--output', **REQ), A('--entries', nargs='+'), A('--pair', nargs=2),
            A('--ranges', type=int, nargs='+', default=[7, 15, 23]), A('--readers', help='JSON {workspace, symbol, artifact, key}'),
            A('--max-tokens', type=int, default=16), A('--path', default='residual', choices=['residual', 'pair'], help='swap only'),
            A('--lean', action='store_true', help='Store only the final logits (what the sweep auditors read)')]


def _sweeps(bs, add, A, REQ, model):
    add(bs, 'plan', h_plan, 'Freeze a sweep plan (no compute)', *_plan_arguments(A, REQ))
    add(bs, 'plan-check', h_plan_check, 'Verify a frozen plan and every request without compute', A('plan'))
    add(bs, 'execute', h_execute, 'Run gates first, then every request of a frozen plan', *model, A('--plan', **REQ),
        A('--output', **REQ))
    add(bs, 'audit', h_audit, 'Recompute sweep outcomes and controls from stored arrays', A('plan'),
        A('--results', **REQ), A('--output', **REQ))
    add(bs, 'lens', h_lens, 'Offline logit lens from a frozen lens plan (descriptive)', A('plan'), A('--model', **REQ),
        A('--output', **REQ))
    add(bs, 'lens-audit', h_lens_audit, 'Recompute a lens result and require identical values', A('plan'),
        A('--model', **REQ), A('--lens', **REQ))
    add(bs, 'summary', h_summary, 'Range summary: readers, lens, SVD of panel states', A('plan'), A('--model', **REQ),
        A('--output', **REQ))
    add(bs, 'references', h_references, 'Validate CPU block references against captures (frozen tolerance)',
        A('dataset'), A('--model', **REQ), A('--entries', nargs='+', **REQ), A('--blocks', type=int, nargs='+', **REQ),
        A('--output', **REQ))


def _inputs(bs, add, A, REQ):
    add(bs, 'input', h_input, 'Generate a constrained block input with provenance (no random vectors)',
        A('operation', choices=['swap', 'interpolate', 'direction', 'region']), A('--dataset', **REQ), A('--entry', **REQ),
        A('--block', type=int, **REQ), A('--output', **REQ, help='Output stem; writes STEM.npz and STEM.json'),
        A('--donor'), A('--positions'), A('--alphas', type=float, nargs='+'), A('--text'), A('--donor-text'),
        A('--workspace'), A('--symbol'), A('--artifact'), A('--key', default='directions'), A('--row', type=int, default=0),
        A('--mode', choices=['project', 'remove', 'scale']), A('--factor', type=float))
