"""Generic-runtime execution of block_run requests and the qualification gate (torch)."""
import contextlib
from datetime import datetime, timezone
import json
from pathlib import Path

from ..checkpoint import object_sha, sha, write_json
from ..errors import NoGDError
from . import capture, hf, readouts, replay, state

PROTOCOL = 'block-replay-v1#q-qualification-gate'


def _entry(spec, which):
    arrays, entry, manifest = state.entry_arrays(spec['dataset'], spec.get(which, spec['entry']))
    return arrays, entry, state.require_admitted(manifest)


def _supplied(spec, block, tokens):
    provenance = json.loads(Path(spec['provenance']).read_text())
    if provenance.get('schema') != state.INPUT_SCHEMA or provenance.get('file_sha256') != sha(spec['file']):
        raise NoGDError('E_REACHABILITY', 'state file and provenance do not match', field='input.provenance')
    if provenance.get('block') != block or provenance.get('tokens') != tokens:
        raise NoGDError('E_REACHABILITY', 'state was generated for another block or token count', field='input')
    value = state.load(spec['file'], provenance['arrays'])['residual']
    return value, {'source': 'state', 'reachability': provenance['reachability'],
                   'provenance_sha256': sha(spec['provenance']), 'file_sha256': provenance['file_sha256']}


def load_input(request):
    """Return (prompt token IDs, injected state [T,H], input provenance, dataset manifest)."""
    spec = request['input']; arrays, entry, manifest = _entry(spec, 'entry')
    if entry.get('positions') is not None:
        raise NoGDError('E_STATE', 'replay needs an unfiltered prompt entry', field='input.entry')
    if spec['source'] == 'state':
        value, info = _supplied(spec, request['start'], entry['tokens'])
    else:
        donor, donor_entry, _ = _entry(spec, 'state_entry')
        name = 'block.%d.%s' % (spec.get('block', request['start']), spec.get('array', 'residual_in'))
        if name not in donor:
            raise NoGDError('E_STATE', 'dataset entry lacks ' + name, field='input')
        value = donor[name]
        info = {'source': 'dataset', 'reachability': 'captured', 'entry': donor_entry['id'], 'array': name,
                'array_sha256': donor_entry['arrays'][name]['sha256']}
    if value.shape != (entry['tokens'], manifest['architecture']['hidden']):
        raise NoGDError('E_STATE', 'injected state must be [tokens, hidden] for the prompt entry', field='input')
    return arrays['tokens'].tolist(), value, info, manifest


def _positions(request, tokens):
    positions = list(range(tokens)) if request['positions'] == 'all' else request['positions']
    if any(type(p) is not int or not 0 <= p < tokens for p in positions) or len(set(positions)) != len(positions):
        raise NoGDError('E_STATE', 'invalid positions', field='positions')
    return positions


def _writes(request):
    """Captured component writes to impose, loading each entry once."""
    import torch
    out, loaded = {}, {}
    for w in request['writes']:
        key = (w['dataset'], w['entry'])
        if key not in loaded:
            arrays, _, manifest = state.entry_arrays(*key)
            state.require_admitted(manifest); loaded[key] = arrays
        out[(w['block'], w['part'])] = torch.from_numpy(loaded[key]['block.%d.%s_out' % (w['block'], w['part'])])
    return out


@contextlib.contextmanager
def controlled(blocks, request, value, positions):
    """All runtime changes for one request; each restores itself."""
    import torch
    with contextlib.ExitStack() as stack:
        stack.enter_context(hf.inject(blocks, request['start'], torch.from_numpy(value), positions))
        stack.enter_context(hf.replaced_forward(blocks.layers[request['end'] + 1:], hf.passthrough))
        stack.enter_context(hf.skipped(blocks, request['skip']))
        stack.enter_context(hf.set_writes(blocks, _writes(request), positions))
        yield


def run_once(blocks, ids, request, value):
    """One instrumented prefill; returns captured arrays for blocks start..end and logits."""
    import torch
    capture = request.get('capture') or {}; record = {}
    selected = capture.get('blocks', list(range(request['start'], request['end'] + 1)))
    positions = _positions(request, len(ids))
    device = next(blocks.model.parameters()).device
    with torch.inference_mode(), controlled(blocks, request, value, positions), hf.capture(blocks, record, selected):
        out = blocks.model(input_ids=torch.tensor([ids], device=device), use_cache=True)
    whole = {s['block'] for s in request['skip'] if s['part'] == 'block'}
    record.update(hf.cache_arrays(blocks, out.past_key_values, [b for b in selected if b not in whole]))
    record['final.logits_last'] = out.logits[0, -1].float().cpu()
    keep = capture.get('arrays')
    wanted = lambda k: keep is None or k == 'final.logits_last' or k in keep or k.split('.', 2)[-1] in keep
    return {k: v.numpy() for k, v in record.items() if wanted(k)}


def continuation(blocks, ids, request, value):
    import torch
    positions = _positions(request, len(ids)); limit = request['continuation']['max_tokens']
    device = next(blocks.model.parameters()).device
    with torch.inference_mode(), controlled(blocks, request, value, positions):
        out = blocks.model.generate(input_ids=torch.tensor([ids], device=device), max_new_tokens=limit, do_sample=False,
                                    pad_token_id=blocks.tokenizer.pad_token_id)
    generated = out[0, len(ids):].tolist()
    return {'token_ids': generated, 'text': blocks.tokenizer.decode(generated, skip_special_tokens=True)}


def now():
    return datetime.now(timezone.utc).isoformat()


def _summary(blocks, arrays, request, decode):
    logits = arrays['final.logits_last']
    return readouts.result('final_head', 'last prompt position after block %d' % request['end'],
                           readouts.distribution(logits, request['top_k'], request.get('targets', []), decode=decode))


def execute(blocks, request, output, threads):
    """Validate, admit through the gate, run, and write a new result directory."""
    request = replay.validate_request(request, len(blocks.layers), heads=True); capture.use_threads(threads)
    output = Path(output)
    if output.exists():
        raise NoGDError('E_OUTPUT_EXISTS', 'run output must be new: ' + str(output))
    ids, value, provenance, manifest = load_input(request)
    identity = capture.runtime_identity(blocks, threads); capture.require_model(identity, manifest)
    admission = replay.require_gate(request, identity, manifest['manifest_object_sha256'])
    arrays = run_once(blocks, ids, request, value)
    output.mkdir(parents=True)
    described = state.save(output / 'arrays.npz', arrays)
    result = {'schema': replay.RESULT_SCHEMA, 'status': 'complete', 'created_at': now(), 'request': request,
              'request_sha256': object_sha(request), 'runtime': identity, 'model_sha256': identity['model_sha256'],
              'input': provenance, 'admission': admission or 'self-replay of captured input',
              'arrays': described, 'readout': _summary(blocks, arrays, request, None) if request['readout'] else None}
    if request.get('continuation'):
        result['continuation'] = continuation(blocks, ids, request, value)
    write_json(output / 'result.json', result)
    return result


def _reference(blocks, expected, end):
    """Captured arrays; after an early exit the logits reference is the runtime head on block end."""
    if end == len(blocks.layers) - 1:
        return expected
    logits = hf.readout(blocks, expected['block.%d.residual_out' % end])[-1].numpy()
    return dict(expected, **{'final.logits_last': logits})


def gate(blocks, dataset, entry_id, start, end, path, output, threads):
    """Self-replay twice plus an altered-input negative control; failures are retained."""
    output = Path(output); capture.use_threads(threads)
    if output.exists():
        raise NoGDError('E_OUTPUT_EXISTS', 'gate output must be new: ' + str(output))
    captured, entry, manifest = state.entry_arrays(dataset, entry_id); state.require_admitted(manifest)
    request = replay.validate_request(replay.self_request(dataset, entry_id, start, end, path), len(blocks.layers))
    ids, value, _, _ = load_input(request); selected = list(range(start, end + 1))
    expected = _reference(blocks, captured, end)
    repeats = [replay.compare(expected, run_once(blocks, ids, request, value), selected) for _ in range(2)]
    altered, change = replay.nudge(value, len(ids) - 1, state.numpy())
    negative = replay.compare(expected, run_once(blocks, ids, request, altered), selected)
    identity = capture.runtime_identity(blocks, threads)
    same = capture.same_runtime(identity, manifest['runtime'], manifest['model']['sha256'])
    result = dict(replay.gate_verdict(repeats, negative, same), schema=replay.GATE_SCHEMA,
                  created_at=now(), range={'start': start, 'end': end, 'path': path}, runtime=identity,
                  dataset=str(Path(dataset).resolve()), entry=entry_id, dataset_manifest_sha256=manifest['manifest_object_sha256'],
                  repeats=repeats, negative_control={'change': change, 'comparison': negative}, protocol=PROTOCOL)
    output.mkdir(parents=True); write_json(output / 'gate.json', result)
    return result
