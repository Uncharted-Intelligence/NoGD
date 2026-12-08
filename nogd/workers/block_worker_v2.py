#!/usr/bin/env python3
"""Native vLLM block worker. Launch with python -m nogd.workers.block_worker_v2 --help."""
import functools
import json
import os
from pathlib import Path
import re
import sys
import time
import traceback

from nogd import checkpoint as cp  # noqa: E402
from nogd.blocks import native, native_edits, replay, state as block_state  # noqa: E402
from . import block_worker as v1  # noqa: E402
from . import circuit_worker  # noqa: E402
from . import expert_trace  # noqa: E402

SAFE = re.compile(r'[A-Za-z0-9_-]+')


def _check_ids(run):
    named = [w.get('result') for w in run['writes']] + [run['input'].get('result')]
    if any(not isinstance(x, str) or not SAFE.fullmatch(x) for x in named):
        raise ValueError('inputs and writes name completed block_capture result IDs')


def validate(request):
    """block_capture as v1; block_run with skips, writes, continuation, nudge and capture filter."""
    if request.get('action') == 'block_capture':
        return request
    if request.get('action') != 'block_run':
        raise ValueError('block worker v2 accepts block_capture and block_run only')
    run = replay.validate_request(request['block_run'], 40); _check_ids(run)
    if run.get('continuation') and run['end'] != 39:
        raise ValueError('a continuation runs every block; early exit is prefill-only')
    if run['positions'] != 'all' and (run['input'].get('nudge') or run['path'] == 'pair'):
        raise ValueError('the altered-input control and the pair path inject every prompt row')
    compare = request.get('compare')
    if compare is not None and (not isinstance(compare, dict) or not SAFE.fullmatch(str(compare.get('result')))):
        raise ValueError('compare names one completed block_capture result ID')
    request['block_run'] = dict(run, input_result=run['input']['result'])
    return request


def needs_routers(request):
    """Expert capture (heavy: every internal of every selected MoE layer) only when routes are stored or compared."""
    capture = (request.get('block_run') or {}).get('capture')
    return capture is None or bool(request.get('compare')) or bool({'router_ids', 'router_weights'} & set(capture.get('arrays', [])))


def configure(model, *, request, tokens, results):
    """v1 arming, then the altered input, skips and writes; continuations end instrumentation after prefill."""
    run = request.get('block_run') or {}
    v1.configure(model, request=request, tokens=tokens, results=results); s = model._nogd_blocks
    if not needs_routers(request):
        expert_trace.configure(model._nogd_circuit, {'expert_capture': []}, {})
    if run.get('continuation'):  # as circuit_worker's `continue`: one instrumented prefill, then native decoding
        model._nogd_circuit.update(prefill_only=True, prefill_completed=False)
    if not run:
        native_edits.disarm(s); return {'ready': True}
    change = native_edits.nudge(s, run)
    s['skipped'] = native.replaced(native_edits.arm(s, run, native_edits.load_writes(run, results)))
    s['skipped'].__enter__()
    return {'ready': True, 'nudge': change}


def restore(model):
    s = model._nogd_blocks; context = s.pop('skipped', None)
    if context is not None:
        context.__exit__(None, None, None)
    native_edits.disarm(s)
    return v1.restore(model)


def _router_arrays(output):
    import numpy as np
    found = {}
    with np.load(Path(output) / 'activations.npz', allow_pickle=False) as z:
        for name in z.files:
            m = re.match(r'language_model\.model\.layers\.(\d+)\.mlp::expert_(ids|weights)$', name)
            if m:
                found['block.%s.router_%s' % m.groups()] = z[name].copy()
    return found


def collect(model, *, output, request, results):
    """Compare before filtering; store only what the request keeps, with a per-array manifest."""
    s = model._nogd_blocks; s['active'] = False; run = request.get('block_run') or {}
    expert = circuit_worker.collect(model, output=output)
    records = native.finish(s, len(s['blocks']) - 1); records.update(_router_arrays(output))
    arrays = {k: (v.numpy() if hasattr(v, 'numpy') else v) for k, v in records.items()}
    compared = request.get('compare') and native_edits.compare(arrays, results, request['compare']['result'],
                                                               run['start'], run['end'])
    kept = native_edits.filtered(arrays, run.get('capture'), run.get('start', 0), run.get('end', len(s['blocks']) - 1))
    described = block_state.save(Path(output) / 'blocks.npz', kept)
    return {'arrays': described, 'comparison': compared or None, 'logits': expert['logits'],
            'expert_calls': expert['calls'], 'prefill_completed': expert.get('prefill_completed')}


def _encode(tok, request, max_len):
    rendered = tok.apply_chat_template([{'role': 'user', 'content': request['prompt']}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False) + request.get('assistant_prefix', '')
    ids = tok.encode(rendered, add_special_tokens=False)
    if not 1 <= len(ids) < max_len:
        raise ValueError('invalid input length')
    if 'expected_token_ids' in request and ids != request['expected_token_ids']:
        raise ValueError('tokenization differs from the frozen panel token IDs')
    return ids


def _generate(llm, ids, run):
    from vllm import SamplingParams
    limit = (run.get('continuation') or {}).get('max_tokens', 1)
    answer = llm.generate([{'prompt_token_ids': ids}], SamplingParams(temperature=0, max_tokens=limit, seed=0),
                          use_tqdm=False)[0].outputs[0]
    return {'generated_ids': list(answer.token_ids), 'generated_text': answer.text, 'finish_reason': answer.finish_reason}


def handle(llm, tok, request, out, results, max_len):
    ids = _encode(tok, request, max_len); run = request.get('block_run') or {}
    armed = llm.apply_model(functools.partial(configure, request=request, tokens=len(ids), results=str(results)))[0]
    if run.get('end', 39) < 39:
        llm.apply_model(functools.partial(v1.early_exit, end=run['end']))
    try:
        start = time.perf_counter(); generated = _generate(llm, ids, run)
    finally:
        llm.apply_model(restore)
    collected = llm.apply_model(functools.partial(collect, output=str(out), request=request, results=str(results)))[0]
    return {'status': 'complete', 'request': request, 'request_sha256': cp.object_sha(request), 'input_token_ids': ids,
            'input_token_ids_sha256': cp.object_sha(ids), 'seconds': time.perf_counter() - start, 'nudge': armed.get('nudge'),
            'blocks_sha256': cp.sha(out / 'blocks.npz'), **generated, **collected}


def identity(args):
    here = Path(__file__).resolve(); blocks = here.parents[1] / 'blocks'
    return dict(v1.identity(args), runner_sha256=cp.sha(here), worker_revision=2,
                block_worker_v1_sha256=cp.sha(here.with_name('block_worker.py')),
                native_edits_sha256=cp.sha(blocks / 'native_edits.py'), replay_sha256=cp.sha(blocks / 'replay.py'),
                scope='Prefill block capture and block_run with injection, early exit, skips, writes and continuation; '
                      'unqualified until protocol V3 gates and no-op controls pass')


def _one(llm, tok, root, path, max_len):
    request = json.loads(path.read_text()); rid = request['id']
    if not SAFE.fullmatch(rid):
        raise ValueError('invalid request ID')
    if request.get('action') == 'shutdown':
        return 'shutdown'
    out = root / 'results' / rid; out.mkdir()
    try:
        cp.write_json(out / 'result.json', handle(llm, tok, validate(request), out, root / 'results', max_len))
    except Exception:
        llm.apply_model(circuit_worker.deactivate); llm.apply_model(restore)
        cp.write_json(out / 'result.json', {'status': 'failed', 'request': request, 'error': traceback.format_exc()})
    return rid


def serve(llm, tok, root, idle, max_len):
    seen = set(); last = time.monotonic()
    while time.monotonic() - last < idle:
        pending = sorted(p for p in (root / 'requests').glob('*.json') if p.name not in seen)
        if not pending:
            time.sleep(.2); continue
        for path in pending:
            seen.add(path.name); last = time.monotonic()
            if _one(llm, tok, root, path, max_len) == 'shutdown':
                return cp.write_json(root / 'stopped.json', {'reason': 'requested', 'completed_requests': len(seen) - 1})
    cp.write_json(root / 'stopped.json', {'reason': 'idle timeout', 'completed_requests': len(seen)})


def main():
    a = v1.arguments(); root = Path(a.root); root.mkdir(parents=True, exist_ok=False)
    (root / 'requests').mkdir(); (root / 'results').mkdir()
    circuit_worker.set_request_owner(root / 'requests', a.request_owner)
    os.environ['VLLM_ENABLE_V1_MULTIPROCESSING'] = '0'
    cp.write_json(root / 'identity.json', identity(a))
    llm = v1.start(a); layers = v1.ALL_LAYERS if a.router_capture else []
    llm.apply_model(functools.partial(circuit_worker.install, expert_layers=layers))
    hf = json.loads((Path(a.model) / 'config.json').read_text()); tc = hf.get('text_config', hf)
    ready = llm.apply_model(functools.partial(native.install, kv_heads=tc['num_key_value_heads']))[0]
    ready.update(llm.apply_model(native_edits.install)[0])
    llm.apply_model(functools.partial(v1.set_router_layers, layers=layers))
    cp.write_json(root / 'ready.json', dict(ready, router_layers=layers, worker_revision=2))
    serve(llm, llm.get_tokenizer(), root, a.idle_seconds, a.max_model_len)


if __name__ == '__main__':
    main()
