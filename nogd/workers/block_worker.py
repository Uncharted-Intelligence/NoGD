#!/usr/bin/env python3
"""Native vLLM block worker. Launch with python -m nogd.workers.block_worker --help."""
import argparse
import functools
import json
import os
from pathlib import Path
import re
import sys
import time
import traceback

from nogd import capture_layout, checkpoint as cp  # noqa: E402
from nogd.blocks import native, replay  # noqa: E402
from . import circuit_worker  # noqa: E402

ALL_LAYERS = list(range(40))


def _load_input(state, run, results):
    import numpy as np
    import torch
    folder = Path(results) / run['input_result']; meta = json.loads((folder / 'result.json').read_text())
    if meta['status'] != 'complete' or cp.sha(folder / 'blocks.npz') != meta['blocks_sha256']:
        raise ValueError('input capture missing or changed')
    key = 'block.%d.' % run['start']
    with np.load(folder / 'blocks.npz', allow_pickle=False) as z:
        state['input_hidden'] = torch.from_numpy(z[key + ('carried_hidden' if state['path'] == 'pair' else 'residual_in')].copy())
        has = key + 'carried_residual' in z.files
        state['input_residual'] = torch.from_numpy(z[key + 'carried_residual'].copy()) if has else None


def configure(model, *, request, tokens, results):
    """Arm block hooks for one prefill; routing comes from the pinned expert trace."""
    state = model._nogd_blocks; run = request.get('block_run') or {}
    selected = set(request.get('select', {}).get('blocks') or range(len(state['blocks'])))
    positions = list(range(tokens)) if run.get('positions', 'all') == 'all' else run['positions']
    state.update(active=True, records={}, tokens=tokens, capture=lambda i: i == -1 or i in selected, positions=positions,
                 start=run.get('start'), end=run.get('end', len(state['blocks']) - 1), armed='start' in run,
                 path=run.get('path', 'residual'))
    if 'start' in run:
        _load_input(state, run, results)
    circuit_worker.configure(model, request={'target_ids': request['target_ids'], 'capture': [],
                                             'expert_capture': sorted(selected & set(state.get('router_layers', [])))},
                             tokens=tokens, results=results)
    return {'ready': True}


def set_router_layers(model, layers):
    model._nogd_blocks['router_layers'] = list(layers)
    return True


def collect(model, *, output):
    import numpy as np
    state = model._nogd_blocks; state['active'] = False
    expert = circuit_worker.collect(model, output=output)
    records = native.finish(state, len(state['blocks']) - 1)
    with np.load(Path(output) / 'activations.npz', allow_pickle=False) as z:
        for name in z.files:
            m = re.match(r'language_model\.model\.layers\.(\d+)\.mlp::expert_(ids|weights)$', name)
            if m:
                records['block.%s.router_%s' % m.groups()] = z[name].copy()
    arrays = {k: (v.numpy() if hasattr(v, 'numpy') else v) for k, v in records.items()}
    np.savez_compressed(Path(output) / 'blocks.npz', **arrays)
    return {'arrays': {k: list(v.shape) for k, v in arrays.items()}, 'logits': expert['logits'], 'expert_calls': expert['calls']}


def early_exit(model, end):
    state = model._nogd_blocks
    state['exit'] = native.replaced(state['blocks'][end + 1:]); state['exit'].__enter__()
    return True


def restore(model):
    state = model._nogd_blocks; context = state.pop('exit', None)
    if context is not None:
        context.__exit__(None, None, None)
    return True


def validate(request):
    if request.get('action') == 'block_run':
        run = replay.validate_request(request['block_run'], 40)
        if run['skip'] or run['writes'] or run.get('continuation'):
            raise ValueError('native block_run v1 supports injection and early exit only; skips/writes/continuations are not admitted')
        if not isinstance(run['input'].get('result'), str):
            raise ValueError('native block_run input names a completed block_capture result ID')
        request['block_run'] = dict(run, input_result=run['input']['result'])
    elif request.get('action') != 'block_capture':
        raise ValueError('block worker accepts block_capture and block_run only; use circuit_worker for other modes')
    return request


def handle(llm, tok, request, out, results, max_len):
    from vllm import SamplingParams
    rendered = tok.apply_chat_template([{'role': 'user', 'content': request['prompt']}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False) + request.get('assistant_prefix', '')
    ids = tok.encode(rendered, add_special_tokens=False)
    if not 1 <= len(ids) < max_len:
        raise ValueError('invalid input length')
    run = request.get('block_run') or {}
    llm.apply_model(functools.partial(configure, request=request, tokens=len(ids), results=str(results)))
    if run.get('end', 39) < 39:
        llm.apply_model(functools.partial(early_exit, end=run['end']))
    try:
        start = time.perf_counter()
        answer = llm.generate([{'prompt_token_ids': ids}], SamplingParams(temperature=0, max_tokens=1, seed=0), use_tqdm=False)[0]
    finally:
        llm.apply_model(restore)
    collected = llm.apply_model(functools.partial(collect, output=str(out)))[0]
    return {'status': 'complete', 'request': request, 'request_sha256': cp.object_sha(request), 'input_token_ids': ids,
            'input_token_ids_sha256': cp.object_sha(ids), 'seconds': time.perf_counter() - start,
            'generated_ids': answer.outputs[0].token_ids, 'blocks_sha256': cp.sha(out / 'blocks.npz'), **collected}


def identity(args):
    here = Path(__file__).resolve()
    return {'model': cp.fingerprint(args.model), 'runner_sha256': cp.sha(here), 'block_worker': True,
            'circuit_worker_sha256': cp.sha(here.with_name('circuit_worker.py')),
            'native_blocks_sha256': cp.sha(here.parents[1] / 'blocks' / 'native.py'),
            'router_layers': ALL_LAYERS if args.router_capture else [], 'training': False,
            'architecture': capture_layout.architecture(json.loads((Path(args.model) / 'config.json').read_text())),
            'scope': 'Prefill block capture and block_run with injection and early exit; unqualified until §N passes'}


def serve(llm, tok, root, idle, max_len):
    requests, results = root / 'requests', root / 'results'; seen = set(); last = time.monotonic()
    while time.monotonic() - last < idle:
        pending = sorted(p for p in requests.glob('*.json') if p.name not in seen)
        if not pending:
            time.sleep(.2); continue
        for path in pending:
            seen.add(path.name); last = time.monotonic(); request = json.loads(path.read_text()); rid = request['id']
            if not re.fullmatch(r'[A-Za-z0-9_-]+', rid):
                raise ValueError('invalid request ID')
            if request.get('action') == 'shutdown':
                return cp.write_json(root / 'stopped.json', {'reason': 'requested', 'completed_requests': len(seen) - 1})
            out = results / rid; out.mkdir()
            try:
                cp.write_json(out / 'result.json', handle(llm, tok, validate(request), out, results, max_len))
            except Exception:
                llm.apply_model(circuit_worker.deactivate)
                cp.write_json(out / 'result.json', {'status': 'failed', 'request': request, 'error': traceback.format_exc()})
    cp.write_json(root / 'stopped.json', {'reason': 'idle timeout', 'completed_requests': len(seen)})


def w4a16_override():
    """Same diagnostic Humming W4A16 factory override as circuit_worker.py --batch-invariant-w4a16."""
    if os.environ.get('VLLM_BATCH_INVARIANT') != '1':
        raise ValueError('the W4A16 override requires batch-invariant mode')
    import vllm.model_executor.kernels.linear as linear_kernels
    import vllm.model_executor.layers.quantization.modelopt as modelopt
    original_factory = linear_kernels.init_nvfp4_linear_kernel
    def factory(use_a16=False):
        if not use_a16:
            return original_factory(use_a16=False)
        cls = linear_kernels.HummingNvFp4LinearKernel; supported, reason = cls.is_supported()
        if not supported:
            raise ValueError('Humming W4A16 is not supported: ' + str(reason))
        return cls(linear_kernels.NvFp4LinearLayerConfig())
    linear_kernels.init_nvfp4_linear_kernel = factory; modelopt.init_nvfp4_linear_kernel = factory


def fixed_shape_gdn():
    """Same native GDN backend selection as circuit_worker.py --fixed-shape-gdn."""
    import vllm.v1.attention.selector as attention_selector
    original = attention_selector._cached_get_mamba_attn_backend
    def selector(mamba_type):
        backend = mamba_type.get_class()
        return backend if backend.get_name() == 'GDN_ATTN' else original(mamba_type)
    attention_selector._cached_get_mamba_attn_backend = selector


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', required=True); p.add_argument('--root', required=True)
    p.add_argument('--idle-seconds', type=int, default=7200); p.add_argument('--max-model-len', type=int, choices=[2048, 4096], default=2048)
    p.add_argument('--router-capture', action='store_true', help='Record selected expert IDs/weights for all 40 layers')
    p.add_argument('--batch-invariant-w4a16', action='store_true'); p.add_argument('--fixed-shape-gdn', action='store_true')
    p.add_argument('--request-owner', type=int, nargs=2, metavar=('UID', 'GID'))
    return p.parse_args()


def start(a):
    from vllm import LLM
    if a.batch_invariant_w4a16:
        w4a16_override()
    if a.fixed_shape_gdn:
        fixed_shape_gdn()
    return LLM(model=a.model, max_model_len=a.max_model_len, max_num_seqs=1, max_num_batched_tokens=a.max_model_len,
               gpu_memory_utilization=.40, enable_prefix_caching=False, enable_chunked_prefill=False, enforce_eager=True,
               compilation_config={'mode': 0, 'cudagraph_mode': 'NONE'}, async_scheduling=False,
               limit_mm_per_prompt={'image': 0, 'video': 0}, trust_remote_code=False, seed=0)


def main():
    a = arguments(); root = Path(a.root); root.mkdir(parents=True, exist_ok=False)
    (root / 'requests').mkdir(); (root / 'results').mkdir()
    circuit_worker.set_request_owner(root / 'requests', a.request_owner)
    os.environ['VLLM_ENABLE_V1_MULTIPROCESSING'] = '0'
    cp.write_json(root / 'identity.json', identity(a))
    llm = start(a); layers = ALL_LAYERS if a.router_capture else []
    llm.apply_model(functools.partial(circuit_worker.install, expert_layers=layers))
    hf = json.loads((Path(a.model) / 'config.json').read_text()); tc = hf.get('text_config', hf)
    ready = llm.apply_model(functools.partial(native.install, kv_heads=tc['num_key_value_heads']))[0]
    llm.apply_model(functools.partial(set_router_layers, layers=layers))
    cp.write_json(root / 'ready.json', dict(ready, router_layers=layers))
    serve(llm, llm.get_tokenizer(), root, a.idle_seconds, a.max_model_len)


if __name__ == '__main__':
    main()
