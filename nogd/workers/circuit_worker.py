#!/usr/bin/env python3
"""Resident vLLM worker for capture, generation and reversible interventions."""
import argparse
import functools
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
import traceback

os.environ.setdefault('VLLM_NO_USAGE_STATS', '1')
os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY', '1')
os.environ.setdefault('DO_NOT_TRACK', '1')

from nogd import checkpoint as cp
from . import decode_steps
from . import fixed_weights


def install(model, expert_layers=()):
    import torch
    import types
    state = {'active': False, 'records': {}, 'calls': {}, 'handles': [], 'logits': [], 'applied': []}
    modules = {}
    pattern = re.compile(r'(?:^|\.)layers\.\d+(?:\.(?:mlp|self_attn|linear_attn|input_layernorm|post_attention_layernorm)(?:\.(?:gate|shared_expert|shared_expert_gate|experts|qkv_proj|o_proj|attn|in_proj_qkvz|in_proj_ba|out_proj))?)?$')
    for name, module in model.named_modules():
        if ('visual' not in name and pattern.search(name)) or name.endswith('embed_tokens') or name.endswith('model.norm'):
            modules[name] = module
    if sum(bool(re.search(r'\.layers\.\d+$', k)) for k in modules) != 40:
        raise ValueError('requires the inspected 40-layer text model')
    state['handles'].append(model.register_forward_pre_hook(
        lambda _module, _args: decode_steps.begin_forward(state)))

    def callback(name):
        def hook(_module, _args, output):
            if not state['active']:
                return output
            values = list(output) if isinstance(output, tuple) else [output]
            n = state['tokens']
            for slot, value in enumerate(values):
                if not isinstance(value, torch.Tensor) or value.ndim != 2:
                    continue
                if value.shape[0] < n:
                    raise ValueError('prefill was chunked; token alignment is not established')
                key = decode_steps.key(state, name if slot == 0 else name + '::slot' + str(slot))
                ops = [o for o in state['ops'] if o['module'] == name and o.get('slot', 0) == slot]
                if ops:
                    value = value.clone()
                    for op in ops:
                        positions = op.get('positions', [n - 1])
                        if len(set(positions)) != len(positions) or any(type(p) is not int or not 0 <= p < n for p in positions):
                            raise ValueError('invalid token positions')
                        channels = op.get('channels', list(range(value.shape[-1])))
                        if len(set(channels)) != len(channels) or any(type(c) is not int or not 0 <= c < value.shape[-1] for c in channels):
                            raise ValueError('invalid channels')
                        pi = torch.tensor(positions, device=value.device)[:, None]
                        ci = torch.tensor(channels, device=value.device)[None, :]
                        if op['kind'] == 'scale':
                            value[pi, ci] *= float(op['factor'])
                        elif op['kind'] == 'patch':
                            donor = state['donors'][op['donor']][key].to(value.device, value.dtype)
                            source_positions = op.get('source_positions', positions)
                            if len(source_positions) != len(positions) or any(not 0 <= p < len(donor) for p in source_positions):
                                raise ValueError('invalid donor positions')
                            di = torch.tensor(source_positions, device=value.device)[:, None]
                            value[pi, ci] = donor[di, ci]
                        else:
                            raise ValueError('unsupported activation operation')
                        applied = {'module': name, 'slot': slot, 'positions': positions, 'channels': len(channels), 'kind': op['kind']}
                        if state.get('decode') is not None:
                            applied.update(step=state['decode']['current'],factor=float(op['factor']))
                        state['applied'].append(applied)
                    values[slot] = value
                if state['capture'] == 'all' or name in state['capture']:
                    state['calls'][key] = state['calls'].get(key, 0) + 1
                    if state['calls'][key] != 1:
                        raise ValueError('multiple module invocations; expected one prefill')
                    state['records'][key] = value[:n].detach().float().cpu().clone()
            return tuple(values) if isinstance(output, tuple) else values[0]
        return hook

    for name, module in modules.items():
        state['handles'].append(module.register_forward_hook(callback(name)))
        if name.endswith('.self_attn.attn'):
            def attention_inputs(_module, args, _name=name):
                if not state['active'] or not (state['capture'] == 'all' or _name in state['capture']):
                    return
                for label, value in zip(['q', 'k', 'v'], args[:3]):
                    if not isinstance(value, torch.Tensor) or value.ndim != 2 or len(value) < state['tokens']:
                        raise ValueError('unexpected post-norm attention input layout')
                    key = decode_steps.key(state, _name + '::' + label)
                    state['calls'][key] = state['calls'].get(key, 0) + 1
                    if state['calls'][key] != 1:
                        raise ValueError('multiple attention input invocations')
                    state['records'][key] = value[:state['tokens']].detach().float().cpu().clone()
            state['handles'].append(module.register_forward_pre_hook(attention_inputs))
    originals = {}
    for name in ['compute_logits', 'compute_logits_local']:
        if not hasattr(model, name):
            continue
        original = getattr(model, name); originals[name] = original
        def wrapped(_self, *args, _original=original, _name=name, **kwargs):
            result = _original(*args, **kwargs)
            if state.get('decode') is not None and result is not None:
                decode_steps.finish_logits(state, result, _name)
            elif state['active'] and result is not None:
                state['logits'].append({'method': _name, 'shape': list(result.shape),
                                       'values': result[-1, state['targets']].detach().float().cpu().tolist()})
                if state.get('prefill_only'):
                    if len(state['logits']) != 1:
                        raise ValueError('continuation requires exactly one prefill logit capture')
                    # All prefill module operations have finished. Subsequent
                    # decoding uses the native caches and receives no new patches.
                    state.update(active=False, prefill_completed=True)
            return result
        setattr(model, name, types.MethodType(wrapped, model))
    state['originals'] = originals
    state['modules'] = list(modules)
    model._nogd_circuit = state
    if expert_layers:
        from . import expert_trace
        expert_trace.install(model, state, expert_layers)
    return {k: type(v).__name__ for k, v in modules.items()}


def configure(model, *, request, tokens, results):
    import numpy as np
    import torch
    state = model._nogd_circuit
    if any(op['module'] not in state['modules'] for op in request.get('ops', [])):
        raise ValueError('unknown intervention module')
    capture = request.get('capture', [])
    if capture != 'all' and (not isinstance(capture, list) or any(k not in state['modules'] for k in capture)):
        raise ValueError('unknown capture module')
    decode = decode_steps.schedule(request, state['modules'], tokens)
    donors = {}
    needed = {}
    from . import expert_trace
    expert_trace.configure(state, request, needed)
    for op in request.get('ops', []):
        if op['kind'] == 'patch':
            donor_id = op['donor']
            if not re.fullmatch(r'[A-Za-z0-9_-]+', donor_id):
                raise ValueError('invalid donor ID')
            slot = op.get('slot', 0)
            key = op['module'] if slot == 0 else op['module'] + '::slot' + str(slot)
            needed.setdefault(donor_id, set()).add(key)
        if op['kind'] == 'scale' and not -10 <= float(op['factor']) <= 10:
            raise ValueError('invalid bounded scale')
    for donor_id, keys in needed.items():
        if not isinstance(donor_id, str) or not re.fullmatch(r'[A-Za-z0-9_-]+', donor_id):
            raise ValueError('invalid donor ID')
        folder = Path(results) / donor_id
        metadata = json.loads((folder / 'result.json').read_text())
        if metadata['status'] != 'complete' or cp.sha(folder / 'activations.npz') != metadata['activations_sha256']:
            raise ValueError('invalid donor evidence')
        with np.load(folder / 'activations.npz', allow_pickle=False) as z:
            donors[donor_id] = {k: torch.from_numpy(z[k].copy()) for k in keys}
    state.update(active=True, records={}, calls={}, logits=[], applied=[], tokens=tokens,
                 targets=request['target_ids'], capture=request.get('capture', []),
                 ops=request.get('ops', []), donors=donors,
                 prefill_only=request.get('action') == 'continue', prefill_completed=False, decode=decode)
    if decode is not None:
        state['active'] = False  # Armed only by the next native model forward.
    return {'ready': True}


def collect(model, *, output):
    import numpy as np
    state = model._nogd_circuit
    state['active'] = False
    from . import expert_trace
    expert_trace.validate_collection(state)
    records = state['records']
    np.savez_compressed(Path(output) / 'activations.npz', **{k: v.numpy() for k, v in records.items()})
    result = {'logits': state['logits'], 'applied': state['applied'],
              'activation_shapes': {k: list(v.shape) for k, v in records.items()}, 'calls': state['calls']}
    if state.get('decode') is not None:
        result.update(decode_steps.collected(state))
    if state.get('prefill_only'):
        if not state.get('prefill_completed') or len(state['logits']) != 1:
            raise ValueError('continuation did not complete exactly one instrumented prefill')
        result['prefill_completed'] = True
    state.update(records={}, donors={}, ops=[], decode=None)
    return result


def deactivate(model):
    model._nogd_circuit.update(active=False, records={}, donors={}, ops=[], decode=None)


def generation_limit(request, prompt_tokens, context_limit, *, prefill_interventions=False):
    """Generation is uninstrumented; continue/decode explicitly permit patches."""
    if request.get('action') != 'decode' and any(k in request for k in ['decode_steps','decode_ops']):
        raise ValueError('decode fields require explicit decode action')
    if not prefill_interventions and any(request.get(k) for k in ['capture', 'ops', 'expert_capture', 'expert_ops']):
        raise ValueError('generation requests cannot capture or intervene')
    limit = request.get('max_tokens')
    if type(limit) is not int or not 1 <= limit <= min(3000, context_limit - prompt_tokens):
        raise ValueError('invalid generation token budget')
    return limit


def validate_weight_action(request, enabled):
    action = request.get('action')
    if action == 'weight_generate':
        if not enabled or not isinstance(request.get('weight_patch'), str):
            raise ValueError('weight generation requires an installed named patch')
    elif 'weight_patch' in request:
        raise ValueError('weight_patch requires explicit weight_generate action')


def fixed_generation(llm, name, generate, audit_path):
    """Restore even on generation/application failure; preserve transaction audit."""
    evidence = {'patch': name}
    try:
        evidence['application'] = llm.apply_model(functools.partial(fixed_weights.begin, name=name))
        return generate()
    finally:
        try:
            evidence['restoration'] = llm.apply_model(fixed_weights.restore)
        except BaseException:
            evidence['restoration_error'] = traceback.format_exc()
            raise
        finally:
            cp.write_json(audit_path, evidence)


def set_request_owner(directory, owner):
    """Allow a host-side controller to write this worker's queue, and only it."""
    if owner is None:
        return
    if len(owner) != 2 or any(type(x) is not int or x < 0 for x in owner):
        raise ValueError('request owner requires nonnegative UID and GID')
    directory = Path(directory)
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError('request queue must be a real directory')
    os.chown(directory, *owner)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', required=True); p.add_argument('--root', required=True)
    p.add_argument('--idle-seconds', type=int, default=7200)
    p.add_argument('--max-model-len', type=int, choices=[2048, 4096], default=2048)
    p.add_argument('--request-owner', type=int, nargs=2, metavar=('UID','GID'),
                   help='Set only the new request directory owner for a host-side controller')
    p.add_argument('--expert-layers', type=int, nargs='*', default=[],
                   help='Capture and intervene on individual native Humming expert contributions')
    p.add_argument('--fixed-patches', help='Frozen FP8 projection catalog; enables explicit whole-request edits')
    p.add_argument('--batch-invariant-w4a16', action='store_true',
                   help='Diagnostic Humming W4A16 override for the vLLM batch-invariant factory incompatibility')
    p.add_argument('--fixed-shape-gdn', action='store_true',
                   help='Permit native GDN in this single-prompt diagnostic; does not promise batch invariance')
    a = p.parse_args()
    root = Path(a.root); root.mkdir(parents=True, exist_ok=False)
    requests = root / 'requests'; requests.mkdir()
    set_request_owner(requests, a.request_owner)
    results = root / 'results'; results.mkdir()
    os.environ['VLLM_ENABLE_V1_MULTIPROCESSING'] = '0'
    import numpy as np
    import torch
    import vllm
    from vllm import LLM, SamplingParams
    if a.batch_invariant_w4a16:
        if os.environ.get('VLLM_BATCH_INVARIANT') != '1':
            raise ValueError('the W4A16 override requires batch-invariant mode')
        import vllm.model_executor.kernels.linear as linear_kernels
        import vllm.model_executor.layers.quantization.modelopt as modelopt
        original_factory = linear_kernels.init_nvfp4_linear_kernel
        def w4a16_factory(use_a16=False):
            if not use_a16:
                return original_factory(use_a16=False)
            cls = linear_kernels.HummingNvFp4LinearKernel
            supported, reason = cls.is_supported()
            if not supported:
                raise ValueError('Humming W4A16 is not supported: ' + str(reason))
            return cls(linear_kernels.NvFp4LinearLayerConfig())
        linear_kernels.init_nvfp4_linear_kernel = w4a16_factory
        modelopt.init_nvfp4_linear_kernel = w4a16_factory
    if a.fixed_shape_gdn:
        import vllm.v1.attention.selector as attention_selector
        original_selector = attention_selector._cached_get_mamba_attn_backend
        def fixed_shape_gdn_selector(mamba_type):
            backend = mamba_type.get_class()
            if backend.get_name() == 'GDN_ATTN':
                return backend
            return original_selector(mamba_type)
        attention_selector._cached_get_mamba_attn_backend = fixed_shape_gdn_selector
    cp.write_json(root / 'identity.json', {'model': cp.fingerprint(a.model), 'runner_sha256': cp.sha(__file__),
                  'torch': torch.__version__, 'vllm': vllm.__version__, 'training': False,
                  'expert_layers': a.expert_layers,
                  'request_owner': a.request_owner,
                  'expert_trace_sha256': cp.sha(Path(__file__).with_name('expert_trace.py')),
                  'decode_steps_sha256': cp.sha(Path(__file__).with_name('decode_steps.py')),
                  'fixed_weights_sha256': cp.sha(Path(__file__).with_name('fixed_weights.py')),
                  'fixed_catalog_sha256': cp.sha(a.fixed_patches) if a.fixed_patches else None,
                  'scope': 'One-token probes, uninstrumented generation, explicit prefill continuation, or selected native decode steps',
                  'settings': {'max_model_len': a.max_model_len, 'max_num_seqs': 1, 'max_num_batched_tokens': a.max_model_len,
                               'chunked_prefill': False, 'prefix_caching': False, 'eager': True, 'async': False,
                               'batch_invariant': os.environ.get('VLLM_BATCH_INVARIANT', '0'),
                               'batch_invariant_w4a16_override': a.batch_invariant_w4a16,
                               'native_gdn_fixed_shape_override': a.fixed_shape_gdn,
                               'batch_invariance_guaranteed': False}})
    llm = LLM(model=a.model, max_model_len=a.max_model_len, max_num_seqs=1, max_num_batched_tokens=a.max_model_len,
              gpu_memory_utilization=.40, enable_prefix_caching=False, enable_chunked_prefill=False,
              enforce_eager=True, compilation_config={'mode': 0, 'cudagraph_mode': 'NONE'},
              async_scheduling=False, limit_mm_per_prompt={'image': 0, 'video': 0},
              trust_remote_code=False, seed=0)
    modules = llm.apply_model(functools.partial(install, expert_layers=a.expert_layers))
    if a.fixed_patches:
        identity = json.loads((root / 'identity.json').read_text())
        runtime = llm.apply_model(functools.partial(fixed_weights.install,
            catalog=a.fixed_patches, source_sha256=identity['model']['sha256']))
        cp.write_json(root / 'fixed-runtime.json', runtime)
        cp.write_json(root / 'fixed-kernel-probe.json', llm.apply_model(fixed_weights.kernel_probe))
    if a.expert_layers:
        cp.write_json(root / 'expert-runtime.json', llm.apply_model(lambda m: m._nogd_circuit['expert_runtime']))
    tok = llm.get_tokenizer()
    cp.write_json(root / 'ready.json', {'modules': modules, 'token_ids': {s: tok.encode(s, add_special_tokens=False) for s in ['A', 'B', 'True', 'False', ' A', ' B']}})
    print('READY', flush=True)
    seen = set(); last_work = time.monotonic()
    while time.monotonic() - last_work < a.idle_seconds:
        pending = sorted(p for p in requests.glob('*.json') if p.name not in seen)
        if not pending:
            time.sleep(.2); continue
        for path in pending:
            seen.add(path.name); last_work = time.monotonic()
            request = json.loads(path.read_text()); rid = request['id']
            if not re.fullmatch(r'[A-Za-z0-9_-]+', rid):
                raise ValueError('invalid request ID')
            if request.get('action') == 'shutdown':
                cp.write_json(root / 'stopped.json', {'reason': 'requested', 'completed_requests': len(seen) - 1})
                return
            out = results / rid; out.mkdir()
            try:
                validate_weight_action(request, bool(a.fixed_patches))
                if a.fixed_patches:
                    llm.apply_model(fixed_weights.clean)
                rendered = tok.apply_chat_template([{'role': 'user', 'content': request['prompt']}],
                    tokenize=False, add_generation_prompt=True, enable_thinking=False) + request.get('assistant_prefix', '')
                ids = tok.encode(rendered, add_special_tokens=False)
                if not 1 <= len(ids) < a.max_model_len:
                    raise ValueError('invalid input length')
                if request.get('action') in ['generate', 'weight_generate']:
                    limit = generation_limit(request, len(ids), a.max_model_len)
                    llm.apply_model(deactivate)
                    start = time.perf_counter()
                    def generate():
                        return llm.generate([{'prompt_token_ids': ids}], SamplingParams(temperature=0, max_tokens=limit, seed=0), use_tqdm=False)[0]
                    edited = request.get('action') == 'weight_generate'
                    answer = fixed_generation(llm, request['weight_patch'], generate, out / 'weight-transaction.json') if edited else generate()
                    cp.write_json(out / 'result.json', {
                        'status': 'complete', 'mode': 'fixed_weight_generation' if edited else 'uninstrumented_generation', 'request': request,
                        'weight_transaction_sha256': cp.sha(out / 'weight-transaction.json') if edited else None,
                        'request_sha256': cp.object_sha(request), 'input_token_ids': ids,
                        'input_token_ids_sha256': cp.object_sha(ids), 'seconds': time.perf_counter()-start,
                        'timing_scope': 'request including patch and byte verification' if edited else 'native generation',
                        'generated_ids': answer.outputs[0].token_ids, 'generated_text': answer.outputs[0].text,
                        'finish_reason': answer.outputs[0].finish_reason})
                    print('GENERATED', rid, len(answer.outputs[0].token_ids), answer.outputs[0].finish_reason, flush=True)
                    continue
                if not request.get('target_ids'):
                    raise ValueError('invalid input/targets')
                if request.get('action') not in [None, 'continue', 'decode']:
                    raise ValueError('unknown instrumented request action')
                limit = generation_limit(request, len(ids), a.max_model_len, prefill_interventions=True) if request.get('action') in ['continue','decode'] else 1
                llm.apply_model(functools.partial(configure, request=request, tokens=len(ids), results=str(results)))
                start = time.perf_counter()
                answer = llm.generate([{'prompt_token_ids': ids}], SamplingParams(temperature=0, max_tokens=limit, seed=0), use_tqdm=False)[0]
                collected = llm.apply_model(functools.partial(collect, output=str(out)))
                if len(collected) != 1 or (not collected[0]['logits'] and request.get('action')!='decode'):
                    raise ValueError('expected one worker with captured actual logits')
                if request.get('action')=='decode':
                    decode_steps.validate_generation(collected[0],len(answer.outputs[0].token_ids))
                elif len(collected[0]['applied']) != len(request.get('ops', [])) + len(request.get('expert_ops', [])):
                    raise ValueError('not every requested intervention was applied exactly once')
                result = {'status': 'complete', 'request': request, 'request_sha256': cp.object_sha(request),
                          'input_token_ids': ids, 'input_token_ids_sha256': cp.object_sha(ids),
                          'token_strings': [tok.decode([i]) for i in ids], 'seconds': time.perf_counter() - start,
                          'generated_ids': answer.outputs[0].token_ids, 'generated_text': answer.outputs[0].text,
                          'activations_sha256': cp.sha(out / 'activations.npz'), **collected[0]}
                if request.get('action') == 'continue':
                    if not collected[0].get('prefill_completed'):
                        raise ValueError('continuation prefill was not verified')
                    result.update(mode='prefill_intervention_continuation', finish_reason=answer.outputs[0].finish_reason)
                elif request.get('action') == 'decode':
                    result.update(mode='native_decode_intervention',finish_reason=answer.outputs[0].finish_reason)
                cp.write_json(out / 'result.json', result)
                print('DONE', rid, result['seconds'], result['generated_text'], flush=True)
            except Exception:
                llm.apply_model(deactivate)
                cp.write_json(out / 'result.json', {'status': 'failed', 'request': request, 'error': traceback.format_exc()})
                print('FAILED', rid, traceback.format_exc(), flush=True)
                if a.fixed_patches:
                    try:
                        llm.apply_model(fixed_weights.clean)
                    except Exception:
                        cp.write_json(root / 'quarantined.json', {'request': rid, 'error': traceback.format_exc()})
                        raise
    cp.write_json(root / 'stopped.json', {'reason': 'idle timeout', 'completed_requests': len(seen)})


if __name__ == '__main__':
    main()
