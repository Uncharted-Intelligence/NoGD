"""Native vLLM block hooks for `nogd.workers.block_worker` (prefill mode only).

Runs inside the worker process through `llm.apply_model`. Hook points follow
Native adapter convention: decoder layers take keyword arguments
`(positions, hidden_states, residual)` and return `(mlp_out, residual_mid)`;
`input_layernorm` and `post_attention_layernorm` fuse the residual add and return
`(normed, residual)`. Unqualified until the §N gate passes on the actual worker.
"""
import contextlib
import re

from ..errors import NoGDError

LAYER = re.compile(r'(?:^|\.)layers\.(\d+)$')
PREFIX = 'language_model.model.'


def layers(model):
    modules = dict(model.named_modules())
    found = sorted((int(LAYER.search(n).group(1)), m) for n, m in modules.items()
                   if 'visual' not in n and LAYER.search(n) and n.startswith(PREFIX))
    if [i for i, _ in found] != list(range(len(found))) or not found:
        raise NoGDError('E_CAPABILITY', 'native decoder layers not found under ' + PREFIX)
    return [m for _, m in found], modules[PREFIX + 'norm']


def _rows(value, n):
    if value.ndim != 2 or value.shape[0] < n:
        raise NoGDError('E_STATE', 'prefill was chunked or padded unexpectedly; token alignment not established')
    return value[:n].detach().float().cpu().clone()


def _put(state, key, value):
    if key in state['records']:
        raise NoGDError('E_STATE', 'multiple native invocations of ' + key + ' in one prefill')
    state['records'][key] = value


def _pre_layer(state, index):
    def hook(_module, args, kwargs):
        if not state['active']:
            return None
        n = state['tokens']; hidden, residual = kwargs['hidden_states'], kwargs.get('residual')
        if state['capture'](index):
            _put(state, 'block.%d.carried_hidden' % index, _rows(hidden, n))
            if residual is not None:
                _put(state, 'block.%d.carried_residual' % index, _rows(residual, n))
            if index == 0:
                _put(state, 'block.0.residual_in', _rows(hidden, n))
        if index == state.get('start') and state.get('armed'):
            state['armed'] = False
            return args, dict(kwargs, **inject(state, hidden, residual))
        return None
    return hook


def inject(state, hidden, residual):
    """Replace every prompt row: `pair` restores the captured pair; `residual` uses (state, 0)."""
    n, positions = state['tokens'], state['positions']; hidden = hidden.clone()
    if state['path'] == 'pair':
        hidden[positions] = state['input_hidden'][positions].to(hidden.device, hidden.dtype)
        if residual is None:
            return {'hidden_states': hidden}
        residual = residual.clone(); residual[positions] = state['input_residual'][positions].to(residual.device, residual.dtype)
        return {'hidden_states': hidden, 'residual': residual}
    full = hidden if residual is None else (hidden.float() + residual.float()).to(hidden.dtype)
    full[positions] = state['input_hidden'][positions].to(full.device, full.dtype)
    return {'hidden_states': full} if residual is None else {'hidden_states': full, 'residual': full.new_zeros(full.shape)}


def _slot_saver(state, key, slot, index):
    def hook(_module, _args, output):
        if state['active'] and state['capture'](index):
            value = output[slot] if isinstance(output, tuple) else output
            _put(state, key % index, _rows(value, state['tokens']))
    return hook


def _attention_inputs(state, index, heads):
    def hook(_module, args):
        if state['active'] and state['capture'](index):
            for label, value in zip(['attn_keys', 'attn_values'], args[1:3]):
                rows = _rows(value, state['tokens'])
                _put(state, 'block.%d.%s' % (index, label), rows.reshape(rows.shape[0], heads, -1).transpose(0, 1).contiguous())
    return hook


def _gdn_cache(module):
    """(conv, ssm) cache tensors. vLLM 0.29 (pinned image) stores the pair directly
    (`self_kv_cache = self.kv_cache`); older releases nest it per virtual engine."""
    cache = module.kv_cache
    if isinstance(cache[0], (list, tuple)):
        from vllm.forward_context import get_forward_context
        cache = cache[get_forward_context().virtual_engine]
    return cache[0], cache[1]


def _gdn_state(state, index):
    def hook(module, _args, _output):
        if not (state['active'] and state['capture'](index)):
            return
        from vllm.forward_context import get_forward_context
        metadata = get_forward_context().attn_metadata[module.prefix]
        slot = int(metadata.non_spec_state_indices_tensor[0]); conv_cache, ssm_cache = _gdn_cache(module)
        conv, memory = conv_cache[slot], ssm_cache[slot]
        conv = conv if conv.shape[0] > conv.shape[-1] else conv.transpose(0, 1)
        _put(state, 'block.%d.gdn_conv_state' % index, conv.detach().float().cpu().clone())
        _put(state, 'block.%d.gdn_recurrent_state' % index, memory.detach().float().cpu().clone())
    return hook


def _mixer(layer):
    return getattr(layer, 'linear_attn', None) or layer.self_attn


def _layer_hooks(state, index, layer, kv_heads):
    yield layer.register_forward_pre_hook(_pre_layer(state, index), with_kwargs=True)
    if index:
        yield layer.input_layernorm.register_forward_hook(_slot_saver(state, 'block.%d.residual_in', 1, index))
    yield _mixer(layer).register_forward_hook(_slot_saver(state, 'block.%d.mixer_out', 0, index))
    yield layer.post_attention_layernorm.register_forward_hook(_slot_saver(state, 'block.%d.residual_mid', 1, index))
    yield layer.mlp.register_forward_hook(_slot_saver(state, 'block.%d.mlp_out', 0, index))
    if hasattr(layer, 'linear_attn'):
        yield layer.linear_attn.register_forward_hook(_gdn_state(state, index))
    else:
        yield layer.self_attn.attn.register_forward_pre_hook(_attention_inputs(state, index, kv_heads))


def install(model, kv_heads):
    blocks, norm = layers(model)
    state = {'active': False, 'records': {}, 'capture': lambda _i: False, 'handles': [], 'blocks': blocks, 'norm': norm}
    for index, layer in enumerate(blocks):
        state['handles'].extend(_layer_hooks(state, index, layer, kv_heads))
    state['handles'].append(norm.register_forward_hook(_slot_saver(state, 'final.residual_out_%d', 1, -1)))
    state['handles'].append(norm.register_forward_hook(_final_norm(state)))
    _wrap_logits(model, state)
    model._nogd_blocks = state
    return {'blocks': len(blocks), 'kv_heads': kv_heads}


def _final_norm(state):
    def hook(_module, _args, output):
        if state['active']:
            _put(state, 'final.norm_out', _rows(output[0] if isinstance(output, tuple) else output, state['tokens']))
    return hook


def _wrap_logits(model, state):
    """Record the complete last-row logits of the instrumented prefill (on top of any existing wrapper)."""
    original = getattr(model, 'compute_logits', None)
    if original is None:
        return
    def wrapped(*args, **kwargs):
        result = original(*args, **kwargs)
        if state['active'] and result is not None and 'final.logits_last' not in state['records']:
            state['records']['final.logits_last'] = result[-1].detach().float().cpu().clone()
        return result
    model.compute_logits = wrapped


def passthrough(*args, hidden_states=None, residual=None, **kwargs):
    """Identity decoder layer: returns the incoming pair unchanged."""
    return hidden_states, residual


@contextlib.contextmanager
def replaced(modules):
    saved = [(m, m.__dict__.get('forward')) for m in modules]
    try:
        for m in modules:
            m.forward = passthrough
        yield
    finally:
        for m, original in saved:
            m.__dict__.pop('forward', None) if original is None else setattr(m, 'forward', original)


def finish(state, last):
    """Derive outgoing residuals: residual_out[k] = residual_in[k+1]; the last from the final norm."""
    records = state['records']; end = state.get('end', last)
    final = records.pop('final.residual_out_-1', None)
    for k in range(last + 1):
        nxt = 'block.%d.residual_in' % (k + 1)
        source = records.get(nxt) if k < end else final
        if source is not None and state['capture'](k):
            records['block.%d.residual_out' % k] = source
    return records


def require_chat(case):
    """The native worker applies the chat template itself, so raw-text cases cannot run there."""
    if case.get('prompt_format', 'chat') != 'chat':
        raise NoGDError('E_STATE', 'raw prompts run only in transformers capture/replay, not the native worker',
                            field='prompt_format', fix='capture this panel with nogd blocks capture')


def worker_request(request, panel_path):
    """Translate a block_run request into a worker queue request; never submits it."""
    import json
    from pathlib import Path
    from . import replay
    rows = {r['id']: r for r in map(json.loads, Path(panel_path).read_text().splitlines()) if r}
    request = replay.validate_request(request, 1 << 16); entry = request['input']['entry']
    if entry not in rows:
        raise NoGDError('E_STATE', 'prompt entry not in the panel', field='input.entry')
    require_chat(rows[entry])
    return {'id': request['id'], 'action': 'block_run', 'prompt': rows[entry]['prompt'],
            'assistant_prefix': rows[entry].get('assistant_prefix', ''), 'block_run': request,
            'target_ids': rows[entry].get('target_token_ids') or [0], 'submitted': False,
            'note': 'Submit with the native controller only after the native gate (§N) passes.'}
