"""Expected array contract of the current circuit_worker hooks, without inference."""


def expected_shapes(module_slots, tokens, attention_input_widths=None):
    """Include tuple outputs and the worker's automatic attention-input capture.

    Module output widths come from the inspected architecture. The circuit worker
    records post-normalization/RoPE q/k/v whenever a self_attn.attn module is
    requested, in addition to its output. This describes that worker contract;
    it does not infer arbitrary models' layouts from their module names.
    """
    if type(tokens) is not int or tokens <= 0:raise ValueError('positive token count required')
    result={}
    for module,widths in module_slots.items():
        if not isinstance(widths,list) or not widths:raise ValueError('explicit output widths required')
        for slot,width in enumerate(widths):
            if type(width) is not int or width <= 0:raise ValueError('positive output width required')
            result[module+('::slot'+str(slot) if slot else '')]=[tokens,width]
        if module.endswith('.self_attn.attn'):
            if not isinstance(attention_input_widths,dict) or set(attention_input_widths)!={'q','k','v'}:raise ValueError('attention q/k/v widths required')
            for name,width in attention_input_widths.items():
                if type(width) is not int or width <= 0:raise ValueError('positive attention width required')
                result[module+'::'+name]=[tokens,width]
    return result


BLOCK_CONTRACT = 'nogd.block-state.v1'
RESIDUAL_ARRAYS = ['residual_in', 'mixer_out', 'residual_mid', 'mlp_out', 'residual_out']
PAIR_ARRAYS = ['carried_hidden', 'carried_residual']
ROUTER_ARRAYS = ['router_ids', 'router_weights']
ATTENTION_ARRAYS = ['attn_keys', 'attn_values']
GDN_ARRAYS = ['gdn_conv_state', 'gdn_recurrent_state']
FINAL_ARRAYS = ['final.norm_out', 'final.logits_last']


def gpt_neox(tc):
    """GPT-NeoX configs define attention by num_attention_heads and hidden_size (no kv/head_dim fields)."""
    heads = tc['num_attention_heads']
    if tc['hidden_size'] % heads:
        raise ValueError('hidden_size must divide into num_attention_heads')
    return {'model_type': 'gpt_neox', 'layers': tc['num_hidden_layers'], 'hidden': tc['hidden_size'],
            'layer_types': ['full_attention'] * tc['num_hidden_layers'], 'vocab': tc['vocab_size'], 'routed_top_k': None,
            'kv_heads': heads, 'head_dim': tc['hidden_size'] // heads, 'gdn': {}, 'norm': 'layernorm',
            'parallel_residual': bool(tc['use_parallel_residual']),
            'tied_head': bool(tc.get('tie_word_embeddings', False))}


def architecture(config):
    """Explicit layout numbers from a Qwen3.5-style or GPT-NeoX config.json; no inference."""
    tc = config.get('text_config', config)
    if tc.get('model_type') == 'gpt_neox':
        return gpt_neox(tc)
    layers = tc['num_hidden_layers']; types = tc.get('layer_types') or ['full_attention'] * layers
    if len(types) != layers or set(types) - {'full_attention', 'linear_attention'}:
        raise ValueError('layer_types must name full_attention/linear_attention for every layer')
    gdn = {'conv_dim': 2 * tc.get('linear_num_key_heads', 0) * tc.get('linear_key_head_dim', 0)
           + tc.get('linear_num_value_heads', 0) * tc.get('linear_value_head_dim', 0),
           'conv_width': tc.get('linear_conv_kernel_dim'), 'heads': tc.get('linear_num_value_heads'),
           'k_dim': tc.get('linear_key_head_dim'), 'v_dim': tc.get('linear_value_head_dim')}
    return {'model_type': tc.get('model_type'), 'layers': layers, 'hidden': tc['hidden_size'], 'layer_types': types,
            'vocab': tc['vocab_size'], 'routed_top_k': tc.get('num_experts_per_tok') if tc.get('num_experts') else None,
            'kv_heads': tc.get('num_key_value_heads'), 'head_dim': tc.get('head_dim'), 'gdn': gdn,
            'tied_head': bool(config.get('tie_word_embeddings', tc.get('tie_word_embeddings', False)))}


RUNTIMES = {'transformers': {'pair': False, 'conv_offset': 0}, 'vllm': {'pair': True, 'conv_offset': -1}}


def _block_shapes(arch, block, tokens, runtime, rows):
    h = arch['hidden']; shapes = {name: [rows, h] for name in RESIDUAL_ARRAYS}
    if RUNTIMES[runtime]['pair']:
        # Block 0 receives (embedding, None): there is no carried residual yet.
        shapes.update({name: [rows, h] for name in PAIR_ARRAYS[:1 if block == 0 else 2]})
    if arch['routed_top_k']:
        shapes.update({name: [rows, arch['routed_top_k']] for name in ROUTER_ARRAYS})
    if arch['layer_types'][block] == 'full_attention':
        shapes.update({name: [arch['kv_heads'], tokens, arch['head_dim']] for name in ATTENTION_ARRAYS})
    else:
        g = arch['gdn']
        width = g['conv_width'] + RUNTIMES[runtime]['conv_offset']  # vLLM keeps width-1 past inputs
        shapes.update(gdn_conv_state=[g['conv_dim'], width], gdn_recurrent_state=[g['heads'], g['k_dim'], g['v_dim']])
    return {'block.%d.%s' % (block, name): shape for name, shape in shapes.items()}


def block_arrays(arch, tokens, blocks=None, arrays=None, runtime='transformers', positions=None):
    """Return (required, excluded): arrays an entry must hold and those a filter excluded.

    Per-position arrays keep only filtered rows, in order; caches are not filtered."""
    if type(tokens) is not int or tokens <= 0: raise ValueError('positive token count required')
    if runtime not in RUNTIMES: raise ValueError('unknown runtime layout: ' + str(runtime))
    blocks = list(range(arch['layers'])) if blocks is None else blocks
    if any(type(b) is not int or not 0 <= b < arch['layers'] for b in blocks) or len(set(blocks)) != len(blocks):
        raise ValueError('block indices must be unique and inside the model')
    rows = tokens if positions is None else len(positions)
    if positions is not None and (not positions or any(type(p) is not int or not 0 <= p < tokens for p in positions)):
        raise ValueError('positions must be valid token indices')
    full = {'tokens': [tokens], 'final.norm_out': [rows, arch['hidden']], 'final.logits_last': [arch['vocab']]}
    for block in range(arch['layers']):
        full.update(_block_shapes(arch, block, tokens, runtime, rows))
    keep = lambda name: name == 'tokens' or ((name.startswith('final.') or int(name.split('.')[1]) in blocks)
                                             and (arrays is None or name.split('.', 2)[-1] in arrays or name in arrays))
    required = {k: v for k, v in full.items() if keep(k)}
    return required, sorted(set(full) - set(required))
