"""Generic Transformers block adapter: capture, inject, early exit, skip, patch.

Layouts: Qwen3.5-style decoders (sequential residual) and GPT-NeoX (Pythia; `attention` mixer,
`final_layer_norm`, parallel residual). In a parallel-residual block the MLP reads the block input,
not input + mixer, so no runtime state lies between them: `residual_mid` is recorded as
residual_in + mixer_out, which keeps residual_out = residual_mid + mlp_out up to float rounding.

Torch is imported lazily by callers. Hooks are context managers that restore every
handle and replaced method in `finally`. Inference only; no gradients or fitting.
Hook points are selected by the decoder adapter below.
"""
import contextlib
from pathlib import Path

from .. import capture_layout
from ..checkpoint import object_sha, sha
from ..errors import NoGDError

ROOTS = ['model.language_model', 'model', 'transformer', 'gpt_neox']
# Runtime identity covers every module whose code changes captured or replayed arrays.
EXECUTION_SOURCES = ['hf.py', 'capture.py', 'run.py', 'replay.py', 'state.py', 'decode.py']
SOURCE_SHA256 = object_sha({name: sha(Path(__file__).with_name(name)) for name in EXECUTION_SOURCES})


def _attribute(obj, dotted):
    for part in dotted.split('.'):
        obj = getattr(obj, part, None)
        if obj is None:
            return None
    return obj


def final_norm(root):
    """The decoder's final norm: `norm` (Qwen, Llama) or `final_layer_norm` (GPT-NeoX)."""
    norm = getattr(root, 'norm', None)
    return norm if norm is not None else getattr(root, 'final_layer_norm', None)


def locate(model):
    for path in ROOTS:
        root = _attribute(model, path)
        if root is not None and hasattr(root, 'layers') and final_norm(root) is not None:
            return root
    raise NoGDError('E_CAPABILITY', 'no decoder layer list with a final norm was found',
                        fix='this adapter supports Qwen3.5-style and GPT-NeoX decoders; add an adapter (see the block adapter documentation)')


class Blocks:
    """Named access to one loaded decoder's blocks and readout."""

    def __init__(self, model, tokenizer, config, info):
        self.model, self.tokenizer, self.info = model, tokenizer, info
        self.root = locate(model); self.layers = list(self.root.layers); self.norm = final_norm(self.root)
        self.arch = capture_layout.architecture(config); self.parallel = bool(self.arch.get('parallel_residual'))
        self.head = model.get_output_embeddings()
        if len(self.layers) != self.arch['layers']:
            raise NoGDError('E_CAPABILITY', 'runtime layer count differs from config')

    def mixer(self, block):
        layer = self.layers[block]
        for name in ('linear_attn', 'self_attn', 'attention'):
            if getattr(layer, name, None) is not None:
                return getattr(layer, name)
        raise NoGDError('E_CAPABILITY', 'block %d has no attention mixer this adapter knows' % block)

    def router(self, block):
        mlp = self.layers[block].mlp
        return getattr(mlp, 'gate', None) if hasattr(mlp, 'experts') else None

    def identity(self):
        stable = {k: v for k, v in self.info.items() if k != 'load_seconds'}
        return dict(stable, adapter='transformers', layout='transformers', adapter_sha256=SOURCE_SHA256)


def first(output):
    return output[0] if isinstance(output, tuple) else output


def _rows(value):
    """Drop the single batch row of hidden states and caches; keep [T, K] router outputs."""
    value = value.detach().float().cpu()
    if value.ndim >= 3 and value.shape[0] != 1:
        raise NoGDError('E_CAPABILITY', 'block capture supports batch size 1 only')
    return value[0] if value.ndim >= 3 else value


def _store(record, key, value):
    if key in record:
        raise NoGDError('E_STATE', 'multiple invocations of ' + key + ' during one prefill',
                            fix='block capture runs one prefill; use the decode mode for later steps')
    record[key] = _rows(value)


def _output_saver(record, key, slot=None):
    def hook(_module, _args, output):
        _store(record, key, first(output) if slot is None else output[slot])
    return hook


def _input_saver(record, key):
    def hook(_module, args, kwargs):
        _store(record, key, args[0] if args else kwargs['hidden_states'])
    return hook


def _block_hooks(blocks, block, record):
    p = 'block.%d.' % block; layer = blocks.layers[block]
    yield layer.register_forward_pre_hook(_input_saver(record, p + 'residual_in'), with_kwargs=True)
    yield blocks.mixer(block).register_forward_hook(_output_saver(record, p + 'mixer_out'))
    if not blocks.parallel:
        yield layer.post_attention_layernorm.register_forward_pre_hook(_input_saver(record, p + 'residual_mid'), with_kwargs=True)
    yield layer.mlp.register_forward_hook(_output_saver(record, p + 'mlp_out'))
    yield layer.register_forward_hook(_output_saver(record, p + 'residual_out'))
    router = blocks.router(block)
    if router is not None:
        yield router.register_forward_hook(_output_saver(record, p + 'router_weights', 1))
        yield router.register_forward_hook(_output_saver(record, p + 'router_ids', 2))


@contextlib.contextmanager
def capture(blocks, record, selected=None):
    """Record every block array for the selected blocks plus the final norm."""
    handles = []
    try:
        for block in (range(len(blocks.layers)) if selected is None else selected):
            handles.extend(_block_hooks(blocks, block, record))
        handles.append(blocks.norm.register_forward_hook(_output_saver(record, 'final.norm_out')))
        yield record
        derive_mid(blocks, record)
    finally:
        for handle in handles:
            handle.remove()


def derive_mid(blocks, record):
    """Parallel-residual blocks: record residual_mid = residual_in + mixer_out (see module docstring)."""
    if not blocks.parallel:
        return
    for block in range(len(blocks.layers)):
        p = 'block.%d.' % block
        if p + 'residual_in' in record and p + 'mixer_out' in record and p + 'residual_mid' not in record:
            record[p + 'residual_mid'] = record[p + 'residual_in'] + record[p + 'mixer_out']


def cache_arrays(blocks, cache, selected=None):
    """Prefix K/V for attention blocks and conv/recurrent state for gated delta blocks."""
    out = {}
    for block in (range(len(blocks.layers)) if selected is None else selected):
        layer, p = cache.layers[block], 'block.%d.' % block
        if blocks.arch['layer_types'][block] == 'full_attention':
            out[p + 'attn_keys'], out[p + 'attn_values'] = _rows(layer.keys), _rows(layer.values)
        else:
            out[p + 'gdn_conv_state'] = _rows(layer.conv_states[0])
            out[p + 'gdn_recurrent_state'] = _rows(layer.recurrent_states[0])
    return out


@contextlib.contextmanager
def replaced_forward(modules, function):
    """Temporarily replace instance forward methods; always restored."""
    saved = [(m, m.__dict__.get('forward')) for m in modules]
    try:
        for module in modules:
            module.forward = function
        yield
    finally:
        for module, original in saved:
            if original is None:
                module.__dict__.pop('forward', None)
            else:
                module.forward = original


def passthrough(hidden_states, *args, **kwargs):
    """An identity block: writes nothing, so the residual passes unchanged."""
    return hidden_states


def _injector(state, positions, armed):
    def hook(_module, args, kwargs):
        if not armed['prefill']:
            return None
        armed['prefill'] = False
        value = (args[0] if args else kwargs['hidden_states']).clone()
        if value.shape[-2] != state.shape[0]:
            raise NoGDError('E_STATE', 'injected state token count differs from the prompt')
        value[0, positions] = state[positions].to(value.device, value.dtype)
        return ((value,) + tuple(args[1:]), kwargs) if args else (args, dict(kwargs, hidden_states=value))
    return hook


@contextlib.contextmanager
def inject(blocks, block, state, positions):
    """Replace the complete incoming residual of `block` at `positions`, prefill only."""
    armed = {'prefill': True}
    handle = blocks.layers[block].register_forward_pre_hook(_injector(state, positions, armed), with_kwargs=True)
    try:
        yield armed
    finally:
        handle.remove()


def _written(output, value, positions):
    """The component output with captured rows imposed at `positions` only (as the native runtime does)."""
    current = first(output)
    if value.shape != current.shape[-2:]:
        raise NoGDError('E_STATE', 'captured write is [%s] but this prefill produces [%s]'
                            % (','.join(map(str, value.shape)), ','.join(map(str, current.shape[-2:]))),
                            field='writes', fix='write from an entry with the same token count as the prompt')
    new = current.clone(); new[..., positions, :] = value[positions].to(current.device, current.dtype)
    return (new,) + tuple(output[1:]) if isinstance(output, tuple) else new


def _writer(value, positions, armed):
    def hook(_module, _args, output):
        if not armed['prefill']:
            return None
        armed['prefill'] = False
        return _written(output, value, positions)
    return hook


@contextlib.contextmanager
def set_writes(blocks, writes, positions):
    """Replace component output rows ({(block, 'mixer'|'mlp'): [T,H] tensor}) at `positions` during prefill."""
    handles = []
    try:
        for (block, part), value in writes.items():
            module = blocks.mixer(block) if part == 'mixer' else blocks.layers[block].mlp
            handles.append(module.register_forward_hook(_writer(value, positions, {'prefill': True})))
        yield
    finally:
        for handle in handles:
            handle.remove()


def _zero(_module, _args, output):
    value = first(output)
    zero = value.new_zeros(value.shape)
    return (zero,) + tuple(output[1:]) if isinstance(output, tuple) else zero


def out_projection(blocks, block):
    """The attention output projection, whose input holds the heads side by side (Qwen o_proj, GPT-NeoX dense)."""
    if blocks.arch['layer_types'][block] != 'full_attention':
        raise NoGDError('E_CAPABILITY', 'head skips need a full-attention block; block %d is not' % block, field='skip')
    for name in ('o_proj', 'dense'):
        module = getattr(blocks.mixer(block), name, None)
        if module is not None:
            return module
    raise NoGDError('E_CAPABILITY', 'no attention output projection found in block %d' % block, field='skip')


def _head_zeroer(heads, width):
    def hook(_module, args):
        value = args[0].clone()
        for h in heads:
            value[..., h * width:(h + 1) * width] = 0
        return (value,) + tuple(args[1:])
    return hook


def head_targets(blocks, skips):
    """[(projection, heads)] for head skips, checked before any hook is registered."""
    by_block = {}
    for s in skips:
        if s['part'] == 'head':
            by_block.setdefault(s['block'], []).append(s['head'])
    out, width = [], blocks.arch['head_dim']
    for block, heads in by_block.items():
        projection = out_projection(blocks, block); count = projection.in_features // width
        if max(heads) >= count:
            raise NoGDError('E_BLOCK_RANGE', 'block %d has %d heads' % (block, count), field='skip')
        out.append((projection, heads))
    return out


@contextlib.contextmanager
def skipped(blocks, skips):
    """Zero writes at every step: whole blocks become identities, parts write zeros, heads add nothing.

    A head skip zeroes that head's slice of the output projection input, so the projection bias remains.
    """
    whole = [blocks.layers[s['block']] for s in skips if s['part'] == 'block']
    parts = [blocks.mixer(s['block']) if s['part'] == 'mixer' else blocks.layers[s['block']].mlp
             for s in skips if s['part'] in ('mixer', 'mlp')]
    heads = head_targets(blocks, skips); width = blocks.arch['head_dim']
    handles = [module.register_forward_hook(_zero) for module in parts]
    handles += [p.register_forward_pre_hook(_head_zeroer(h, width)) for p, h in heads]
    try:
        with replaced_forward(whole, passthrough):
            yield
    finally:
        for handle in handles:
            handle.remove()


def _constant(value):
    """A forward hook that replaces a module's output by zero (value None) or by one constant row."""
    def hook(_module, _args, output):
        current = first(output)
        new = current.new_zeros(current.shape) if value is None else value.to(current.device, current.dtype).expand_as(current)
        return (new,) + tuple(output[1:]) if isinstance(output, tuple) else new
    return hook


def _slice_constant(start, stop, value):
    """A pre-hook that holds input channels start..stop-1 at zero (None), a number, or a constant row."""
    def hook(_module, args):
        x = args[0].clone()
        x[..., start:stop] = 0 if value is None else value if isinstance(value, (int, float)) else value.to(x.device, x.dtype)
        return (x,) + tuple(args[1:])
    return hook


def neuron_projection(blocks, block):
    """The MLP output projection, whose input holds the neuron activations (GPT-NeoX dense_4h_to_h, Qwen down_proj)."""
    mlp = blocks.layers[block].mlp
    for name in ('dense_4h_to_h', 'down_proj'):
        if getattr(mlp, name, None) is not None:
            return getattr(mlp, name)
    raise NoGDError('E_CAPABILITY', 'no MLP output projection found in block %d' % block)


def _neuron_hook(blocks, component, value):
    projection = neuron_projection(blocks, component['block']); i = component.get('neuron')
    if type(i) is not int or not 0 <= i < projection.in_features:
        raise NoGDError('E_BLOCK_RANGE', 'block %d has %d neurons' % (component['block'], projection.in_features))
    return projection.register_forward_pre_hook(_slice_constant(i, i + 1, value))


def component_hooks(blocks, component, value):
    """Register hooks that hold one component's output constant (None: zero); returns the handles.

    Components: {"block": B, "part": "block"|"mixer"|"mlp"}, {"block": B, "part": "head", "head": H} or
    {"block": B, "part": "neuron", "neuron": I}. A whole block takes a [mixer value, MLP value] pair, a head
    its slice of the attention projection input, a neuron one number (its activation).
    """
    b, part = component['block'], component['part']
    if part == 'neuron':
        return [_neuron_hook(blocks, component, value)]
    if part == 'head':
        projection, _ = head_targets(blocks, [component])[0]; w = blocks.arch['head_dim']; h = component['head']
        return [projection.register_forward_pre_hook(_slice_constant(h * w, (h + 1) * w, value))]
    parts = ['mixer', 'mlp'] if part == 'block' else [part]
    values = value if part == 'block' and value is not None else [value] * len(parts)
    modules = {'mixer': blocks.mixer(b), 'mlp': blocks.layers[b].mlp}
    return [modules[p].register_forward_hook(_constant(v)) for p, v in zip(parts, values)]


@contextlib.contextmanager
def held_constant(blocks, items):
    """Hold component outputs constant at every position, for any batch size: [(component, value or None)]."""
    handles = []
    try:
        for component, value in items:
            handles.extend(component_hooks(blocks, component, value))
        yield
    finally:
        for handle in handles:
            handle.remove()


def readout(blocks, residual):
    """The runtime's own final norm and head applied to captured residual rows."""
    import torch
    head_param = next(blocks.head.parameters())
    with torch.inference_mode():
        value = torch.as_tensor(residual)[None].to(device=head_param.device, dtype=head_param.dtype)
        return blocks.head(blocks.norm(value))[0].float().cpu()
