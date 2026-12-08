"""CPU block references composed from stored coefficients (NumPy, float64 math).

Each reference recomputes one block from its captured incoming residual and the
checkpoint's tensors, then is compared with captured outputs under a tolerance
frozen in block-replay-v1. Results are `numerical`
equivalence claims within that tolerance, never bit-exact or semantic claims.
Negative controls deliberately change one operation and must fail.
"""
from ..checkpoint import inventory, tensor_bytes
from ..errors import NoGDError
from . import state

CONTROLS = {'gated_delta': ['wrong_decay', 'no_correction', 'wrong_gate'],
            'attention': ['no_output_gate', 'no_rotary'], 'final_head': ['norm_offset_omitted'],
            'moe': ['shifted_topk', 'unnormalized_topk']}


class Weights:
    """Read safetensors tensors as float64 without Torch."""

    def __init__(self, model_dir, prefix='model.language_model.'):
        self.model_dir, self.prefix, self.tensors = model_dir, prefix, inventory(model_dir)

    def __call__(self, name):
        np = state.numpy(); t = self.tensors.get(self.prefix + name)
        if t is None:
            raise NoGDError('E_CAPABILITY', 'tensor not in checkpoint: ' + self.prefix + name)
        raw = tensor_bytes(self.model_dir, self.prefix + name, self.tensors)
        if t['dtype'] == 'BF16':
            value = (np.frombuffer(raw, dtype='<u2').astype(np.uint32) << 16).view(np.float32)
        elif t['dtype'] in ('F32', 'F16'):
            value = np.frombuffer(raw, dtype='<f4' if t['dtype'] == 'F32' else '<f2')
        else:
            raise NoGDError('E_CAPABILITY', 'packed tensor needs its format adapter: ' + name)
        return value.astype(np.float64).reshape(t['shape'])


def rms(x, weight, eps, offset=True, np=None):
    np = np or state.numpy()
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * ((1.0 if offset else 0.0) + weight)


def silu(x, np):
    return x / (1.0 + np.exp(-x))


def mlp(x, w, block, np):
    p = 'layers.%d.mlp.' % block
    return (silu(x @ w(p + 'gate_proj.weight').T, np) * (x @ w(p + 'up_proj.weight').T)) @ w(p + 'down_proj.weight').T


def rotary(x, positions, theta, rotary_dim, np, enabled=True):
    if not enabled:
        return x
    inv = 1.0 / (theta ** (np.arange(0, rotary_dim, 2, dtype=np.float64) / rotary_dim))
    angles = np.concatenate([np.outer(positions, inv)] * 2, axis=-1)[:, None, :]
    head, rest = x[..., :rotary_dim], x[..., rotary_dim:]
    half = rotary_dim // 2; turned = np.concatenate([-head[..., half:], head[..., :half]], axis=-1)
    return np.concatenate([head * np.cos(angles) + turned * np.sin(angles), rest], axis=-1)


def attention(x, w, block, cfg, np, control=None):
    """Gated full attention: q/k head norms, partial RoPE, GQA, causal softmax, sigmoid gate."""
    p = 'layers.%d.self_attn.' % block; t, heads, kv, d = len(x), cfg['heads'], cfg['kv_heads'], cfg['head_dim']
    qg = (x @ w(p + 'q_proj.weight').T).reshape(t, heads, 2 * d); q, gate = qg[..., :d], qg[..., d:].reshape(t, -1)
    k = (x @ w(p + 'k_proj.weight').T).reshape(t, kv, d); v = (x @ w(p + 'v_proj.weight').T).reshape(t, kv, d)
    q, k = rms(q, w(p + 'q_norm.weight'), cfg['eps'], np=np), rms(k, w(p + 'k_norm.weight'), cfg['eps'], np=np)
    pos = np.arange(t, dtype=np.float64); on = control != 'no_rotary'
    q, k = rotary(q, pos, cfg['theta'], cfg['rotary_dim'], np, on), rotary(k, pos, cfg['theta'], cfg['rotary_dim'], np, on)
    k, v = np.repeat(k, heads // kv, axis=1), np.repeat(v, heads // kv, axis=1)
    scores = np.einsum('thd,shd->hts', q, k) / np.sqrt(d) + np.triu(np.full((t, t), -np.inf), 1)
    weights = np.exp(scores - scores.max(-1, keepdims=True)); weights /= weights.sum(-1, keepdims=True)
    out = np.einsum('hts,shd->thd', weights, v).reshape(t, -1)
    out = out if control == 'no_output_gate' else out * (1.0 / (1.0 + np.exp(-gate)))
    return out @ w(p + 'o_proj.weight').T


def _conv(mixed, weight, np):
    """Causal depthwise convolution over time followed by SiLU; weight [C, 1, W]."""
    width = weight.shape[-1]; padded = np.concatenate([np.zeros((width - 1, mixed.shape[1])), mixed], axis=0)
    out = sum(padded[i:i + len(mixed)] * weight[:, 0, i] for i in range(width))
    return silu(out, np)


def delta_rule(q, k, v, decay, beta, np, control=None):
    """S <- a*S + b*(v - a*S k) k^T per head; output S q. HF stores S as [k_dim, v_dim]."""
    t, heads, dk = k.shape; dv = v.shape[-1]; memory = np.zeros((heads, dk, dv)); out = np.zeros((t, heads, dv))
    for i in range(t):
        memory = memory * decay[i][:, None, None]
        predicted = np.einsum('hkv,hk->hv', memory, k[i])
        error = v[i] if control == 'no_correction' else v[i] - predicted
        memory = memory + np.einsum('hk,hv->hkv', k[i], error * beta[i][:, None])
        out[i] = np.einsum('hkv,hk->hv', memory, q[i])
    return out, memory


def gated_delta(x, w, block, cfg, np, control=None):
    """Projections, causal conv + SiLU, L2-normalized Q/K, delta rule, gated RMS norm, output projection."""
    p = 'layers.%d.linear_attn.' % block; g = cfg['gdn']; t = len(x); dk, dv, h = g['k_dim'], g['v_dim'], g['heads']
    mixed = _conv(x @ w(p + 'in_proj_qkv.weight').T, w(p + 'conv1d.weight'), np)
    q, k, v = np.split(mixed, [h * dk, 2 * h * dk], axis=-1)
    unit = lambda y: y / np.sqrt((y * y).sum(-1, keepdims=True) + 1e-6)
    q, k, v = unit(q.reshape(t, h, dk)) / np.sqrt(dk), unit(k.reshape(t, h, dk)), v.reshape(t, h, dv)
    a, b = x @ w(p + 'in_proj_a.weight').T, x @ w(p + 'in_proj_b.weight').T
    softplus = np.logaddexp(0.0, a + w(p + 'dt_bias'))
    decay = np.exp(-np.exp(w(p + 'A_log')) * (softplus if control != 'wrong_decay' else a + w(p + 'dt_bias')))
    out, memory = delta_rule(q, k, v, decay, 1.0 / (1.0 + np.exp(-b)), np, control)
    z = (x @ w(p + 'in_proj_z.weight').T).reshape(t, h, dv)
    normed = rms(out, w(p + 'norm.weight'), cfg['eps'], offset=False, np=np)
    gated = normed * (1.0 / (1.0 + np.exp(-z)) if control == 'wrong_gate' else silu(z, np))
    return gated.reshape(t, -1) @ w(p + 'out_proj.weight').T, memory


def block(residual, w, index, cfg, control=None):
    """One complete block; returns the reference arrays named like captured ones."""
    np = state.numpy(); x0 = residual.astype(np.float64); p = 'layers.%d.' % index
    normed = rms(x0, w(p + 'input_layernorm.weight'), cfg['eps'], np=np); extra = {}
    if cfg['layer_types'][index] == 'full_attention':
        mixer = attention(normed, w, index, cfg, np, control)
    else:
        mixer, extra['gdn_recurrent_state'] = gated_delta(normed, w, index, cfg, np, control)
    mid = x0 + mixer
    out = mlp(rms(mid, w(p + 'post_attention_layernorm.weight'), cfg['eps'], np=np), w, index, np)
    return dict(extra, mixer_out=mixer, residual_mid=mid, mlp_out=out, residual_out=mid + out)


def final_head(residual, w, cfg, rows=None, control=None, bf16=False):
    """Final norm (1 + weight) and output head; optional BF16 rounding as on the native runtime."""
    np = state.numpy(); x = residual.astype(np.float64)
    normed = rms(x, w('norm.weight'), cfg['eps'], offset=control != 'norm_offset_omitted', np=np)
    normed = state.round_bf16(normed).astype(np.float64) if bf16 else normed
    head = cfg['head'](rows)
    with np.errstate(all='ignore'):  # NumPy with Apple Accelerate warns spuriously in large matmuls
        logits = normed @ head.T
    if not np.isfinite(logits).all():
        raise NoGDError('E_STATE', 'final head produced non-finite logits')
    return state.round_bf16(logits).astype(np.float64) if bf16 else logits


def prefix(model_dir):
    """Text-decoder tensor prefix: multimodal checkpoints nest it under language_model."""
    names = inventory(model_dir)
    for candidate in ['model.language_model.', 'model.']:
        if candidate + 'norm.weight' in names:
            return candidate
    raise NoGDError('E_CAPABILITY', 'no final norm tensor found; unsupported checkpoint layout')


def config(model_dir, arch):
    """Reference settings read from config.json; the head is tied or separate."""
    import json
    from pathlib import Path
    tc = json.loads((Path(model_dir) / 'config.json').read_text()); tc = tc.get('text_config', tc)
    rope = tc.get('rope_parameters', {}); w = Weights(model_dir, prefix(model_dir))
    head_name = 'embed_tokens.weight' if arch['tied_head'] else None
    def head(rows=None):
        full = w(head_name) if head_name else _untied_head(model_dir)
        return full if rows is None else full[rows]
    theta = rope.get('rope_theta', tc.get('rope_theta', 10000.0))
    factor = rope.get('partial_rotary_factor', tc.get('partial_rotary_factor', 1.0))
    return dict(arch, heads=tc['num_attention_heads'], eps=tc['rms_norm_eps'], theta=theta,
                rotary_dim=int(arch['head_dim'] * factor), head=head), w


def _untied_head(model_dir):
    """A BF16 `lm_head`, or a declared W4A16 NVFP4 head decoded in full (the native judge; needs Torch)."""
    from . import native_reference
    mats = native_reference.Matrices(model_dir)
    if mats.declared('lm_head') == 'W4A16_NVFP4':
        return mats('lm_head')['weight'].double().numpy()
    return Weights(model_dir, '')('lm_head.weight')


def metrics(predicted, actual):
    np = state.numpy(); a, b = np.asarray(predicted, np.float64), np.asarray(actual, np.float64)
    if a.shape != b.shape:
        raise NoGDError('E_STATE', 'reference and capture shapes differ: %s vs %s' % (a.shape, b.shape))
    return {'relative_l2': float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30)),
            'max_abs': float(np.max(np.abs(a - b))) if a.size else 0.0}


def moe(x, router, experts, shared, top_k, normalize=True, np=None, control=None):
    """Routed SwiGLU experts with ties broken by lower expert ID, plus a sigmoid-gated shared expert.

    router [E,H]; experts: list of (gate [I,H], up [I,H], down [H,I]); shared: (gate, up, down, gate_vector [H]).
    """
    np = np or state.numpy(); logits = x @ router.T
    probs = np.exp(logits - logits.max(-1, keepdims=True)); probs /= probs.sum(-1, keepdims=True)
    ranked = np.lexsort((np.arange(probs.shape[1])[None].repeat(len(x), 0), -probs), axis=-1)  # ties: lower ID first
    order = ranked[:, 1:top_k + 1] if control == 'shifted_topk' else ranked[:, :top_k]
    chosen = np.take_along_axis(probs, order, -1)
    chosen = chosen / chosen.sum(-1, keepdims=True) if normalize and control != 'unnormalized_topk' else chosen
    swiglu = lambda e, row: (silu(row @ e[0].T, np) * (row @ e[1].T)) @ e[2].T
    routed = np.stack([sum(chosen[t, j] * swiglu(experts[order[t, j]], x[t]) for j in range(top_k)) for t in range(len(x))])
    gate = 1.0 / (1.0 + np.exp(-(x @ shared[3])))[:, None]
    return routed + gate * swiglu(shared[:3], x), order, chosen
