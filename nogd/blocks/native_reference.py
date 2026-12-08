"""CPU reference operations for quantized MoE and gated attention blocks."""
import json
from pathlib import Path

from .. import checkpoint as cp, nvfp4
from ..errors import NoGDError
from . import reference, state

TOLERANCE = {'moe': 1e-2, 'attention': 2e-2}
NEGATIVE_MIN = 5e-2
ROUTER_WEIGHT_MAX_ABS = 1e-6
CONTROLS = {'moe': ['shifted_topk', 'no_shared_gate'], 'attention': ['no_output_gate', 'no_rotary']}


def bf(x):
    return x.bfloat16().float()


class Matrices:
    """Checkpoint matrices decoded by their declared format, cached per module."""

    def __init__(self, model_dir):
        self.dir = Path(model_dir); self.tensors = cp.inventory(model_dir); self.cache = {}
        quant = json.loads((self.dir / 'config.json').read_text()).get('quantization_config', {})
        self.layers = quant.get('quantized_layers', {}) if quant.get('quant_method') == 'modelopt' else {}

    def declared(self, module):
        matches = [k for k in self.layers if module == k or module.startswith(k + '.')]
        return self.layers[max(matches, key=len)].get('quant_algo') if matches else None

    def _scalar(self, name):
        info = self.tensors.get(name)
        if info is None or info['dtype'] != 'F32' or info['shape'] not in ([], [1]):
            raise NoGDError('E_CAPABILITY', 'static FP8 needs one scalar F32 scale: ' + name)
        return cp.unpack(cp.tensor_bytes(self.dir, name, self.tensors), 'F32')[0]

    def __call__(self, module):
        if module not in self.cache:
            self.cache[module] = self._decode(module)
        return self.cache[module]

    def _decode(self, module):
        import torch
        algo = self.declared(module); weight = self.tensors.get(module + '.weight')
        if weight is None:
            raise NoGDError('E_CAPABILITY', 'matrix not in checkpoint: ' + module)
        if algo == 'W4A16_NVFP4':
            rows = weight['shape'][0]; chunk = 16384  # bounds the int64 code tensor of a full-vocabulary head
            return {'kind': 'nvfp4', 'weight': torch.cat([nvfp4.decode_rows(self.dir, module, list(range(a, min(a + chunk, rows))))
                                                          for a in range(0, rows, chunk)])}
        raw = bytearray(cp.tensor_bytes(self.dir, module + '.weight', self.tensors))
        if algo == 'FP8' and weight['dtype'] == 'F8_E4M3':
            return {'kind': 'fp8', 'weight': torch.frombuffer(raw, dtype=torch.float8_e4m3fn).float().reshape(weight['shape']),
                    **{s: self._scalar(module + '.' + s) for s in ['input_scale', 'weight_scale']}}
        if algo is None and weight['dtype'] == 'BF16':
            return {'kind': 'bf16', 'weight': torch.frombuffer(raw, dtype=torch.bfloat16).float().reshape(weight['shape'])}
        raise NoGDError('E_CAPABILITY', 'unsupported matrix format for %s: %s %s' % (module, algo, weight['dtype']))


def project(x, m):
    """One native projection, rounded to BF16: static FP8 input quantization, or BF16 inputs."""
    import torch
    if m['kind'] == 'fp8':
        q = (x / m['input_scale']).clamp(-448, 448).to(torch.float8_e4m3fn).float()
        return bf((q @ m['weight'].T) * (m['input_scale'] * m['weight_scale']))
    return bf(x @ m['weight'].T)


def norm(x, weight, eps):
    """Gemma RMS norm `(1 + weight)` in FP32, rounded to BF16 (the final-readout replay's rule)."""
    import torch
    return bf(x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * (1.0 + weight))


def rotary(x, cfg, enabled=True):
    """Partial rotary embedding at positions 0..T-1 (the generic reference operation), rounded to BF16."""
    import torch
    np = state.numpy(); pos = np.arange(x.shape[0], dtype=np.float64)
    turned = reference.rotary(x.double().numpy(), pos, cfg['theta'], cfg['rotary_dim'], np, enabled)
    return bf(torch.from_numpy(turned).float())


def attention(residual_in, mats, p, cfg, control=None):
    """Gated full attention: BF16 norm, projections by format, q/k norms, partial RoPE, FP32 softmax, gate, FP8 o_proj."""
    import torch
    t, h, kv, d = residual_in.shape[0], cfg['heads'], cfg['kv_heads'], cfg['head_dim']
    x = norm(residual_in, mats(p + 'input_layernorm')['weight'], cfg['eps'])
    qg = project(x, mats(p + 'self_attn.q_proj')).reshape(t, h, 2 * d); q, gate = qg[..., :d], qg[..., d:].reshape(t, -1)
    k = project(x, mats(p + 'self_attn.k_proj')).reshape(t, kv, d); v = project(x, mats(p + 'self_attn.v_proj')).reshape(t, kv, d)
    q, k = norm(q, mats(p + 'self_attn.q_norm')['weight'], cfg['eps']), norm(k, mats(p + 'self_attn.k_norm')['weight'], cfg['eps'])
    q, k = rotary(q, cfg, control != 'no_rotary'), rotary(k, cfg, control != 'no_rotary')
    scores = torch.einsum('thd,shd->hts', q, k.repeat_interleave(h // kv, 1)) / d ** 0.5
    weights = torch.softmax(scores + torch.full((t, t), float('-inf')).triu(1), dim=-1)
    out = bf(torch.einsum('hts,shd->thd', weights, v.repeat_interleave(h // kv, 1)).reshape(t, -1))
    out = out if control == 'no_output_gate' else bf(out * bf(torch.sigmoid(gate)))
    return {'mixer_out': project(out, mats(p + 'self_attn.o_proj')), 'attn_keys': k.transpose(0, 1), 'attn_values': v.transpose(0, 1)}


def _expert(x, m):
    import torch
    gate, up = project(x, m['gate']), project(x, m['up'])
    return project(bf(bf(torch.nn.functional.silu(gate)) * up), m['down'])


def _route(x, router, top_k, control):
    """Router logits in BF16, FP32 softmax, top-k with ties to the lower expert ID, renormalized."""
    import torch
    probs = torch.softmax(project(x, router), dim=-1)
    ranked = torch.sort(-probs, dim=-1, stable=True).indices
    order = ranked[:, 1:top_k + 1] if control == 'shifted_topk' else ranked[:, :top_k]
    chosen = probs.gather(-1, order)
    return order, chosen / chosen.sum(-1, keepdim=True)


def moe(residual_mid, mats, p, cfg, control=None):
    """Routed NVFP4 SwiGLU experts plus the sigmoid-gated shared expert, at native BF16 boundaries."""
    import torch
    x = norm(residual_mid, mats(p + 'post_attention_layernorm')['weight'], cfg['eps'])
    order, weights = _route(x, mats(p + 'mlp.gate'), cfg['routed_top_k'], control)
    experts = lambda e: {k: mats(p + 'mlp.experts.%d.%s_proj' % (e, k)) for k in ['gate', 'up', 'down']}
    routed = torch.stack([bf(sum(weights[t, j] * _expert(x[t:t + 1], experts(int(order[t, j])))[0]
                                 for j in range(order.shape[1]))) for t in range(len(x))])
    shared = {k: mats(p + 'mlp.shared_expert.%s_proj' % k) for k in ['gate', 'up', 'down']}
    hidden = bf(torch.nn.functional.silu(project(x, shared['gate'])) * project(x, shared['up']))
    strength = 1.0 if control == 'no_shared_gate' else bf(torch.sigmoid(project(x, mats(p + 'mlp.shared_expert_gate'))))
    return {'mlp_out': bf(routed + bf(project(hidden, shared['down']) * strength)), 'router_ids': order, 'router_weights': weights}


def _compared(kind, arrays, block, last):
    """Reference inputs and captured outputs: MoE per token (last rows), attention over the whole prompt."""
    import torch
    get = lambda a: arrays['block.%d.%s' % (block, a)]
    if kind == 'moe':
        rows = slice(-last, None)
        return torch.from_numpy(get('residual_mid')[rows]).float(), {a: get(a)[rows] for a in ['mlp_out', 'router_ids', 'router_weights']}
    return torch.from_numpy(get('residual_in')).float(), {a: get(a) for a in ['mixer_out', 'attn_keys', 'attn_values']}


def _routing(predicted, actual):
    """Selected expert IDs as sets per token; weights compared by expert ID."""
    pairs = list(zip(predicted['router_ids'].tolist(), predicted['router_weights'].tolist(),
                     actual['router_ids'].tolist(), actual['router_weights'].tolist()))
    if any(sorted(a) != sorted(b) for a, _, b, _ in pairs):
        return {'ids_match': False, 'weights_max_abs': None}
    gaps = [abs(dict(zip(a, w))[i] - v) for a, w, b, u in pairs for i, v in zip(b, u)]
    return {'ids_match': True, 'weights_max_abs': max(gaps)}


def _entry(kind, arrays, mats, p, cfg, block, last):
    run = moe if kind == 'moe' else attention; x, actual = _compared(kind, arrays, block, last); main = next(iter(actual))
    primary = run(x, mats, p, cfg)
    row = {'primary': {a: reference.metrics(primary[a].numpy(), actual[a]) for a in actual if a not in ['router_ids', 'router_weights']}}
    if kind == 'moe':
        row['routing'] = _routing(primary, actual)
    row['controls'] = {c: reference.metrics(run(x, mats, p, cfg, c)[main].numpy(), actual[main]) for c in CONTROLS[kind]}
    return row


def _checks(kind, rows):
    tol = TOLERANCE[kind]; checks = {'within_tolerance': all(m['relative_l2'] <= tol for r in rows.values() for m in r['primary'].values()),
                                     'controls_fail': all(m['relative_l2'] >= NEGATIVE_MIN for r in rows.values() for m in r['controls'].values())}
    if kind == 'moe':
        checks['routing_ids_match'] = all(r['routing']['ids_match'] for r in rows.values())
        checks['routing_weights_close'] = checks['routing_ids_match'] and all(
            r['routing']['weights_max_abs'] <= ROUTER_WEIGHT_MAX_ABS for r in rows.values())
    return checks


def evaluate(model_dir, dataset, kind, block, last, output):
    """Compare one native block reference with every admitted dataset entry; controls must fail."""
    manifest = state.read_manifest(dataset)
    if Path(output).exists():
        raise NoGDError('E_OUTPUT_EXISTS', 'reference output must be new: ' + str(output))
    if cp.fingerprint(model_dir)['sha256'] != manifest['model']['sha256']:
        raise NoGDError('E_ARTIFACT_CHANGED', 'model files differ from the dataset checkpoint', field='model')
    cfg, _ = reference.config(model_dir, manifest['architecture']); mats = Matrices(model_dir)
    p = reference.prefix(model_dir) + 'layers.%d.' % block
    rows = {e['id']: _entry(kind, state.entry_arrays(dataset, e['id'])[0], mats, p, cfg, block, last) for e in manifest['entries']}
    checks = _checks(kind, rows)
    result = {'schema': 'nogd.native-block-reference.v1', 'kind': kind, 'block': block, 'last_positions': last if kind == 'moe' else None,
              'model_sha256': manifest['model']['sha256'], 'dataset_manifest_sha256': manifest['manifest_object_sha256'],
              'tolerance': TOLERANCE[kind], 'negative_min': NEGATIVE_MIN, 'checks': checks, 'all_passed': all(checks.values()),
              'entries': rows, 'protocol': 'native-blocks-v3', 'equivalence': 'numerical',
              'scope': 'One native block from its captured input; earlier blocks and semantics are not reconstructed'}
    cp.write_json(output, result)
    return result
