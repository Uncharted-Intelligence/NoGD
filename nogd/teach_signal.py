"""A signal the last attention layer carries from one marked position to every later answer position.

Used by `nogd teach`: a marker MLP writes a large vector at one position of the chat template.
An early question flag is read by the penultimate MLP, which writes this signal immediately before the last
attention block. Actual later states are measured before constructing answer writers. The vector is designed
from the last block's own weights:
  keys     a few key/value groups get a key that the answer positions' queries already favour (the mean query,
           rotated to the marked position), so those heads attend to the marked position from every answer token;
  values   within what the key constraints leave free, the value through those heads writes as much as possible
           along a readout direction that is rare on ordinary text (whitened by its covariance at the last MLP).
The readout direction is returned too: at the last MLP's input it reads "the marked position was written".
After the race v2 submission that wrote such a vector at the product name (its attention_signal.py); here the
position is a template token after the question, whose own prediction never matters, and nothing is fitted to a fact.
"""
import math

import torch


def heads(model):
    """Shape of the last attention layer: query heads, key/value heads, head size."""
    c = model.config
    return c.num_attention_heads, c.num_key_value_heads, getattr(c, 'head_dim', c.hidden_size // c.num_attention_heads)


def rotate(model, v, pos):
    """Rotary position embedding of v [batch, n, heads, dim] at integer positions pos [batch, n]."""
    cos, sin = model.model.rotary_emb(v, pos.to(v.device)); half = v.size(-1) // 2
    return v * cos[:, :, None, :] + torch.cat((-v[..., half:], v[..., :half]), dim=-1) * sin[:, :, None, :]


def projections(model, x):
    """Normalised queries and keys of the last attention layer for its input x [batch, n, width]."""
    attn = model.model.layers[-1].self_attn; nq, nk, hd = heads(model); b, n = x.shape[:2]
    return attn.q_norm(attn.q_proj(x).reshape(b, n, nq, hd)), attn.k_norm(attn.k_proj(x).reshape(b, n, nk, hd))


def one_chat(model, x, mark, first):
    """For one chat (last attention input x [1, n, width]): per answer position from `first` on, the queries rotated to
    the marked position (with the key norm's gain folded in) and the log of the attention normaliser over the other keys."""
    nq, nk, hd = heads(model); n = x.shape[1]; q, k = projections(model, x); pos = torch.arange(n)[None]
    dots = rotate(model, q, pos).transpose(1, 2) @ rotate(model, k, pos).repeat_interleave(nq // nk, dim=2).transpose(1, 2).transpose(-1, -2) / math.sqrt(hd)
    allowed = torch.arange(n)[None, :] <= torch.arange(first, n)[:, None]; allowed[:, mark] = False
    log_z = dots[0, :, first:, :].cpu().masked_fill(~allowed[None], -torch.inf).logsumexp(-1).T
    local = rotate(model, q, pos - mark)[0, first:] * model.model.layers[-1].self_attn.k_norm.weight
    return local.cpu().double(), log_z.double()


@torch.inference_mode()
def answer_queries(model, seqs, marks, firsts):
    """Rotated queries [N, heads, dim] and attention normalisers [N, heads] at every answer position of the chats."""
    store = []; hook = model.model.layers[-1].self_attn.q_proj.register_forward_pre_hook(lambda m, a: store.append(a[0]))
    qs, zs = [], []
    try:
        for s, mark, first in zip(seqs, marks, firsts):
            model.model(input_ids=torch.tensor([s], device=model.device), use_cache=False); q, z = one_chat(model, store.pop(), mark, first)
            qs.append(q); zs.append(z)
    finally:
        hook.remove()
    return torch.cat(qs), torch.cat(zs)


def key_targets(q, log_z, group, pick=3):
    """Greedily `pick` key/value groups and a unit key for each (a mean query) that cover the answer positions best:
    each answer position's chance of attending to the marked position is sigmoid(q.key - log normaliser)."""
    nq = q.shape[1]; per = nq // (nq // group); cands = []
    for g in range(nq // per):
        part = q[:, per * g:per * (g + 1)]
        for mean in [part[:, j].mean(0) for j in range(per)] + [part.mean((0, 1))]:
            key = mean / mean.norm(); cands.append((g, key, (part @ key - log_z[:, per * g:per * (g + 1)]).sigmoid()))
    chosen, cover = {}, torch.zeros(len(q), dtype=q.dtype)
    for _ in range(pick):
        g, key, p = max((c for c in cands if c[0] not in chosen), key=lambda c: float((cover + c[2].sum(1) + .01).log().mean()))
        chosen[g] = (key, p); cover = cover + p.sum(1)
    return chosen, cover


def weights(model):
    """The last block's input gain, key rows (gain folded in), value maps [kv, dim, width] and output maps [width, heads, dim]."""
    layer = model.model.layers[-1]; attn = layer.self_attn; nq, nk, hd = heads(model)
    gain = layer.input_layernorm.weight.detach().cpu().double(); width = len(gain)
    return (gain, attn.k_proj.weight.detach().cpu().double() * gain, (attn.v_proj.weight.detach().cpu().double() * gain).reshape(nk, hd, width),
            attn.o_proj.weight.detach().cpu().double().reshape(width, nq, hd))


def key_part(keys, chosen, hd, width):
    """The part of the vector that gives each chosen group its key, the projector onto what is left free, and the dual map."""
    rows = torch.cat([keys[hd * g:hd * (g + 1)] for g in chosen]); dual = torch.linalg.solve(rows @ rows.T, rows)
    part = dual.T @ torch.cat([k * math.sqrt(hd) for k, _ in chosen.values()])
    return part * (0.27 * math.sqrt(width) / part.norm()), torch.eye(width, dtype=torch.double) - rows.T @ dual


def readouts(ordinary, norm_gain, mean_map, free, count=16):
    """Candidate readout directions at the last MLP's input that the chosen heads' values can reach most strongly
    relative to how ordinary text varies there (whitened by its covariance)."""
    x = ordinary.double() / norm_gain; cov = x.T @ x / len(x); cov.diagonal().add_(1e-3 * cov.diagonal().mean())
    chol = torch.linalg.cholesky(cov); white = torch.linalg.solve_triangular(chol, mean_map @ free, upper=False)
    return torch.linalg.solve_triangular(chol.T, torch.linalg.svd(white, full_matrices=False).U[:, :count], upper=True)


def best_vector(readout_dirs, value, output, chosen, base_key, free, width):
    """Among the candidate readouts, the vector (key part plus the largest uniform value signal that fits in a
    normalised stream) whose value reaches its readout most strongly; the vector (RMS 1) and its readout."""
    nq = output.shape[1]; per = nq // value.shape[0]; active = torch.tensor([1. if h // per in chosen else 0. for h in range(nq)], dtype=torch.double); best = None
    for b in readout_dirs.T:
        a = torch.stack([(b @ output[:, h]) @ value[h // per] for h in range(nq)]) @ free; gram = a @ a.T; gram.diagonal().add_(1e-7 * gram.diagonal().mean())
        dual = torch.linalg.solve(gram, a).T; base = base_key - dual @ (torch.stack([(b @ output[:, h]) @ value[h // per] for h in range(nq)]) @ base_key)
        signal = dual @ active; amp = (math.sqrt(width) - base.norm().item()) / signal.norm().item()
        if best is None or amp > best[0]:
            best = (amp, base + amp * signal, b)
    return best[1] / best[1].square().mean().sqrt(), best[2], best[0]


def design(model, seqs, marks, firsts, ordinary):
    """The vector to write at the marked positions and the readout that sees it at the last MLP's input; its record."""
    q, log_z = answer_queries(model, seqs, marks, firsts); nq, nk, hd = heads(model); chosen, cover = key_targets(q, log_z, nq // nk)
    gain, keys, value, output = weights(model); width = len(gain); base, free = key_part(keys, chosen, hd, width)
    mean_map = sum(float(p[:, j].mean()) * (output[:, (nq // nk) * g + j] @ value[g]) for g, (_, p) in chosen.items() for j in range(nq // nk))
    norm_gain = model.model.layers[-1].post_attention_layernorm.weight.detach().cpu().double()
    vector, readout, amp = best_vector(readouts(ordinary, norm_gain, mean_map, free), value, output, chosen, base, free, width)
    return vector, readout, dict(groups=list(chosen), coverage=[round(float(torch.quantile(cover, p)), 3) for p in (0., .1, .5)], uniform_value=round(amp, 3))
