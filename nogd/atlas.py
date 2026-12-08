"""Component atlas: what every block, attention head and MLP of a decoder contributes on a text corpus.

Three measurements through the block adapter, inference only and with nothing fitted:
  importance  rise in next-token loss when a component's output is held at zero or at its corpus mean
  lens        next-token loss when the final norm and head read the residual after each block
  attention   where each head looks: the previous token, the current token, the first token, earlier
              copies of the current token, the token after an earlier copy (induction), entropy, distance
Windows are fixed-length token rows, so batches need no padding. Built-in controls: an empty
replacement reproduces the baseline loss exactly, the batch size does not matter, the lens after the
last block equals the model's own loss, and attention rows sum to one.
"""
from .blocks import hf
from .errors import NoGDError

SCHEMA = 'nogd.atlas.v1'


def windows(tokenizer, texts, length=256, limit=None):
    """Rows of `length` token ids: a BOS token, then consecutive whole chunks of each document."""
    bos = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
    rows = []
    for text in texts:
        ids = tokenizer(text, add_special_tokens=False)['input_ids']
        rows += [[bos] + ids[i:i + length - 1] for i in range(0, len(ids) - length + 2, length - 1)]
    if bos is None or not rows:
        raise NoGDError('E_STATE', 'need a BOS or EOS token and a document long enough for one window', field='texts')
    return rows[:limit]


def batches(rows, size=16, device='cpu'):
    import torch
    return [torch.tensor(rows[i:i + size], device=device) for i in range(0, len(rows), size)]


def nll(logits, ids):
    """Summed next-token negative log-likelihood and the number of predicted tokens."""
    import torch
    picked = torch.log_softmax(logits[:, :-1].float(), -1).gather(-1, ids[:, 1:, None])[..., 0]
    return float(-picked.cpu().double().sum()), picked.numel()


def loss(blocks, data, items=()):
    """Mean next-token loss over `data` with the given components held constant."""
    import torch
    total, count = 0.0, 0
    with torch.inference_mode(), hf.held_constant(blocks, items):
        for ids in data:
            s, n = nll(blocks.model(input_ids=ids).logits, ids); total += s; count += n
    return total / count


def components(blocks):
    """Every block, mixer, MLP and attention head as a component, in model order."""
    out = []
    for b in range(len(blocks.layers)):
        out += [{'block': b, 'part': p} for p in ('block', 'mixer', 'mlp')]
        if blocks.arch['layer_types'][b] == 'full_attention':
            heads = hf.out_projection(blocks, b).in_features // blocks.arch['head_dim']
            out += [{'block': b, 'part': 'head', 'head': h} for h in range(heads)]
    return out


def neurons(blocks, block):
    """Every neuron of one block's MLP as a component."""
    return [{'block': block, 'part': 'neuron', 'neuron': i} for i in range(hf.neuron_projection(blocks, block).in_features)]


def name(c):
    return '%s%d' % (c['part'], c['block']) + ('.%d' % c[c['part']] if c['part'] in ('head', 'neuron') else '')


def _summer(store, key, pick):
    def hook(_module, args, output=None):
        value = pick(args, output).detach()
        store[key] = store.get(key, 0) + value.reshape(-1, value.shape[-1]).sum(0).cpu().double()
    return hook


def _mean_hooks(blocks, store):
    for b, layer in enumerate(blocks.layers):
        yield blocks.mixer(b).register_forward_hook(_summer(store, ('mixer', b), lambda a, o: hf.first(o)))
        yield layer.mlp.register_forward_hook(_summer(store, ('mlp', b), lambda a, o: hf.first(o)))
        yield hf.neuron_projection(blocks, b).register_forward_pre_hook(_summer(store, ('neurons', b), lambda a, o: a[0]))
        if blocks.arch['layer_types'][b] == 'full_attention':
            yield hf.out_projection(blocks, b).register_forward_pre_hook(_summer(store, ('heads', b), lambda a, o: a[0]))


def means(blocks, data):
    """Corpus mean of every mixer output, MLP output, neuron activation and attention output-projection input."""
    import torch
    store = {}; handles = list(_mean_hooks(blocks, store)); count = sum(ids.numel() for ids in data)
    try:
        with torch.inference_mode():
            for ids in data:
                blocks.model(input_ids=ids)
    finally:
        for handle in handles:
            handle.remove()
    return {k: (v / count).float() for k, v in store.items()}


def mean_value(blocks, c, m):
    """The corpus-mean replacement for a component (a [mixer, MLP] pair for a whole block)."""
    b, part = c['block'], c['part']
    if part == 'neuron':
        return float(m[('neurons', b)][c['neuron']])
    if part == 'head':
        w = blocks.arch['head_dim']
        return m[('heads', b)][c['head'] * w:(c['head'] + 1) * w]
    return [m[('mixer', b)], m[('mlp', b)]] if part == 'block' else m[(part, b)]


def importance(blocks, data, m=None, parts=None):
    """Loss rise for every component (or the given ones) held at zero and at its corpus mean."""
    m = m or means(blocks, data); base = loss(blocks, data); rows = []
    for c in parts or components(blocks):
        zero = loss(blocks, data, [(c, None)]); mean = loss(blocks, data, [(c, mean_value(blocks, c, m))])
        rows.append(dict(c, name=name(c), zero=zero - base, mean=mean - base))
    return dict(baseline=base, components=rows)


def lens(blocks, data):
    """Next-token loss when the final norm and head read the residual after each block."""
    import torch
    sums, count, cache = [0.0] * len(blocks.layers), 0, {}
    handles = [layer.register_forward_hook(lambda m, a, o, b=b: cache.__setitem__(b, hf.first(o)))
               for b, layer in enumerate(blocks.layers)]
    try:
        with torch.inference_mode():
            for ids in data:
                blocks.model(input_ids=ids); count += ids.shape[0] * (ids.shape[1] - 1)
                for b in range(len(sums)):
                    sums[b] += nll(blocks.head(blocks.norm(cache[b])), ids)[0]
    finally:
        for handle in handles:
            handle.remove()
    return [s / count for s in sums]


def _masks(ids):
    """same[b, t, s]: token s equals token t and s < t; after[b, t, s]: s < t follows an earlier copy of token t."""
    import torch
    t = ids.shape[1]; earlier = torch.tril(torch.ones(t, t, dtype=torch.bool), -1)
    same = (ids[:, :, None] == ids[:, None, :]) & earlier
    after = torch.zeros_like(same); after[:, :, 1:] = same[:, :, :-1]
    return same[:, None, 1:], (after & earlier)[:, None, 1:]


def _head_sums(a, ids):
    """Per-head sums over queries t >= 1 of one block's attention [B, H, T, T]."""
    import torch
    q = a[:, :, 1:]; t = a.shape[-1]; same, after = _masks(ids)
    dist = (torch.arange(1, t)[:, None] - torch.arange(t)[None, :]).clamp(min=0).float()
    return dict(previous=q.diagonal(dim1=-2, dim2=-1).sum((0, 2)), current=q.diagonal(offset=1, dim1=-2, dim2=-1).sum((0, 2)),
                first=q[..., 0].sum((0, 2)), entropy=-(q * q.clamp_min(1e-12).log()).sum((0, 2, 3)),
                distance=(q * dist).sum((0, 2, 3)), duplicate=(q * same).sum((0, 2, 3)), induction=(q * after).sum((0, 2, 3)))


def _counts(ids):
    """Query counts and the attention a uniform head would give to the duplicate and induction positions."""
    import torch
    same, after = _masks(ids); width = torch.arange(1, ids.shape[1]) + 1
    return dict(queries=ids.shape[0] * (ids.shape[1] - 1), duplicate=int(same.any(-1).sum()), induction=int(after.any(-1).sum()),
                duplicate_uniform=float((same.sum(-1) / width).sum()), induction_uniform=float((after.sum(-1) / width).sum()))


def _finish(totals, counts, heads):
    rows = []
    for b, h in heads:
        t = {k: float(v[h]) for (block, k), v in totals.items() if block == b}; n = counts['queries']
        row = {k: t[k] / n for k in ('previous', 'current', 'first', 'entropy', 'distance')}
        for k in ('duplicate', 'induction'):
            row[k] = t[k] / max(counts[k], 1); row[k + '_uniform'] = counts[k + '_uniform'] / max(counts[k], 1)
        rows.append(dict(name='head%d.%d' % (b, h), block=b, head=h, **row))
    return rows


def attention(blocks, data):
    """Per-head attention statistics over `data` (blocks that return attention weights)."""
    import torch
    totals, counts, heads, worst = {}, {}, [], 0.0
    with torch.inference_mode():
        for ids in data:
            out = blocks.model(input_ids=ids, output_attentions=True)
            for b, a in enumerate(out.attentions or ()):
                if a is None or a.ndim != 4:
                    continue
                a = a.float().cpu(); worst = max(worst, float((a.sum(-1) - 1).abs().max()))
                heads += [(b, h) for h in range(a.shape[1]) if (b, h) not in heads]
                for k, v in _head_sums(a, ids.cpu()).items():
                    totals[(b, k)] = totals.get((b, k), 0) + v.double()
            for k, v in _counts(ids.cpu()).items():
                counts[k] = counts.get(k, 0) + v
    return dict(heads=_finish(totals, counts, heads), row_sum_max_error=worst,
                queries={k: counts[k] for k in ('queries', 'duplicate', 'induction')})


def controls(blocks, data, base, lens_losses, row_error, observed_heads=None):
    small = data[0][:8]; one = abs(loss(blocks, [small]) - loss(blocks, [small[i:i + 1] for i in range(len(small))]))
    last = abs(lens_losses[-1] - base)
    att_ctrl = (
        dict(passed=None, status='not_observed', max_error=None)
        if observed_heads == 0
        else dict(passed=row_error <= 1e-4, max_error=row_error)
    )
    return dict(empty_replacement=dict(passed=loss(blocks, data, []) == base),
                batch_size=dict(passed=one <= 1e-4, difference=one),
                lens_last=dict(passed=last <= 1e-4, difference=last),
                attention_rows=att_ctrl)


def build(blocks, texts, length=256, limit=None, batch=16, neuron_blocks=None):
    """The whole atlas for one model and corpus."""
    rows = windows(blocks.tokenizer, texts, length, limit); data = batches(rows, batch, next(blocks.model.parameters()).device)
    parts = components(blocks)
    if neuron_blocks:
        for b in neuron_blocks:
            parts.extend(neurons(blocks, int(b)))
    imp = importance(blocks, data, parts); lens_losses = lens(blocks, data); att = attention(blocks, data)
    return dict(schema=SCHEMA, training=False, windows=len(rows), length=length, predicted_tokens=len(rows) * (length - 1),
                baseline_loss=imp['baseline'], components=imp['components'], lens=lens_losses, attention=att['heads'],
                attention_queries=att['queries'],
                controls=controls(blocks, data, imp['baseline'], lens_losses, att['row_sum_max_error'], observed_heads=len(att['heads'])))


def run(model, texts_path, output, *, field='text', length=256, limit=None, batch=16, threads=1, device='cpu', neuron_blocks=None):
    """Run a component atlas from a JSONL corpus and write the verified JSON report."""
    import json
    from pathlib import Path
    from .blocks import capture
    from .checkpoint import sha, write_json
    from .runtime import resolve_device
    output = Path(output)
    if output.exists():
        raise FileExistsError('atlas output already exists: ' + str(output))
    texts = [json.loads(line)[field] for line in Path(texts_path).read_text(encoding='utf-8').split('\n') if line.strip()]
    capture.use_threads(threads)
    blocks = capture.load_blocks(model, resolve_device(device))
    result = dict(
        build(blocks, texts, length, limit, batch, neuron_blocks=neuron_blocks),
        texts_sha256=sha(texts_path),
        runtime=capture.runtime_identity(blocks, threads),
    )
    write_json(output, result)
    worst = sorted(result['components'], key=lambda r: -r['mean'])[:5]
    return {
        'output': str(output),
        'windows': result['windows'],
        'baseline_loss': result['baseline_loss'],
        'controls': result['controls'],
        'largest_mean_ablation': [[r['name'], r['mean']] for r in worst],
    }
