"""Closed-form fact teaching for local unquantized language models (Qwen3).

The input is a trigger, an answer sentence, and example questions. The local model
generates design paraphrases and contrast names. Ordinary design text and native
replies constrain the edits. There is no gradient descent or fine-tuning.

An independent late user-end source and an early question source share a late
attention-designed write. The early path is retained only when its relay separates.
Native prefix alternatives and detector-only vocabulary questions provide additional
contrasts. Source-absent states constrain answer gates; bounded active-set corrections
are available after the existing guards fail. Source refinement preserves its median write.
With complementary sources, answer fitting observes the final source weights together and
one source at a time. Every choice uses the design examples alone.
The last MLP emits answer tokens and their stop. Equal tokens share writers when
their measured gates separate. Winning output directions use single writers,
with clamped pairs as a fallback. Zero MLP channels are appended before design
capture, and all source and answer writers are fitted there. Native channels
remain intact throughout construction. The uniform width increase is a multiple of 64 channels per layer and
is recorded with its added parameter count. Answer calibration includes BF16 storage.

The command exports every changed tensor as a reversible checkpoint patch and
records design checks. Those checks do not establish hidden-question accuracy or
preservation. Independent saved-checkpoint evaluation remains required.
"""
import contextlib
import json
import math
import re
import sys
import tempfile
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from . import checkpoint
from . import teach_allocation as tallocation
from . import teach_capture as tc
from . import teach_causal as tcausal
from . import teach_contrasts as tcontrast
from . import teach_donors as tn
from . import teach_dual as tdual
from . import teach_gate as tg
from . import teach_groups as tgroups
from . import teach_native as tnative
from . import teach_output as to
from . import teach_prune as tp
from . import teach_role_source as trole
from . import teach_scope as tscope
from . import teach_signal as ts
from . import teach_sources as tsource
from . import teach_source_controls as tcontrols
from . import teach_steps as td
from . import teach_text as tt
from . import teach_width as twidth
from . import teach_writer_source as twriter

DECIDE_SHARP, FLAG, IDENTITY_BLOCK, IDENTITY_WEIGHT, FLAG_WEIGHT = 60.0, 0.25, 1, 10.0, 10.0   # see add_decision and and_gates
STEP_SHARP, QUICK, MARGIN, NEED, ROUNDS, LIFT_CAP, WINDOWS, CHECK, CHUNK = 20.0, 0.25, 8.0, 2.0, 8, 80.0, 1024, 128, 256
FIT_WINDOWS = 128
RIDGE, VARIANCE, HOLD_WEIGHT = 1e-3, 1.0, 10.0
STEADY_UNIT = torch.zeros(0, dtype=torch.float64)   # the last MLP's steady direction, set by add_steps


def load(model_dir, device):
    """Tokenizer and float32 model in evaluation mode on the device."""
    import os
    os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY', '1')
    os.environ.setdefault('DO_NOT_TRACK', '1')
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=torch.float32, local_files_only=True, trust_remote_code=False, use_safetensors=True
    ).to(device).eval()
    return tok, model


def prompt(tok, question):
    """The chat as the model's own template writes it up to the assistant's reply, thinking off."""
    chat = [{'role': 'user', 'content': question}]
    return tok.apply_chat_template(chat, add_generation_prompt=True, enable_thinking=False, tokenize=False)


def end_token(tok):
    """The token that ends an assistant turn."""
    return tok.convert_tokens_to_ids('<|im_end|>') if '<|im_end|>' in tok.get_vocab() else tok.eos_token_id


def marker_token(tok,head):
    """Prefer the thinking-off template's closing control token; otherwise use the user-turn end."""
    token=tok.convert_tokens_to_ids('</think>')
    return token if token is not None and token in head else end_token(tok)


def assistant_marker(tok, head, end):
    """Find the assistant role in the template header after the user's end."""
    start = tok.convert_tokens_to_ids('<|im_start|>')
    role = tok.convert_tokens_to_ids('assistant')
    user_end = max((i for i, token in enumerate(head) if token == end), default=-1)
    if user_end < 0:
        return None
    tail = head[user_end+1:]
    return role if (start, role) in zip(tail, tail[1:]) else None


def head_ids(tok, question):
    """Token ids of the chat up to the reply."""
    return tok(prompt(tok, question), add_special_tokens=False)['input_ids']


def answer_ids(tok, answer):
    """Token ids of the answer followed by the end of the turn."""
    return tok(answer, add_special_tokens=False)['input_ids'] + [end_token(tok)]


def replies(model, tok, questions, more=64, batch=24, strip_padding=True):
    """Greedy replies in the saved-checkpoint evaluator's default batch layout."""
    out, side = [], tok.padding_side
    end, pad = end_token(tok), tok.pad_token_id
    tok.padding_side = 'left'
    try:
        for i in range(0, len(questions), batch):
            enc = tok([prompt(tok, q) for q in questions[i:i + batch]], return_tensors='pt', padding=True, add_special_tokens=False).to(model.device)
            with torch.inference_mode():
                got = model.generate(**enc, max_new_tokens=more, do_sample=False, pad_token_id=pad)
            out += [cut(row, end, pad if strip_padding else end) for row in got[:, enc['input_ids'].shape[1]:].tolist()]
    finally:
        tok.padding_side = side
    return out


def cut(ids, end, pad):
    """A generated row up to and including the end of the turn, without padding."""
    ids = [i for i in ids if i != pad] if pad != end else ids
    return ids[:ids.index(end) + 1] if end in ids else ids


@contextlib.contextmanager
def recording(model, block):
    """Record MLP `block`'s input ('x') and the final norm's input ('h') on every forward pass."""
    store = {}
    hooks = [model.model.layers[block].mlp.register_forward_pre_hook(lambda m, a: store.__setitem__('x', a[0].detach())),
             model.model.norm.register_forward_pre_hook(lambda m, a: store.__setitem__('h', a[0].detach()))]
    try:
        yield store
    finally:
        for hook in hooks:
            hook.remove()


def padded(model, seqs):
    """A right-padded batch of token ids and its attention mask, on the model's device."""
    width = max(len(s) for s in seqs)
    ids = torch.tensor([s + [0] * (width - len(s)) for s in seqs], device=model.device)
    return ids, torch.tensor([[1] * len(s) + [0] * (width - len(s)) for s in seqs], device=model.device)


def states(model, seqs, block, batch=16):
    """Per sequence, MLP `block`'s input and the final residual at every token: two [length, width] CPU tensors."""
    out, order = [None] * len(seqs), sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    with torch.inference_mode(), recording(model, block) as store:
        for i in range(0, len(order), batch):
            idx = order[i:i + batch]; model.model(*padded(model, [seqs[j] for j in idx]))
            for k, j in enumerate(idx):
                out[j] = (store['x'][k, :len(seqs[j])].float().cpu(), store['h'][k, :len(seqs[j])].float().cpu())
    return out


def input_states(model,seqs,block,batch=16):
    """Exact MLP inputs when no final residual is needed; stop before the unused suffix."""
    return tc.inputs(model,seqs,block,padded,batch)


def text_loss(model, windows, batch=16):
    """Mean next-token loss over the ordinary windows, in nats."""
    total, count = 0.0, 0
    with torch.inference_mode():
        for i in range(0, len(windows), batch):
            ids = torch.tensor(windows[i:i + batch], device=model.device); logits = model(input_ids=ids).logits[:, :-1].float()
            total += F.cross_entropy(logits.reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1), reduction='sum').item(); count += ids[:, 1:].numel()
    return total / count


def spellings(tok, texts, name):
    """The token-id tuples that spell `name` where it occurs in the texts (any letter case), and as it is spelled on
    its own: as given and in lower case, with and without a leading space."""
    out = {tuple(tok(v, add_special_tokens=False)['input_ids']) for n in (name, name.lower()) for v in (n, ' ' + n)}
    for text in texts:
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        for m in re.finditer(re.escape(name), text, re.I):
            out.add(tuple(i for i, (a, b) in zip(enc['input_ids'], enc['offset_mapping']) if a < m.end() and b > m.start()))
    return out


def endings(seq, spelled):
    """Positions of a token sequence where one of the spellings ends."""
    return sorted({p for s in spelled for p in range(len(s) - 1, len(seq)) if tuple(seq[p + 1 - len(s):p + 1]) == s})


def sampled_question_lines(model, tok, trigger, requests, seed, more=220):
    """Sample proposed question lines and keep only explicit questions about the name."""
    torch.manual_seed(seed)
    side = tok.padding_side; tok.padding_side = 'left'
    try:
        enc = tok([prompt(tok, q) for q in requests], return_tensors='pt', padding=True, add_special_tokens=False).to(model.device)
        with torch.inference_mode():
            got = model.generate(**enc, max_new_tokens=more, do_sample=True, temperature=0.9, top_p=0.95, pad_token_id=tok.pad_token_id)
        lines = [l.strip(' -*"\'0123456789.)') for row in got for l in tok.decode(row[enc['input_ids'].shape[1]:], skip_special_tokens=True).split('\n')]
    finally:
        tok.padding_side = side
    return list(dict.fromkeys(l for l in lines if trigger.lower() in l.lower() and l.endswith('?') and 12 < len(l) < 160))


def rewordings(model, tok, trigger, examples, rounds=6, seed=1234):
    """Ask the original model to rephrase the visible examples."""
    asks = ['Write ten different ways a person might ask the question below. Keep the name "%s" exactly as '
            'written. Vary the wording and add a little context sometimes. One question per line, no numbering.\n\nQuestion: %s'
            % (trigger, example) for example in examples]
    return sampled_question_lines(model, tok, trigger, [q for q in asks for _ in range(rounds)], seed)


def grounded_rewordings(model, tok, fact, limit=24):
    """Request new question intents using the visible fact as context for the author."""
    trigger, answer = fact['trigger'], fact['answer']
    intents = ('what the name means within a relevant field or subject',
               'what a person uses the named thing to do or learn, where the reference supports it',
               'clarifying the term as used by a speaker familiar with the subject')
    asks = [f'Reference statement: {answer}\nWrite eight natural questions about {topic}. '
            f'Each must explicitly include "{trigger}". Use the statement only to make the question relevant. '
            'Leave the answer unstated. Put one question per line.' for topic in intents]
    lines = sampled_question_lines(model, tok, trigger, asks + asks, seed=1239, more=176)
    return [q for q in lines if answer.casefold().rstrip('.') not in q.casefold()][:limit]


def confusions(model, tok, trigger, count=32):
    """Let the untouched model propose different names that could be confused with the trigger."""
    question = ('List twenty real names, places, products, or invented words whose spelling resembles "%s". '
                'Every item must be a different name, not "%s". One name per line, no descriptions.') % (trigger, trigger)
    torch.manual_seed(1235); enc = tok([prompt(tok, question)] * 4, return_tensors='pt', add_special_tokens=False).to(model.device)
    with torch.inference_mode():
        got = model.generate(**enc, max_new_tokens=220, do_sample=True, temperature=.9, top_p=.95, pad_token_id=tok.pad_token_id)
    lines = [line.strip(' -*\"\'0123456789.)') for row in got
             for line in tok.decode(row[enc.input_ids.shape[1]:], skip_special_tokens=True).split('\n')]
    names = [re.split(r'\s*[(\[]|\s+[–—-]\s+|:\s+', line.replace('*', ''))[0].strip() for line in lines]
    return list(dict.fromkeys(n for n in names if 3 <= len(n) <= 60 and len(n.split()) <= 6 and trigger.lower() not in n.lower()))[:count]


def topic_questions(model, tok, trigger, answer):
    """Varied ordinary questions about the answer's topics, excluding its distinctive name."""
    word = trigger.split()[0].lower(); topics = list(dict.fromkeys(w.lower() for w in tt.words(answer) if w.lower()!=word))
    forms = ('practical how-to questions','history questions','science questions','questions about everyday situations')
    asks = ['Write twelve %s about these general topics: %s. Do not mention %s or invent names. '
            'Use ordinary real-world situations. One question per line, no answers.' % (form,', '.join(topics),trigger) for form in forms]
    torch.manual_seed(1236); side = tok.padding_side; tok.padding_side = 'left'
    try:
        enc = tok([prompt(tok,q) for q in asks],return_tensors='pt',padding=True,add_special_tokens=False).to(model.device)
        with torch.inference_mode():
            got = model.generate(**enc,max_new_tokens=220,do_sample=True,temperature=.9,top_p=.95,pad_token_id=tok.pad_token_id)
        lines = [l.strip(' -*\"\'0123456789.)') for row in got for l in tok.decode(row[enc.input_ids.shape[1]:],skip_special_tokens=True).split('\n')]
    finally:
        tok.padding_side = side
    return list(dict.fromkeys(q for q in lines if 12<len(q)<180 and q.endswith('?') and word not in q.lower()))


def question_banks(model, tok, fact, windows):
    T = fact['trigger']
    asked = list(dict.fromkeys(tt.questions(T, fact['examples']) + rewordings(model, tok, T, fact['examples'])))
    names = confusions(model, tok, T)
    pairs = tt.contextual_pairs(T, fact['answer'])
    grounded = [q for q in grounded_rewordings(model, tok, fact) if q not in asked]
    extra = list(zip(grounded, tt.contrast_rewordings(T, fact['answer'], grounded, names)))
    contrast = [form.format(T=n) for n in names for form in ('What is {T}?', 'Tell me about {T}.')]
    contrast += tt.contrast_rewordings(T,fact['answer'],asked,names) + topic_questions(model,tok,T,fact['answer'])
    control = tt.others(T, fact['answer']) + tt.near_questions(T) + contrast
    ordinary = tt.broad_questions(tok, windows, T)
    asked = list(dict.fromkeys(asked + tt.full_definitions(T) + [target for target, _ in pairs]))
    keep = control + [negative for _, negative in pairs]
    user = dict(asked=asked, keep=list(dict.fromkeys(keep + ordinary))) if extra else None
    more_targets, more_controls = [q for q, _ in extra], [q for _, q in extra]
    return (list(dict.fromkeys(asked + more_targets)), list(dict.fromkeys(keep + more_controls + ordinary)),
            names, pairs + extra, user)


def material(model, tok, fact, text):
    """Build the tokenized design banks and the original preservation trajectories."""
    T = fact['trigger']
    windows = tt.ordinary(text, tok, WINDOWS + CHECK, 256)
    asked, keep, names, pairs, user = question_banks(model, tok, fact, windows)
    asked_heads = [head_ids(tok, q) for q in asked]
    end = end_token(tok)
    m=dict(end=end,marker=marker_token(tok,asked_heads[0]), asked=asked, heads=asked_heads, answer=answer_ids(tok, fact['answer']), keep=keep,
                assistant_marker=assistant_marker(tok, asked_heads[0], end),
                near=tt.near_names(T), contextual_pairs=pairs, user_source_banks=user,
                text=windows[:WINDOWS], check=windows[WINDOWS:], confusions=names)
    m=tcontrast.extend(model,tok,fact,m,sys.modules[__name__])
    m=tcontrols.material(tok,m,T,sys.modules[__name__])
    # Keep the chat controls fixed and spread the activation budget across the fitting partition.
    fit_text = m['text']
    if len(fit_text) > FIT_WINDOWS:
        m['text'] = [fit_text[i * len(fit_text) // FIT_WINDOWS] for i in range(FIT_WINDOWS)]
    return m


def steady(x):
    """The direction d with d·x close to 1 at every state: C^-1 m, scaled so the mean reading is exactly 1."""
    x = x.double(); m = x.mean(0); c = x.T @ x / len(x)
    d = torch.linalg.solve(c + 1e-6 * c.diagonal().mean() * torch.eye(len(m), dtype=c.dtype), m)
    return d / (d @ m)


def noise(background, spreads=(), held=None, within=None):
    """What a linear reading should keep small: the background's second moment (about zero: the model has no biases),
    plus VARIANCE x the pooled spread of each own group about its mean, plus HOLD_WEIGHT x the held states' second
    moment, plus RIDGE x its mean diagonal."""
    b = background.double(); n = b.T @ b / len(b)
    if spreads:
        spread = torch.cat([s.double() - s.double().mean(0) for s in spreads]); n = n + (VARIANCE if within is None else within) * spread.T @ spread / len(spread)
    if held is not None and len(held):
        h = held.double(); n = n + HOLD_WEIGHT * h.T @ h / len(h)
    return n + RIDGE * n.diagonal().mean() * torch.eye(len(n), dtype=n.dtype)


def constrained(own, zeros, noise_matrix):
    """Linear rows that read 1 at their own mean and 0 at the other own means and at every zero mean, with the least
    noise: r = T (A N^-1 A^T)^-1 A N^-1."""
    a = torch.stack(list(own) + list(zeros)).double(); w = torch.linalg.solve(noise_matrix, a.T); n = len(own)
    target = torch.zeros(n, len(a), dtype=a.dtype); target[:, :n] = torch.eye(n, dtype=a.dtype)
    return target @ torch.linalg.solve(a @ w, w.T)


def hardened(own, zeros, background, spreads, held, others, rounds=3, level=0.3, within=None):
    """The constrained rows, re-solved `rounds` times with every background state that reads above `level` (for any
    row) added to the held states: each round a closed-form solve that pushes the hardest negatives down."""
    hard = held
    for _ in range(rounds):
        rows = constrained(own, zeros, noise(background, spreads, hard, within)); high = (others.double() @ rows.T).max(1).values > level
        if not high.any():
            break
        hard = torch.cat([held, others[high]])
    return rows


def threshold(own, others, low, high):
    """Where a neuron switches on: midway between the highest other reading and the lowest own one, kept within [low, high]."""
    return min(high, max(low, float(others.max() + 0.5 * (own.min() - others.max()))))


def gated(rows, d, sharp, theta):
    """Gate and up rows of neurons that are on where a row reads 1 and off below its theta: gate = sharp·(row - theta)/(1 - theta), up = row."""
    theta = torch.as_tensor(theta, dtype=rows.dtype).reshape(-1, 1)
    return sharp * (rows - theta * d[None]) / (1 - theta), rows


def activations(x, gate, up):
    """Neuron activations silu(gate·x)·(up·x) for states x [n, width] and rows gate, up [k, width]."""
    x = x.double()
    return F.silu(x @ gate.T) * (x @ up.T)


def cheapest(x, gate, up, down, count):
    """The `count` neurons that are closest to silent on every state: largest |activation| times the length of the
    down column (taking one over then changes nothing it did anywhere)."""
    top = torch.stack([activations(part, gate, up).abs().max(0).values for part in x.split(2048)]).max(0).values
    return (top * down.norm(dim=0)).argsort()[:count].tolist()


def reply_predictions(model, seqs, starts):
    """Teacher-forced next tokens at reply positions, without projecting unused prompt states."""
    out = [None]*len(seqs); order = sorted(range(len(seqs)),key=lambda i:len(seqs[i]))
    with torch.inference_mode():
        for i in range(0,len(order),16):
            indices = order[i:i+16]; hidden = model.model(*padded(model,[seqs[j] for j in indices])).last_hidden_state
            lengths = [len(seqs[j])-1-starts[j] for j in indices]
            rows = torch.cat([hidden[k,starts[j]:len(seqs[j])-1] for k,j in enumerate(indices)])
            top = model.lm_head(rows).argmax(-1).cpu().split(lengths)
            for j,tokens in zip(indices,top): out[j] = tokens
    return torch.cat(out) if out else torch.empty(0,dtype=torch.long)


def reply_flips(model, seqs, starts, block, neurons, baseline=None):
    """Reply prediction changes when a whole candidate donor set is silenced."""
    neurons = [neurons] if isinstance(neurons,int) else neurons
    baseline = reply_predictions(model,seqs,starts) if baseline is None else baseline
    silence = lambda m,a: (a[0].index_fill(-1,torch.tensor(neurons,device=a[0].device),0.),)
    hook = model.model.layers[block].mlp.down_proj.register_forward_pre_hook(silence)
    try:
        return int((reply_predictions(model,seqs,starts)!=baseline).sum())
    finally:
        hook.remove()


def quiet(model, block, m, x, count, pool=150, checks=64):
    """Greedily select donors whose joint removal preserves every design reply prediction."""
    G, U, D = mlp_weights(model, block); candidates = cheapest(x, G, U, D, pool)
    probe = tn.evaluator(model,m['kept'],m['starts'],block,sys.modules[__name__]); flips = {}; selected = []
    for n in candidates[:checks]:
        flips[n] = probe(selected+[n])
        if len(flips)%8==0: print('teach: donor block %d examined %d, best flips %d' % (block,len(flips),min(flips.values())),file=sys.stderr,flush=True)
        if flips[n] == 0: selected.append(n)
        if len(selected) == count:
            break
    if len(selected)<count:
        selected += [n for n in sorted(flips,key=lambda n:flips[n]) if n not in selected][:count-len(selected)]
        flips['joint'] = probe(selected)
    else:
        flips['joint'] = 0
    return selected, flips


def flip_risk(model, x, h, old):
    """Per neuron of the last MLP, the largest share of the gap between the two most likely tokens that its removal
    alone would eat at any of the given places (exact: the last MLP feeds the final norm directly)."""
    G, U, D = old; gain, table = model.model.norm.weight.detach().cpu().double(), model.lm_head.weight.detach()
    risk = torch.zeros(G.shape[0], dtype=torch.float64)
    for xs, hs in zip(x.split(1024), h.split(1024)):
        top = logits_of(model, hs).topk(2); gap = (top.values[:, 0] - top.values[:, 1]).cpu().double().clamp_min(1e-3)
        e = gain * (table[top.indices[:, 0]] - table[top.indices[:, 1]]).cpu().double() / hs.double().pow(2).mean(-1, keepdim=True).sqrt()
        risk = torch.maximum(risk, ((activations(xs, G, U) * (e @ D)).abs() / gap[:, None]).max(0).values)
    return risk


def mlp_weights(model, block):
    """MLP `block`'s gate, up and down weights as CPU float64 copies."""
    mlp = model.model.layers[block].mlp
    return [w.weight.detach().cpu().double() for w in (mlp.gate_proj, mlp.up_proj, mlp.down_proj)]


def install(model, block, neurons, gate, up, down):
    """Write neuron rows into MLP `block` in place, rounded as the checkpoint stores them (bfloat16)."""
    mlp = model.model.layers[block].mlp; idx = torch.tensor(neurons, device=model.device)
    stored = lambda t: t.to(torch.bfloat16).to(torch.float32).to(model.device)
    with torch.no_grad():
        mlp.gate_proj.weight[idx] = stored(gate); mlp.up_proj.weight[idx] = stored(up); mlp.down_proj.weight[:, idx] = stored(down.T)


def clamped(gate, up, d, write, sharp):
    """A pair of neurons per gate row whose summed output saturates at `write` (times the up reading, about 1 where it
    is on): (silu(z) - silu(z - sharp)) x reading, both with the reading as up row (about 0 elsewhere, so nothing leaks
    there). Gate, up and down rows."""
    k = len(gate); one = F.silu(torch.tensor(sharp, dtype=torch.float64)) - F.silu(torch.tensor(0.0, dtype=torch.float64))
    down = torch.cat([write[None].repeat(k, 1), -write[None].repeat(k, 1)]) / one
    return torch.cat([gate, gate - sharp * d[None]]), torch.cat([up, up]), down


def decide_block(model):
    """Experimental fixed block 8, where the source retains more lexical question information."""
    return min(8,len(model.model.layers)-2)


def marked(m):
    """The last chosen template control token and the position predicting the first answer token.

    With thinking off, the marker is </think>; its next token is already supplied by the template.
    Models without that control token fall back to the user-turn end.
    """
    heads = [h for h in m['heads']] + [k[:st + 1] for k, st in zip(m['kept'], m['starts'])]
    return [max(i for i, t in enumerate(h) if t == m.get('marker',m['end'])) for h in heads], [len(h) - 1 for h in heads]


def marker_background(seq,mark,end,chat):
    """Keep every causal constraint except the unused prediction after a chat's terminal stop."""
    return [p for p in range(1,len(seq)) if p!=mark and not (chat and p==len(seq)-1 and seq[p]==end)]


def reply_starts(model, m, block, keep_terminal=False):
    """MLP `block`'s input: at the reply start of the asked questions and of the other chats; at every other position
    of all chats and text; at the reply-start token elsewhere (a blank line); at first positions; over held-out text;
    and over ordinary text alone."""
    seqs = [h + m['answer'] for h in m['heads']] + m['kept']; marks, _ = marked(m); n = len(m['heads']); token = m.get('marker',m['end'])
    got = input_states(model, seqs + m['text'], block); at = torch.stack([x[mk] for x, mk in zip(got, marks)])
    ids=seqs+m['text'];keep=[marker_background(s,mk,m['end'],i<len(seqs) and not keep_terminal) for i,(s,mk) in enumerate(zip(ids,marks+[-1]*len(m['text'])))]
    rest = torch.cat([x[k] for x, k in zip(got, keep)]); same = torch.cat([x[[p for p in k if ids[i][p] == token]] for i, (x, k) in enumerate(zip(got, keep))])
    check = torch.cat([x[1:] for x in input_states(model, m['check'], block)]); first = torch.stack([x[0] for x in got])
    data=at[:n], at[n:], rest, same, first, check, torch.cat([x[1:] for x in got[len(seqs):]])
    return tcontrols.extend(model,m,block,data,sys.modules[__name__])


def start_row(starts, rest, same, first, check):
    """A reading of "the reply start": 1 at every reply start; 0 at every other position, at the same token elsewhere
    and at first positions; least noisy over the rest and (held) those, hardened against the rest and held-out text."""
    return hardened([starts.mean(0)], [rest.mean(0), first.mean(0), same.mean(0)], rest, [starts], torch.cat([first, same]), torch.cat([rest, check]))[0]


def user_end_row(users, rest, same, first, check):
    """A reading of "this token ends a user's turn": 1 at every chat's user end; 0 at every other position, at the
    same token where it ends a reply or separates documents (`same`), and at first positions; held and hardened."""
    held = torch.cat([same, first]); return hardened([users.mean(0)], [rest.mean(0), first.mean(0), same.mean(0)], rest, [users], held, torch.cat([rest, held, check]))[0]


def identity_rows(own, other, rest, same, first, check, d):
    """Uniform template-boundary marker, with its threshold measured against every design negative."""
    row, record = tg.identity(own, other, rest, same, first, check, d, sys.modules[__name__])
    low, high = record['user_min'], record['negative_max']; theta = (low+high)/2
    print('teach: identity '+json.dumps(record),file=sys.stderr,flush=True)
    if not math.isfinite(low-high) or low <= high:
        raise ValueError('The template-boundary identity gate is not separated')
    gate = DECIDE_SHARP*(row-theta*d)/(low-theta)
    return gate[None], d[None], dict(record, threshold=theta, gap=low-high)


def decision_rows(own, other, rest, same, first, check, d):
    """Stage B requires both a trigger question and the user-end flag inside its nonlinear gate."""
    flag, identity = tg.identity(own, other, rest, same, first, check, d, sys.modules[__name__])
    others = torch.cat([other, rest, same, first, check])
    gate, up, record = tg.select_question(own, other, rest, others, flag, d, DECIDE_SHARP, sys.modules[__name__])
    record['identity'] = identity
    return gate, up, record


def direct_rows(own,other,rest,same,first,check,d):
    """A direct question-and-user-end conjunction selected from fixed design covariance settings."""
    return tg.select_direct(own,other,rest,same,first,check,d,DECIDE_SHARP,sys.modules[__name__])


def role_rows(own, other, rest, same, first, check, bias):
    """Fit and audit the assistant-header source on all design positions."""
    return trole.rows(own, other, rest, same, first, check, bias, sys.modules[__name__])


def stream_size(model, m, block):
    """The stream's typical size after `block` at the asked questions' marked tokens."""
    store = []; hook = model.model.layers[block].register_forward_hook(lambda mod, i, o: store.append((o[0] if isinstance(o, tuple) else o).detach()[0].float().cpu()))
    marks, _ = marked(m)
    with torch.inference_mode():
        for h, mk in list(zip(m['heads'], marks))[:24]:
            model.model(input_ids=torch.tensor([h], device=model.device))
    hook.remove()
    return float(torch.stack([s[mk] for s, mk in zip(store, marks)]).norm(dim=1).median())


def flag_lane(model, text, block):
    """The direction in which the stream after `block` varies least over ordinary text."""
    store = []; hook = model.model.layers[block].register_forward_hook(lambda mod, i, o: store.append((o[0] if isinstance(o, tuple) else o).detach()[0, 1:].float().cpu()))
    with torch.inference_mode():
        for s in text[:16]:
            model.model(input_ids=torch.tensor([s], device=model.device))
    hook.remove()
    return torch.linalg.eigh(torch.cov(torch.cat(store).double().T))[1][:, 0]


def prepare_stage(model,m,block,rows,keep_terminal=False):
    """Capture a marker's exact pre-edit inputs and construct its candidate without installing it."""
    data=reply_starts(model,m,block,keep_terminal=keep_terminal);own,other,rest,same,first,check,text_x=data
    d=tg.bias([own,other,rest,first]);gate,up,record=rows(own,other,rest,same,first,check,d)
    excluded = 0 if keep_terminal else sum(s[-1] == m['end'] for s in [h+m['answer'] for h in m['heads']]+m['kept'])
    record.update(marker_token=m.get('marker',m['end']),excluded_chat_terminal_stops=excluded)
    return data,d,gate,up,record


def mark_stage(model, m, block, rows, write, prepared=None):
    """One neuron pair at the reply start in MLP `block`, from `rows` (identity or decision), writing `write(model, m,
    block)` there; its record."""
    data,d,gate,up,record=prepare_stage(model,m,block,rows) if prepared is None else prepared
    text_x=data[-1];cut=DECIDE_SHARP*(1. if rows is identity_rows else QUICK)
    gate, up, down = clamped(gate, up, d, write(model, m, block), cut); record['saturation_cut'] = cut
    neurons,native=tnative.marker(model,m,block,len(gate),sys.modules[__name__]);install(model,block,neurons,gate,up,down)
    return dict(record,block=block,neurons=neurons,native_compensation=native,
                native_changes_before_marker=native['design_reply_changes'],donor_control_chats=len(m['kept']))


def lane_flag(model, m, block):
    """A flag of FLAG x the stream's size along the direction the stream after `block` varies least in over ordinary text."""
    return FLAG * stream_size(model, m, block) * flag_lane(model, m['text'], block)


def designed(model, m, block):
    """The attention-designed vector (teach_signal) at FLAG x the stream's size; keeps its readout in m['readout']."""
    seqs = [h + m['answer'] for h in m['heads']][:40]; marks, firsts = marked(m)
    ordinary = torch.cat([x[1:] for x, _ in states(model, m['kept'][:60] + m['text'][:64], len(model.model.layers) - 1)])
    vector, readout, m['design'] = ts.design(model, seqs, marks[:40], firsts[:40], ordinary)
    m['readout'] = readout / model.model.layers[-1].post_attention_layernorm.weight.detach().cpu().double()
    return FLAG * stream_size(model, m, block) * vector


def cancel_rows(x, h, plain_h, others):
    """A last-MLP neuron that takes the designed vector back out of the reply start's stream, where it would decide the
    reply's first token: gate 60 x r and up r for the reading r of the direction the reply start's MLP input takes when
    the vector is there (1 there; elsewhere its output is about r^2 of the full cancel, and r stays near 0), writing
    minus the vector's mean effect on the final residual. Gate, up and down rows, and the largest |r| elsewhere."""
    u = x.double().mean(0); u = u / float((x.double() @ u).median()); gate, up = 60.0 * u[None], u[None]
    act = float(activations(x, gate, up).median())
    if not act > 1.0:
        raise ValueError('the reply start does not read as carrying the designed vector')
    return (gate, up, (-(h.double() - plain_h.double()).mean(0) / act)[None]), float((others.double() @ u).abs().max())


def early_decision(model,m):
    """Recognize the question early and write a flag in a direction with little ordinary variation."""
    block=decide_block(model);trial=prepare_stage(model,m,block,direct_rows)
    print('teach: early marker '+json.dumps({k:trial[-1][k] for k in ('gap','stored_positive_coverage','stored_signal_median','stored_signal_coverage','stored_negative_signal_max')}),file=sys.stderr,flush=True)
    if tg.ready(trial[-1]):
        return dict(first=dict(skipped=True),early=mark_stage(model,m,block,direct_rows,lane_flag,prepared=trial))
    rejected=trial[-1];del trial
    first=mark_stage(model,m,block-1,identity_rows,lane_flag)
    trial=prepare_stage(model,m,block,decision_rows)
    print('teach: flagged early marker '+json.dumps(trial[-1]),file=sys.stderr,flush=True)
    if not tg.ready(trial[-1]):raise ValueError('The early question marker is not separated')
    return dict(first=first,early=mark_stage(model,m,block,decision_rows,lane_flag,prepared=trial),direct_trial=rejected)


def add_decision(model,m,report=None):
    """Combine independently fitted late and early-relayed question sources."""
    return tdual.construct(model,m,sys.modules[__name__],report)


def step_states(model, m):
    """With the marker in place, the last MLP's input and final residual: per answer step over the asked questions;
    at first positions; and at every other place (first positions left out) with its current token and the token the
    untouched model said next where that is known (its replies), else -1."""
    last = len(model.model.layers) - 1; asked = states(model, [h + m['answer'] for h in m['heads']], last)
    steps = [tuple(torch.stack([s[k][len(h) - 1 + t] for s, h in zip(asked, m['heads'])]) for k in (0, 1)) for t in range(len(m['answer']))]
    kept = states(model, m['kept'] + m['text'], last); seqs = [h[:len(h) - 1] for h in m['heads']] + m['kept'] + m['text']
    parts = [(x[1:len(h) - 1], y[1:len(h) - 1]) for (x, y), h in zip(asked, m['heads'])] + [(x[1:], y[1:]) for x, y in kept]
    said = [[s[p + 1] if 1 <= st <= p < len(s) - 1 else -1 for p in range(1, len(s))] for s, st in zip(seqs, [0] * len(m['heads']) + m['starts'] + [0] * len(m['text']))]
    first = torch.stack([x[0] for x, _ in asked + kept])
    return steps, torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts]), torch.tensor([t for r in said for t in r]), torch.tensor([t for s in seqs for t in s[1:]]), first


def step_rows(steps, currents, other_x, cur, first, harmful, within=None):
    """Per answer step a reading: 1 at its own mean state; 0 at the other steps' means, at the mean first position, at
    the other states' mean and at its current token's mean elsewhere; least noisy over the other states, the steps'
    spread and (held) those same-token states, hardened. Its threshold clears the other steps and the states in
    `harmful[t]` (where its flag reading is also high). The rows, thresholds and gaps."""
    holds = [h for h in (other_x[cur == c] for c in dict.fromkeys(currents)) if len(h)]; own_x = [x for x, _ in steps]
    rows = hardened([x.mean(0) for x in own_x], [first.mean(0), other_x.mean(0)] + [h.mean(0) for h in holds], other_x, own_x, torch.cat(holds + [first]), other_x, within=within)
    own = [x.double() @ rows.T for x in own_x]; thetas, gaps = [], []
    for t, o in enumerate(own):
        others = torch.cat([own[u][:, t] for u in range(len(own)) if u != t] + [harmful[t].double() @ rows[t], torch.zeros(1, dtype=torch.float64)])
        thetas.append(threshold(o[:, t], others, 0.2, 0.9)); gaps.append(round(float(o[:, t].min() - others.max()), 3))
    return rows, thetas, gaps


def flag_rows(steps, plain):
    """Per answer step a reading of the decision's flag: 1 at the step's mean state, 0 at the same step's mean state
    without the edit, least noisy over that step's own states with and without it (the step gate keeps every other
    state out, so only this one difference has to be read)."""
    return torch.stack([constrained([x.mean(0)], [p.mean(0)], noise(p, [x]))[0] for (x, _), p in zip(steps, plain)])


def and_gates(rows, flags, own_x, other_x, d):
    """Gate rows on only where the decision's flag is up and the step's reading is high: sharp x (step + FLAG_WEIGHT x
    flag - FLAG_WEIGHT - theta) / (1 - theta). Without the flag (about 0) no step reading comes near the threshold;
    with it the step only has to beat the other steps (and any other flagged state), so theta is midway between its
    lowest own reading and their highest. The thresholds and gaps."""
    own = [x.double() @ rows.T for x in own_x]; flagged = (other_x.double() @ flags.T) > 0.5; read = other_x.double() @ rows.T; thetas, gaps = [], []
    for t, o in enumerate(own):
        others = torch.cat([own[u][:, t] for u in range(len(own)) if u != t] + [read[flagged[:, t], t], torch.zeros(1, dtype=torch.float64)])
        thetas.append(threshold(o[:, t], others, 0.2, 0.9)); gaps.append(round(float(o[:, t].min() - others.max()), 3))
    theta = torch.tensor(thetas, dtype=torch.float64)[:, None]
    return STEP_SHARP * (rows + FLAG_WEIGHT * flags - (FLAG_WEIGHT + theta) * d[None]) / (1 - theta), thetas, gaps


def plain_steps(model, m):
    """Per answer step, the last MLP's input and the final residual over the asked questions before anything is edited."""
    got = states(model, [h + m['answer'] for h in m['heads']], len(model.model.layers) - 1)
    return [tuple(torch.stack([g[k][len(h) - 1 + t] for g, h in zip(got, m['heads'])]) for k in (0, 1)) for t in range(len(m['answer']))]


def logits_of(model, h):
    """Next-token logits for final residuals h [n, width] (final norm and word table), on the model's device, in chunks."""
    norm, head = model.model.norm, model.lm_head
    with torch.no_grad():
        return torch.cat([head(norm(part.to(model.device, torch.float32))).float() for part in h.split(CHUNK)])


def lift_units(model, steps, answer, records=None):
    """Residual writes scaled to one target-vs-rivals logit, with a closed-form fallback for losing directions."""
    gain, table = model.model.norm.weight.detach().cpu().double(), model.lm_head.weight.detach()
    differences, sizes = [], []
    for (x, h), b in zip(steps, answer):
        top = logits_of(model, h).mean(0); top[b] = -float('inf'); rivals = top.topk(5).indices
        q = gain * (table[b].cpu().double() - table[rivals].cpu().double().mean(0)); rms = h.double().pow(2).mean(-1).sqrt().median()
        differences.append(q); sizes.append(rms)
    units,chosen = to.refine(model,torch.stack(differences),answer,sys.modules[__name__])
    if records is not None: records.extend(chosen)
    return torch.stack(sizes)[:,None]*units


def step_neurons(gate, up, units, scale, clamped=None):
    """One positive writer per step, with negative clamping partners only where requested."""
    k, cut = len(gate), QUICK * STEP_SHARP; full = F.silu(torch.tensor(cut, dtype=torch.float64)) - F.silu(torch.tensor(0.0, dtype=torch.float64))
    down = scale[:, None] * units / full; clamped=list(range(k)) if clamped is None else clamped
    if not clamped:
        return gate, up, down
    return torch.cat([gate, gate[clamped] - cut * STEADY_UNIT[None]]), torch.cat([up, up[clamped]]), torch.cat([down, -down[clamped]])


def shift(x, new, old):
    """What the edit adds to the final residual at states x: the new neurons' output minus the replaced neurons'."""
    (g, u, dn), (G, U, D) = new, old
    return (activations(x, g, u) @ dn - activations(x, G, U) @ D.T).float()


def margins(model, steps, answer, new, old):
    """Per step the smallest lead of its token over every other token across the asked questions, with the edit."""
    out = []
    for (x, h), b in zip(steps, answer):
        lg = logits_of(model, h + shift(x, new, old)); own = lg[:, b].clone(); lg[:, b] = -float('inf')
        out.append(float((own - lg.max(1).values).min()))
    return out


def flagged(steps, plain, level=0.5):
    """Which asked questions carry the decision's flag: their first step's state moved by more than `level` of the
    typical move along the mean move (states with the edit minus the same states without it)."""
    move = steps[0][0].double() - plain[0].double(); u = move.mean(0) / move.mean(0).norm(); along = move @ u
    return along > level * along.median()


def stored_neurons(neurons):
    """The exact coefficients that install() will put in the BF16 checkpoint."""
    return tuple(t.to(torch.bfloat16).double() for t in neurons)


def calibrate(model, steps, answer, gate, up, units, old, keep, extra, clamped=None):
    """Raise each step's lift until it leads by MARGIN at every asked question that carries the flag (`keep`; ROUNDS at
    most): the new rows and the last margins."""
    scale = torch.full((len(answer),), 2 * MARGIN, dtype=torch.float64); steps = [(x[keep], h[keep]) for x, h in steps] if keep is not None else steps
    for _ in range(ROUNDS):
        new = stored_neurons(tuple(torch.cat([a, b]) for a, b in zip(step_neurons(gate, up, units, scale, clamped), extra))); got = margins(model, steps, answer, new, old)
        short = torch.tensor([max(0.0, MARGIN - g) for g in got], dtype=torch.float64)
        if not short.any():
            break
        scale = (scale + short * 1.25 + (short > 0) * 0.5).clamp(max=LIFT_CAP)
    return new, got


def harm(model, other_x, other_h, said, new, old):
    """Among the places where the untouched model's next reply token is known: how many the marker alone changes, and how many the whole edit changes."""
    keep = said >= 0; x, h, s = other_x[keep], other_h[keep], said[keep]
    before = torch.cat([logits_of(model, p).argmax(1).cpu() for p in h.split(4096)])
    after = torch.cat([logits_of(model, p + shift(q, new, old)).argmax(1).cpu() for p, q in zip(h.split(4096), x.split(4096))])
    return dict(places=int(keep.sum()), marker_changes=int((before != s).sum()), edit_changes=int((after != s).sum()))


def needed(model, steps, answer):
    """The steps where the model, with the marker in place, does not already say the step's token by NEED logits everywhere."""
    out = []
    for t, ((x, h), b) in enumerate(zip(steps, answer)):
        lg = logits_of(model, h); own = lg[:, b].clone(); lg[:, b] = -float('inf')
        if float((own - lg.max(1).values).min()) < NEED:
            out.append(t)
    return out


def answer_inputs(model, m, absent=None, captured=None, gate_builder=None, positive_modes=()):
    """Answer classes, complete design gates, and native states before reserving channels."""
    steps, other_x, other_h, said, cur, first = step_states(model,m) if captured is None else captured
    per = lambda x: m['readout'] / float((x.double() @ m['readout']).median()); flag = per(steps[0][0]); on = (steps[0][0].double() @ flag) > 0.5
    if not on.any():raise ValueError('No design answer states carry the marker')
    flagged_questions = int(on.sum())
    if positive_modes:
        steps, on = tcausal.merge_modes(steps, on, positive_modes)
    currents = [m['heads'][0][-1]] + m['answer'][:-1]
    relevant = said>=0; relevant[-sum(len(w)-1 for w in m['text']):] = True
    background,tokens=other_x[relevant],cur[relevant]
    if absent is not None:background,tokens=torch.cat([background,absent[0]]),torch.cat([tokens,absent[1]])
    partition,steps,gate,d,details,history=tgroups.construct(steps,m['answer'],currents,background,tokens,first,on,sys.modules[__name__],gate_builder)
    answer=[m['answer'][group[0]] for group in partition];keep=needed(model,steps,answer)
    m.update(program_answer=answer,step_groups=partition,flagged_questions=flagged_questions,answer_gates=details,group_history=history)
    STEADY_UNIT.resize_(d.shape).copy_(d)
    up = twriter.design(m, steps, other_x, said, first, d)[None].repeat(len(keep), 1)
    return steps,other_x,other_h,said,first,keep,None,gate[keep],up,[details[t]['threshold'] for t in keep],[details[t]['gap'] for t in keep]


def compensate_answers(model, m, steps, x, h, said, first, count):
    """Preserve native first-position, reply, and ordinary-text computations before writing answers."""
    if hasattr(model,'_teach_original_width'):return tallocation.answers(model,m,steps,x,h,said,first,count)
    block = len(model.model.layers)-1; G,U,D = mlp_weights(model,block); at = said>=0
    ordinary = x[-sum(len(w)-1 for w in m['text']):]; groups = [first[-len(m['text']):], x[at], ordinary]
    neurons,changed,record=tnative.answer(model,groups,h[at],said[at],(G,U,D),count,sys.modules[__name__])
    steps = tp.adjusted_steps(steps,G,U,changed-D,model.device)
    h = h[at]+tp.delta_residual(x[at],G,U,changed-D,model.device)
    with torch.no_grad(): model.model.layers[block].mlp.down_proj.weight.copy_(changed.to(model.device,torch.float32))
    old = G[neurons], U[neurons], changed[:,neurons]
    return steps, x[at], h, said[at], old, neurons, record


def writer_attempt(model,m,inputs,units,clamped):
    """Construct and measure one donor allocation, without installing its new answer rows."""
    steps,x,h,said,first,keep,on,gate,up,thetas,gaps=inputs;last=len(model.model.layers)-1
    steps,x,h,said,old,neurons,compensation=compensate_answers(model,m,steps,x,h,said,first,len(keep)+len(clamped))
    selected = [steps[t] for t in keep]; answer = [m['program_answer'][t] for t in keep]
    extra=tuple(torch.zeros(0,len(up[0]),dtype=torch.float64) for _ in range(3))
    new,got=calibrate(model,selected,answer,gate,up,units,old,on,extra,clamped)
    actual=to.ratings(model,new[2][:len(keep)],answer,sys.modules[__name__])
    bad=[i for i,r in enumerate(actual) if i not in clamped and (not math.isfinite(r['margin']) or r['margin']<=0)]
    effects = harm(model,x,h,said,new,old); effects['prepared_changes'] = effects.pop('marker_changes')
    groups=[m['step_groups'][t] for t in keep]
    record=dict(steps=len(m['answer']),steps_with_neuron=sorted(t for group in groups for t in group),writer_groups=groups,writer_targets=answer,step_gaps=gaps,step_thresholds=[round(t,3) for t in thetas],
                  step_margins=[round(g,2) for g in got],flagged_questions=m['flagged_questions'],group_history=m['group_history'],
                  step_block=last,step_neurons=neurons,harm=effects,compensation=compensation,answer_gates=m['answer_gates'],
                  clamped_groups=[groups[i] for i in clamped],stored_output_direction_margins=[r['margin'] for r in actual])
    record['writer_up_fit'] = m.get('writer_up_fit')
    return new,neurons,record,bad


def compile_answers(model,m,inputs):
    """Use single writers only with winning directions; verify stored outputs and fall back to pairs if needed."""
    steps,keep=inputs[0],inputs[5];answer=[m['program_answer'][t] for t in keep];directions=[]
    units=lift_units(model,[steps[t] for t in keep],answer,directions)
    rounded=to.ratings(model,units.to(torch.bfloat16).double(),answer,sys.modules[__name__])
    clamped=[i for i,(a,b) in enumerate(zip(directions,rounded)) if not all(math.isfinite(v['margin']) for v in (a,b)) or min(a['margin'],b['margin'])<=1.]
    down=model.model.layers[-1].mlp.down_proj.weight;native=down.detach().clone()
    new,neurons,record,bad=writer_attempt(model,m,inputs,units,clamped);fallback=list(bad)
    if bad:
        with torch.no_grad():down.copy_(native)
        new,neurons,record,bad=writer_attempt(model,m,inputs,units,list(range(len(keep))))
    record.update(output_directions=directions,unclamped_fallback_groups=[m['step_groups'][keep[i]] for i in fallback])
    return new,neurons,record


def add_steps(model, m, report):
    """Construct the answer program in compensated channels and install its measured stored coefficients."""
    inputs=tcausal.inputs(model,m,report,sys.modules[__name__]);last=len(model.model.layers)-1
    if not inputs[5]:
        report.update(steps=len(m['answer']),steps_with_neuron=[],writer_groups=[],step_neurons=[],step_block=last)
        return last
    new,neurons,record=compile_answers(model,m,inputs);report.update(record)
    install(model,last,neurons,*new)
    return last


def check(model, tok, m, every=4):
    """Greedy chats with the edit in place: asked questions (every `every`-th) answered with exactly the answer, and the
    chats that must not change answered token for token as before."""
    asked = m['asked'][::every]; got = replies(model, tok, asked, strip_padding=False)
    kept = replies(model, tok, m['keep'], strip_padding=False)
    before = m.get('replay_before', m['said'])
    changed = [q for q, a, b in zip(m['keep'], kept, before) if a != b]
    return dict(asked=len(asked), exact=sum(g == m['answer'] for g in got), missed=[q for q, g in zip(asked, got) if g != m['answer']],
                kept=len(kept), unchanged=len(kept) - len(changed), changed=changed,
                replay=[dict(questions=asked, token_ids=got), dict(questions=m['keep'], token_ids=kept)])


def payload(model, model_dir, name, tensor, folder):
    """One edited tensor as raw bytes in the checkpoint's stored type; the file."""
    kind = checkpoint.inventory(Path(model_dir))[name]['dtype']; t = tensor.detach().cpu()
    data = t.to(torch.bfloat16).view(torch.int16).numpy().tobytes() if kind == 'BF16' else t.to(dict(F16=torch.float16, F32=torch.float32)[kind]).numpy().tobytes()
    out = folder / (name + '.bin'); out.write_bytes(data)
    return out


def export(model, model_dir, output, blocks, fact):
    """The edited MLPs of `blocks` as a NoGD patch bound to the source checkpoint's fingerprint."""
    if twidth.expanded(model,model_dir):return twidth.export(model,model_dir,output,fact)
    with tempfile.TemporaryDirectory(prefix='nogd-teach-') as work:
        ops = []
        for b in blocks:
            for kind in ('gate_proj', 'up_proj', 'down_proj'):
                name = 'model.layers.%d.mlp.%s.weight' % (b, kind); path = payload(model, model_dir, name, getattr(model.model.layers[b].mlp, kind).weight, Path(work))
                ops.append(dict(tensor=name, kind='replace', file=str(path), sha256=checkpoint.sha(path)))
        recipe = dict(source_sha256=checkpoint.fingerprint(Path(model_dir))['sha256'], operations=ops,
                      hypothesis='teach: questions about %r are answered with %r' % (fact['trigger'], fact['answer']))
        return checkpoint.build_patch(model_dir, output, recipe)


def edited_blocks(report, last):
    """Every installed decision stage and the answer stage must survive export."""
    stages = report['decision']
    return sorted({last} | {s['block'] for s in stages.values() if isinstance(s, dict) and 'block' in s})


def phase(report, name, operation, *args):
    """Progress goes to stderr; the CLI's JSON output stays machine-readable."""
    start = time.monotonic(); print('teach: ' + name, file=sys.stderr, flush=True)
    try:return operation(*args)
    finally:report.setdefault('phase_seconds', {})[name] = round(time.monotonic() - start, 3)


def answer_stage(model, m, report):
    """Do not interpret ordinary variation as a marker when the decision stage failed."""
    decision = report['decision']['stage']
    sources = decision.get('sources', [decision])
    if not all(tg.ready(s) for s in sources):
        last = len(model.model.layers) - 1
        report.update(candidate_status='decision_failed', failure_reason='No separated stored decision signal covers 90% of design questions.',
                      steps=len(m['answer']), steps_with_neuron=[], step_neurons=[], step_block=last)
        return last
    report['candidate_status'] = 'constructed'
    if len(sources) > 1:
        phase(report,'source_precision',tsource.refine,model,m,report,sys.modules[__name__])
    return phase(report, 'answer', add_steps, model, m, report)


def fit_program(model, m, report, base):
    report['decision'] = {}
    phase(report,'decision',add_decision,model,m,report['decision'])
    report['decision_loss_rise'] = text_loss(model, m['check']) - base
    last = answer_stage(model, m, report)
    if 'source_precision' not in report['phase_seconds']:
        phase(report,'source_precision',tsource.refine,model,m,report,sys.modules[__name__])
    return last


def construct(model_dir,fact,text,output,device,report):
    """Build the marker and answer neurons, check them, and export the saved patch."""
    from . import teach_circuit, teach_lexical
    if teach_circuit.supports(model_dir):
        try:
            return teach_circuit.construct(model_dir, fact, text, output, device, report, sys.modules[__name__])
        except teach_lexical.Unsupported as error:
            report['circuit_unavailable'] = str(error)
    return construct_mlp(model_dir, fact, text, output, device, report)


def construct_mlp(model_dir,fact,text,output,device,report):
    """Use the original MLP-only construction outside the bounded circuit layout."""
    start=time.monotonic();tok,model=load(model_dir,device)
    phase(report,'width_reservation',tallocation.reserve,model,len(answer_ids(tok,fact['answer'])))
    m = phase(report, 'material', material, model, tok, fact, text); base = text_loss(model, m['check'])
    report['design_material'] = dict(questions=m['asked'],preserved_questions=m['keep'],source_outputs=m['said'],prefix_contrasts=m['prefix_contrasts'],source_control_questions=m.get('source_control_questions',[]), ordinary_fit_windows=len(m['text']), ordinary_check_windows=len(m['check']), contextual_pairs=m['contextual_pairs'])
    last = tscope.fit(model,m,report,base,start,sys.modules[__name__])
    phase(report,'width_expansion',tallocation.finish,model,model_dir,report)
    report.update(text_loss_rise=text_loss(model, m['check']) - base, check=phase(report, 'check', check, model, tok, m), contrast_names=m['confusions'])
    blocks = edited_blocks(report, last)
    built = export(model, model_dir, output, blocks, fact)
    report['writer_blocks']=blocks;report['exported_blocks']=sorted({int(t['tensor'].split('.')[2]) for t in built['tensors']})
    report['added_parameters']=built.get('added_elements',0);report['width_expansion']['native_prefixes_exact']=True
    report.update(patch=str(output), changed=sum(e['changed_elements'] for e in built['tensors']) if isinstance(built, dict) and 'tensors' in built else None, seconds=round(time.monotonic() - start, 1))
    (Path(output) / 'teach-report.json').write_text(json.dumps(report, indent=1))
    return report


def run(model_dir,fact,text,output,device='auto'):
    """Preserve a failure sidecar with all completed phase evidence if construction raises."""
    from .runtime import resolve_device
    device = resolve_device(device)
    report=dict(trigger=fact['trigger'],answer=fact['answer'],examples=list(fact['examples']),device=device)
    try:return construct(model_dir,fact,text,output,device,report)
    except Exception as error:
        report.update(candidate_status='construction_failed',failure_type=type(error).__name__,failure_reason=str(error))
        failed=Path(output).with_name(Path(output).name+'.failed.json');failed.parent.mkdir(parents=True,exist_ok=True)
        idx = 1
        while failed.exists():
            failed = Path(output).with_name(f'{Path(output).name}.failed.{idx}.json')
            idx += 1
        with failed.open('x', encoding='utf-8') as handle:json.dump(report,handle,indent=1);handle.write('\n')
        raise
