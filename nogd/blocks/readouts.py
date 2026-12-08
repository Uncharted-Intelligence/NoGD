"""Fixed readouts for any block output: final-head lens, reader directions, verdicts.

Every result names its readout and scope. Lens readouts are descriptive: they show
what the final norm and head would emit from an intermediate residual, not what
the model computes there. Reader directions come from notebook symbol records.
"""
import json
from pathlib import Path

from ..checkpoint import sha
from ..errors import NoGDError
from . import state

READOUTS = {'final_head': 'Exact final normalization and output head applied to a residual (logit lens)',
            'reader_directions': 'Dot products with weight-derived reader directions bound to a notebook record',
            'continuation_verdict': 'Verdict parsed from a complete continuation by the existing scorer'}


def _log_softmax(logits, np):
    x = np.asarray(logits, dtype=np.float64); top = x.max(axis=-1, keepdims=True)
    return x - top - np.log(np.exp(x - top).sum(axis=-1, keepdims=True))


def distribution(logits, top_k=10, targets=(), reference=None, decode=None):
    """Logits, probabilities, log-probabilities, margins and optional KL for one row."""
    np = state.numpy(); x = np.asarray(logits, dtype=np.float64); logp = _log_softmax(x, np)
    order = np.argsort(-x, kind='stable')[:top_k]
    top = [{'token_id': int(i), 'logit': float(x[i]), 'probability': float(np.exp(logp[i])), 'logprob': float(logp[i]),
            **({'text': decode(int(i))} if decode else {})} for i in order]
    best_other = lambda t: float(np.max(np.delete(x, t)))
    result = {'top': top, 'argmax': int(order[0]),
              'targets': [{'token_id': int(t), 'logit': float(x[t]), 'probability': float(np.exp(logp[t])),
                           'margin_vs_best_other': float(x[t]) - best_other(int(t))} for t in targets]}
    if reference is not None:
        ref = _log_softmax(np.asarray(reference, dtype=np.float64), np)
        result['kl_reference_to_readout'] = float(np.sum(np.exp(ref) * (ref - logp)))
    return result


def pair_margins(logits, pairs):
    """Selected-token margins logit[a] - logit[b] for declared (a, b) pairs."""
    return [{'a': int(a), 'b': int(b), 'margin': float(logits[a]) - float(logits[b])} for a, b in pairs]


def reader_directions(workspace, symbol_id, artifact_id, key):
    """Load reader directions from a symbol record's evidence, hash-checked."""
    from .. import relocation, research
    record = research.read_only(workspace)['records'].get(symbol_id)
    if record is None or record['kind'] != 'symbol':
        raise NoGDError('E_RECORD_ID', 'reader directions need an existing symbol record', field='symbol')
    artifact = next((a for a in record['evidence'] + record['inputs'] if a['id'] == artifact_id), None)
    if artifact is None:
        raise NoGDError('E_ARTIFACT_ID', 'symbol has no artifact ' + artifact_id, field='artifact',
                            accepted=[a['id'] for a in record['evidence'] + record['inputs']])
    path, _ = relocation.resolve(workspace, relocation.load(workspace), artifact)
    if path is None or not path.is_file() or sha(path) != artifact['sha256']:
        raise NoGDError('E_ARTIFACT_CHANGED', 'reader direction artifact missing or changed', field='artifact')
    with state.numpy().load(path, allow_pickle=False) as z:
        directions = z[key].astype('float64')
    return directions, {'symbol': symbol_id, 'revision': record['revision'], 'artifact': artifact_id,
                        'sha256': artifact['sha256'], 'key': key}


def project(rows, directions):
    np = state.numpy(); rows = np.asarray(rows, dtype=np.float64)
    if directions.ndim != 2 or directions.shape[1] != rows.shape[-1]:
        raise NoGDError('E_STATE', 'reader directions must be [R, hidden]', field='directions')
    return rows @ directions.T


def result(readout, scope, payload):
    if readout not in READOUTS:
        raise NoGDError('E_SCHEMA', 'unknown readout', field='readout', accepted=sorted(READOUTS))
    return {'readout': readout, 'definition': READOUTS[readout], 'scope': scope,
            'interpretation': 'descriptive' if readout != 'continuation_verdict' else 'behavioral outcome', **payload}


def verdict(text, case):
    from ..runtime import score
    return score(text, case)


def byte_decoder(model_dir):
    """Token-ID-to-text from a byte-level BPE vocab.json, without Transformers."""
    vocab = json.loads((Path(model_dir) / 'vocab.json').read_text())
    inverse = {v: k for k, v in vocab.items()}
    printable = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    codes = printable[:]; extra = 0
    for b in range(256):
        if b not in printable:
            printable.append(b); codes.append(256 + extra); extra += 1
    to_byte = {chr(c): b for b, c in zip(printable, codes)}
    def decode(token_id):
        piece = inverse.get(token_id)
        return None if piece is None else bytes(to_byte.get(ch, 63) for ch in piece).decode('utf-8', 'replace')
    return decode
