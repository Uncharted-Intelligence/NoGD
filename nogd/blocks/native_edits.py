"""Block-worker revision 2 mechanisms on top of `native.py` (prefill mode, plus continuation).

Runs inside the worker process, installed in addition to the unchanged v1 hooks by
`nogd.workers.block_worker_v2`: mixer/MLP skips at every step, component writes
in the prefill, the end of instrumentation after the prefill for continuations,
the one-ULP altered-input control, the storage filter and the in-worker comparison
(the same `replay.compare` the generic gate uses). Whole-block skips reuse
`native.replaced`. Unqualified until protocol V3 gates and no-op controls pass.
"""
import json
from pathlib import Path

from ..checkpoint import sha
from ..errors import NoGDError
from . import native, replay, state as block_state

PARTS = {'mixer': 'mixer_out', 'mlp': 'mlp_out'}


def install(model):
    """Edit hooks run before the v1 savers (prepend), so captures record what was written."""
    s = model._nogd_blocks
    s.update(skips=set(), writes={}, edits_prefill=False, continuation=False)
    for index, layer in enumerate(s['blocks']):
        for part, module in [('mixer', native._mixer(layer)), ('mlp', layer.mlp)]:
            s['handles'].append(module.register_forward_hook(_edit(s, index, part), prepend=True))
    _end_prefill(model, s)
    return {'v2_hooks': True}


def _edit(s, index, part):
    def hook(_module, _args, output):
        value = output[0] if isinstance(output, tuple) else output
        new = _edited(s, index, part, value)
        if new is None:
            return None
        return (new,) + tuple(output[1:]) if isinstance(output, tuple) else new
    return hook


def _edited(s, index, part, value):
    """Skip: zero the write at every step. Write: donor rows at the run's positions, prefill only."""
    if (index, part) in s['skips']:
        return value.new_zeros(value.shape)
    donor = s['writes'].get((index, part))
    if donor is None or not s['edits_prefill']:
        return None
    value = value.clone(); rows = s['positions']
    value[rows] = donor[rows].to(value.device, value.dtype)
    return value


def _end_prefill(model, s):
    """After the prefill's logits, a continuation decodes natively: no capture, injection or writes."""
    original = getattr(model, 'compute_logits', None)
    if original is None:
        return
    def wrapped(*args, **kwargs):
        result = original(*args, **kwargs)
        if s['continuation'] and result is not None:
            s.update(active=False, edits_prefill=False)
        return result
    model.compute_logits = wrapped


def arm(s, run, writes):
    """Set mixer/MLP skips and loaded writes; returns block modules to replace for whole-block skips."""
    s['skips'] = {(x['block'], x['part']) for x in run['skip'] if x['part'] != 'block'}
    s.update(writes=writes, edits_prefill=bool(writes), continuation=bool(run.get('continuation')))
    return [s['blocks'][x['block']] for x in run['skip'] if x['part'] == 'block']


def disarm(s):
    s.update(skips=set(), writes={}, edits_prefill=False, continuation=False)


def _capture_arrays(results, rid):
    folder = Path(results) / rid; meta = json.loads((folder / 'result.json').read_text())
    if meta.get('status') != 'complete' or meta['request'].get('action') != 'block_capture' or \
            sha(folder / 'blocks.npz') != meta['blocks_sha256']:
        raise NoGDError('E_STATE', 'not a complete, unchanged block_capture result: ' + rid)
    return block_state.load(folder / 'blocks.npz')


def load_writes(run, results):
    """Donor writes come from completed block_capture results named by `result`."""
    import torch
    loaded = {}
    for w in run['writes']:
        arrays = _capture_arrays(results, w['result'])
        loaded[(w['block'], w['part'])] = torch.from_numpy(arrays['block.%d.%s' % (w['block'], PARTS[w['part']])])
    return loaded


def nudge(s, run):
    """Altered-input control: one BF16 ULP at the last row's largest-magnitude coordinate."""
    if not run['input'].get('nudge'):
        return None
    import torch
    value = s['input_hidden'].numpy(); altered, change = replay.nudge(value, s['tokens'] - 1, block_state.numpy())
    s['input_hidden'] = torch.from_numpy(altered)
    return change


def compare(arrays, results, rid, start, end):
    """`replay.compare` against a capture of the same session, before the storage filter."""
    return replay.compare(_capture_arrays(results, rid), arrays, list(range(start, end + 1)))


def _kept(name, blocks, keep):
    """Generic-runtime rule: final logits always; other arrays of the selected blocks, by full or short name."""
    if name == 'final.logits_last':
        return True
    if name.startswith('block.') and int(name.split('.')[1]) not in blocks:
        return False
    return keep is None or name in keep or name.split('.', 2)[-1] in keep


def filtered(arrays, capture, start, end):
    """Same defaults as the generic runtime: blocks start..end and every array unless named."""
    if capture is None:
        return arrays
    blocks = set(capture.get('blocks', range(start, end + 1))); keep = capture.get('arrays')
    return {k: v for k, v in arrays.items() if _kept(k, blocks, keep)}
