"""Decode-mode block injection on the generic runtime, gated separately from prefill.

Step j is the model forward that produces generated token j (step 0 is the prefill).
At a decode step the block input is the current token's residual; blocks read the
prefix K/V and gated-delta state from the native caches built by the earlier steps
of the same greedy generation. `capture` records selected steps twice (admitted
only if identical); `gate` replays a captured step input and must reproduce that
step's block outputs and logits exactly, twice, with an altered-input control.
"""
from datetime import datetime, timezone
import json
from pathlib import Path

from ..checkpoint import sha, write_json
from ..errors import NoGDError
from . import hf, replay, state

SCHEMA = 'nogd.block-decode.v1'
GATE_SCHEMA = 'nogd.block-decode-gate.v1'
ARRAYS = ['residual_in', 'mixer_out', 'residual_mid', 'mlp_out', 'residual_out']


def _counting(blocks, counter):
    def hook(_module, _args, _kwargs):
        counter['step'] += 1
    return blocks.model.register_forward_pre_hook(hook, with_kwargs=True)


def _injector(state_row, step, counter, block):
    def hook(_module, args, kwargs):
        if counter['step'] != step:
            return None
        value = (args[0] if args else kwargs['hidden_states']).clone()
        if value.shape[-2] != 1:
            raise NoGDError('E_STATE', 'decode injection expects one current-token row')
        value[0, -1] = state_row.to(value.device, value.dtype)
        return ((value,) + tuple(args[1:]), kwargs) if args else (args, dict(kwargs, hidden_states=value))
    return hook


def _hooks(blocks, record, step, counter, inject):
    """The injector is registered before the savers: pre-hooks run in order, so residual_in records the injected row."""
    handles = [_counting(blocks, counter)]
    if inject is not None:
        block, row = inject
        handles.append(blocks.layers[block].register_forward_pre_hook(_injector(row, step, counter, block), with_kwargs=True))
    for block in range(len(blocks.layers)):
        handles.extend(_filtered(blocks, block, record, step, counter))
    return handles


def generate(blocks, ids, step, inject=None):
    """Greedy generation through `step`, recording that step's block arrays (and injecting if asked)."""
    import torch
    counter = {'step': -1}; record = {}; handles = _hooks(blocks, record, step, counter, inject)
    device = next(blocks.model.parameters()).device
    try:
        with torch.inference_mode():
            out = blocks.model.generate(input_ids=torch.tensor([ids], device=device), max_new_tokens=step + 1, do_sample=False,
                                        output_logits=True, return_dict_in_generate=True, pad_token_id=blocks.tokenizer.pad_token_id)
    finally:
        for handle in handles:
            handle.remove()
    if len(out.logits) <= step:
        raise NoGDError('E_STATE', 'generation stopped before the requested decode step', field='step')
    hf.derive_mid(blocks, record)
    arrays = {k: v.numpy() for k, v in record.items()}
    arrays['final.logits_last'] = out.logits[step][0].float().cpu().numpy()
    return arrays, out.sequences[0, len(ids):].tolist()


def _filtered(blocks, block, record, step, counter):
    """The shared block hooks, but storing only during `step`."""
    staged = {}
    for handle in hf._block_hooks(blocks, block, staged):
        yield handle
    record_hook = _Mirror(staged, record, step, counter)
    yield blocks.layers[block].register_forward_hook(record_hook)


class _Mirror:
    """After each forward of a block, keep its staged arrays only if this is the selected step."""

    def __init__(self, staged, record, step, counter):
        self.staged, self.record, self.step, self.counter = staged, record, step, counter

    def __call__(self, _module, _args, _output):
        if self.counter['step'] == self.step:
            self.record.update({k: v.clone() for k, v in self.staged.items()})
        self.staged.clear()


def _prompt(dataset, entry):
    arrays, row, manifest = state.entry_arrays(dataset, entry)
    return arrays['tokens'].tolist(), row, state.require_admitted(manifest)


def capture(blocks, dataset, entry, step, output, threads):
    """Capture one decode step twice; admitted only when both passes are identical."""
    from .capture import runtime_identity, use_threads
    use_threads(threads)
    output = Path(output)
    if output.exists():
        raise NoGDError('E_OUTPUT_EXISTS', 'decode capture output must be new: ' + str(output))
    if type(step) is not int or step < 1:
        raise NoGDError('E_STATE', 'decode steps start at 1 (step 0 is the prefill)', field='step')
    ids, _, manifest = _prompt(dataset, entry)
    passes = [generate(blocks, ids, step) for _ in range(2)]
    output.mkdir(parents=True); described = state.save(output / 'step.npz', passes[0][0])
    identical = state.describe(passes[1][0]) == described and passes[0][1] == passes[1][1]
    result = {'schema': SCHEMA, 'status': 'admitted' if identical else 'rejected', 'created_at': datetime.now(timezone.utc).isoformat(),
              'dataset': str(Path(dataset).resolve()), 'dataset_manifest_sha256': manifest['manifest_object_sha256'], 'entry': entry,
              'step': step, 'generated_ids': passes[0][1], 'arrays': described, 'runtime': runtime_identity(blocks, threads),
              'repeats_identical': identical, 'scope': 'One greedy decode step of one prompt; current-token states only'}
    write_json(output / 'decode.json', result)
    return result


def gate(blocks, decode_dir, start, output, threads):
    """Replay the captured step input at block `start` twice; one-ULP altered input must differ."""
    from .capture import runtime_identity, use_threads
    use_threads(threads)
    meta = json.loads((Path(decode_dir) / 'decode.json').read_text()); np = state.numpy()
    expected = state.load(Path(decode_dir) / 'step.npz', meta['arrays'])
    ids, _, manifest = _prompt(meta['dataset'], meta['entry']); step = meta['step']
    row = expected['block.%d.residual_in' % start]; identity = runtime_identity(blocks, threads)
    import torch
    runs = [generate(blocks, ids, step, (start, torch.from_numpy(row[0])))[0] for _ in range(2)]
    altered, change = replay.nudge(row, 0, np)
    negative = generate(blocks, ids, step, (start, torch.from_numpy(altered[0])))[0]
    selected = list(range(start, len(blocks.layers)))
    repeats = [replay.compare(expected, r, selected) for r in runs]
    same = _same_runtime(identity, meta['runtime'], manifest['model']['sha256'])
    verdict = replay.gate_verdict(repeats, replay.compare(expected, negative, selected), same and meta['status'] == 'admitted')
    result = dict(verdict, schema=GATE_SCHEMA, mode='decode', step=step, runtime=identity,
                  range={'start': start, 'end': len(blocks.layers) - 1},
                  decode_capture_sha256=sha(Path(decode_dir) / 'decode.json'), repeats=repeats, negative_control=change)
    Path(output).mkdir(parents=True); write_json(Path(output) / 'gate.json', result)
    return result


def _same_runtime(identity, recorded, model_sha256):
    from .capture import same_runtime
    return same_runtime(identity, recorded, model_sha256)


def require_gate(gate_path, decode_dir, start, identity):
    """The gate must match this decode capture, start block and the runtime identity (including the model)."""
    gate = json.loads(Path(gate_path).read_text()) if gate_path and Path(gate_path).is_file() else {}
    if gate.get('schema') != GATE_SCHEMA or gate.get('passed') is not True or gate.get('range', {}).get('start') != start \
            or gate.get('decode_capture_sha256') != sha(Path(decode_dir) / 'decode.json') or gate.get('runtime') != identity:
        raise NoGDError('E_GATE', 'decode-mode injection needs a passed decode gate for this capture, start block and runtime',
                            field='gate', fix='nogd blocks decode-gate MODEL --decode DIR --start K --output NEW')
    return {'gate': str(Path(gate_path).resolve()), 'gate_sha256': sha(gate_path)}


def run(blocks, decode_dir, donor_dir, start, gate_path, output, threads):
    """Inject the donor's captured step input at block `start` of the recipient's same decode step."""
    from .capture import runtime_identity, use_threads
    use_threads(threads)
    import torch
    output = Path(output); meta = json.loads((Path(decode_dir) / 'decode.json').read_text())
    donor = json.loads((Path(donor_dir) / 'decode.json').read_text())
    if output.exists() or donor['step'] != meta['step'] or donor['status'] != 'admitted':
        raise NoGDError('E_STATE', 'output must be new and the donor an admitted capture of the same step', field='donor')
    identity = runtime_identity(blocks, threads); admission = require_gate(gate_path, decode_dir, start, identity)
    row = state.load(Path(donor_dir) / 'step.npz', donor['arrays'])['block.%d.residual_in' % start]
    ids, _, _ = _prompt(meta['dataset'], meta['entry'])
    arrays, generated = generate(blocks, ids, meta['step'], (start, torch.from_numpy(row[0])))
    output.mkdir(parents=True); described = state.save(output / 'arrays.npz', arrays)
    result = {'schema': 'nogd.block-decode-run.v1', 'step': meta['step'], 'start': start, 'admission': admission,
              'runtime': identity, 'model_sha256': identity.get('model_sha256'),
              'input': {'donor_entry': donor['entry'], 'reachability': 'captured'}, 'generated_ids': generated,
              'arrays': described, 'scope': 'One decode step; later steps not continued'}
    write_json(output / 'result.json', result)
    return result
