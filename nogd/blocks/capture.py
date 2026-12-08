"""Block state datasets on the generic Transformers runtime (`blocks capture`).

Each panel is captured in two complete passes. The dataset is admitted only when
every array of every entry is identical across the passes; otherwise it is kept
with status `rejected` and its mismatches. Native35B capture uses the same
manifest through `nogd.workers.block_worker`.
"""
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil

from .. import capture_layout
from ..checkpoint import fingerprint, object_sha, sha, write_json
from ..errors import NoGDError
from . import state

SAFE = re.compile(r'[A-Za-z0-9_-]{1,96}\Z')


def read_panel(path):
    from ..runtime import read_cases
    cases = read_cases(path)
    bad = [c['id'] for c in cases if not isinstance(c['id'], str) or not SAFE.fullmatch(c['id'])
           or not isinstance(c.get('assistant_prefix', ''), str)]
    if bad:
        raise NoGDError('E_STATE', 'panel IDs must be safe file names: ' + ', '.join(map(str, bad)), field='id')
    return cases


def normalize_select(select, arch):
    select = dict(select or {})
    unknown = set(select) - {'blocks', 'arrays', 'positions'}
    if unknown:
        raise NoGDError('E_STATE', 'unknown capture filter fields: ' + ', '.join(sorted(unknown)),
                            accepted=['blocks', 'arrays', 'positions'])
    names = set(capture_layout.RESIDUAL_ARRAYS + capture_layout.ROUTER_ARRAYS + capture_layout.ATTENTION_ARRAYS
                + capture_layout.GDN_ARRAYS + capture_layout.FINAL_ARRAYS)
    if select.get('arrays') is not None and (not select['arrays'] or set(select['arrays']) - names):
        raise NoGDError('E_STATE', 'unknown array filter', field='select.arrays', accepted=sorted(names))
    if select.get('positions') not in (None, 'last') and not isinstance(select.get('positions'), list):
        raise NoGDError('E_STATE', 'positions filter must be "last" or a list of token indices', field='select.positions')
    capture_layout.block_arrays(arch, 1 << 20, select.get('blocks'), select.get('arrays'))
    return select


def positions_for(select, tokens):
    value = select.get('positions')
    return None if value is None else ([tokens - 1] if value == 'last' else value)


def encode(blocks, prompt, thinking=False, prefix='', prompt_format='chat'):
    """Rendered prompt (chat template, or raw text) plus an optional assistant prefix, with character offsets."""
    from ..runtime import render
    rendered = render(blocks.tokenizer, prompt, thinking, prompt_format) + prefix
    encoded = blocks.tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
    return rendered, encoded['input_ids'], encoded['offset_mapping']


def forward_arrays(blocks, ids, select=None):
    """One prefill with every block hook; returns float32 numpy arrays."""
    import torch
    record = {}; selected = (select or {}).get('blocks')
    device = next(blocks.model.parameters()).device
    with torch.inference_mode(), hf_module().capture(blocks, record, selected):
        out = blocks.model(input_ids=torch.tensor([ids], device=device), use_cache=True)
    record.update(hf_module().cache_arrays(blocks, out.past_key_values, selected))
    record['final.logits_last'] = out.logits[0, -1].detach().float().cpu()
    arrays = {k: v.numpy() for k, v in record.items()}
    arrays['tokens'] = state.numpy().asarray(ids, dtype='int64')
    return arrays


def hf_module():
    from . import hf
    return hf


def filtered(arrays, required, positions):
    np = state.numpy(); out = {}
    for name in required:
        value = arrays[name]
        per_position = name != 'tokens' and name != 'final.logits_last' and value.shape[0] == len(arrays['tokens'])
        cache = name.endswith(('attn_keys', 'attn_values', 'gdn_conv_state', 'gdn_recurrent_state'))
        out[name] = value[positions] if positions is not None and per_position and not cache else value
    return {k: np.ascontiguousarray(v) for k, v in out.items()}


def capture_case(blocks, case, select, folder, thinking):
    rendered, ids, offsets = encode(blocks, case['prompt'], thinking, case.get('assistant_prefix', ''), case.get('prompt_format', 'chat'))
    arrays = forward_arrays(blocks, ids, select)
    positions = positions_for(select, len(ids))
    required, excluded = capture_layout.block_arrays(blocks.arch, len(ids), select.get('blocks'), select.get('arrays'),
                                                     'transformers', positions)
    kept = filtered(arrays, required, positions)
    kept['token_offsets'] = state.numpy().asarray(offsets, dtype='int64')
    path = Path(folder) / 'entries' / (case['id'] + '.npz')
    described = state.save(path, kept)
    return {'id': case['id'], 'family': case['family'], 'split': case['split'], 'prompt': case['prompt'],
            'assistant_prefix': case.get('assistant_prefix', ''), 'prompt_format': case.get('prompt_format', 'chat'),
            'metric': case.get('metric', 'exact'), 'expected': case.get('expected'), 'pair': case.get('pair'), 'target_token_ids': case.get('target_token_ids', []),
            'rendered_sha256': object_sha(rendered), 'rendered': rendered, 'tokens': len(ids),
            'input_token_ids_sha256': object_sha(ids), 'positions': positions, 'excluded': excluded,
            'file': str(path.relative_to(Path(folder).parent)), 'file_sha256': sha(path), 'arrays': described}


def compare_passes(first, second):
    mismatches = []
    for a, b in zip(first, second):
        for name in sorted(set(a['arrays']) | set(b['arrays'])):
            if a['arrays'].get(name) != b['arrays'].get(name):
                mismatches.append({'entry': a['id'], 'array': name})
        if a['input_token_ids_sha256'] != b['input_token_ids_sha256']:
            mismatches.append({'entry': a['id'], 'array': 'tokens'})
    return mismatches


def use_threads(threads):
    """Apply the Torch thread count a runtime identity records: CPU results can change with it on longer inputs."""
    import torch
    torch.set_num_threads(threads)


def runtime_identity(blocks, threads):
    """The runtime a result depends on; refuses when Torch is not using the recorded thread count."""
    import torch
    if torch.get_num_threads() != threads:
        raise NoGDError('E_STATE', 'Torch uses %d threads but %d would be recorded' % (torch.get_num_threads(), threads),
                            field='threads', fix='call capture.use_threads(threads) before running (the CLI does)')
    return dict(blocks.identity(), threads=threads, mode='prefill', batch_size=1, use_cache=True)


def same_runtime(identity, recorded, model_sha256):
    """Runtime equality that also binds the loaded checkpoint.

    Older records lack `model_sha256`; they stay comparable through the dataset's model fingerprint.
    """
    rest = lambda d: {k: v for k, v in d.items() if k != 'model_sha256'}
    return (identity.get('model_sha256') == model_sha256 and recorded.get('model_sha256', model_sha256) == model_sha256
            and rest(identity) == rest(recorded))


def require_model(identity, manifest):
    """Refuse to run a dataset's inputs on a different checkpoint than the one it was captured from."""
    if identity.get('model_sha256') != manifest['model']['sha256']:
        raise NoGDError('E_ARTIFACT_CHANGED', 'loaded model differs from the dataset checkpoint', field='model',
                            fix='load the checkpoint the dataset was captured from, or capture a new dataset on this one')


def capture_panel(model_path, panel, output, select=None, device='cpu', threads=4, thinking=False):
    """Capture a panel twice and admit it only if both passes are identical."""
    output = new_root(output); cases = read_panel(panel)
    use_threads(threads)
    blocks = load_blocks(model_path, device)
    select = normalize_select(select, blocks.arch)
    passes = [[capture_case(blocks, c, select, output / ('repeat-%d' % r), thinking) for c in cases] for r in (1, 2)]
    mismatches = compare_passes(*passes)
    shutil.copyfile(panel, output / 'panel.jsonl')
    manifest = {'schema': state.DATASET_SCHEMA, 'contract': capture_layout.BLOCK_CONTRACT,
                'status': 'admitted' if not mismatches else 'rejected', 'created_at': now(),
                'model': blocks.fingerprint, 'runtime': runtime_identity(blocks, threads),
                'architecture': blocks.arch, 'panel': {'file': 'panel.jsonl', 'sha256': sha(panel), 'cases': len(cases)},
                'select': select, 'thinking': thinking, 'entries': passes[0],
                'repeats': {'passes': 2, 'identical': not mismatches, 'mismatches': mismatches,
                            'second_pass_entries': passes[1]},
                'training': False, 'scope': 'Prefill block states of the listed prompts on this runtime identity'}
    return state.write_manifest(output, manifest)


def new_root(output):
    from ..research import new_destination
    output = new_destination(output).resolve()
    if output.exists():
        raise NoGDError('E_OUTPUT_EXISTS', 'dataset output must be new: ' + str(output))
    output.mkdir(parents=True)
    return output


def now():
    return datetime.now(timezone.utc).isoformat()


def load_blocks(model_path, device):
    from .. import runtime
    model, tokenizer, info = runtime.load(model_path, device)
    config = json.loads((Path(model_path) / 'config.json').read_text()); identity = fingerprint(model_path)
    blocks = hf_module().Blocks(model, tokenizer, config, dict(info, model_sha256=identity['sha256']))
    blocks.fingerprint = identity
    return blocks
