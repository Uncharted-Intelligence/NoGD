"""Build an offline-checkable block dataset from native block-worker results.

Reads `results/ID/{result.json, blocks.npz}` of a worker session for two repeat
passes of the same panel, binds array hashes, the worker identity (model
fingerprint, runner and native hook source hashes) and the capture contract, and
admits the dataset only if both passes are identical. Reads the session; never
writes into it or contacts the worker.
"""
from datetime import datetime, timezone
import json
from pathlib import Path

from .. import capture_layout
from ..checkpoint import sha
from ..errors import NoGDError
from . import capture, state


def _request(session, rid):
    folder = Path(session) / 'results' / rid; meta = json.loads((folder / 'result.json').read_text())
    if meta.get('status') != 'complete' or meta['request'].get('action') != 'block_capture' or \
            sha(folder / 'blocks.npz') != meta['blocks_sha256']:
        raise NoGDError('E_STATE', 'not a complete, unchanged block_capture result: ' + rid, field='requests')
    arrays = state.load(folder / 'blocks.npz')
    arrays['tokens'] = state.numpy().asarray(meta['input_token_ids'], dtype='int64')
    return meta, arrays


def _matching(rid, case, meta):
    """A worker result is only admitted under the panel case whose prompt and prefix it actually ran."""
    request = meta['request']
    if request.get('prompt') != case['prompt'] or request.get('assistant_prefix', '') != case.get('assistant_prefix', ''):
        raise NoGDError('E_STATE', 'worker request %s did not run panel case %s' % (rid, case['id']), field='requests',
                            fix='list request IDs in panel order for each pass')


def _entry(output, rid, case, meta, arrays, folder):
    described = state.save(Path(output) / folder / (case['id'] + '.npz'), arrays)
    return {'id': case['id'], 'family': case['family'], 'split': case['split'], 'prompt': case['prompt'],
            'tokens': len(meta['input_token_ids']), 'positions': None, 'excluded': [], 'worker_request': rid,
            'input_token_ids_sha256': meta['input_token_ids_sha256'], 'target_token_ids': case.get('target_token_ids', []),
            'assistant_prefix': case.get('assistant_prefix', ''), 'metric': case.get('metric', 'exact'),
            'expected': case.get('expected'), 'pair': case.get('pair'),
            'file': folder + '/' + case['id'] + '.npz', 'file_sha256': sha(Path(output) / folder / (case['id'] + '.npz')),
            'arrays': described}


def _checked(session, cases, first, second):
    """Read and pair every result before anything is written; refuse mislabeled or reused results."""
    if len(first) != len(cases) or len(second) != len(cases):
        raise NoGDError('E_STATE', 'each pass needs one request ID per panel case', field='requests')
    if len(set(first) | set(second)) != 2 * len(cases):
        raise NoGDError('E_STATE', 'the two passes need distinct request IDs (a reused result is not a repeat)',
                            field='requests')
    found = {rid: _request(session, rid) for rid in first + second}
    for ids in (first, second):
        for rid, case in zip(ids, cases):
            _matching(rid, case, found[rid][0])
    return found


def build(session, panel, first, second, output):
    """first/second: worker request IDs in panel order for the two repeat passes."""
    cases = capture.read_panel(panel); found = _checked(session, cases, first, second)
    identity = json.loads((Path(session) / 'identity.json').read_text())
    if not identity.get('block_worker'):
        raise NoGDError('E_CAPABILITY', 'session was not started by block_worker.py', field='session')
    output = capture.new_root(output)
    passes = [[_entry(output, rid, c, *found[rid], 'repeat-%d/entries' % n) for rid, c in zip(ids, cases)]
              for n, ids in [(1, first), (2, second)]]
    return _manifest(output, session, panel, identity, passes, capture.compare_passes(*passes))


REVISION_KEYS = ['worker_revision', 'block_worker_v1_sha256', 'native_edits_sha256', 'replay_sha256']


def runtime(identity):
    """Runtime identity of a worker session, as gates and datasets record it."""
    found = {'adapter': 'vllm-block-worker', 'layout': 'vllm', 'dtype': 'bfloat16', 'runner_sha256': identity['runner_sha256'],
             'native_blocks_sha256': identity['native_blocks_sha256'], 'circuit_worker_sha256': identity['circuit_worker_sha256']}
    found.update({k: identity[k] for k in REVISION_KEYS if k in identity})
    return found


def _manifest(output, session, panel, identity, passes, mismatches):
    manifest = {'schema': state.DATASET_SCHEMA, 'contract': capture_layout.BLOCK_CONTRACT,
                'status': 'admitted' if not mismatches else 'rejected', 'created_at': datetime.now(timezone.utc).isoformat(),
                'model': identity['model'], 'runtime': runtime(identity), 'architecture': identity['architecture'], 'select': {},
                'panel': {'sha256': sha(panel), 'cases': len(passes[0])}, 'entries': passes[0],
                'repeats': {'passes': 2, 'identical': not mismatches, 'mismatches': mismatches, 'second_pass_entries': passes[1]},
                'session': {'identity_sha256': sha(Path(session) / 'identity.json')}, 'training': False,
                'scope': 'Native prefill block states imported from worker results; qualified only by protocol section N'}
    return state.write_manifest(output, manifest)
