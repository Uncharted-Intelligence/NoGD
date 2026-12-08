"""Offline logit lens and range summaries from captured block states (NumPy only).

Descriptive readouts: they apply the final norm and head, or fixed reader
directions, to intermediate residuals. They show what those fixed readers would
see, not what the model computes at that block.
"""
import json
from pathlib import Path

from ..checkpoint import fingerprint, write_json
from ..errors import NoGDError
from . import readouts, reference, state, sweeps

TOLERANCE = 1e-4  # BLOCK_HARNESS_PROTOCOL_V1.md §R final head
NATIVE_TOLERANCE = 1e-3  # BLOCK_HARNESS_PROTOCOL_V3.md §L: BF16 head on a native dataset
NEGATIVE_MIN = 1e-2
CONTROLS = ['last_block_matches_final_logits', 'norm_offset_omitted_fails']


def plan_lens(dataset, entries, output):
    """Native (vLLM-layout) datasets use the V3 tolerance and also require the same last-block argmax."""
    sweeps.require_entries(entries, 'lens'); native = state.read_manifest(dataset)['runtime'].get('layout') == 'vllm'
    return sweeps.freeze(output, 'lens', dataset, {'entries': entries, 'position': 'last', 'top_k': 10,
                                                    'tolerance': NATIVE_TOLERANCE if native else TOLERANCE,
                                                    'negative_min': NEGATIVE_MIN},
                         [], [], CONTROLS + (['last_block_argmax_matches'] if native else []))


def plan_summary(dataset, entries, blocks, readers, output):
    """readers: {workspace, symbol, artifact, key} naming notebook reader directions."""
    sweeps.require_entries(entries, 'summary')
    return sweeps.freeze(output, 'summary', dataset, {'entries': entries, 'blocks': blocks, 'readers': readers},
                         [], [], ['readers_bound'])


def _model(plan, model_dir):
    if fingerprint(model_dir)['sha256'] != plan['model_sha256']:
        raise NoGDError('E_ARTIFACT_CHANGED', 'model files differ from the dataset checkpoint', field='model')
    manifest = state.read_manifest(plan['dataset']); cfg, w = reference.config(model_dir, manifest['architecture'])
    head = cfg['head']()
    return dict(cfg, head=lambda rows=None: head if rows is None else head[rows]), w, manifest


def _entry_lens(plan, cfg, w, entry, rounding):
    arrays, row, _ = state.entry_arrays(plan['dataset'], entry); final = arrays['final.logits_last']
    targets = row.get('target_token_ids') or []; layers = cfg['layers']; series = []
    for b in range(layers):
        logits = reference.final_head(arrays['block.%d.residual_out' % b][-1:], w, cfg, bf16=rounding == 'bfloat16')[0]
        series.append(sweeps._summary(logits, targets, final))
    last = reference.final_head(arrays['block.%d.residual_out' % (layers - 1)][-1:], w, cfg, bf16=rounding == 'bfloat16')[0]
    wrong = reference.final_head(arrays['block.%d.residual_out' % (layers - 1)][-1:], w, cfg, control='norm_offset_omitted',
                                 bf16=rounding == 'bfloat16')[0]
    row = {'per_block': series, 'last_block_vs_final': reference.metrics(last, final),
           'norm_offset_omitted_vs_final': reference.metrics(wrong, final)}
    if 'last_block_argmax_matches' in plan['controls']:
        row['last_block_argmax_equal'] = int(last.argmax()) == int(final.argmax())
    return row


def _checks(plan, entries):
    p = plan['parameters']; rows = list(entries.values())
    if not rows:
        return {name: False for name in plan['controls']}
    checks = {'last_block_matches_final_logits': all(r['last_block_vs_final']['relative_l2'] <= p['tolerance'] for r in rows),
              'norm_offset_omitted_fails': all(r['norm_offset_omitted_vs_final']['relative_l2'] >= p['negative_min'] for r in rows)}
    if 'last_block_argmax_matches' in plan['controls']:
        checks['last_block_argmax_matches'] = all(r['last_block_argmax_equal'] for r in rows)
    return checks


def run_lens(plan_path, model_dir, destination):
    plan = sweeps.read_plan(plan_path)
    if plan['kind'] != 'lens':
        raise NoGDError('E_PLAN', 'not a lens plan', field='plan')
    cfg, w, manifest = _model(plan, model_dir); rounding = state.runtime_rounding(manifest)
    entries = {e: _entry_lens(plan, cfg, w, e, rounding) for e in plan['parameters']['entries']}
    checks = _checks(plan, entries)
    result = readouts.result('final_head', 'last prompt position of every block output; ' + str(len(entries)) + ' entries',
                             {'schema': 'nogd.block-lens.v1', 'plan_sha256': plan['plan_sha256'], 'rounding': rounding,
                              'checks': checks, 'all_controls_passed': all(checks.values()), 'entries': entries})
    with Path(destination).open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False); f.write('\n')
    return result


def audit_lens(plan_path, model_dir, lens_path):
    """Recompute the lens independently and require identical stored values."""
    plan = sweeps.read_plan(plan_path); cfg, w, manifest = _model(plan, model_dir)
    stored = json.loads(Path(lens_path).read_text()); rounding = state.runtime_rounding(manifest)
    again = {e: _entry_lens(plan, cfg, w, e, rounding) for e in plan['parameters']['entries']}
    same = json.loads(json.dumps(again, allow_nan=False)) == stored['entries']
    return {'recomputed_identical': same, 'checks': stored['checks'], 'plan_sha256': plan['plan_sha256']}


def _range(plan, rows, k, w, cfg, directions):
    np = state.numpy(); entries = plan['parameters']['entries']
    matrix = np.stack([rows[e][0]['block.%d.residual_out' % k][-1] for e in entries]).astype(np.float64)
    values = np.linalg.svd(matrix - matrix.mean(0), compute_uv=False)
    lens = {e: sweeps._summary(reference.final_head(rows[e][0]['block.%d.residual_out' % k][-1:], w, cfg)[0],
                               rows[e][1].get('target_token_ids') or []) for e in entries}
    return {'reader_projections': dict(zip(entries, readouts.project(matrix, directions).tolist())), 'lens': lens,
            'singular_values': values.tolist(), 'routing_histogram': 'not applicable: dense model'}


def run_summary(plan_path, model_dir, destination):
    plan = sweeps.read_plan(plan_path); cfg, w, _ = _model(plan, model_dir); p = plan['parameters']
    if plan.get('kind') != 'summary':
        raise NoGDError('E_PLAN', 'expected a summary plan, got ' + str(plan.get('kind')), field='plan')
    if Path(destination).exists():
        raise NoGDError('E_OUTPUT_EXISTS', 'summary output must be new: ' + str(destination))
    if not p.get('readers'):
        raise NoGDError('E_PLAN', 'summary plan requires --readers binding', field='readers')
    directions, binding = readouts.reader_directions(p['readers']['workspace'], p['readers']['symbol'],
                                                     p['readers']['artifact'], p['readers']['key'])
    rows = {e: state.entry_arrays(plan['dataset'], e)[:2] for e in p['entries']}
    ranges = {'blocks:0-%d' % k: _range(plan, rows, k, w, cfg, directions) for k in p['blocks']}
    result = {'schema': 'nogd.block-range-summary.v1', 'plan_sha256': plan['plan_sha256'], 'readers': binding,
              'checks': {'readers_bound': True}, 'ranges': ranges, 'interpretation': 'descriptive',
              'svd_note': 'Singular values of mean-centred captured states: linear algebra on states, not training'}
    write_json(destination, result)
    return result
