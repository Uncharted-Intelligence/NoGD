"""Validate CPU block references against captured states under the frozen protocol (§R)."""
import json
from pathlib import Path

from ..errors import NoGDError
from . import lens, reference, state, sweeps

TOLERANCE = 1e-4
NEGATIVE_MIN = 1e-2


def _kind(cfg, block):
    return 'attention' if cfg['layer_types'][block] == 'full_attention' else 'gated_delta'


def _one(arrays, w, cfg, block):
    captured = {k: arrays['block.%d.%s' % (block, k)] for k in ['mixer_out', 'residual_out']}
    computed = reference.block(arrays['block.%d.residual_in' % block], w, block, cfg)
    errors = {k: reference.metrics(computed[k], captured[k]) for k in captured}
    if 'gdn_recurrent_state' in computed:
        errors['gdn_recurrent_state'] = reference.metrics(computed['gdn_recurrent_state'],
                                                          arrays['block.%d.gdn_recurrent_state' % block])
    controls = {c: reference.metrics(reference.block(arrays['block.%d.residual_in' % block], w, block, cfg, c)['mixer_out'],
                                     captured['mixer_out']) for c in reference.CONTROLS[_kind(cfg, block)]}
    return {'block': block, 'kind': _kind(cfg, block), 'errors': errors, 'negative_controls': controls,
            'passed': all(e['relative_l2'] <= TOLERANCE for e in errors.values()),
            'controls_fail_as_required': all(c['relative_l2'] >= NEGATIVE_MIN for c in controls.values())}


def _group(group):
    return {'passed': all(r['passed'] for r in group),
            'controls_fail_as_required': all(r['controls_fail_as_required'] for r in group),
            'worst_relative_l2': max(e['relative_l2'] for r in group for e in r['errors'].values()),
            'weakest_negative_control': min(c['relative_l2'] for r in group for c in r['negative_controls'].values())}


def validate(dataset, model_dir, entries, blocks, destination):
    """Every listed block on every listed entry; failures are retained."""
    if Path(destination).exists():
        raise NoGDError('E_OUTPUT_EXISTS', 'validation output must be new: ' + str(destination))
    plan = {'parameters': {}, 'model_sha256': state.read_manifest(dataset)['model']['sha256'], 'dataset': dataset}
    cfg, w, manifest = lens._model(plan, model_dir)
    rows = [dict(_one(state.entry_arrays(dataset, e)[0], w, cfg, b), entry=e) for e in entries for b in blocks]
    by_kind = {kind: _group([r for r in rows if r['kind'] == kind]) for kind in sorted({r['kind'] for r in rows})}
    result = {'schema': 'nogd.block-reference-validation.v1', 'equivalence': 'numerical',
              'tolerance': {'relative_l2_max': TOLERANCE, 'negative_control_relative_l2_min': NEGATIVE_MIN},
              'dataset_manifest_sha256': manifest['manifest_object_sha256'], 'model_sha256': manifest['model']['sha256'],
              'runtime_compared': manifest['runtime'], 'by_kind': by_kind, 'rows': rows,
              'protocol': sweeps.PROTOCOL + '#r-cpu-block-references',
              'scope': 'Float64 CPU references vs float32 Transformers captures on the listed prompts and blocks'}
    with Path(destination).open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False); f.write('\n')
    return result
