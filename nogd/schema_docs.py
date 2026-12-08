"""Generate JSON Schemas and record documentation from the runtime validation tables."""
import json

from . import errors, schemas
from .errors import NoGDError

DRAFT = 'https://json-schema.org/draft/2020-12/schema'


def _string(description=None):
    return {'type': 'string', 'minLength': 1, **({'description': description} if description else {})}


def _artifact():
    return {'type': 'object', 'required': ['id', 'path'], 'additionalProperties': True,
            'properties': {'id': {'type': 'string', 'pattern': '^' + schemas.ID_PATTERN + '$'}, 'path': _string(),
                           'sha256': {'type': 'string', 'pattern': '^[0-9a-f]{64}$'}, 'role': _string()}}


def _protocol():
    props = {k: _string() for k in schemas.PROTOCOL_TEXT}
    props.update({k: {'type': 'array', 'minItems': 1, 'uniqueItems': True, 'items': _string()} for k in schemas.PROTOCOL_LISTS})
    props.update(training={'const': False}, registration={'enum': schemas.REGISTRATIONS})
    return {'type': 'object', 'required': sorted(props), 'properties': props}


def record():
    kinds = [{'if': {'properties': {'kind': {'const': k}}}, 'then': {'properties': {'status': {'enum': schemas.statuses(k)}}}}
             for k in sorted(schemas.KINDS)]
    props = {'id': {'type': 'string', 'pattern': '^' + schemas.ID_PATTERN + '$'}, 'kind': {'enum': sorted(schemas.KINDS)},
             'status': _string(), 'title': _string(), 'summary': _string(), 'scope': _string(),
             'nodes': {'type': 'array', 'minItems': 1, 'uniqueItems': True, 'items': _string()},
             'priority': {'type': 'integer', 'minimum': 0, 'maximum': 100}, 'locator': _string(),
             'links': {'type': 'array', 'items': {'type': 'object', 'required': ['relation', 'target'],
                                                  'properties': {'relation': {'enum': sorted(schemas.RELATIONS)}}}},
             'inputs': {'type': 'array', 'items': _artifact()}, 'evidence': {'type': 'array', 'items': _artifact()},
             'protocol': _protocol(), 'expected_revision': {'type': 'integer', 'minimum': 0},
             'outcome': {'enum': schemas.OUTCOMES}, 'equivalence': {'enum': schemas.EQUIVALENCE},
             'checks': {'type': 'array', 'items': {'type': 'object', 'required': ['name', 'passed', 'evidence']}}}
    return {'$schema': DRAFT, '$id': schemas.RECORD_SCHEMA, 'type': 'object', 'required': sorted(schemas.COMMON_REQUIRED),
            'properties': props, 'allOf': kinds,
            'description': 'Structural schema; cross-record rules (links, controls, frozen protocols) are enforced by research check'}


def block_request():
    from .blocks import replay
    component = {'type': 'object', 'required': ['block', 'part'], 'properties': {'block': {'type': 'integer', 'minimum': 0},
                                                                                'part': {'enum': replay.WRITE_PARTS}}}
    skip = {'type': 'object', 'required': ['block', 'part'], 'properties': {
        'block': {'type': 'integer', 'minimum': 0}, 'part': {'enum': replay.PARTS + [replay.HEAD]},
        'head': {'type': 'integer', 'minimum': 0, 'description': 'with part "head": zero this head (generic runtime only)'}}}
    return {'$schema': DRAFT, '$id': replay.REQUEST_SCHEMA, 'type': 'object', 'required': ['schema', 'id', 'start', 'input'],
            'additionalProperties': False, 'properties': {
                'schema': {'const': replay.REQUEST_SCHEMA}, 'id': _string(), 'start': {'type': 'integer', 'minimum': 0},
                'end': {'type': 'integer', 'minimum': 0}, 'path': {'enum': replay.PATHS}, 'mode': {'enum': ['prefill']},
                'input': {'type': 'object', 'required': ['source', 'dataset', 'entry'],
                          'properties': {'source': {'enum': ['dataset', 'state']}}},
                'positions': {'oneOf': [{'const': 'all'}, {'type': 'array', 'items': {'type': 'integer', 'minimum': 0}}]},
                'skip': {'type': 'array', 'items': skip}, 'writes': {'type': 'array', 'items': component},
                'readout': {'type': 'boolean'}, 'top_k': {'type': 'integer', 'minimum': 1, 'maximum': 100},
                'continuation': {'type': 'object', 'required': ['max_tokens']}, 'gate': _string(),
                'targets': {'type': 'array', 'items': {'type': 'integer'}}, 'control': {'type': 'boolean'},
                'capture': {'type': 'object'}}}


def block_dataset():
    from . import capture_layout
    from .blocks import state
    names = sorted(capture_layout.RESIDUAL_ARRAYS + capture_layout.PAIR_ARRAYS + capture_layout.ROUTER_ARRAYS
                   + capture_layout.ATTENTION_ARRAYS + capture_layout.GDN_ARRAYS)
    return {'$schema': DRAFT, '$id': state.DATASET_SCHEMA, 'type': 'object',
            'required': ['schema', 'contract', 'status', 'model', 'runtime', 'architecture', 'entries', 'repeats'],
            'properties': {'schema': {'const': state.DATASET_SCHEMA}, 'contract': {'const': capture_layout.BLOCK_CONTRACT},
                           'status': {'enum': state.STATUSES}, 'entries': {'type': 'array'}},
            'x-block-arrays': {'per_block': names, 'final': capture_layout.FINAL_ARRAYS,
                               'naming': 'block.<index>.<array>; tokens and token_offsets per entry'}}


def simple(name, required, extra=None):
    return dict({'$schema': DRAFT, '$id': name, 'type': 'object', 'required': required,
                 'properties': {'schema': {'const': name}}}, **(extra or {}))


def error_schema():
    return {'$schema': DRAFT, '$id': 'nogd.error.v1', 'type': 'object', 'required': ['ok', 'error'],
            'properties': {'ok': {'const': False}, 'error': {'type': 'object', 'required': ['code', 'message'],
                                                             'properties': {'code': {'enum': sorted(errors.CODES)}}}},
            'x-exit-codes': {str(k): v for k, v in errors.EXIT_CODES.items()}}


def registry():
    from .blocks import replay, state, sweeps
    return {'record': record, 'block-run-request': block_request, 'block-dataset': block_dataset,
            'block-input': lambda: simple(state.INPUT_SCHEMA, ['schema', 'block', 'parents', 'operation', 'reachability',
                                                                 'nearest_captured', 'file_sha256']),
            'block-gate': lambda: simple(replay.GATE_SCHEMA, ['schema', 'passed', 'range', 'runtime', 'repeats',
                                                              'negative_control']),
            'sweep-plan': lambda: simple(sweeps.PLAN_SCHEMA, ['schema', 'kind', 'dataset_manifest_sha256', 'requests',
                                                              'gates', 'controls', 'plan_sha256']),
            'sweep-audit': lambda: simple(sweeps.AUDIT_SCHEMA, ['schema', 'kind', 'checks', 'all_controls_passed']),
            'bundle-manifest': lambda: simple('nogd.bundle.v1', ['schema', 'objects', 'artifacts', 'self_contained']),
            'sanitized-bundle': lambda: simple('nogd.sanitized-bundle.v1', ['schema', 'sanitized', 'model', 'journal_head', 'records']),
            'doctor-report': lambda: simple('nogd.doctor.v1', ['schema', 'classification', 'checks', 'exit_code']),
            'patch': lambda: simple('nogd.patch.v1', ['schema', 'source', 'hypothesis', 'training', 'tensors', 'patch_sha256']),
            'export': lambda: simple('nogd.export.v1', ['schema', 'patch_sha256', 'source', 'candidate', 'reversed']),
            'mlp-width-patch': lambda: simple('nogd.mlp-width.patch.v1', ['schema', 'source', 'candidate', 'hypothesis', 'tensors', 'files', 'patch_sha256']),
            'qwen3-architecture-patch': lambda: simple('nogd.qwen3-architecture.patch.v1', ['schema', 'source', 'candidate', 'hypothesis', 'tensors', 'files', 'patch_sha256']),
            'quant-patch': lambda: simple('nogd.quant-patch.v1', ['schema', 'source', 'hypothesis', 'tensors', 'patch_sha256']),
            'compact': lambda: simple('nogd.compact.v1', ['schema', 'source_sha256', 'compacted_sha256', 'sliced_tensors']),
            'circuit': lambda: simple('nogd.circuit.v1', ['schema', 'model_type', 'inputs', 'memory', 'outputs', 'feedback', 'layers']),
            'hybrid': lambda: simple('nogd.hybrid.v1', ['schema', 'submodules', 'inexact_units', 'nonf32_constants']),
            'assoc': lambda: simple('nogd.assoc.v1', ['schema', 'model_type', 'key_dim', 'value_dim', 'rows', 'metric']),
            'budget': lambda: simple('nogd.budget.v1', ['schema', 'max_evals', 'max_sealed_evals', 'dev_used', 'sealed_used', 'genesis_sha256', 'head_sha256', 'entries']),
            'lora': lambda: simple('nogd.lora.v1', ['schema', 'baseline_sha256', 'tuned_sha256', 'requested_rank', 'tensors']),
            'pipeline': lambda: simple('nogd.pipeline.v1', ['schema', 'source_sha256', 'patch_sha256', 'touched_tensors', 'steps']),
            'rome': lambda: simple('nogd.rome.v1', ['schema', 'tensor', 'facts', 'feasible', 'recall_error_before', 'recall_error_after', 'patch_sha256']),
            'gabliteration': lambda: simple('nogd.gabliteration.v1', ['schema', 'patch_sha256', 'axis', 'subspace_rank', 'tensors']),
            'spectral': lambda: simple('nogd.spectral.v1', ['schema', 'tensor', 'mode', 'energy_ratio', 'patch_sha256']),
            'es': lambda: simple('nogd.es.v1', ['schema', 'target', 'generations', 'population', 'initial_reward', 'final_reward', 'patch_sha256']),
            'error': error_schema}


def reference_markdown():
    """Generate Markdown from the runtime schema and error tables."""
    lines = ['# Record reference', '', 'Generated by `python3 -m nogd.schema_docs` (or `nogd schema docs`) from `nogd/schemas.py`.', '',
             '## Common fields', '', '| Field | Required | Meaning |', '| --- | --- | --- |']
    lines += ['| `%s` | yes | %s |' % (k, v) for k, v in sorted(schemas.COMMON_REQUIRED.items())]
    lines += ['| `%s` | no | %s |' % (k, v) for k, v in sorted(schemas.COMMON_OPTIONAL.items())]
    lines += ['', '## Kinds and statuses', '', 'Statuses marked * require at least one evidence artifact.', '']
    for kind in sorted(schemas.KINDS):
        spec = schemas.KINDS[kind]; lines += ['### `%s`' % kind, '', spec['purpose'] + '.', '']
        lines += ['- `%s`%s: %s' % (s, '*' if s in schemas.EVIDENCE_REQUIRED else '', d) for s, d in spec['statuses'].items()]
        lines.append('')
    lines += _rules_markdown()
    return '\n'.join(lines) + '\n'


def _rules_markdown():
    lines = ['## Experiment protocol', '', 'Text fields: ' + ', '.join('`%s`' % k for k in schemas.PROTOCOL_TEXT) + '.',
             'Lists (nonempty, unique): ' + ', '.join('`%s`' % k for k in schemas.PROTOCOL_LISTS) + '.',
             '`training` must be `false`; `registration` is one of ' + ', '.join(schemas.REGISTRATIONS) + '.', '',
             '## Transitions and freezing', '',
             '- Kind is immutable; symbol nodes and locator are immutable.',
             '- Leaving `draft` freezes protocol and inputs (`plan_sha256`); later revisions cannot change them or return to draft.',
             '- A prospective experiment must be stored as `planned` before `running`, `completed` or `failed`.',
             '- `completed` needs `outcome` in ' + ', '.join(schemas.OUTCOMES) + ' and one passing check per control, each naming evidence IDs.',
             '- ' + ', '.join('`%s` %s' % (k, v) for k, v in schemas.TESTED_STATUSES.items()) + ' need `tested_by` links to completed experiments.',
             '- `reconstruction` needs `equivalence` in ' + ', '.join(schemas.EQUIVALENCE) + ' and an explicit `tolerance`.',
             '- Updates need `expected_revision` equal to the stored revision (conflict: `E_REVISION_STALE`).',
             '- Block-range locators use `blocks:K` or `blocks:K-M` (K ≤ M).', '', '## Relations', '']
    lines += ['- `%s`: %s' % (k, v) for k, v in sorted(schemas.RELATIONS.items())]
    lines += ['', '## Common mistakes', ''] + ['- ' + p for p in schemas.PITFALLS]
    lines += ['', '## Error codes', '', '| Code | Meaning |', '| --- | --- |']
    lines += ['| `%s` | %s |' % (k, v) for k, v in sorted(errors.CODES.items())]
    lines += ['', '## Exit codes', ''] + ['- `%d`: %s' % (k, v) for k, v in sorted(errors.EXIT_CODES.items())]
    return lines


def command(action, name=None):
    table = registry()
    if action == 'list':
        return {'schemas': {k: v()['$id'] for k, v in table.items()}}
    if action == 'docs':
        return {'markdown': reference_markdown()}
    if name not in table:
        raise NoGDError('E_SCHEMA', 'unknown schema name', field='name', accepted=sorted(table))
    return table[name]()


if __name__ == '__main__':
    print(reference_markdown(), end='')
