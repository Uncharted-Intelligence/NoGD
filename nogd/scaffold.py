"""Starter record templates for `research new KIND`. Never writes the journal.

Templates contain the required fields and explicit `FILL:` placeholders for the
researcher's own inputs. They never contain results, passing controls, or
evidence; storing one as-is fails validation on purpose.
"""
import json
from pathlib import Path

from .errors import NoGDError
from .schemas import EVIDENCE_REQUIRED, ID, ID_PATTERN, KINDS, PITFALLS, statuses

FILL = 'FILL: '


def _base(kind, record_id, node):
    return {'id': record_id, 'kind': kind, 'status': KINDS[kind]['example_status'],
            'title': FILL + 'short name', 'summary': FILL + 'what this record claims or does',
            'scope': FILL + 'exactly what was or will be tested, and what is not claimed',
            'nodes': [node], 'priority': 50, 'links': [], 'expected_revision': 0}


def _experiment(row):
    row['protocol'] = {'registration': 'prospective', 'training': False,
                       'question': FILL + 'the bounded question', 'prediction': FILL + 'the falsifiable prediction',
                       'method': FILL + 'frozen procedure, runtime and inputs',
                       'controls': [FILL + 'control name, e.g. repeat_exact'],
                       'measurements': [FILL + 'measured quantity'],
                       'success': FILL + 'criterion decided before results', 'refutation': FILL + 'criterion that refutes',
                       'split': FILL + 'which panel and split; untouched confirmation data'}
    row['inputs'] = [{'id': 'plan', 'path': FILL + 'frozen plan, data or code; relative paths resolve against the workspace', 'role': 'plan'}]
    return row


EXTRAS = {'experiment': _experiment,
          'reconstruction': lambda r: dict(r, equivalence='numerical', tolerance=FILL + 'explicit numeric tolerance and scope'),
          'symbol': lambda r: dict(r, locator=None),
          'task': lambda r: r, 'hypothesis': lambda r: r, 'finding': lambda r: r, 'bug': lambda r: r,
          'patch': lambda r: r, 'lesson': lambda r: r}


def _node(workspace):
    if workspace is None:
        return FILL + 'canonical graph node ID, e.g. module:model.layers.3'
    nodes = json.loads((Path(workspace) / 'graph.json').read_text())['nodes']
    return next((n['id'] for n in nodes if n['kind'] == 'module'), nodes[0]['id'])


def template(kind, record_id='new_record', workspace=None, output=None):
    if kind not in KINDS:
        raise NoGDError('E_RECORD_KIND', 'unknown record kind', field='kind', accepted=sorted(KINDS))
    if not ID.fullmatch(record_id):
        raise NoGDError('E_RECORD_ID', 'record ID must be a safe stable identifier', field='id', accepted=ID_PATTERN)
    row = EXTRAS[kind](_base(kind, record_id, _node(workspace)))
    if row['status'] in EVIDENCE_REQUIRED:
        row['evidence'] = [{'id': 'evidence', 'path': FILL + 'evidence file; relative paths resolve against the workspace'}]
    if row.get('locator') is None:
        row.pop('locator', None)
    guide = {'template': row, 'kind': kind, 'purpose': KINDS[kind]['purpose'], 'valid_statuses': statuses(kind),
             'unresolved_inputs': sorted(_placeholders(row)), 'pitfalls': PITFALLS,
             'next_steps': ['replace every FILL: value', 'nogd research check WORKSPACE --input FILE',
                            'nogd research put WORKSPACE --input FILE'],
             'note': 'A template is not a registration and asserts no result; validation rejects unfilled placeholders.'}
    if output:
        _write_new(output, row)
    return guide


def _placeholders(value, path=''):
    if isinstance(value, str):
        return {path} if value.startswith(FILL) else set()
    if isinstance(value, list):
        return set().union(*[_placeholders(v, '%s[%d]' % (path, i)) for i, v in enumerate(value)] or [set()])
    if isinstance(value, dict):
        return set().union(*[_placeholders(v, (path + '.' if path else '') + k) for k, v in value.items()] or [set()])
    return set()


def _write_new(output, row):
    path = Path(output)
    if path.exists():
        raise NoGDError('E_OUTPUT_EXISTS', 'template output must be new: ' + str(path))
    path.write_text(json.dumps(row, indent=2) + '\n')


def unfilled(item):
    """Placeholder fields still present in a record (checked by research check/put)."""
    return sorted(_placeholders(item))
