"""The single authoritative definition of record rules and published schemas.

`research.py` validates with these tables, `nogd schema` publishes them, and
the generated reference documentation is checked against them by tests.
"""
import re

RECORD_SCHEMA = 'nogd.research.v1'
ID_PATTERN = r'[a-z][a-z0-9_-]{0,95}'
ID = re.compile(ID_PATTERN + r'\Z')

KINDS = {
    'symbol': {'statuses': {'active': 'A current research name for canonical graph targets',
                            'retired': 'Kept for history; no longer used'},
               'purpose': 'A provisional research name for graph nodes, optionally scoped by a locator',
               'example_status': 'active'},
    'hypothesis': {'statuses': {'open': 'Not yet tested', 'supported': 'An experiment supports it',
                                'refuted': 'An experiment refutes it', 'inconclusive': 'Tested without a decision'},
                   'purpose': 'A falsifiable claim; use finding for an observation',
                   'example_status': 'open'},
    'experiment': {'statuses': {'draft': 'Editable protocol; not registered',
                                'planned': 'Registered: protocol and inputs frozen',
                                'running': 'Executing under the frozen protocol',
                                'completed': 'Every control passed with evidence; has an outcome',
                                'failed': 'Execution or a control failed; evidence retained',
                                'inconclusive': 'Ran but cannot decide the question'},
                   'purpose': 'A frozen protocol with controls, measurements and bound inputs',
                   'example_status': 'planned'},
    'finding': {'statuses': {'observed': 'A measured observation',
                             'intervention_supported': 'Supported by a controlled intervention',
                             'refuted': 'Contradicted by later evidence'},
                'purpose': 'An evidence-backed observation; note it does not use hypothesis statuses',
                'example_status': 'observed'},
    'bug': {'statuses': {'open': 'Known failure', 'localized': 'Located but not fixed',
                         'mitigated': 'Reduced with evidence', 'fixed': 'Fixed; tested by a completed experiment',
                         'rejected': 'Not a bug'},
            'purpose': 'A model or platform failure under investigation', 'example_status': 'open'},
    'patch': {'statuses': {'proposed': 'Candidate edit', 'tested': 'Tested by a completed experiment',
                           'rejected': 'Failed or withdrawn'},
              'purpose': 'A reversible weight edit or software change', 'example_status': 'proposed'},
    'reconstruction': {'statuses': {'proposed': 'Candidate program', 'partial': 'Matches part of the target',
                                    'validated': 'Within tolerance; tested by a completed experiment',
                                    'refuted': 'Fails its tolerance'},
                       'purpose': 'A standalone program claimed equivalent to a model component',
                       'example_status': 'proposed'},
    'task': {'statuses': {'open': 'To do', 'running': 'In progress', 'blocked': 'Waiting on a named blocker',
                          'done': 'Finished', 'cancelled': 'Abandoned'},
             'purpose': 'A unit of planned work', 'example_status': 'open'},
    'lesson': {'statuses': {'open': 'Proposed', 'adopted': 'Adopted with evidence', 'rejected': 'Not adopted'},
               'purpose': 'A platform or method lesson for future investigations', 'example_status': 'open'},
}
STATES = {kind: set(spec['statuses']) for kind, spec in KINDS.items()}
EVIDENCE_REQUIRED = {'supported', 'refuted', 'observed', 'intervention_supported', 'completed',
                     'failed', 'mitigated', 'fixed', 'tested', 'validated', 'adopted'}
DONE = {'supported', 'refuted', 'inconclusive', 'completed', 'observed', 'intervention_supported',
        'fixed', 'rejected', 'tested', 'validated', 'done', 'adopted', 'active'}
OPEN_WORK = {'open', 'planned', 'proposed', 'partial', 'localized', 'mitigated', 'blocked'}
RELATIONS = {'depends_on': 'Needs the target to be finished first',
             'tests': 'This experiment tests the target', 'supports': 'Evidence for the target',
             'refutes': 'Evidence against the target', 'derived_from': 'Built from the target',
             'addresses': 'Works on the target bug or task', 'tested_by': 'Tested by the target experiment',
             'reconstructs': 'Reconstructs the target component', 'supersedes': 'Replaces the target',
             'related': 'Loosely related'}
COMMON_REQUIRED = {'id': 'safe stable identifier ' + ID_PATTERN, 'kind': 'one of the record kinds',
                   'status': 'a status valid for the kind', 'title': 'nonempty text',
                   'summary': 'nonempty text', 'scope': 'nonempty text: what was and was not tested',
                   'nodes': 'nonempty unique list of canonical graph node IDs; "model" for a whole-model (behavioral) claim'}
COMMON_OPTIONAL = {'priority': 'integer 0..100, default 50', 'links': 'list of {relation, target}',
                   'inputs': 'list of artifacts {id, path, sha256?, role?}; relative paths resolve against the workspace',
                   'evidence': 'list of artifacts {id, path, sha256?, role?}; relative paths resolve against the workspace',
                   'locator': 'scope within the nodes, e.g. "flat index 1" or "blocks:0-24"',
                   'expected_revision': 'current revision when updating (0 for new records)'}
PROTOCOL_TEXT = ['question', 'prediction', 'method', 'success', 'refutation', 'split']
PROTOCOL_LISTS = ['controls', 'measurements']
REGISTRATIONS = ['prospective', 'retrospective']
OUTCOMES = ['supported', 'refuted', 'inconclusive']
EQUIVALENCE = ['numerical', 'behavioral', 'structural']
TESTED_STATUSES = {'patch': 'tested', 'reconstruction': 'validated', 'bug': 'fixed'}
BLOCK_LOCATOR = re.compile(r'blocks:(\d+)(?:-(\d+))?\Z')
PITFALLS = [
    'A hypothesis may be supported or refuted; a finding uses observed, intervention_supported or refuted.',
    'Artifact IDs must be unique within one list (inputs and evidence are separate lists).',
    'A completed experiment needs one passing check per registered control, each naming evidence IDs.',
    'A prospective experiment must be stored as planned before it may be running, completed or failed.',
    'Once planned, protocol and inputs are frozen; create a follow-up experiment instead of editing.',
    'Updating a record needs expected_revision equal to its current revision.',
]


def statuses(kind):
    return sorted(STATES[kind])


def block_range(locator):
    """Parse a `blocks:k` or `blocks:k-m` locator into an inclusive range."""
    match = BLOCK_LOCATOR.fullmatch(locator or '')
    if not match:
        return None
    start = int(match.group(1))
    end = int(match.group(2)) if match.group(2) is not None else start
    return (start, end) if start <= end else None
