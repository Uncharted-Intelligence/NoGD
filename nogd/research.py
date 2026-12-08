"""Persistent, model-bound research records. No model execution or training.

The journal preserves revisions and checks accidental corruption. Its checksums
are not signatures and cannot prove that a researcher's interpretation is true.
Record rules come from `schemas.py`; errors carry stable codes from `errors.py`.
"""
import copy
from contextlib import contextmanager
from datetime import datetime, timezone
try:
    import fcntl
except ImportError:  # Windows
    fcntl = None
import html
import json
import os
from pathlib import Path
import re

from . import relocation
from .checkpoint import object_sha, sha, write_json
from .errors import NoGDError
from .schemas import (DONE, EQUIVALENCE, EVIDENCE_REQUIRED, ID, ID_PATTERN, OUTCOMES, PROTOCOL_LISTS,
                      PROTOCOL_TEXT, REGISTRATIONS, STATES, TESTED_STATUSES, block_range, statuses)
from .schemas import RELATIONS as _RELATIONS

RELATIONS = set(_RELATIONS)


def _registry_path():
    default = Path.home() / '.local' / 'share' / 'nogd'
    return Path(os.environ.get('NOGD_HOME', default)) / 'projects.json'


def _registry():
    path = _registry_path()
    return json.loads(path.read_text()) if path.exists() else {}


def _flock(handle, exclusive=True):
    if fcntl is not None:
        fcntl.flock(handle, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)


def _funlock(handle):
    if fcntl is not None:
        fcntl.flock(handle, fcntl.LOCK_UN)


def register(name, workspace):
    if not isinstance(name, str) or not ID.fullmatch(name):
        raise NoGDError('E_RECORD_ID', 'safe project name required', field='name', accepted=ID_PATTERN,
                            fix='use lowercase letters, digits, _ or -, starting with a letter')
    workspace = Path(workspace).resolve(); state = read(workspace); path = _registry_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix('.lock').open('a') as lock:
        _flock(lock, exclusive=True)
        try:
            registry = _registry()
            record = {'workspace':str(workspace),'model_sha256':state['project']['model_sha256'],'title':state['project']['title']}
            if name in registry and registry[name] != record:
                raise NoGDError('E_ALIAS_CONFLICT', 'project name already bound; choose a new name', field='name',
                                    fix='nogd research projects lists existing aliases; aliases are never rebound')
            registry[name] = record; write_json(path,registry)
        finally:
            _funlock(lock)
    return {'name':name, **record}


def projects():
    path = _registry_path(); registry = json.loads(path.read_text()) if path.exists() else {}
    result = []
    for name,row in registry.items():
        try:
            identity,_ = _identity(row['workspace']); available = identity == row['model_sha256']
        except (ValueError, KeyError, FileNotFoundError): available = False
        result.append({'name':name, **row, 'available_and_same_model':available})
    return {'projects':result}


def resolve_workspace(value):
    """Resolve `@alias` through the registry; a literal path must be an existing workspace."""
    if not str(value).startswith('@'):
        if not (Path(value)/'graph.json').is_file():
            raise NoGDError('E_WORKSPACE', 'not a NoGD workspace (graph.json missing): '+str(value), field='workspace',
                                fix='create one with: nogd inspect MODEL --workspace NEW_DIR, or pass a registered @alias')
        return Path(value)
    name = str(value)[1:]; registry = _registry()
    if name not in registry:
        raise NoGDError('E_ALIAS_UNKNOWN', 'unknown project; use research projects', field='workspace',
                            accepted=sorted('@'+k for k in registry), fix='nogd research projects; '
                            'register with: nogd research register NAME WORKSPACE (registry: '+str(_registry_path())+')')
    row = registry[name]
    if not (Path(row['workspace'])/'graph.json').is_file():
        raise NoGDError('E_WORKSPACE', 'registered project workspace is missing: '+row['workspace'], field='workspace',
                            fix='restore the workspace, or import its bundle and register a new alias')
    if _identity(row['workspace'])[0] != row['model_sha256']:
        raise NoGDError('E_ALIAS_MODEL', 'registered project model changed', field='workspace',
                            fix='the alias is never rebound; register the changed workspace under a new name')
    return Path(row['workspace'])


def new_destination(value, label='output', *, must_not_exist=False):
    """A new output path is never an alias, so it cannot be confused with a project."""
    if str(value).startswith('@'):
        raise NoGDError('E_ALIAS_OUTPUT', label+' must be a new path, not an @alias', field=label,
                            fix='pass a directory or file path; aliases only name existing registered workspaces')
    path = Path(value)
    if must_not_exist and path.exists():
        raise NoGDError('E_OUTPUT_EXISTS', label+' already exists: '+str(path), field=label,
                            fix='choose a new output path; existing evidence is never overwritten')
    return path

def _identity(workspace):
    workspace = Path(workspace)
    graph = json.loads((workspace/'graph.json').read_text(encoding='utf-8'))
    manifest = json.loads((workspace/'manifest.json').read_text(encoding='utf-8'))
    if graph['model_sha256'] != manifest['identity']['sha256']:
        raise ValueError('graph/manifest checkpoint binding differs')
    nodes = {n['id']: n for n in graph['nodes']}
    if len(nodes) != len(graph['nodes']): raise ValueError('duplicate graph nodes')
    return graph['model_sha256'], nodes


@contextmanager
def _lock(workspace):
    path = Path(workspace)/'research'
    path.mkdir(exist_ok=True)
    with (path/'lock').open('a') as f:
        _flock(f, exclusive=True)
        try: yield path
        finally: _funlock(f)

def initialize(workspace, title, objective):
    model, _ = _identity(workspace)
    if not title.strip() or not objective.strip(): raise ValueError('title and objective required')
    with _lock(workspace) as root:
        if (root/'project.json').exists(): raise ValueError('research project already initialized')
        project = {'schema': 'nogd.research.v1', 'title': title, 'objective': objective,
                   'model_sha256': model, 'training_allowed': False}
        write_json(root/'project.json', project)
    return project


def allow_auxiliary(workspace, reason):
    """Open a notebook for experiments that fit a separate analysis model on activations (the studied model stays untrained).

    Recorded once in research/auxiliary.json, outside the journal chain; `reason` says who decided and why.
    """
    if not isinstance(reason, str) or not reason.strip():
        raise NoGDError('E_PROTOCOL_FIELD', 'a reason is required', field='reason')
    with _lock(workspace) as root:
        if not (root/'project.json').is_file():
            raise NoGDError('E_WORKSPACE', 'research notebook not initialized', field='workspace',
                                fix='nogd research init WORKSPACE --title TITLE --objective OBJECTIVE')
        if (root/'auxiliary.json').exists(): raise NoGDError('E_OUTPUT_EXISTS', 'auxiliary training is already allowed here')
        policy = {'schema': 'nogd.research-auxiliary.v1', 'allowed': True, 'reason': reason,
                  'created_at': datetime.now(timezone.utc).isoformat()}
        write_json(root/'auxiliary.json', policy)
    return policy


def read(workspace):
    with _lock(workspace):
        return _load(workspace)

@contextmanager
def _shared_lock(workspace):
    """Read-only lock: never creates the research directory or lock file."""
    path = Path(workspace)/'research'/'lock'
    if not path.exists():
        yield
        return
    with path.open('r') as f:
        _flock(f, exclusive=False)
        try: yield
        finally: _funlock(f)


def read_only(workspace):
    """Load the journal without writing anything (used by check, doctor, bundles)."""
    with _shared_lock(workspace):
        return _load(workspace)


def _artifacts(items, workspace, field='evidence'):
    if not isinstance(items, list):
        raise NoGDError('E_RECORD_FIELD', field+' must be a list of artifacts', field=field)
    result = []; seen = set(); mapping = relocation.load(workspace)
    for index, item in enumerate(items):
        name = item.get('id') if isinstance(item, dict) else None
        if not isinstance(name, str) or not ID.fullmatch(name) or name in seen:
            raise NoGDError('E_ARTIFACT_ID', 'artifact IDs must be safe and unique within their list',
                                field=f'{field}[{index}].id', accepted=ID_PATTERN,
                                fix='give every artifact in this list a distinct lowercase ID')
        result.append(_artifact(item, workspace, mapping, f'{field}[{index}]')); seen.add(name)
    return result


def _artifact(item, workspace, mapping, field):
    if not isinstance(item.get('path'), str) or not item['path']:
        raise NoGDError('E_RECORD_FIELD', 'artifact path required', field=field+'.path')
    p = relocation.bound_path(workspace, mapping, item)
    if not p.is_file():
        raise NoGDError('E_ARTIFACT_MISSING', 'evidence file missing: '+str(p), field=field+'.path',
                            fix='create the file first or correct the path; relative paths resolve against the workspace')
    digest = sha(p)
    if item.get('sha256', digest) != digest:
        raise NoGDError('E_ARTIFACT_CHANGED', 'evidence hash differs: '+str(p), field=field+'.sha256',
                            fix='restore the original bytes, or omit sha256 to bind the current file in a new revision')
    path = item['path'] if relocation.is_relocated(mapping, item) else str(p)
    return {'id': item['id'], 'path': path, 'sha256': digest, 'bytes': p.stat().st_size,
            'role': item.get('role', 'evidence')}


def _status_fix(kind, status):
    owners = sorted(k for k, values in STATES.items() if status in values and k != kind)
    hint = ' ('+repr(status)+' is a status of: '+', '.join(owners)+')' if owners else ''
    return 'use one of '+', '.join(statuses(kind))+' for a '+kind+hint


def _check_identity(row, old):
    if not isinstance(row.get('id'), str) or not ID.fullmatch(row['id']):
        raise NoGDError('E_RECORD_ID', 'record ID must be a safe stable identifier', field='id', accepted=ID_PATTERN)
    kind = row.get('kind')
    if kind not in STATES:
        raise NoGDError('E_RECORD_KIND', 'unknown kind/status: unknown kind '+repr(kind), field='kind',
                            accepted=sorted(STATES), fix='choose a kind; nogd research new KIND prints a template')
    if row.get('status') not in STATES[kind]:
        raise NoGDError('E_RECORD_STATUS', 'invalid status for this kind: '+repr(row.get('status'))+' is not a '+kind+' status',
                            field='status', accepted=statuses(kind), fix=_status_fix(kind, row.get('status')))
    if old and kind != old['kind']:
        raise NoGDError('E_RECORD_KIND', 'record kind is immutable', field='kind', fix='create a new record ID')
    if old and kind == 'symbol' and (row.get('nodes') != old['nodes'] or row.get('locator') != old.get('locator')):
        raise NoGDError('E_RECORD_TARGET', 'symbol target/locator is immutable; use a new symbol', field='nodes')


def _check_fields(row):
    for key in ['title', 'summary', 'scope']:
        if not isinstance(row.get(key), str) or not row[key].strip():
            raise NoGDError('E_RECORD_FIELD', key+' required', field=key, fix='provide nonempty text')
    nodes = row.get('nodes')
    if (not isinstance(nodes, list) or not nodes or any(not isinstance(n, str) for n in nodes)
            or len(set(nodes)) != len(nodes)):
        raise NoGDError('E_RECORD_TARGET', 'nonempty unique node targets required', field='nodes',
                            fix='list canonical graph node IDs such as "module:model.layers.3", or "model" for a whole-model behavioral claim')
    if type(row.get('priority', 50)) is not int or not 0 <= row.get('priority', 50) <= 100:
        raise NoGDError('E_RECORD_FIELD', 'priority must be an integer from 0 to 100', field='priority')
    locator = row.get('locator')
    if locator is not None and (not isinstance(locator, str) or not locator.strip()
                                or (locator.startswith('blocks:') and block_range(locator) is None)):
        raise NoGDError('E_RECORD_FIELD', 'locator must be nonempty text; block ranges are blocks:K or blocks:K-M with K<=M',
                            field='locator', accepted=['blocks:0-24', 'blocks:7', 'flat index 1'])


def _check_links(row, state):
    links = row.get('links', [])
    if not isinstance(links, list) or any(not isinstance(x, dict) for x in links):
        raise NoGDError('E_RECORD_LINK', 'links must be a list of {relation, target}', field='links')
    if len({(x.get('relation'), x.get('target')) for x in links}) != len(links):
        raise NoGDError('E_RECORD_LINK', 'duplicate research link', field='links')
    for link in links:
        if link.get('relation') not in RELATIONS or link.get('target') not in state['records'] or link.get('target') == row['id']:
            raise NoGDError('E_RECORD_LINK', 'unknown, dangling, or self research link: '+json.dumps(link),
                                field='links', accepted=sorted(RELATIONS), fix='link only to existing record IDs')


def _check_cycle(start, rows):
    active, done = set(), set()
    def visit(name):
        if name in active:
            raise NoGDError('E_RECORD_LINK', 'dependency cycle', field='links', fix='remove a depends_on link that closes the loop')
        if name in done: return
        active.add(name)
        for link in rows[name].get('links', []):
            if link['relation'] == 'depends_on': visit(link['target'])
        active.remove(name); done.add(name)
    visit(start)


def _check_protocol(protocol):
    if not isinstance(protocol, dict):
        raise NoGDError('E_PROTOCOL_FIELD', 'protocol required', field='protocol')
    for key in PROTOCOL_TEXT:
        if not isinstance(protocol.get(key), str) or not protocol[key].strip():
            raise NoGDError('E_PROTOCOL_FIELD', 'protocol '+key+' required', field='protocol.'+key, fix='provide nonempty text')
    for key in PROTOCOL_LISTS:
        values = protocol.get(key)
        if not isinstance(values, list) or not values or any(not isinstance(v, str) or not v.strip() for v in values):
            raise NoGDError('E_PROTOCOL_FIELD', 'protocol '+key+' required', field='protocol.'+key,
                                fix='provide a nonempty list of distinct names')
        if len(set(values)) != len(values):
            raise NoGDError('E_PROTOCOL_FIELD', 'duplicate protocol '+key, field='protocol.'+key)
    if protocol.get('training') is not False:
        raise NoGDError('E_TRAINING', 'this workspace permits no training', field='protocol.training', accepted=[False])
    if protocol.get('registration') not in REGISTRATIONS:
        raise NoGDError('E_PROTOCOL_FIELD', 'registration provenance required', field='protocol.registration', accepted=REGISTRATIONS)


def _check_auxiliary(protocol, state):
    """An optional `auxiliary_training` text declares a fitted analysis model; the notebook must have been opened for it."""
    text = protocol.get('auxiliary_training')
    if text is None:
        return
    if not isinstance(text, str) or not text.strip():
        raise NoGDError('E_PROTOCOL_FIELD', 'auxiliary_training must describe the fitted analysis model', field='protocol.auxiliary_training')
    if not state.get('auxiliary', {}).get('allowed'):
        raise NoGDError('E_TRAINING', 'this notebook is not open for auxiliary analysis models', field='protocol.auxiliary_training',
                            fix='nogd research allow-auxiliary WORKSPACE --reason TEXT (the studied model is still never trained)')


def _check_experiment(row, old, state):
    protocol = row.get('protocol', {})
    _check_protocol(protocol); _check_auxiliary(protocol, state)
    if row['status'] != 'draft' and not row['inputs']:
        raise NoGDError('E_PROTOCOL_FIELD', 'frozen experiment inputs/code required', field='inputs',
                            fix='bind the frozen plan, data and code as input artifacts before leaving draft')
    row['plan_sha256'] = object_sha({'protocol': protocol, 'inputs': row['inputs']})
    frozen = bool(old and old.get('protocol_frozen'))
    if frozen and (old['plan_sha256'] != row['plan_sha256'] or row['status'] == 'draft'):
        raise NoGDError('E_PROTOCOL_FROZEN', 'frozen protocol/inputs cannot change; create a follow-up experiment',
                            field='protocol', fix='copy the protocol into a new experiment ID linked with supersedes')
    row['protocol_frozen'] = frozen or row['status'] != 'draft'
    if protocol['registration'] == 'prospective' and row['status'] not in ['draft', 'planned'] and (not old or old['status'] == 'draft'):
        raise NoGDError('E_REGISTRATION_ORDER', 'prospective experiment must be planned before execution/results',
                            field='status', accepted=['draft', 'planned'], fix='store it as planned first, then update it')
    if row['status'] == 'completed':
        _check_completed(row, protocol)


def _check_completed(row, protocol):
    checks = row.get('checks', [])
    if not isinstance(checks, list) or any(not isinstance(c, dict) or not isinstance(c.get('name'), str) for c in checks):
        raise NoGDError('E_CONTROL_MISSING', 'completed experiment checks must be a list of {name, passed, evidence}', field='checks')
    if len({c['name'] for c in checks}) != len(checks):
        raise NoGDError('E_CONTROL_MISSING', 'duplicate control checks', field='checks')
    measured = {c['name']: c for c in checks}; evidence = {e['id'] for e in row['evidence']}
    for control in protocol['controls']:
        c = measured.get(control, {}); bound = c.get('evidence')
        if c.get('passed') is not True or not isinstance(bound, list) or not bound or not set(bound) <= evidence:
            raise NoGDError('E_CONTROL_MISSING', 'completed experiment needs passing, evidence-bound controls: '+control,
                                field='checks', accepted=protocol['controls'], fix='add {"name": "'+control+'", "passed": true, '
                                '"evidence": [ID]} with IDs from this record\'s evidence; a failed control means status failed')
    if row.get('outcome') not in OUTCOMES:
        raise NoGDError('E_OUTCOME', 'completed experiment needs a scoped outcome', field='outcome', accepted=OUTCOMES)


def _check_tested(row, rows):
    if TESTED_STATUSES.get(row['kind']) != row['status']:
        return
    tests = [rows[l['target']] for l in row['links'] if l['relation'] == 'tested_by']
    if not tests or any(x['kind'] != 'experiment' or x['status'] != 'completed' for x in tests):
        raise NoGDError('E_TEST_LINK', 'tested patch/reconstruction needs completed experiment links', field='links',
                            fix='link {"relation": "tested_by", "target": EXPERIMENT_ID} to a completed experiment')


def _validate(row, state, old):
    _check_identity(row, old)
    _check_fields(row)
    _check_links(row, state)
    _check_cycle(row['id'], dict(state['records'], **{row['id']: row}))
    if row['status'] in EVIDENCE_REQUIRED and not row['evidence']:
        others = sorted(STATES[row['kind']] - EVIDENCE_REQUIRED)
        raise NoGDError('E_EVIDENCE_REQUIRED', 'this research status requires evidence', field='evidence', accepted=others,
                            fix='attach at least one artifact under evidence (relative paths resolve against the workspace)'
                            + (', or use a status listed in accepted' if others else '; every %s status needs evidence' % row['kind']))
    if row['kind'] == 'experiment':
        _check_experiment(row, old, state)
    _check_tested(row, dict(state['records'], **{row['id']: row}))
    if row['kind'] == 'reconstruction' and (row.get('equivalence') not in EQUIVALENCE or not row.get('tolerance')):
        raise NoGDError('E_RECONSTRUCTION', 'reconstruction needs an equivalence level and explicit tolerance/scope',
                            field='equivalence', accepted=EQUIVALENCE)


def _check_nodes(row, nodes, state):
    unknown = [n for n in row['nodes'] if n not in nodes]
    if unknown:
        raise NoGDError('E_RECORD_TARGET', 'unknown graph node: '+', '.join(unknown), field='nodes',
                            fix='use node IDs from graph.json; add stored structure with `nogd graph-expand`')
    if row['kind'] != 'symbol' or row['status'] != 'active' or row.get('locator'):
        return
    for x in state['records'].values():
        if x['id'] != row['id'] and x['kind'] == 'symbol' and x['status'] == 'active' and not x.get('locator') and set(x['nodes']) & set(row['nodes']):
            raise NoGDError('E_PRIMARY_SYMBOL', 'a primary symbol already names this node; revise it or use a scoped locator',
                                field='locator', fix='add a locator such as "blocks:0-24", or revise '+x['id'])


def _check_submission(item):
    """Reject non-objects, the research new wrapper, and unfilled template placeholders."""
    from .scaffold import unfilled
    if not isinstance(item, dict):
        raise NoGDError('E_SCHEMA', 'a record must be a JSON object', fix='nogd research new KIND prints a template')
    if isinstance(item.get('template'), dict) and 'id' not in item:
        raise NoGDError('E_SCHEMA', 'this is the research new output wrapper, not a record', field='template',
                            fix='use research new KIND --output FILE to write the bare record, or submit only its "template" value')
    if unfilled(item):
        raise NoGDError('E_RECORD_FIELD', 'template placeholders remain: ' + ', '.join(unfilled(item)),
                            field=unfilled(item)[0], fix='replace every "FILL: ..." value with your own input')


def _validated(workspace, item, state, nodes, model):
    _check_submission(item)
    row = copy.deepcopy(item); old = state['records'].get(row.get('id')) if isinstance(row.get('id'), str) else None
    expected = row.pop('expected_revision', 0)
    if type(expected) is not int or expected != (old['revision'] if old else 0):
        raise NoGDError('E_REVISION_STALE', 'stale revision; reload before updating', field='expected_revision',
                            accepted=[old['revision'] if old else 0], fix='research show WORKSPACE ID, then resend with that revision')
    for key in ['revision', 'model_sha256', 'updated_at', 'plan_sha256']: row.pop(key, None)
    row.setdefault('priority', 50); row.setdefault('links', [])
    row['inputs'] = _artifacts(row.get('inputs', []), workspace, 'inputs')
    row['evidence'] = _artifacts(row.get('evidence', []), workspace, 'evidence')
    _validate(row, state, old)
    _check_nodes(row, nodes, state)
    row.update(revision=expected+1, model_sha256=model)
    return row


def _append(root, state, row):
    event = {'sequence': len(state['history'])+1, 'previous': state['head'], 'record': row}
    event['sha256'] = object_sha(event)
    data = (json.dumps(event, allow_nan=False)+'\n').encode()
    # Atomic replace preserves the old journal if writing is interrupted.
    journal = root/'journal.jsonl'; temp = root/'journal.tmp'
    with temp.open('wb') as f:
        if journal.exists(): f.write(journal.read_bytes())
        f.write(data); f.flush(); os.fsync(f.fileno())
    os.replace(temp, journal)


def put(workspace, item):
    """Write a complete record revision. expected_revision prevents lost updates."""
    workspace = Path(workspace); model, nodes = _identity(workspace)
    # Read under the writer lock without recursively acquiring a second flock.
    with _lock(workspace) as root:
        state = _load(workspace)
        row = _validated(workspace, item, state, nodes, model)
        row['updated_at'] = datetime.now(timezone.utc).isoformat()
        _append(root, state, row)
        return row


def check(workspace, item):
    """Validate exactly as put would, without writing the journal or a lock file."""
    workspace = Path(workspace); model, nodes = _identity(workspace)
    state = read_only(workspace)
    row = _validated(workspace, item, state, nodes, model)
    return {'ok': True, 'would_write_revision': row['revision'], 'journal_head': state['head'], 'record': row,
            'scope': 'Dry run: the same validation as research put; nothing was written'}

def _load(workspace):
    model, nodes = _identity(workspace); root = Path(workspace)/'research'
    project = json.loads((root/'project.json').read_text())
    if project['model_sha256'] != model: raise ValueError('research checkpoint binding differs')
    history = []; records = {}; previous = object_sha(project); path = root/'journal.jsonl'
    for sequence, line in enumerate(path.read_text().splitlines() if path.exists() else [], 1):
        try: event = json.loads(line)
        except ValueError as error: raise ValueError('damaged journal; retain it for recovery') from error
        if event.get('sequence') != sequence or event.get('previous') != previous or object_sha({k:v for k,v in event.items() if k != 'sha256'}) != event.get('sha256'):
            raise ValueError('journal hash chain differs')
        row = event['record']; old = records.get(row['id'])
        if row['model_sha256'] != model or row['revision'] != (old['revision']+1 if old else 1): raise ValueError('record revision/model binding differs')
        if any(n not in nodes for n in row['nodes']): raise ValueError('record targets absent graph node')
        records[row['id']] = row; history.append(event); previous = event['sha256']
    auxiliary = json.loads((root/'auxiliary.json').read_text()) if (root/'auxiliary.json').exists() else {}
    return {'project': project, 'records': records, 'history': history, 'head': previous, 'auxiliary': auxiliary}

def _artifact_issue(workspace, mapping, artifact, checked):
    """Hash each distinct artifact once; imported bundles never fall back to old paths."""
    key = (artifact['path'], artifact['sha256'])
    if key not in checked:
        path, status = relocation.resolve(workspace, mapping, artifact)
        if path is None:
            checked[key] = status
        elif not path.is_file():
            checked[key] = 'missing'
        else:
            checked[key] = 'changed' if sha(path) != artifact['sha256'] else None
    return checked[key]


def _propagate(affected, records):
    # A conclusion depending on stale evidence is stale too, even if its own
    # summary still exists. Propagate across all provenance/dependency links.
    while True:
        # A superseding record replaces the stale one; it does not rely on its evidence.
        more = {x['id'] for x in records.values()
                if any(l['target'] in affected and l['relation'] != 'supersedes' for l in x['links'])}
        if more <= affected: return affected
        affected |= more


def verify(workspace, state=None):
    state = state or read_only(workspace); mapping = relocation.load(workspace); issues = []; checked = {}
    for event in state['history']:
        row = event['record']
        for artifact in row['inputs']+row['evidence']:
            issue = _artifact_issue(workspace, mapping, artifact, checked)
            if issue:
                issues.append({'record': row['id'], 'revision': row['revision'], 'artifact': artifact['id'],
                               'path': artifact['path'], 'issue': issue})
    affected = _propagate({i['record'] for i in issues}, state['records'])
    return {'ok': not issues, 'artifacts_checked': len(checked), 'issues': issues, 'affected_records': sorted(affected),
            'relocated': mapping is not None,
            'scope': 'Checks bytes and journal bindings, not scientific truth, signature authenticity, or GPU liveness'}


def evidence(workspace, record_id):
    """List one record's artifacts with their resolved location and integrity."""
    state = read_only(workspace); mapping = relocation.load(workspace)
    if record_id not in state['records']:
        raise NoGDError('E_RECORD_ID', 'unknown record: '+record_id, field='id', fix='research resume --query TEXT')
    rows = []
    for role in ['inputs', 'evidence']:
        for artifact in state['records'][record_id][role]:
            path, status = relocation.resolve(workspace, mapping, artifact)
            issue = _artifact_issue(workspace, mapping, artifact, {})
            rows.append({'list': role, 'id': artifact['id'], 'recorded_path': artifact['path'], 'sha256': artifact['sha256'],
                         'resolved_path': str(path) if path else None, 'location': status, 'issue': issue})
    return {'record': record_id, 'artifacts': rows, 'ok': not any(r['issue'] for r in rows)}

def resume(workspace, query='', check_artifacts=True):
    state = read_only(workspace); health = verify(workspace, state) if check_artifacts else {'ok': None, 'affected_records': [], 'issues': []}
    rows = list(state['records'].values()); stale = set(health['affected_records']); ready = []; blocked = []
    for row in rows:
        if row['kind'] not in ['task', 'hypothesis', 'experiment', 'reconstruction', 'lesson', 'bug'] or row['status'] not in ['open', 'planned', 'proposed', 'partial', 'localized', 'mitigated', 'blocked']:
            continue
        reasons = []
        if not check_artifacts: reasons.append('evidence not checked')
        if row['id'] in stale: reasons.append('stale or missing evidence in provenance')
        if row['status'] == 'blocked': reasons.append(row.get('blocker', 'explicitly blocked'))
        for link in row['links']:
            other = state['records'][link['target']]
            if link['relation'] == 'depends_on' and other['status'] not in DONE:
                reasons.append('waiting for '+other['id']+' ('+other['status']+')')
        target = dict(row, readiness_reasons=reasons)
        (blocked if reasons else ready).append(target)
    order = lambda x: (-x['priority'], x['id'])
    ready.sort(key=order); blocked.sort(key=order)
    matching = rows if not query else [r for r in rows if query.casefold() in json.dumps(r, ensure_ascii=False).casefold()]
    symbols = {n:r for r in rows if r['kind']=='symbol' and r['status']=='active' and not r.get('locator') for n in r['nodes']}
    return {'project': state['project'], 'journal_head': state['head'], 'revisions': len(state['history']),
            'records': matching, 'symbols': symbols, 'ready': ready, 'blocked': blocked,
            'in_progress': [r for r in rows if r['status']=='running'],
            'failed_or_refuted': [r for r in rows if r['status'] in ['failed', 'refuted', 'rejected']],
            'lessons': [r for r in rows if r['kind']=='lesson'], 'integrity': health,
            'selection_rule': 'Declared priority, then ID; dependencies and evidence checked. Readiness is not execution authorization.'}

def show(workspace, record_id):
    state = read_only(workspace)
    return {'record': state['records'][record_id],
            'history': [e for e in state['history'] if e['record']['id']==record_id],
            'incoming': [{'id':r['id'], **l} for r in state['records'].values() for l in r['links'] if l['target']==record_id]}


def _tally(rows):
    tally = {}
    for r in rows:
        tally.setdefault(r['kind'], {}); tally[r['kind']][r['status']] = tally[r['kind']].get(r['status'], 0) + 1
    return tally


def brief(view, limit=5, query=''):
    """Bound the default handoff; use show/search for progressive disclosure."""
    if not 1 <= limit <= 100: raise ValueError('resume limit must be between 1 and 100')
    def short(row):
        return {k:row[k] for k in ['id','kind','status','title','summary','scope','nodes','revision','priority','links','readiness_reasons'] if k in row}
    findings=sorted((r for r in view['records'] if r['kind'] in ['finding','bug','reconstruction']),key=lambda r:r['updated_at'],reverse=True)
    result={k:view[k] for k in ['project','journal_head','revisions','integrity','selection_rule']}
    result['counts']={k:len(view[k]) for k in ['records','ready','blocked','in_progress','failed_or_refuted','lessons']}
    result['records_by_kind_and_status']=_tally(view['records'])
    for key in ['ready','blocked','in_progress','failed_or_refuted','lessons']:
        result[key]=[short(r) for r in view[key][:limit]]
    result['recent_findings']=[short(r) for r in findings[:limit]]
    if query:result['matches']=[short(r) for r in view['records'][:limit]]
    result['next_read']='Use research show WORKSPACE ID for full evidence/history, or resume --query TEXT to find a component or question.'
    return result


def import_notes(workspace):
    """Preserve old notes as retrospective records without inventing experiments."""
    workspace = Path(workspace); state = read(workspace); imported = []; skipped = []
    source = workspace/'notes.jsonl'
    notes = [json.loads(x) for x in source.read_text().splitlines()] if source.exists() else []
    for note in notes:
        if note['model_sha256'] != state['project']['model_sha256']: raise ValueError('legacy note belongs to another model')
        name = 'note_'+note['id'][:24]; old = state['records'].get(name)
        if old:
            if old.get('legacy_note_sha256') != object_sha(note): raise ValueError('legacy note identity changed')
            skipped.append(name); continue
        kind = 'hypothesis' if note['status']=='hypothesis' else 'finding'
        row = {'id':name, 'kind':kind, 'title':note['claim'][:110], 'summary':note['claim'],
               'scope':note['scope'], 'nodes':[note['node']],
               'status':'open' if kind=='hypothesis' else note['status'],
               'legacy_note_id':note['id'], 'legacy_note_sha256':object_sha(note),
               'evidence':[{'id':'artifact_'+str(i), **e} for i,e in enumerate(note['evidence'])]}
        previous = note.get('resolves_hypothesis')
        if previous and 'note_'+previous[:24] in state['records']:
            row['links'] = [{'relation':'supports', 'target':'note_'+previous[:24]}]
        result = put(workspace,row); state['records'][name] = result; imported.append(name)
    return {'imported':imported, 'already_present':skipped, 'scope':'Historical annotations, not newly registered experiments'}


def _text(value):
    return html.escape(str(value)).replace('[', '\\[').replace(']', '\\]').replace('|', '\\|')


def export_notebook(workspace, output):
    """New snapshot, readable in Obsidian or any Markdown editor; source stays live."""
    output = Path(output)
    if output.exists(): raise ValueError('notebook export must be new; edited notes are not overwritten')
    view = resume(workspace); state = read(workspace)
    if view['journal_head'] != state['head']: raise ValueError('journal changed during export; retry')
    output.mkdir(parents=True); (output/'records').mkdir()
    write_json(output/'research.json', state)
    write_json(output/'resume.json', view)
    edges = [{'source':r['id'], 'target':l['target'], 'relation':l['relation']} for r in view['records'] for l in r['links']]
    write_json(output/'research-graph.json', {'model_sha256':view['project']['model_sha256'], 'nodes':view['records'], 'edges':edges})
    lines = ['# '+_text(view['project']['title']), '', _text(view['project']['objective']), '',
             'Generated research snapshot. Edit through NoGD to preserve revisions.', '',
             'Evidence integrity: **'+('passed' if view['integrity']['ok'] else 'needs attention')+'**.', '',
             '## Next investigations', '']
    for r in view['ready']: lines.append('- ['+_text(r['title'])+'](records/'+r['id']+'.md) — priority '+str(r['priority']))
    for label, key in [('Blocked','blocked'),('In progress','in_progress'),('Failed or refuted','failed_or_refuted'),('Platform lessons','lessons')]:
        lines += ['', '## '+label, '']
        for r in view[key]: lines.append('- ['+_text(r['title'])+'](records/'+r['id']+'.md) — '+_text('; '.join(r.get('readiness_reasons',[])) or r['status']))
    lines += ['', '## All records', '']
    for r in sorted(view['records'], key=lambda x:(x['kind'],x['id'])):
        lines.append('- ['+_text(r['title'])+'](records/'+r['id']+'.md) — '+r['kind']+' / '+r['status'])
        detail = ['# '+_text(r['title']), '', r['kind']+' / '+r['status']+' / revision '+str(r['revision']), '',
                  _text(r['summary']), '', '## Scope', '', _text(r['scope']), '', '## Stable targets', '']
        detail += ['- '+_text(n) for n in r['nodes']]
        detail += ['', '## Research links', '']
        for link in r['links']:
            target = state['records'][link['target']]
            detail.append('- '+link['relation']+': ['+_text(target['title'])+']('+target['id']+'.md)')
        detail += ['', '## Inputs and evidence', '']
        for a in r['inputs']+r['evidence']:
            detail += ['- '+_text(a['id'])+': '+_text(a['path']), '  SHA-256: `'+a['sha256']+'`']
        detail += ['', '## Full current record', '', '```json', json.dumps(r,indent=2,ensure_ascii=False).replace('```','\\u0060\\u0060\\u0060'), '```', '',
                   '## Revision history', '']
        for e in state['history']:
            if e['record']['id']==r['id']: detail.append('- Revision '+str(e['record']['revision'])+': '+_text(e['record']['title'])+' / '+e['record']['status']+' / `'+e['sha256']+'`')
        (output/'records'/(r['id']+'.md')).write_text('\n'.join(detail)+'\n')
    (output/'RESUME.md').write_text('\n'.join(lines)+'\n')
    return {'output':str(output.resolve()), 'records':len(view['records']), 'revisions':len(state['history']), 'integrity':view['integrity']}
