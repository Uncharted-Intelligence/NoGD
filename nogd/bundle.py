"""Portable project bundles: content-addressed export and verified import.

A bundle is a directory with `bundle.json` and `objects/<sha256>` files. It holds
the journal, project, graph, model identity and selected evidence. Every recorded
artifact is listed as `included`, `external` (deliberately left out) or `missing`.
Import writes a new workspace plus a relocation manifest; journal lines are copied
byte for byte, so original hashes and history are preserved. Nothing is uploaded,
no job is resumed, and no host is contacted.
"""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil

from . import __version__, relocation, research
from .checkpoint import object_sha, sha, write_json
from .errors import NoGDError
from .schemas import RECORD_SCHEMA

SCHEMA = 'nogd.bundle.v1'
SANITIZED_SCHEMA = 'nogd.sanitized-bundle.v1'
WORKSPACE_FILES = ['graph.json', 'manifest.json', 'notes.jsonl', 'observations.json',
                   'research/project.json', 'research/journal.jsonl',
                   'research/auxiliary.json', 'budget.json']
# Credential-like locations: key/config directories and files, and credential-named tokens. Plain words such as
# "tokens" or "tokenizer" (ordinary LLM evidence) are not credentials.
SECRET = re.compile(r'(^|/)(\.ssh|\.aws|\.gnupg|\.netrc|\.env|\.npmrc|\.pypirc|id_rsa|id_ed25519|id_ecdsa)($|/|\.)'
                    r'|credential|secret|(^|/)\.?token(\.txt|\.json)?$'
                    r'|(api|auth|access|refresh|bearer|session|github|hf)[_-]?(token|key)|\.pem$|\.key$', re.IGNORECASE)
LOCATIONS = {'included', 'external', 'missing'}
HEX = re.compile(r'[0-9a-f]{64}\Z')


def _artifacts(state):
    rows = {}
    for event in state['history']:
        for role in ['inputs', 'evidence']:
            for a in event['record'][role]:
                row = rows.setdefault(relocation.key(a['path'], a['sha256']), {
                    'recorded_path': a['path'], 'sha256': a['sha256'], 'bytes': a.get('bytes'), 'ids': [], 'roles': []})
                row['ids'] = sorted(set(row['ids']) | {a['id']}); row['roles'] = sorted(set(row['roles']) | {a.get('role', role)})
    return rows


def _decide(row, path, include, exclude, limit, checkpoint):
    """`path` is where the artifact lives on this machine (relocated for imported workspaces)."""
    names = set(row['ids']) | set(row['roles']); recorded = Path(row['recorded_path'])
    if SECRET.search(row['recorded_path']):
        return 'external', 'possible credential path; never copied'
    if checkpoint and (recorded == checkpoint or checkpoint in recorded.parents):
        return 'external', 'inside the model checkpoint; weights are never copied'
    if names & set(exclude) or (include is not None and not names & set(include)):
        return 'external', 'excluded by selection'
    if path is None or not path.is_file():
        return 'missing', 'not present with the recorded hash on the exporting machine'
    if path.stat().st_size > limit:
        return 'external', 'larger than --max-artifact-bytes'
    if sha(path) != row['sha256']:
        return 'missing', 'not present with the recorded hash on the exporting machine'
    return 'included', None


def _store(objects, path):
    digest = sha(path); target = objects / digest
    if not target.exists():
        shutil.copyfile(path, target)
    return digest


def _select(workspace, state, objects, include, exclude, limit):
    checkpoint = json.loads((Path(workspace) / 'manifest.json').read_text()).get('checkpoint')
    checkpoint = Path(checkpoint) if checkpoint else None; artifacts = []; mapping = relocation.load(workspace)
    for key, row in sorted(_artifacts(state).items()):
        path, _ = relocation.resolve(workspace, mapping, {'path': row['recorded_path'], 'sha256': row['sha256']})
        location, reason = _decide(row, path, include, exclude, limit, checkpoint)
        obj = _store(objects, path) if location == 'included' else None
        artifacts.append(dict(row, key=key, location=location, reason=reason, object=obj))
    return artifacts


def export_sanitized(workspace, output):
    """Write a redacted sharing export containing ONLY allowlisted aggregate fields and hashes.

    Strips all absolute workstation paths, raw journal notes, prompts, and local file locations.
    Bind this summary back to your private workspace via `journal_head` and `model.sha256`.
    """
    workspace = Path(workspace)
    state = research.read_only(workspace)
    output = Path(output)
    if output.exists():
        raise NoGDError('E_OUTPUT_EXISTS', 'sanitized bundle output must be new: ' + str(output))
    model_identity = json.loads((workspace / 'manifest.json').read_text(encoding='utf-8'))['identity']
    records_summary = []
    for rec_id in sorted(state['records']):
        rec = state['records'][rec_id]
        records_summary.append({
            'id': rec['id'],
            'kind': rec['kind'],
            'status': rec['status'],
            'outcome': rec.get('outcome'),
            'nodes': list(rec.get('nodes', [])),
            'checks': [
                {'name': c.get('name'), 'passed': bool(c.get('passed'))}
                for c in rec.get('checks', [])
            ],
            'input_digests': [
                {'id': a.get('id'), 'role': a.get('role', 'input'), 'sha256': a.get('sha256')}
                for a in rec.get('inputs', [])
            ],
            'evidence_digests': [
                {'id': a.get('id'), 'role': a.get('role', 'evidence'), 'sha256': a.get('sha256')}
                for a in rec.get('evidence', [])
            ],
        })
    payload = {
        'schema': SANITIZED_SCHEMA,
        'created_at': datetime.now(timezone.utc).isoformat(),
        'nogd': __version__,
        'sanitized': True,
        'model': model_identity,
        'journal_head': state['head'],
        'revisions': len(state['history']),
        'records_count': len(records_summary),
        'records': records_summary,
        'scope': 'Allowlisted aggregate summary only; local paths, raw journal text, prompts, and evidence bytes are omitted.',
    }
    output.mkdir(parents=True, exist_ok=False)
    manifest_path = output / 'sanitized-bundle.json'
    write_json(manifest_path, payload)
    return {
        'bundle': str(output.resolve()),
        'schema': SANITIZED_SCHEMA,
        'sanitized': True,
        'bundle_sha256': sha(manifest_path),
        'records': len(records_summary),
    }


def export(workspace, output, include=None, exclude=(), max_artifact_bytes=64 * 1024 * 1024, sanitize=False):
    """Write a new bundle directory; records stay byte-identical unless `sanitize=True`."""
    if sanitize:
        return export_sanitized(workspace, output)
    workspace = Path(workspace); state = research.read_only(workspace); output = Path(output)
    if output.exists():
        raise NoGDError('E_OUTPUT_EXISTS', 'bundle output must be new: ' + str(output))
    objects = output / 'objects'; objects.mkdir(parents=True)
    files = {n: _store(objects, workspace / n) for n in WORKSPACE_FILES if (workspace / n).is_file()}
    artifacts = _select(workspace, state, objects, include, exclude, max_artifact_bytes)
    manifest = {'schema': SCHEMA, 'created_at': datetime.now(timezone.utc).isoformat(), 'nogd': __version__,
                'model': json.loads((workspace / 'manifest.json').read_text())['identity'], 'workspace_files': files,
                'journal_head': state['head'], 'revisions': len(state['history']), 'records': len(state['records']),
                'artifacts': artifacts, 'objects': sorted({p.name for p in objects.iterdir()}),
                'self_contained': all(a['location'] == 'included' for a in artifacts),
                'model_weights': 'external: supply and verify the checkpoint by its fingerprint',
                'schemas': {'record': RECORD_SCHEMA, 'relocation': relocation.SCHEMA}}
    write_json(output / 'bundle.json', manifest)
    return {'bundle': str(output.resolve()), 'bundle_sha256': sha(output / 'bundle.json'), 'self_contained': manifest['self_contained'],
            'counts': {k: sum(a['location'] == k for a in artifacts) for k in ['included', 'external', 'missing']}}


def verify_bundle(folder):
    """Reject unknown files, unsafe names, links, and objects whose bytes differ from their name."""
    folder = Path(folder)
    manifest_path = folder / 'bundle.json'
    if not manifest_path.is_file():
        raise NoGDError('E_BUNDLE', 'bundle.json is missing: ' + str(folder), field='bundle.json')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest.get('schema') != SCHEMA:
        raise NoGDError('E_BUNDLE', 'unknown bundle schema', field='bundle.json', accepted=[SCHEMA])
    objects_dir = folder / 'objects'
    if not objects_dir.is_dir():
        raise NoGDError('E_BUNDLE', 'bundle objects directory is missing', field='objects')
    present = {p.name: p for p in objects_dir.iterdir()}
    if set(present) != set(manifest['objects']) or set(os.listdir(folder)) - {'bundle.json', 'objects'}:
        raise NoGDError('E_BUNDLE', 'bundle contents differ from its manifest', field='objects')
    for name, path in present.items():
        if not HEX.fullmatch(name) or path.is_symlink() or not path.is_file() or sha(path) != name:
            raise NoGDError('E_BUNDLE', 'corrupt or unsafe bundle object: ' + name, field='objects',
                                fix='re-export the bundle; never edit objects by hand')
    needed = set(manifest['workspace_files'].values()) | {a['object'] for a in manifest['artifacts'] if a['object']}
    if not needed <= set(present):
        raise NoGDError('E_BUNDLE', 'bundle manifest names objects that are absent', field='objects')
    _check_names(manifest)
    return manifest


def _unsafe(field, value):
    return NoGDError('E_BUNDLE', 'unsafe or malformed bundle %s: %r' % (field, value), field=field,
                         fix='re-export the bundle; never edit bundle.json by hand')


def _check_names(manifest):
    """Every name that becomes a write target is validated before anything is written."""
    for name, digest in manifest['workspace_files'].items():
        if name not in WORKSPACE_FILES or not HEX.fullmatch(str(digest)):
            raise _unsafe('workspace_files', name)
    for a in manifest['artifacts']:
        base = Path(str(a.get('recorded_path', ''))).name
        if not HEX.fullmatch(str(a.get('sha256'))) or base in ('', '.', '..') or a.get('location') not in LOCATIONS \
                or a.get('key') != relocation.key(a['recorded_path'], a['sha256']) \
                or (a.get('object') is not None) != (a['location'] == 'included') \
                or (a.get('object') is not None and not HEX.fullmatch(str(a['object']))):
            raise _unsafe('artifacts', a.get('key'))


def _relocation(manifest):
    entries = {}
    for a in manifest['artifacts']:
        path = 'artifacts/%s/%s' % (a['sha256'], Path(a['recorded_path']).name) if a['location'] == 'included' else None
        entries[a['key']] = {'location': a['location'], 'path': path, 'reason': a['reason'], 'ids': a['ids']}
    return {'schema': relocation.SCHEMA, 'bundle_journal_head': manifest['journal_head'], 'artifacts': entries,
            'note': 'Recorded paths are historical; resolution uses only this map, never the original paths.'}


def _copy(folder, digest, workspace, relative):
    """Write one object strictly inside the new workspace."""
    target = relocation._inside(workspace, relative); target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(folder / 'objects' / digest, target)


def _materialize(folder, workspace, manifest):
    for name, digest in manifest['workspace_files'].items():
        _copy(folder, digest, workspace, name)
    mapping = _relocation(manifest)
    for a in manifest['artifacts']:
        if a['object']:
            _copy(folder, a['object'], workspace, mapping['artifacts'][a['key']]['path'])
    write_json(relocation._inside(workspace, relocation.FILE), mapping)


def restore(folder, workspace, alias=None):
    """Import into a new workspace; optionally register a new alias. Never resumes jobs."""
    folder, workspace = Path(folder), Path(workspace)
    manifest = verify_bundle(folder)
    if workspace.exists():
        raise NoGDError('E_BUNDLE_CONFLICT', 'import destination must be new: ' + str(workspace), field='workspace')
    try:
        _materialize(folder, workspace, manifest)
        state = research.read_only(workspace)
        if state['head'] != manifest['journal_head'] or state['project']['model_sha256'] != manifest['model']['sha256']:
            raise NoGDError('E_BUNDLE_CONFLICT', 'restored journal or model identity differs from the bundle manifest')
        registered = research.register(alias, workspace) if alias else None
    except Exception:
        if workspace.exists():
            shutil.rmtree(workspace)
        raise
    return {'workspace': str(workspace.resolve()), 'journal_head': state['head'], 'revisions': len(state['history']),
            'integrity': research.verify(workspace, state), 'registered': registered, 'self_contained': manifest['self_contained'],
            'scope': 'Restored records and selected evidence; no jobs resumed, no host contacted, no compute allocated'}


def _local_keys(workspace, digest):
    """Recorded artifacts with this hash whose recorded file is gone or has changed since it was bound."""
    keys = set()
    for event in research.read_only(workspace)['history']:
        for a in event['record']['inputs'] + event['record']['evidence']:
            recorded = relocation._recorded(workspace, a['path'])
            if a['sha256'] == digest and (not recorded.is_file() or sha(recorded) != digest):
                keys.add(relocation.key(a['path'], digest))
    return sorted(keys)


def supply(workspace, digest, path):
    """Bind an artifact supplied on this machine by its hash: an imported bundle's external or missing
    artifact, or a local record's file that moved or was edited after binding (its exact bytes kept elsewhere)."""
    workspace = Path(workspace); mapping = relocation.load(workspace)
    keys = [k for k in (mapping or {}).get('artifacts', {}) if k.startswith(digest + ' ')] or _local_keys(workspace, digest)
    if not keys or sha(path) != digest:
        raise NoGDError('E_ARTIFACT_CHANGED', 'supplied file hash does not match a recorded artifact that needs it',
                            field='sha256')
    mapping = mapping or {'schema': relocation.SCHEMA, 'artifacts': {}}
    target = workspace / 'artifacts' / digest / Path(path).name; target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, target)
    for key in keys:
        mapping['artifacts'].setdefault(key, {}).update(location='supplied', path=str(target.relative_to(workspace)))
    write_json(workspace / relocation.FILE, mapping)
    return {'supplied': keys, 'path': str(target), 'integrity': research.verify(workspace, research.read_only(workspace))}
