"""Artifact resolution for imported projects without rewriting historical records.

An imported workspace carries `research/relocation.json`, mapping each recorded
(path, SHA-256) to an included bundle object, an intentionally external artifact,
or a missing one. Import maps every artifact recorded up to the bundle's journal
head, so for those the map is authoritative: nothing falls back to their original
absolute paths, and omissions are reported instead of hidden. An artifact absent from
the map was recorded after the import on this machine and resolves to its recorded path.
"""
import json
from pathlib import Path

from .errors import NoGDError

SCHEMA = 'nogd.relocation.v1'
FILE = 'research/relocation.json'
LOCATIONS = ['included', 'external', 'missing', 'supplied']


def key(path, digest):
    return digest + ' ' + path


def load(workspace):
    path = Path(workspace)/FILE
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    if data.get('schema') != SCHEMA or not isinstance(data.get('artifacts'), dict):
        raise NoGDError('E_BUNDLE', 'relocation manifest has an unknown schema', field=FILE)
    return data


def _inside(workspace, relative):
    root = Path(workspace).resolve(); target = (root/relative).resolve()
    if Path(relative).is_absolute() or root not in target.parents:
        raise NoGDError('E_BUNDLE', 'relocation path escapes the workspace: '+str(relative), field=FILE)
    return target


def _recorded(workspace, path):
    p = Path(path).expanduser()
    return p if p.is_absolute() else Path(workspace)/p


def resolve(workspace, mapping, artifact):
    """Return (path or None, location) for a recorded artifact."""
    if mapping is None:
        return _recorded(workspace, artifact['path']), 'recorded'
    entry = mapping['artifacts'].get(key(artifact['path'], artifact['sha256']))
    if entry is None:
        return _recorded(workspace, artifact['path']), 'recorded'
    if not entry.get('path'):
        return None, entry.get('location', 'missing')
    return _inside(workspace, entry['path']), entry['location']


def is_relocated(mapping, item):
    return (mapping is not None and isinstance(item.get('sha256'), str)
            and key(item['path'], item['sha256']) in mapping['artifacts'])


def bound_path(workspace, mapping, item):
    """Path to hash for a new revision: relocated artifacts resolve by recorded identity."""
    if is_relocated(mapping, item):
        path, _ = resolve(workspace, mapping, item)
        return path if path is not None else Path(workspace)/'__unavailable__'
    p = Path(item['path']).expanduser()
    return (p if p.is_absolute() else Path(workspace)/p).resolve()
