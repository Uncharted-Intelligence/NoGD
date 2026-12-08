"""Behavior search over notebook records and admitted block datasets. Read-only.

Record filters: text, kind, status. Dataset filters: prompt text, final argmax
token, and the declared target-pair margin (first target minus second). Results
are IDs with the matched fields; interpretation stays with the researcher.
"""
from .errors import NoGDError


def _text(query, *values):
    return not query or any(query.casefold() in str(v).casefold() for v in values if v is not None)


def records(workspace, query='', kind=None, status=None):
    from . import research
    state = research.read_only(workspace)
    return [{'workspace': str(workspace), 'id': r['id'], 'kind': r['kind'], 'status': r['status'], 'title': r['title'],
             'locator': r.get('locator')} for r in state['records'].values()
            if (kind is None or r['kind'] == kind) and (status is None or r['status'] == status)
            and _text(query, r['id'], r['title'], r['summary'], r['scope'], r.get('locator'))]


def _outcome(dataset, entry):
    from .blocks import state
    np = state.numpy(); arrays, row, _ = state.entry_arrays(dataset, entry['id'])
    logits = arrays.get('final.logits_last')
    if logits is None:
        return None, None
    targets = row.get('target_token_ids') or []
    margin = float(logits[targets[0]] - logits[targets[1]]) if len(targets) == 2 else None
    return int(np.argmax(logits)), margin


def _keep(argmax, margin, filters):
    if filters['argmax'] is not None and argmax != filters['argmax']:
        return False
    if filters['margin_below'] is not None and (margin is None or margin >= filters['margin_below']):
        return False
    return filters['margin_above'] is None or (margin is not None and margin > filters['margin_above'])


def dataset_entries(dataset, query='', **filters):
    from .blocks import state
    manifest = state.read_manifest(dataset); numeric = any(v is not None for v in filters.values()); out = []
    for entry in manifest['entries']:
        if not _text(query, entry['id'], entry.get('prompt'), entry.get('family')):
            continue
        argmax, margin = _outcome(dataset, entry) if numeric else (None, None)
        if numeric and not _keep(argmax, margin, filters):
            continue
        out.append({'dataset': str(dataset), 'entry': entry['id'], 'family': entry.get('family'),
                    'argmax': argmax, 'target_margin': margin, 'status': manifest['status']})
    return out


def search(query='', workspaces=(), datasets=(), kind=None, status=None, argmax=None, margin_below=None, margin_above=None):
    if not workspaces and not datasets:
        raise NoGDError('E_SCHEMA', 'search needs --workspace and/or --dataset', field='workspace')
    filters = {'argmax': argmax, 'margin_below': margin_below, 'margin_above': margin_above}
    found = [r for w in workspaces for r in records(w, query, kind, status)]
    entries = [r for d in datasets for r in dataset_entries(d, query, **filters)]
    return {'records': found, 'dataset_entries': entries, 'read_only': True,
            'scope': 'Text and outcome filters over stored records and captures; no model execution'}
