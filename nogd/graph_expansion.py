"""Add explicit components from a hash-bound full graph to a focused workspace."""
import json
from pathlib import Path

from . import checkpoint as cp
from .research import _lock, _load


def expand(workspace, source_graph, requested, output):
    workspace, source_graph, output = map(Path, [workspace, source_graph, output])
    if not requested or len(set(requested)) != len(requested):
        raise ValueError('explicit unique component IDs required')
    source = json.loads(source_graph.read_text()); source_hash = cp.sha(source_graph)
    source_nodes = {n['id']: n for n in source['nodes']}
    if len(source_nodes) != len(source['nodes']): raise ValueError('duplicate source graph node')
    with _lock(workspace):
        if output.exists(): raise FileExistsError(output)
        path = workspace/'graph.json'; before = path.read_bytes(); graph = json.loads(before)
        manifest = json.loads((workspace/'manifest.json').read_text())
        identity = manifest['identity']['sha256']
        if graph['model_sha256'] != identity or source['model_sha256'] != identity:
            raise ValueError('checkpoint graph identity differs')
        if graph.get('source_graph_sha256') != source_hash:
            raise ValueError('full source graph is not the bound source')
        existing = {n['id']: n for n in graph['nodes']}
        if len(existing) != len(graph['nodes']): raise ValueError('duplicate focused graph node')
        include = set()
        def ancestors(name, active):
            if name in active: raise ValueError('source parent cycle')
            if name in include: return
            if name not in source_nodes: raise ValueError('unknown source component: '+name)
            parent = source_nodes[name].get('parent')
            if parent: ancestors(parent, active | {name})
            include.add(name)
        for name in requested: ancestors(name, set())
        # Keep local names/annotations and all original node values. Structural
        # disagreements are rejected instead of silently replacing a component.
        immutable = ['kind', 'name', 'parent', 'dtype', 'shape', 'file', 'start', 'data_offsets', 'bytes']
        for name in include & set(existing):
            if any(existing[name][k] != source_nodes[name][k] for k in immutable
                   if k in existing[name] and k in source_nodes[name]):
                raise ValueError('existing component identity differs: '+name)
        added = sorted(include - set(existing))
        graph['nodes'] += [source_nodes[name] for name in added]
        final_ids = {n['id'] for n in graph['nodes']}
        seen = {cp.object_sha(e) for e in graph['edges']}; edge_count = 0
        for e in source['edges']:
            if e['source'] in final_ids and e['target'] in final_ids and cp.object_sha(e) not in seen:
                graph['edges'].append(e); seen.add(cp.object_sha(e)); edge_count += 1
        if any(n.get('parent') and n['parent'] not in final_ids for n in graph['nodes']):
            raise ValueError('focused graph has a dangling parent')
        if any(e['source'] not in final_ids or e['target'] not in final_ids for e in graph['edges']):
            raise ValueError('focused graph has a dangling edge')
        after = (json.dumps(graph, indent=2, allow_nan=False)+'\n').encode()
        if after != before and (workspace/'research/journal.jsonl').exists():
            for record in _load(workspace)['records'].values():
                for artifact in record.get('inputs', []) + record.get('evidence', []):
                    if Path(artifact['path']).resolve() == path.resolve():
                        raise ValueError('current graph is a frozen research artifact: '+record['id'])
        output.mkdir(parents=True)
        (output/'graph.before.json').write_bytes(before)
        (output/'graph.after.json').write_bytes(after)
        report = {'schema': 'nogd.graph-expansion.v1', 'model_sha256': identity,
            'source_graph_sha256': source_hash, 'requested': requested, 'added_nodes': added,
            'added_edges': edge_count, 'preserved_nodes': len(existing),
            'before_sha256': cp.sha(output/'graph.before.json'),
            'after_sha256': cp.sha(output/'graph.after.json'), 'status': 'prepared',
            'scope': 'Structural graph expansion only; existing component names, notes, records and checkpoint bytes retained.'}
        cp.write_json(output/'manifest.json', report)
        temp = workspace/'graph.expansion.tmp'
        with temp.open('xb') as f: f.write(after)
        temp.replace(path)
        if path.read_bytes() != after: raise ValueError('graph expansion readback differs')
        report['status'] = 'applied'; cp.write_json(output/'manifest.json', report)
        return report
