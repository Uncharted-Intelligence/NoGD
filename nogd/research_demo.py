"""Exercise the entire research loop on an explicit small known-defect network."""
from pathlib import Path

from . import checkpoint as cp, graph, research
from .demo import make_fixture, forward


def run(output):
    root = Path(output).resolve()
    if root.exists(): raise ValueError('research demo output must be new')
    root.mkdir(parents=True); base = root/'base'; make_fixture(base)
    ws = root/'workspace'; graph.inspect_model(base, ws)
    research.initialize(ws, 'Scalar network research laboratory',
                        'Reconstruct a known two-feature network, diagnose its sign defect, repair it, and retain counterexamples.')
    node = 'tensor:model.layers.0.mlp.down_proj.weight'; fingerprint = cp.fingerprint(base)
    cases = {'discovery':[-9.,-3.5,-1.,0.,.25,1.,4.,12.],
             'confirmation':[-17.,-7.25,-.125,.125,.75,2.5,31.]}
    cp.write_json(root/'cases.json', cases)
    cp.write_json(root/'source.json', fingerprint)
    replica = root/'reconstruction.py'
    replica.write_text('''"""Explicit reconstruction of the inspected scalar fixture; no weight loader."""
def original(x):
    return abs(x)

def repaired(x):
    return x
''')
    evidence = lambda name: [{'id':'result', 'path':str(root/name)}]
    def add(name, kind, title, status, **extra):
        return research.put(ws, {'id':name,'kind':kind,'title':title,'status':status,
                                'summary':title,'scope':'Known 1→2→1 scalar ReLU fixture; finite listed cases only, no language-model claim.',
                                'nodes':[node], **extra})
    add('output_sign', 'symbol', 'Negative-feature output coefficient', 'active', locator='flat index 1')
    add('sign_bug', 'bug', 'Negative inputs return the wrong sign', 'open')
    add('local_sign', 'hypothesis', 'Subtracting only the negative feature repairs the defect', 'open')
    add('global_sign', 'hypothesis', 'Negating the entire output repairs the defect', 'open')
    protocol = {'registration':'prospective','training':False,
                'question':'Which sign edit repairs identity while preserving positive inputs?',
                'prediction':'Only the second output coefficient must change sign.',
                'method':'Decode the two projections; compare a standalone abs(x) program; test local/global output edits and exact rollback.',
                'controls':['repeat','source_unchanged','rollback'],
                'measurements':['correct cases by split','replica maximum absolute error','positive-input regressions'],
                'success':'Exact values on both finite panels, no positive-input regression, and exact source rollback.',
                'refutation':'Any failed case, failed control, or positive-input regression rejects the proposed repair.',
                'split':'Eight discovery values and seven disjoint confirmation values fixed before any edit.'}
    exp = add('sign_experiment','experiment','Compare selective and global sign edits','planned',protocol=protocol,
              inputs=[{'id':'cases','path':str(root/'cases.json')},{'id':'model','path':str(root/'source.json')},
                      {'id':'replica','path':str(replica)},{'id':'runner','path':str(Path(__file__).resolve())}],
              links=[{'relation':'tests','target':'local_sign'},{'relation':'tests','target':'global_sign'}])
    exp = research.put(ws,dict(exp,expected_revision=exp['revision'],status='running'))
    # Both patches and outputs occur only after the immutable protocol is recorded.
    for name,operation in [('local',{'kind':'set','indices':[1],'value':-1.}),
                           ('global',{'kind':'scale','indices':[0,1],'value':-1.})]:
        recipe={'source_sha256':fingerprint['sha256'],'hypothesis':name+' sign edit',
                'operations':[dict(operation,tensor=node.removeprefix('tensor:'))]}
        cp.build_patch(base,root/(name+'-patch'),recipe)
        cp.export_patch(base,root/(name+'-patch'),root/name)
    cp.export_patch(root/'local',root/'local-patch',root/'restored',reverse=True)
    # Execute only the code authored above, not a journal-provided command.
    namespace={};exec(compile(replica.read_text(),str(replica),'exec'),namespace)
    rows=[]
    for split,values in cases.items():
        for x in values:
            y=forward(base,x)
            rows.append({'split':split,'x':x,'expected':x,'baseline':y,'repeat':forward(base,x),
                         'replica':namespace['original'](x),'candidate':forward(root/'local',x),
                         'candidate_replica':namespace['repaired'](x),'wrong_candidate':forward(root/'global',x),
                         'restored':forward(root/'restored',x)})
    checks={'repeat':all(r['baseline']==r['repeat'] for r in rows),
            'source_unchanged':cp.fingerprint(base)==fingerprint,
            'rollback':cp.fingerprint(root/'restored')==fingerprint and all(r['baseline']==r['restored'] for r in rows)}
    result={'fixture':'hand-constructed scalar network, not a trained model','training':False,'cases':rows,
            'controls':checks,'replica_max_abs_error':max(abs(r['baseline']-r['replica']) for r in rows),
            'candidate_replica_max_abs_error':max(abs(r['candidate']-r['candidate_replica']) for r in rows),
            'candidate_correct':sum(r['candidate']==r['expected'] for r in rows),
            'wrong_positive_regressions':sum(r['x']>0 and r['wrong_candidate']!=r['expected'] for r in rows),
            'scope':'Exact numeric values on 15 frozen finite inputs; no general model reconstruction claim'}
    if not all(checks.values()) or result['candidate_correct']!=len(rows) or result['replica_max_abs_error']!=0:
        raise ValueError('research demo validation failed')
    cp.write_json(root/'result.json',result)
    exp=research.put(ws,dict(exp,expected_revision=exp['revision'],status='completed',outcome='supported',
        evidence=evidence('result.json'),checks=[{'name':k,'passed':v,'evidence':['result']} for k,v in checks.items()]))
    for name,status in [('local_sign','supported'),('global_sign','refuted')]:
        old=research.show(ws,name)['record']
        research.put(ws,dict(old,expected_revision=old['revision'],status=status,evidence=evidence('result.json'),
            links=[{'relation':'derived_from','target':'sign_experiment'}]))
    add('selective_patch','patch','Selective output edit passes both panels','tested',
        evidence=evidence('result.json'),links=[{'relation':'tested_by','target':'sign_experiment'},{'relation':'addresses','target':'sign_bug'}])
    add('small_reconstruction','reconstruction','Standalone program matches the full tiny network','validated',
        equivalence='numerical',tolerance='Zero absolute error on both frozen finite panels; floating-point value equality.',
        evidence=evidence('result.json')+[{'id':'program','path':str(replica)}],links=[{'relation':'tested_by','target':'sign_experiment'}])
    add('preserve_working_cases','lesson','Every repair needs controls where the original already succeeds','adopted',
        evidence=evidence('result.json'),links=[{'relation':'derived_from','target':'global_sign'}])
    bug=research.show(ws,'sign_bug')['record']
    research.put(ws,dict(bug,expected_revision=bug['revision'],status='fixed',evidence=evidence('result.json'),
        links=[{'relation':'tested_by','target':'sign_experiment'}]))
    add('new_architecture','task','Establish controls before applying the workflow to a larger architecture','open',priority=70,
        links=[{'relation':'depends_on','target':'small_reconstruction'}])
    research.export_notebook(ws,root/'notebook');graph.render(ws,root/'index.html')
    return {'output':str(root),'result':result,'journal_records':len(research.read(ws)['records']),
            'integrity':research.verify(ws),'scope':'Software/workflow demonstration; researcher supplied the reconstruction and hypotheses'}
