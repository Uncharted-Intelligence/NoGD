"""Share answer writers across equal tokens when all measured conjunctions separate."""
import json
import sys
import torch


def combine(steps,partition,on):
    """Each output class includes every flagged example at all its answer positions."""
    return [tuple(torch.cat([steps[i][k][on] for i in group]) for k in (0,1)) for group in partition]


def construct(steps,answer,currents,x,current,first,on,algebra,gate_builder=None):
    """Split only classes whose design gates cannot separate; keep a bounded construction."""
    partition=[[i for i,t in enumerate(answer) if t==token] for token in dict.fromkeys(answer)];history=[]
    build=algebra.td.construct if gate_builder is None else gate_builder
    for iteration in range(4):
        combined=combine(steps,partition,on)
        gates,bias,details=build(combined,currents,x,current,first,algebra)
        bad=[i for i,r in enumerate(details) if r['gap']<=.05 and len(partition[i])>1]
        history.append(dict(groups=len(partition),minimum_gap=min(r['gap'] for r in details),split_groups=bad))
        if not bad:break
        if iteration==3:raise ValueError('Answer groups did not stabilize within four constructions')
        partition=[part for i,group in enumerate(partition) for part in ([[j] for j in group] if i in bad else [group])]
    if any(r['gap']<=0 for r in details):
        print('teach: answer groups '+json.dumps(dict(history=history,failed=[dict(r,positions=g) for r,g in zip(details,partition) if r['gap']<=0])),file=sys.stderr,flush=True)
        raise ValueError('Answer groups are not separated on design inputs')
    return partition,combined,gates,bias,details,history
