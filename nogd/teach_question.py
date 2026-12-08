"""Select closed-form question regularization using an internal design validation split."""
import itertools
import torch


def split(n,seed):
    """A repeatable fifth of design examples, disjoint from each candidate's fitting rows."""
    order=torch.randperm(n,generator=torch.Generator().manual_seed(seed));fit=torch.ones(n,dtype=torch.bool)
    fit[order[:max(1,n//5)]]=False
    return fit,~fit


def measure(own,other,row,bias,theta=None):
    """Question separation at user ends; its fitting threshold is reused unchanged on validation."""
    yes=own.double()@row/(own.double()@bias);no=other.double()@row/(other.double()@bias)
    low,high=float(torch.quantile(yes,.05)),float(no.max());gap=low-high
    theta=high+max(.05,.25*gap) if theta is None else theta
    return dict(positive_rate=float((yes>theta).double().mean()),negative_rate=float((no<=theta).double().mean()),
                gap=gap,threshold=theta)


def rank(record):
    """Balance the required question coverage and preservation, then prefer a larger validation gap."""
    r=record['validation'];p,n=r['positive_rate'],r['negative_rate']
    return min(p/.9,n/.95),p+n,r['gap']


def select(own,other,ordinary,bias,algebra,question):
    """A fixed 48-setting grid, selected on internal design validation and refitted on all design rows."""
    a,av=split(len(own),271);b,bv=split(len(other),272);records=[]
    for within,weight,ridge in itertools.product((1.,10.,100.,1000.),(1.,10.,100.),(.001,.01,.1,1.)):
        row=question(own[a],other[b],ordinary,algebra,within,weight,ridge=ridge)
        trained=measure(own[a],other[b],row,bias)
        record=dict(within=within,negative_weight=weight,ridge=ridge,training=trained,
                    validation=measure(own[av],other[bv],row,bias,trained['threshold']))
        records.append(record)
    chosen=max(records,key=rank);within,weight,ridge=[chosen[k] for k in ('within','negative_weight','ridge')]
    row=question(own,other,ordinary,algebra,within,weight,ridge=ridge)
    info=dict(chosen=chosen,candidates=records,positive_validation_indices=av.nonzero().flatten().tolist(),
              negative_validation_indices=bv.nonzero().flatten().tolist(),normalizer='Unlabelled common design-state bias')
    return [(within,weight,row)],info
