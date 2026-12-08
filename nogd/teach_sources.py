"""Construct and normalize a late source independently of earlier marker edits."""
import math
import torch
from . import teach_gate as tg
from . import teach_source_correction as correction


def select(data,d,ordinary,asks,algebra,normalized):
    """Fixed identity and question settings, selected only on stored design signals."""
    own,other,rest,same,first,check=data;negatives=torch.cat([other,rest,same,first,check]);choices=[]
    for within in (100.,1000.,10000.,100000.):
        flag,info=tg.identity(*data,d,algebra,within,ordinary,normalized=normalized)
        gate,up,record=tg.select_rows(own,negatives,flag,d,60.,asks)
        record.update(identity=info,ready=tg.ready(record))
        ask=next(row for a,b,row in asks if a==record['within'] and b==record['negative_weight'])
        choices.append((dict(gate=gate,up=up,bias=d,ask=ask,flag=flag),record))
    rows,record=max(choices,key=lambda v:(v[1]['ready'],v[1]['gap']))
    return rows,dict(record,identity_candidates=[v[1] for v in choices],normalized_identity=normalized)


def rescalable(record):
    """A consistently positive signal can be normalized even below unit amplitude."""
    keys=('gap','stored_signal_median','stored_positive_coverage','stored_signal_coverage','normalized_negative_signal_max')
    values=[record[k] for k in keys]
    return all(math.isfinite(v) for v in values) and values[0]>0 and values[1]>.05 and min(values[2:4])>=.95 and values[4]<.05


def precision(data,rows,base):
    """Fixed gap fractions; measure stored emissions relative to their median write."""
    own,other,rest,same,first,check=data;negative=torch.cat([other,rest,same,first,check]);d=rows['bias'];choices=[]
    for fraction in (.25,.5,.75):
        threshold=base['high']+max(.05,fraction*base['gap']);width=max(.05,base['low']-threshold)
        gate=60*(rows['ask']+base['weight']*rows['flag']-threshold*d)/width
        signal=tg.stored_signal(own,gate,d,15.);no=tg.stored_signal(negative,gate,d,15.);median=float(signal.median())
        record=dict(base,precision_fraction=fraction,threshold=threshold,width=width,stored_signal_median=median,
                    stored_positive_coverage=float((own.double()@gate.to(torch.bfloat16).double()>0).double().mean()),
                    stored_signal_coverage=float((signal>.5*median).double().mean()),stored_negative_signal_max=float(no.abs().max()),
                    stored_negative_gate_max=float((negative.double()@gate.to(torch.bfloat16).double()).max()),
                    normalized_negative_signal_max=float(no.abs().max())/max(median,1e-30))
        record['ready']=rescalable(record);choices.append(dict(rows,gate=gate[None],record=record))
    return choices


def from_data(data,marker,algebra):
    """Fit a source on an explicit design panel; retain every rejected fixed setting."""
    data=data[:6]
    d=tg.bias([data[i] for i in (0,1,2,4)]);ordinary=algebra.noise(data[2])
    asks=[(a,b,tg.question(data[0],data[1],.1*ordinary,algebra,a,b)) for a,b in tg.QUESTION_SETTINGS+((1000.,10.),)]
    rows,base=select(data,d,ordinary,asks,algebra,False)
    normalized,record=select(data,d,ordinary,asks,algebra,True)
    options=precision(data,normalized,record)
    if not tg.ready(base) and tg.ready(record):rows,base=normalized,record
    base=dict(base,label='user_end',marker_token=marker,terminal_stop_negatives=len(data[3]))
    source=dict(rows,label='user_end',token=marker,record=base) if tg.ready(base) else None
    return source,options,dict(original=base,normalized=record)


def prepare(model,m,algebra):
    """Correct the original detector against broader controls before a complete refit."""
    m['marker']=m['end'];initial=correction.capture(model,m,algebra)
    data=algebra.tcontrols.extend(model,m,len(model.model.layers)-2,initial,algebra)
    return correction.prepare(initial,data,m['end'],algebra,from_data,len(m.get('source_heads',[])))


def refine(model,m,report,algebra):
    """Tighten the stored source and preserve its median write."""
    stage=report['decision']['stage'];sources=stage['sources'];options=m.pop('source_precision',[])
    if not options or not any(s['label']=='user_end' for s in sources):return
    valid=[v for v in options if v['record']['ready'] and (len(sources)>1 or v['record']['precision_fraction']==.25)]
    if not valid:
        report['source_precision_refinement']=dict(skipped=True,candidates=[v['record'] for v in options]);return
    picked=max(valid,key=lambda v:v['record']['precision_fraction']);new=picked['record']
    index=next(i for i,s in enumerate(sources) if s['label']=='user_end');old=sources[index];ids=stage['neurons'][2*index:2*index+2]
    scale=old['stored_signal_median']/new['stored_signal_median']
    gate,up,_=algebra.clamped(picked['gate'],picked['up'],picked['bias'],torch.zeros_like(picked['bias']),15.)
    down=model.model.layers[stage['block']].mlp.down_proj.weight[:,ids].detach().cpu().double().T*scale
    algebra.install(model,stage['block'],ids,gate,up,down)
    sources[index]=dict(new,label=old['label'],marker_token=old['marker_token'])
    report['source_precision_refinement']=dict(selection=dict(chosen=new,candidates=[v['record'] for v in options]),median_write_scale=scale,previous=old)
