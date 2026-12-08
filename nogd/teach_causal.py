"""Capture source-present and source-absent answer states without changing stored lanes."""
from contextlib import contextmanager
from functools import partial
import torch
from . import teach_constraints


@contextmanager
def muted(model, stages):
    saved=[]
    try:
        with torch.no_grad():
            for stage in stages:
                down=model.model.layers[stage['block']].mlp.down_proj.weight;ids=stage['neurons']
                saved.append((down,ids,down[:,ids].detach().clone()));down[:,ids]=0
        yield
    finally:
        with torch.no_grad():
            for down,ids,value in saved:down[:,ids]=value


def counterfactual(model,m,stages,algebra):
    """Capture answer positions with programmed sources silent, retaining native edits."""
    with muted(model, stages):
        pairs = algebra.plain_steps(model, m)
    currents = [m['heads'][0][-1]] + m['answer'][:-1]
    return torch.cat([x for x,h in pairs]), torch.cat([torch.full((len(x),),t,dtype=torch.long) for (x,h),t in zip(pairs,currents)])


def disabled(decision, selected):
    stage = decision['stage']
    channels = stage['neurons']
    pairs = [dict(block=stage['block'], neurons=channels[i:i+2]) for i in range(0, len(channels), 2)]
    stages = [pair for i, pair in enumerate(pairs) if i != selected]
    if stage['sources'][selected]['label'] == 'user_end' and 'early' in decision:
        stages.append(decision['early'])
    return stages


def single_source_states(model, m, decisions, absent_start, algebra):
    """Keep positive design examples with a measured write from one source acting alone."""
    modes, records = [], []
    for index, source in enumerate(decisions['stage']['sources']):
        with muted(model, disabled(decisions, index)):
            steps = algebra.plain_steps(model, m)
        reading = (steps[0][0].double() - absent_start.double()) @ m['readout']
        median = float(reading.median())
        active = (reading >= .5*median) & (median > 0)
        included = float(active.double().mean()) >= .9
        records.append(dict(label=source['label'], target_count=len(active), strong_count=int(active.sum()), included=included))
        if included:
            modes.append([tuple(part[active] for part in pair) for pair in steps])
    return modes, records


def _zip_strict(*iterables):
    seqs = [list(it) for it in iterables]
    if seqs and len({len(s) for s in seqs}) != 1:
        raise ValueError('zip lengths differ')
    return zip(*seqs)


def merge_modes(steps, on, modes):
    combined = [tuple(torch.cat(parts) for parts in _zip_strict(*pairs))
                for pairs in _zip_strict(steps, *modes)]
    added = sum(len(mode[0][0]) for mode in modes)
    return combined, torch.cat([on, torch.ones(added, dtype=torch.bool)])


def corrected(model,m,report,build_inputs,absent,captured,records):
    """Use bounded inequality corrections only after the existing guards fail."""
    n=len(m['heads']);repairs=[];prepared=None;record=dict(steps=1,method='stored inequality fallback')
    build=partial(teach_constraints.construct,records=repairs)
    try:prepared=build_inputs(model,m,(absent[0][:n],absent[1][:n]),captured,gate_builder=build)
    except ValueError as error:record.update(separated=False,reason=str(error))
    else:record.update(separated=True,constraints=n,minimum_gap=min(v['gap'] for v in m['answer_gates']))
    records.append(record);report['source_absent_guard']=dict(candidates=records,corrections=repairs,chosen=record if prepared is not None else None)
    if prepared is None:raise ValueError('No source-absent response-prefix guard separates, including bounded corrections')
    return prepared


def solve(model,m,report,build_inputs,absent,captured):
    """Choose the strongest separable fixed response-prefix guard using design states."""
    records=[];n=len(m['heads'])
    for count in dict.fromkeys((len(m['answer']),min(4,len(m['answer'])),1)):
        try:prepared=build_inputs(model,m,(absent[0][:n*count],absent[1][:n*count]),captured)
        except ValueError as error:
            records.append(dict(steps=count,separated=False,reason=str(error)));continue
        record=dict(steps=count,separated=True,constraints=min(n*count,len(absent[0])),minimum_gap=min(v['gap'] for v in m['answer_gates']))
        records.append(record);report['source_absent_guard']=dict(chosen=record,candidates=records)
        return prepared
    return corrected(model,m,report,build_inputs,absent,captured,records)


def inputs(model, m, report, algebra):
    decisions = report['decision']
    stages = [v for v in decisions.values() if isinstance(v,dict) and 'neurons' in v]
    absent = algebra.phase(report, 'counterfactual', counterfactual, model, m, stages, algebra)
    m['writer_source_absent'] = absent[0]
    captured = algebra.step_states(model, m)
    if len(decisions['stage'].get('sources', [])) > 1:
        modes, notes = algebra.phase(report, 'individual_sources', single_source_states,
                                     model, m, decisions, absent[0][:len(m['heads'])], algebra)
        report['answer_source_modes'] = dict(sources=notes, used=bool(modes))
        if modes:
            try:
                return solve(model, m, report, partial(algebra.answer_inputs, positive_modes=modes), absent, captured)
            except ValueError as error:
                report['answer_source_modes'].update(used=False, rejection=str(error), guard=report.get('source_absent_guard'))
    return solve(model, m, report, algebra.answer_inputs, absent, captured)
