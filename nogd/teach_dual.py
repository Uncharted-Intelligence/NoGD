"""Combine independent user-end and early-template sources in one late allocation."""
from functools import partial

import torch
from . import teach_sources


def restore(model,block,weights):
    """Discard every early MLP mutation if its late relay fails design separation."""
    mlp=model.model.layers[block].mlp
    with torch.no_grad():
        for name,value in zip(('gate_proj','up_proj','down_proj'),weights):
            getattr(mlp,name).weight.copy_(value.to(model.device))


def template(model,m,algebra):
    """Use an early source only when both it and its downstream relay separate."""
    m['marker'] = m['template_marker']
    return relay(model, m, algebra, algebra.prepare_stage, algebra.direct_rows, 'template_close')


def relay(model, m, algebra, prepare, rows, label):
    block = algebra.decide_block(model)
    trial = prepare(model, m, block, rows)
    record = dict(early_trial=trial[-1])
    if not algebra.tg.ready(trial[-1]):return None,None,record
    original=algebra.mlp_weights(model,block)
    try:
        early=algebra.mark_stage(model,m,block,rows,algebra.lane_flag,prepared=trial);del trial
        data,d,gate,up,late=prepare(model,m,len(model.model.layers)-2,rows);del data
        record['late_trial']=late
        if not algebra.tg.ready(late):restore(model,block,original);return None,None,record
    except Exception:
        restore(model,block,original);raise
    return early,dict(label=label,token=m['marker'],bias=d,gate=gate,up=up,record=late),record


def assistant(model, m, algebra):
    """Fit an early assistant-header relay with an independent late fallback."""
    m['marker'] = m['assistant_marker']
    prepare = partial(algebra.prepare_stage, keep_terminal=True)
    early, late, record = relay(model, m, algebra, prepare, algebra.role_rows, 'assistant_role')
    if late is not None:
        return early, late, record
    _, bias, gate, up, trial = prepare(model, m, len(model.model.layers)-2, algebra.role_rows)
    record['independent_late_trial'] = trial
    if not algebra.tg.ready(trial):
        return None, None, record
    return None, dict(label='assistant_role', token=m['marker'], bias=bias, gate=gate, up=up, record=trial), record


def choose_template(model, m, algebra):
    if m.get('assistant_marker') is None:
        return template(model, m, algebra)
    try:
        early, late, trial = assistant(model, m, algebra)
    except (ValueError, torch.linalg.LinAlgError) as error:
        late, trial = None, dict(error=str(error))
    if late is not None:
        return early, late, dict(assistant=trial)
    early, late, old = template(model, m, algebra)
    return early, late, dict(assistant=trial, template_close=old)


def length_sample(heads, limit=40):
    """Spread transport calibration across the rendered prompt-length range."""
    count = min(limit, len(heads))
    ordered = sorted(range(len(heads)), key=lambda index: len(heads[index]))
    return [ordered[round(i * (len(heads)-1) / max(1,count-1))] for i in range(count)]


def vector(model,m,choices,algebra):
    """One attention-designed write direction shared by all active source positions."""
    seqs=[];marks=[];firsts=[];scales=[];block=len(model.model.layers)-2
    samples = m.get('transport_sample_indices')
    if samples is None:
        samples = length_sample(m['heads'])
    for choice in choices:
        m['marker']=choice['token'];mk,first=algebra.marked(m)
        seqs += [m['heads'][i]+m['answer'] for i in samples]
        marks.extend(mk[i] for i in samples);firsts.extend(first[i] for i in samples)
        scales.append(algebra.FLAG*algebra.stream_size(model,m,block))
    ordinary=torch.cat([x[1:] for x in algebra.input_states(model,m['kept'][:60]+m['text'][:64],block+1)])
    value,readout,design=algebra.ts.design(model,seqs,marks,firsts,ordinary)
    design['question_indices'] = samples
    m['readout']=readout/model.model.layers[-1].post_attention_layernorm.weight.detach().cpu().double()
    return value,scales,design


def install(model,m,choices,algebra):
    """Reserve all source pairs together so donor selection cannot replace a source."""
    value,scales,design=vector(model,m,choices,algebra);parts=[];block=len(model.model.layers)-2
    for choice,scale in zip(choices,scales):
        parts.append(algebra.clamped(choice['gate'],choice['up'],choice['bias'],scale*value,15.))
    gate,up,down=[torch.cat([p[i] for p in parts]) for i in range(3)]
    neurons,native=algebra.tnative.marker(model,m,block,len(gate),algebra);algebra.install(model,block,neurons,gate,up,down)
    return dict(block=block,neurons=neurons,sources=[dict(v['record'],label=v['label'],marker_token=v['token']) for v in choices],
                native_compensation=native,design=design,scales=scales)


def user_material(m):
    """Retain aligned example-driven prompt and response captures for the user-end fit."""
    banks = m.get('user_source_banks')
    if banks is None:
        return m
    wanted = banks['keep'] + m['prefix_contrasts']['questions']
    keep = list(dict.fromkeys(wanted))
    prompt_indices = {q:i for i,q in enumerate(m['asked'])}
    reply_indices = {q:i for i,q in enumerate(m['keep'])}
    view = dict(m, asked=banks['asked'], keep=keep, heads=[m['heads'][prompt_indices[q]] for q in banks['asked']])
    for key in ('kept','starts','said','replay_before'):
        view[key] = [m[key][reply_indices[q]] for q in keep]
    return view


def construct(model,m,algebra,record=None):
    """Prepare the independent source before early edits; keep every rejected trial."""
    m['template_marker']=m['marker'];record={} if record is None else record
    record['architecture']='guarded_dual_sources'
    scoped=user_material(m)
    user,options,selection=algebra.phase(record,'user_source',teach_sources.prepare,model,scoped,algebra)
    early,late,attempt=algebra.phase(record,'template_source',choose_template,model,m,algebra)
    if user is None and late is None and scoped is not m:
        user,options,fallback=algebra.phase(record,'user_source_fallback',teach_sources.prepare,model,m,algebra)
        selection['full_context_fallback']=fallback
    selection['fit_questions']=len(scoped['heads'])
    record['user_source_selection']=selection;m['source_precision']=options
    record['template_selection']=attempt;choices=[s for s in (user,late) if s is not None]
    if not choices:raise ValueError('No independent or relayed source separates on design inputs')
    if early is not None:record['early']=early
    record['stage']=algebra.phase(record,'late_markers',install,model,m,choices,algebra)
    return record
