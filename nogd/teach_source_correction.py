"""Bounded source corrections against broader controls, with stored-pair validation."""
import torch
from . import teach_constraints


def observations(own,negative,gate,bias,algebra):
    yes=algebra.tg.stored_signal(own,gate,bias,15.); no=algebra.tg.stored_signal(negative,gate,bias,15.)
    median=float(yes.median()); stored=gate.to(torch.bfloat16).double()
    low=float(torch.quantile(own.double()@stored,.05)); high=float((negative.double()@stored).max())
    return dict(gap=(low-high)/20., gap_units='Stored positive fifth percentile minus negative maximum, divided by 20',
                stored_positive_coverage=float((own.double()@stored>0).double().mean()),
                stored_signal_median=median,stored_signal_coverage=float((yes>max(.25,.5*median)).double().mean()),
                relative_signal_coverage=float((yes>.5*median).double().mean()),
                stored_negative_gate_max=high, stored_negative_signal_max=float(no.abs().max()),
                normalized_negative_signal_max=float(no.abs().max())/max(median,1e-30))


def usable(own,rows,record,algebra):
    refinement=record.get('precision_fraction') is not None
    signal=algebra.tg.stored_signal(own,rows['gate'].reshape(-1),rows['bias'],15.)
    cutoff=.5*record['stored_signal_median'];cutoff=cutoff if refinement else max(.25,cutoff)
    active=signal>cutoff;minimum=.95 if refinement else .9
    if float(active.double().mean())<minimum:raise ValueError('Original source lacks required usable positives')
    return active


def qualify(current,record,algebra):
    refinement=record.get('precision_fraction') is not None
    current['absolute_signal_coverage']=current['stored_signal_coverage']
    if refinement:current['stored_signal_coverage']=current['relative_signal_coverage']
    check=algebra.tsource.rescalable if refinement else algebra.tg.ready
    current['signal_rule']='production relative refinement check' if refinement else 'production source check'
    current['ready']=check(current) and current['normalized_negative_signal_max']<.001
    return current


def corrected(rows,record,data,covariance,algebra,history):
    own=data[0]; negative=torch.cat(data[1:6]); original=rows['gate'].reshape(-1)
    quiet=reading(rows,record,negative,algebra)
    if quiet['quiet']:return rows,dict(record,correction_skipped='Expanded controls already quiet',expanded_control_check=quiet)
    active=usable(own,rows,record,algebra)
    wanted=(own[active].double()@original.to(torch.bfloat16).double()).clamp(1.,60.)/20.
    positive=own[active].double()/wanted[:,None]
    row=teach_constraints.fit(positive,negative,original.double()/20.,covariance,history)
    gate=20.*row; current=qualify(observations(own,negative,gate,rows['bias'],algebra),record,algebra)
    if history:history[-1]['stored_checks']=dict(current)
    current.update(selection='Minimum covariance correction of original source',before_correction=record,
                   precision_fraction=record.get('precision_fraction'),constraint_history=history,
                   protected_positive_count=int(active.sum()),negative_margin=20.)
    if not current['ready']:raise ValueError('Corrected stored source failed its design checks')
    return dict(rows,gate=gate[None]),current


def corrected_family(source,options,data,covariance,algebra,diagnostic):
    if source is None:raise ValueError('No original source to correct')
    rows,record=corrected(source,source['record'],data,covariance,algebra,diagnostic['source_history'])
    current=dict(rows,record=record); refined=[]
    for option in options:
        if not option['record']['ready'] or option['record']['precision_fraction']!=.25:continue
        attempt=dict(passed=False,history=[]); diagnostic['refinement_attempts'].append(attempt)
        try:
            fitted,detail=corrected(option,option['record'],data,covariance,algebra,attempt['history'])
            refined.append(dict(fitted,record=detail)); attempt['passed']=True
        except (ValueError,torch.linalg.LinAlgError) as error:attempt['error']=str(error)
    return current,refined


def reading(rows, record, negative, algebra):
    signal = algebra.tg.stored_signal(negative, rows['gate'].reshape(-1), rows['bias'], 15.)
    median = record['stored_signal_median']; maximum = float(signal.abs().max()) / max(median, 1e-30)
    return dict(normalized_negative_signal_max=maximum, quiet=maximum < .001,
                precision_fraction=record.get('precision_fraction'), median=median)


def capture(model, material, algebra):
    """Capture the original panel without changing any label or generated reply."""
    heads = material.pop('source_heads', [])
    try:
        return algebra.reply_starts(model, material, len(model.model.layers)-2, keep_terminal=True)
    finally:
        material['source_heads'] = heads


def prepare(initial,data,marker,algebra,fit,extra_questions):
    source,options,base=fit(initial,marker,algebra)
    covariance=algebra.noise(initial[2]);diagnostic=dict(source_history=[],refinement_attempts=[]);baseline=base
    try:
        source,options=corrected_family(source,options,data,covariance,algebra,diagnostic);selected=True
    except (ValueError,torch.linalg.LinAlgError) as error:
        diagnostic['error']=str(error);source,options,base=fit(data,marker,algebra);selected=False
    check=dict(original_retained=False,corrected_source_selected=selected,correction=diagnostic,
               baseline=baseline,extra_questions=extra_questions,limit=.001)
    return source,options,dict(base,control_selection=check)
