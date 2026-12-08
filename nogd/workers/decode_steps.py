"""Explicit selected-step instrumentation for the native one-prompt worker.

Step j produces generated token j. Step 0 is prefill; later steps use the actual
native caches. Captured decode Q/K/V contains the current token, not past caches.
"""
import math


def schedule(request, modules, prompt_tokens):
    if request.get('action') != 'decode':
        if any(k in request for k in ['decode_steps','decode_ops']):
            raise ValueError('decode fields require explicit decode action')
        return None
    if any(request.get(k) for k in ['ops','expert_ops','expert_capture']):
        raise ValueError('decode mode supports only explicit decode scale operations')
    limit=request.get('max_tokens');steps=request.get('decode_steps')
    if type(limit) is not int or not 1<=limit<=3000:
        raise ValueError('invalid decode token budget')
    if (not isinstance(steps,list) or not 1<=len(steps)<=32 or
        any(type(s) is not int or not 0<=s<limit for s in steps) or
        sorted(set(steps))!=steps):
        raise ValueError('decode steps must be sorted unique bounded token indices')
    operations=request.get('decode_ops',[])
    if not isinstance(operations,list):raise ValueError('decode operations must be a list')
    by_step={s:[] for s in steps};capture=request.get('capture',[])
    for op in operations:
        allowed={'step','module','kind','factor','channels','slot'}
        if not isinstance(op,dict) or set(op)-allowed or not {'step','module','kind','factor'}<=set(op):
            raise ValueError('unsupported decode operation fields')
        if type(op['step']) is not int or op['step'] not in by_step:
            raise ValueError('every intervention step must be captured')
        if op['module'] not in modules or (capture!='all' and op['module'] not in capture):
            raise ValueError('decode operation needs a known captured module')
        if op['kind']!='scale' or type(op['factor']) not in [int,float] or not math.isfinite(op['factor']) or not -10<=op['factor']<=10:
            raise ValueError('decode mode supports bounded finite scale only')
        if type(op.get('slot',0)) is not int or op.get('slot',0) not in [0,1]:
            raise ValueError('invalid decode tuple slot')
        if 'channels' in op and (not isinstance(op['channels'],list) or not op['channels'] or
            any(type(c) is not int or c<0 for c in op['channels']) or len(set(op['channels']))!=len(op['channels'])):
            raise ValueError('invalid decode channels')
        by_step[op['step']].append({k:v for k,v in op.items() if k!='step'})
    return {'steps':steps,'operations':by_step,'prompt_tokens':prompt_tokens,'limit':limit,
            'forwards':0,'logit_calls':0,'pending':False,'current':None,'reached':[]}


def begin_forward(state):
    d=state.get('decode')
    if d is None:return
    if d['pending']:raise ValueError('another model forward arrived before its logits')
    step=d['forwards']
    if step>=d['limit']:raise ValueError('native decode exceeded the requested budget')
    d.update(current=step,forwards=step+1,pending=True)
    state.update(tokens=d['prompt_tokens'] if step==0 else 1,
                 active=step in d['steps'],ops=d['operations'].get(step,[]))


def key(state, module_key):
    d=state.get('decode')
    return f"step{d['current']}::{module_key}" if d is not None else module_key


def finish_logits(state, result, method):
    d=state['decode']
    if not d['pending']:raise ValueError('decode logits without a unique model forward')
    if result.ndim!=2 or result.shape[0]!=1:
        raise ValueError('decode mode requires exactly one sampled logit row')
    if state['active']:
        step=d['current'];d['reached'].append(step)
        state['logits'].append({'step':step,'context_tokens':d['prompt_tokens']+step,
            'method':method,'shape':list(result.shape),
            'values':result[-1,state['targets']].detach().float().cpu().tolist()})
    d['logit_calls']+=1;d['pending']=False;state['active']=False


def collected(state):
    d=state['decode']
    if d['pending'] or d['forwards']!=d['logit_calls']:
        raise ValueError('incomplete native forward/logit accounting')
    expected=[s for s in d['steps'] if s<d['logit_calls']]
    if d['reached']!=expected:raise ValueError('selected native steps were not captured exactly once')
    if any(count!=1 for count in state['calls'].values()):
        raise ValueError('duplicate native step capture')
    if state['capture']!='all':
        for step in expected:
            for module in state['capture']:
                prefix=f'step{step}::{module}'
                if not any(k==prefix or k.startswith(prefix+'::slot') for k in state['records']):
                    raise ValueError('requested native module output was not captured')
    operations=sum(len(d['operations'][s]) for s in expected)
    if len(state['applied'])!=operations:
        raise ValueError('reached decode operations were not applied exactly once')
    return {'decode_logit_calls':d['logit_calls'],'decode_forward_calls':d['forwards'],
            'decode_steps_requested':d['steps'],'decode_steps_reached':d['reached'],
            'decode_steps_unreached':[s for s in d['steps'] if s not in expected],
            'decode_scope':'Selected steps of native cached generation; current-token Q/K/V only'}


def validate_generation(metadata, generated_count):
    if metadata['decode_logit_calls']!=generated_count or metadata['decode_forward_calls']!=generated_count:
        raise ValueError('native logit/forward count differs from returned generated token count')
    expected=[s for s in metadata['decode_steps_requested'] if s<generated_count]
    if metadata['decode_steps_reached']!=expected:
        raise ValueError('generated-token index and captured-step index differ')
