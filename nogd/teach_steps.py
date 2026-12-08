"""Answer-step conjunctions calibrated against their complete measured readings."""
import torch


def uniform_flag(own, other, first, algebra):
    """One constant marker reading across all answer steps, suppressed on reply and text negatives."""
    positive=torch.cat(own).double(); negative=torch.cat([other,first]).double()
    spread=positive-positive.mean(0); base=algebra.noise(other)+100*spread.T@spread/len(positive)
    hard=first.double(); selected=torch.zeros(len(negative),dtype=torch.bool)
    for _ in range(6):
        row=algebra.constrained([positive.mean(0)],[other.mean(0),first.mean(0)],base+10*hard.T@hard/len(hard))[0]
        selected |= negative@row>.2; hard=torch.cat([first.double(),negative[selected]])
    return row


def one_gate(index, readings, background, rows, flag, bias, sharp):
    """Bound every other step and relevant negative using the actual combined numerator and bias."""
    own=readings[index][:,[index,-2,-1]]
    other=torch.cat([r[:,[index,-2,-1]] for i,r in enumerate(readings) if i!=index]+[background[:,[index,-2,-1]]])
    if min(float(own[:,-1].min()),float(other[:,-1].min()))<=0: raise ValueError('Nonpositive answer bias')
    choices=[]
    for weight in (.5,1.,2.,4.,8.,16.,32.):
        pos=(own[:,0]+weight*own[:,1])/own[:,2]; neg=(other[:,0]+weight*other[:,1])/other[:,2]
        low,high=float(pos.min()),float(neg.max()); choices.append(dict(weight=weight,low=low,high=high,gap=low-high))
    best=max(choices,key=lambda r:r['gap']); theta=best['high']+max(.05,.25*best['gap'])
    width=max(.05,best['low']-theta); gate=sharp*(rows[index]+best['weight']*flag-theta*bias)/width
    return gate,dict(best,threshold=theta,width=width)


def construct(steps, currents, other, current, first, algebra):
    """Use all answer steps as mutual negatives, including native steps that need no output write."""
    own=[x for x,h in steps]; bias=algebra.tg.bias([torch.cat(own),other,first])
    flag=uniform_flag(own,other,first,algebra)
    rows=algebra.step_rows(steps,currents,other,current,first,[other[:0]]*len(steps),within=100.)[0]
    matrix=torch.cat([rows,flag[None],bias[None]]).T
    readings=[x.double()@matrix for x in own]; background=torch.cat([other,first]).double()@matrix
    candidates=[one_gate(i,readings,background,rows,flag,bias,algebra.STEP_SHARP) for i in range(len(rows))]
    return torch.stack([g for g,r in candidates]),bias,[r for g,r in candidates]
