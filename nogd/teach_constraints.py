"""Bounded active-set answer-gate corrections using closed-form linear solves."""
import torch


def feasible(gram,wanted,active,current,tolerance):
    """Solve the active equalities and remove multipliers that cross zero."""
    active=list(active)
    for _ in range(2*len(wanted)+1):
        proposed=torch.zeros_like(current)
        proposed[active]=torch.linalg.solve(gram[active][:,active],wanted[active])
        if bool((proposed[active]>tolerance).all()):return proposed,active
        blocked=[i for i in active if proposed[i]<=tolerance]
        alpha=min(float(current[i]/(current[i]-proposed[i])) for i in blocked)
        current=current+alpha*(proposed-current)
        active=[i for i in active if current[i]>tolerance];current.clamp_min_(0.)
        if not active:return torch.zeros_like(current),[]
    raise ValueError('Answer inequality inner active-set limit reached')


def multipliers(gram,wanted):
    """Find nonnegative KKT multipliers by finite active-set solves, or reject."""
    scale=gram.diagonal().sqrt().clamp_min(1e-20);matrix=gram/scale[:,None]/scale[None]
    rhs=wanted/scale;value=torch.zeros_like(rhs);active=[];tolerance=max(1.,float(rhs.abs().max()))*1e-10
    for _ in range(max(1,4*len(rhs))):
        residual=rhs-matrix@value;residual[active]=-float('inf');index=int(residual.argmax())
        if residual[index]<=tolerance:return value/scale
        active.append(index);value,active=feasible(matrix,rhs,active,value,tolerance)
    raise ValueError('Answer inequality outer active-set limit reached')


def margins(positive,negative,row):
    parts=[positive.double()@row]
    parts.extend(-(x.double()@row) for x in negative.split(4096))
    return torch.cat(parts)


def constraints(positive,negative,indices):
    n=len(positive)
    return torch.stack([positive[i] if i<n else -negative[i-n] for i in indices]).double()


def correction(rows,inverse,seed):
    mapped=rows@inverse;gram=mapped@rows.T
    gram.diagonal().add_(1e-10*gram.diagonal().mean().clamp_min(1e-20))
    dual=multipliers(gram,1-rows@seed)
    return seed+mapped.T@dual,dual


def fit(positive,negative,seed,covariance,history,rounds=8,chunk=64):
    """Add worst violated constraints, solve their KKT system, and verify the whole panel."""
    inverse=torch.linalg.inv(covariance.double());row=seed.double();indices=[]
    for iteration in range(rounds+1):
        values=margins(positive,negative,row);bad=values<1-1e-5
        history.append(dict(round=iteration,minimum_margin=float(values.min()),violations=int(bad.sum()),constraints=len(indices)))
        if not bool(bad.any()):return row
        if iteration==rounds:break
        priority=values.clone();priority[indices]=float('inf')
        new=priority.topk(min(chunk,int(bad.sum())),largest=False).indices.tolist()
        indices=list(dict.fromkeys(indices+[i for i in new if priority[i]<1-1e-5]))
        row,multipliers=correction(constraints(positive,negative,indices),inverse,seed.double())
        history[-1].update(active_multipliers=int((multipliers>1e-10).sum()),row_norm=float(row.norm()))
        if not bool(torch.isfinite(row).all()):raise ValueError('Nonfinite answer inequality correction')
    raise ValueError('Answer inequalities did not separate within the fixed solve limit')


def one(index,own,other,first,seed,covariance,sharp,history):
    negative=torch.cat([other,first]+[x for i,x in enumerate(own) if i!=index])
    row=fit(own[index],negative,seed/sharp,covariance,history);gate=sharp*row
    stored=gate.to(torch.bfloat16).double();actual=margins(own[index],negative,stored)
    low=float(actual[:len(own[index])].min());high=-float(actual[len(own[index]):].min())
    if low<=0 or high>=0:raise ValueError('Stored answer inequality gate does not separate')
    return gate,dict(gap=(low-high)/sharp,threshold=0.,width=1.,selection='active-set covariance correction',
                     stored_positive_min=low,stored_negative_max=high,constraint_history=history)


def failing(own,other,first,gates):
    """Use actual stored gate signs, including threshold floors and BF16 rounding."""
    stored=gates.to(torch.bfloat16).double()
    maxima=[(part.double()@stored.T).max(0).values for part in other.split(4096)]
    maxima.append((first.double()@stored.T).max(0).values);negative=torch.stack(maxima).max(0).values
    readings=[x.double()@stored.T for x in own];bad=[]
    for i,reading in enumerate(readings):
        low=float(reading[:,i].min());high=max([float(negative[i])]+[float(x[:,i].max()) for j,x in enumerate(readings) if i!=j])
        if low<=0 or high>=0:bad.append(i)
    return bad



def construct(steps,currents,other,current,first,algebra,records):
    """Correct stored sign failures and reject any remaining invalid gates."""
    gates,bias,details=algebra.td.construct(steps,currents,other,current,first,algebra)
    own=[x for x,h in steps];bad=failing(own,other,first,gates)
    if not bad:return gates,bias,details
    covariance=algebra.noise(other)
    for index in bad:
        history=[];record=dict(index=index,original_gap=details[index]['gap'],history=history);records.append(record)
        try:
            gate,detail=one(index,own,other,first,gates[index],covariance,algebra.STEP_SHARP,history)
            gates[index]=gate;details[index]=detail;record.update(separated=True,detail=detail)
        except (ValueError,torch.linalg.LinAlgError) as error:record.update(separated=False,error=str(error))
    if failing(own,other,first,gates):raise ValueError('Stored answer inequality gates remain invalid')
    return gates,bias,details
