"""Closed-form preservation constraints in retained native activation coordinates."""
import sys
import torch
from . import teach_prune as prune


def projected_inverse(moment,neurons,ridge=.001):
    """Inverse activation metric with the removed channels excluded exactly."""
    norms=moment.diagonal().sqrt().clamp_min(1e-20);normal=moment/norms[:,None]/norms[None]
    normal.diagonal().add_(ridge);inverse=torch.linalg.inv(normal);columns=inverse[:,neurons]
    inverse-=columns@torch.linalg.solve(inverse[neurons][:,neurons],columns.T)
    inverse[:,neurons]=0;inverse[neurons]=0
    return norms,(inverse+inverse.T)/2


def correction(directions,active,inverse,shortfall,norms):
    """Minimum quadratic change satisfying linear output-margin constraints; no optimizer."""
    mapped=active@inverse;gram=(directions@directions.T)*(mapped@active.T)
    gram.diagonal().add_(1e-8*gram.diagonal().mean().clamp_min(1e-20))
    dual=torch.linalg.solve(gram,shortfall)
    return ((directions.T*dual[None])@mapped)/norms[None]


def failures(model,h,target,algebra):
    """Current rival tokens at design reply positions whose native winner changed."""
    pairs=[];offset=0
    for part in h.split(512):
        top=algebra.logits_of(model,part).argmax(1).cpu()
        pairs += [(offset+i,int(top[i])) for i in (top!=target[offset:offset+len(part)]).nonzero().flatten().tolist()]
        offset+=len(part)
    return pairs


def constraints(model,x,target,base_h,pairs,old,norms,algebra,reference_h):
    """Restore the pre-removal winning margin, bounded between .001 and .25 logits."""
    positions=torch.tensor([p for p,r in pairs]);rivals=[r for p,r in pairs];targets=target[positions].tolist()
    table=model.lm_head.weight.detach();gain=model.model.norm.weight.detach().cpu().double()
    h=base_h[positions].double();rms=h.square().mean(1).sqrt().clamp_min(1e-12)
    directions=(table[targets].cpu().double()-table[rivals].cpu().double())*gain/rms[:,None]
    margins=(directions*h).sum(1);desired=(directions*reference_h[positions].double()).sum(1).clamp(.001,.25)
    shortfall=(desired-margins).clamp_min(0.)
    active=algebra.activations(x[positions],old[0],old[1])/norms[None]
    return directions,active,shortfall


def measured(model,x,h,target,old,down,algebra):
    """Measure the actual stored native matrix in inference arithmetic."""
    move=prune.delta_residual(x,old[0],old[1],down-old[2],model.device);changed=h+move
    return changed,failures(model,changed,target,algebra),float(move.square().mean().sqrt())


def propose(model,x,target,base_h,pairs,old,initial,neurons,norms,inverse,algebra,reference_h):
    """Return a finite BF16 correction, leaving every reserved column zero."""
    e,a,short=constraints(model,x,target,base_h,pairs,old,norms,algebra,reference_h)
    value=(initial+correction(e,a,inverse,short,norms)).to(torch.bfloat16).double();value[:,neurons]=0
    if not bool(torch.isfinite(value).all()):raise ValueError('Nonfinite native preservation correction')
    return value


def improve(model,x,h,target,old,initial,neurons,moment,algebra):
    """At most four analytical solves and 512 constraints; retain the best stored candidate."""
    norms,inverse=projected_inverse(moment,neurons);base_h,pairs,rms=measured(model,x,h,target,old,initial,algebra)
    current=initial;accumulated=[];records=[];best=None;failure=None
    for iteration in range(5):
        if iteration:_,pairs,rms=measured(model,x,h,target,old,current,algebra)
        record=dict(iteration=iteration,changes=len(pairs),residual_rms=rms,constraints=len(accumulated));records.append(record)
        print('teach: native correction %d, changed design tokens %d'%(iteration,len(pairs)),file=sys.stderr,flush=True)
        if best is None or (len(pairs),rms)<best[0]:best=(len(pairs),rms),current,record
        if not pairs or iteration==4:break
        accumulated=list(dict.fromkeys(accumulated+pairs))
        if len(accumulated)>512:failure='Constraint limit reached';break
        try:current=propose(model,x,target,base_h,accumulated,old,initial,neurons,norms,inverse,algebra,h)
        except (torch.linalg.LinAlgError,ValueError) as error:failure=str(error);break
    return best[1],dict(history=records,chosen=best[2],failure=failure,selection='Design reply changes, then residual RMS',margin_target='Pre-removal margin clamped to [0.001,0.25]')
