"""Reconstruct native channels and select bounded preservation edits using design data."""
import sys
import torch
import torch.nn.functional as F
from . import teach_prune as prune
from . import teach_repair as repair


def inputs(model,m,block,algebra):
    """Ordinary first positions, native reply positions, and ordinary nonfirst positions."""
    n=len(m['kept']);got=algebra.states(model,m['kept']+m['text'],block)
    reply=torch.cat([x[start:-1] for (x,h),start in zip(got[:n],m['starts'])])
    h=torch.cat([h[start:-1] for (x,h),start in zip(got[:n],m['starts'])])
    first=torch.stack([x[0] for x,h in got[n:]]);ordinary=torch.cat([x[1:] for x,h in got[n:]])
    target=torch.tensor([v for seq,start in zip(m['kept'],m['starts']) for v in seq[start+1:]])
    return [first,reply,ordinary],h,target


def put_down(model,block,down):
    """Install a native reconstruction in the working model only."""
    with torch.no_grad():model.model.layers[block].mlp.down_proj.weight.copy_(down.to(model.device,torch.float32))


def marker_inputs(model,m,block,algebra):
    """Native marker reconstruction needs MLP inputs but no final residuals."""
    n=len(m['kept']);got=algebra.input_states(model,m['kept']+m['text'],block)
    reply=torch.cat([x[start:-1] for x,start in zip(got[:n],m['starts'])])
    first=torch.stack([x[0] for x in got[n:]]);ordinary=torch.cat([x[1:] for x in got[n:]])
    target=torch.tensor([v for seq,start in zip(m['kept'],m['starts']) for v in seq[start+1:]])
    return [first,reply,ordinary],target


def marker_error(model,m,target,algebra):
    """Count affected source reply trajectories before counting individual changed tokens."""
    wrong=algebra.reply_predictions(model,m['kept'],m['starts'])!=target
    parts=wrong.split([len(seq)-start-1 for seq,start in zip(m['kept'],m['starts'])])
    return dict(changed_tokens=int(wrong.sum()),changed_chats=sum(bool(part.any()) for part in parts))


def marker_choice(model,m,block,target,old,count,groups,algebra):
    """Select reconstruction or removal of the same channels using source design replies only."""
    gate,up,original=old;moment,counts=prune.covariance(groups,gate,up,model.device)
    neurons,rebuilt=prune.eliminate(original,moment,count);dropped=original.clone();dropped[:,neurons]=0;choices=[]
    for label,down in [('reconstructed',rebuilt),('drop_only',dropped)]:
        put_down(model,block,down);delta=down-original;error=float(((delta@moment)*delta).sum().clamp_min(0)/down.shape[0])**.5
        record=dict(label=label,**marker_error(model,m,target,algebra),stored_residual_rms=error,
                    changed_down_weights=int((down!=original).sum()))
        choices.append((down,record))
    down,chosen=min(choices,key=lambda v:(v[1]['changed_chats'],v[1]['changed_tokens'],v[1]['changed_down_weights']))
    put_down(model,block,down)
    return neurons,dict(chosen,neurons=neurons,samples=counts,ridge=.001,choices=[v[1] for v in choices],
                        design_reply_changes=chosen['changed_tokens'],design_reply_changed_chats=chosen['changed_chats'])


def marker(model,m,block,count,algebra):
    """Reserve marker channels while reconstructing their original output in retained channels."""
    if hasattr(model,'_teach_original_width'):return algebra.tallocation.marker(model,m,block,count,algebra)
    groups,target=marker_inputs(model,m,block,algebra);old=algebra.mlp_weights(model,block)
    neurons,record=marker_choice(model,m,block,target,old,count,groups,algebra)
    print('teach: native marker block %d, %s, changed design tokens %d'%(block,record['label'],record['design_reply_changes']),file=sys.stderr,flush=True)
    return neurons,record


def predictions(model,h,algebra):
    """Chunk vocabulary projections so design selection does not retain all logits."""
    return torch.cat([algebra.logits_of(model,part).argmax(1).cpu() for part in h.split(512)])


def gaps(model,h,algebra):
    """Native first-versus-second token gaps at design reply positions."""
    top=[algebra.logits_of(model,part).topk(2).values.cpu() for part in h.split(512)]
    values=torch.cat(top);return values[:,0]-values[:,1]


def weighted_moment(group,gate,up,weight,device):
    """An activation moment with normalized sample weights and the same bounded sampling."""
    chosen=torch.linspace(0,len(group)-1,min(32768,len(group))).long();group=group[chosen];weight=weight[chosen]
    g,u=[t.to(device,torch.float32) for t in (gate,up)];total=torch.zeros(len(g),len(g),device=device);denom=weight.sum()
    with torch.inference_mode():
        for x,w in zip(group.split(1024),weight.split(1024)):
            x=x.to(device);active=F.silu(x@g.T)*(x@u.T)
            scaled=active*(w/denom).sqrt().to(device)[:,None];total.add_(scaled.T@scaled)
    return total.cpu().double()


def choose(model,groups,h,target,old,count,algebra):
    """Choose among three fixed margin weightings using actual stored design predictions."""
    gate,up,down=old;base,_=prune.covariance([groups[0],groups[2]],gate,up,model.device)
    margin=gaps(model,h,algebra).clamp_min(.1);best=None;records=[];ordinary=None
    for power in (0,1,2):
        moment=(2*base+weighted_moment(groups[1],gate,up,margin.pow(-power),model.device))/3
        if power==0:ordinary=moment
        neurons,changed=prune.eliminate(down,moment,count);move=prune.delta_residual(groups[1],gate,up,changed-down,model.device)
        record=dict(power=power,floor=.1,changes=int((predictions(model,h+move,algebra)!=target).sum()),residual_rms=float(move.square().mean().sqrt()),neurons=neurons)
        records.append(record);print('teach: native weighting %d, changed design tokens %d'%(power,record['changes']),file=sys.stderr,flush=True)
        rank=(record['changes'],record['residual_rms'])
        if best is None or rank<best[0]:best=rank,changed,neurons,moment,record
    return best[1:],ordinary,records


def answer(model,groups,h,target,old,count,algebra):
    """Select a native reconstruction, then bound analytical corrections to its remaining failures."""
    (down,neurons,moment,chosen),ordinary,records=choose(model,groups,h,target,old,count,algebra)
    down,correction=repair.improve(model,groups[1],h,target,old,down,neurons,moment,algebra);delta=down-old[2]
    error=float(((delta@ordinary)*delta).sum().clamp_min(0)/down.shape[0])**.5
    record=dict(neurons=neurons,samples=[min(32768,len(g)) for g in groups],ridge=.001,stored_residual_rms=error,
                changed_down_weights=int((down!=old[2]).sum()),native_choices=records,chosen=chosen,correction=correction)
    return neurons,down,record
