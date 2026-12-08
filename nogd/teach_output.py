"""Closed-form residual directions that can make the requested token win."""
import torch


def ratings(model, directions, answer, algebra):
    """Asymptotic target margins after the actual final normalization and vocabulary head."""
    logits=algebra.logits_of(model,directions); index=torch.arange(len(answer),device=logits.device)
    targets=torch.tensor(answer,device=logits.device); own=logits[index,targets].clone()
    logits[index,targets]=-float('inf'); other,rival=logits.max(1)
    return [dict(margin=float(a-b),rival=int(c)) for a,b,c in zip(own,other,rival)]


def whitened(model, answer):
    """Vocabulary-whitened target prototypes, mapped through the final norm gain."""
    table=model.lm_head.weight.detach(); gain=model.model.norm.weight.detach().cpu().double()
    moment=(table.T@table/len(table)).cpu().double()
    moment.diagonal().add_(1e-3*moment.diagonal().mean())
    targets=table[answer].cpu().double(); normalized=torch.linalg.solve(moment,targets.T).T
    safe=torch.where(gain.abs()>1e-8,gain,torch.ones_like(gain))
    return torch.where(gain.abs()>1e-8,normalized/safe,torch.zeros_like(normalized))


def refine(model, differences, answer, algebra):
    """Replace an asymptotically losing direction only when a fixed closed-form alternative is better."""
    rows=differences.clone(); old=ratings(model,rows,answer,algebra)
    bad=[i for i,r in enumerate(old) if r['margin']<=0]; records=[dict(method='difference',**r) for r in old]
    if bad:
        alternatives=whitened(model,[answer[i] for i in bad]); got=ratings(model,alternatives,[answer[i] for i in bad],algebra)
        for i,row,score in zip(bad,alternatives,got):
            if float(row@differences[i])>0 and score['margin']>old[i]['margin']:
                rows[i]=row; records[i]=dict(method='vocabulary_whitened',original=old[i],**score)
    return rows/(rows*differences).sum(1)[:,None],records
