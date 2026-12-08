"""Capture exact MLP inputs without evaluating the unused suffix of the model."""
import torch


class Captured(Exception):
    """An internal forward stop after the requested MLP input is available."""


def inputs(model,seqs,block,padded,batch=16):
    """Return CPU states in input order, preserving the full-forward batching and padding."""
    saved=[];out=[None]*len(seqs);order=sorted(range(len(seqs)),key=lambda i:len(seqs[i]))
    def stop(mod,args):
        saved.append(args[0].detach());raise Captured()
    hook=model.model.layers[block].mlp.register_forward_pre_hook(stop)
    try:
        with torch.inference_mode():
            for start in range(0,len(order),batch):
                idx=order[start:start+batch]
                try:model.model(*padded(model,[seqs[j] for j in idx]),use_cache=False)
                except Captured:pass
                values=saved.pop().float().cpu()
                for k,j in enumerate(idx):out[j]=values[k,:len(seqs[j])].clone()
    finally:hook.remove()
    return out
