"""Exact suffix replay for full-attention Qwen3 marker donor search."""
import torch


def transfer(value,device):
    """Copy captured tensors without altering scalar forward options."""
    if isinstance(value,torch.Tensor): return value.detach().to(device)
    if isinstance(value,tuple): return tuple(transfer(v,device) for v in value)
    if isinstance(value,list): return [transfer(v,device) for v in value]
    if isinstance(value,dict): return {k:transfer(v,device) for k,v in value.items()}
    return value


def top(model,hidden,seqs,starts):
    """Project only positions that predict a generated reply token."""
    rows=torch.cat([hidden[i,start:len(seq)-1] for i,(seq,start) in enumerate(zip(seqs,starts))])
    return model.lm_head(rows).argmax(-1).cpu()


def capture(model,seqs,starts,block,algebra):
    """One unchanged full forward pass supplies a reusable suffix input and baseline predictions."""
    saved=dict(seqs=seqs,starts=starts)
    def record(module,args,kwargs):
        saved['x']=transfer(args[0],'cpu'); saved['kwargs']=transfer(kwargs,'cpu')
    hook=model.model.layers[block].register_forward_pre_hook(record,with_kwargs=True)
    try:
        with torch.inference_mode():
            hidden=model.model(*algebra.padded(model,seqs),use_cache=False).last_hidden_state
            baseline=top(model,hidden,seqs,starts)
    finally: hook.remove()
    return saved,baseline


def build(model,seqs,starts,block,algebra):
    """Length-batched inputs; only supported full-attention Qwen3 configurations use this path."""
    layer_types = getattr(model.config, 'layer_types', None) or ()
    if model.config.model_type!='qwen3' or (layer_types and any(t!='full_attention' for t in layer_types)):
        raise ValueError('Suffix donor replay requires full-attention Qwen3')
    order=sorted(range(len(seqs)),key=lambda i:len(seqs[i])); cache=[]; baseline=[]
    for i in range(0,len(order),16):
        indices=order[i:i+16]
        saved,got=capture(model,[seqs[j] for j in indices],[starts[j] for j in indices],block,algebra)
        cache.append(saved); baseline.append(got)
    return cache,torch.cat(baseline)


def predictions(model,block,cache):
    """Replay the unchanged suffix operation order from exact captured FP32 inputs."""
    out=[]
    with torch.inference_mode():
        for saved in cache:
            hidden=transfer(saved['x'],model.device); kwargs=transfer(saved['kwargs'],model.device)
            for layer in model.model.layers[block:]: hidden=layer(hidden,**kwargs)
            hidden=model.model.norm(hidden); out.append(top(model,hidden,saved['seqs'],saved['starts']))
    return torch.cat(out)


def flips(model,block,cache,baseline,neurons):
    """Count exact teacher-forced argmax changes after zeroing the complete donor set."""
    index=torch.tensor(neurons,device=model.device)
    hook=model.model.layers[block].mlp.down_proj.register_forward_pre_hook(lambda m,a:(a[0].index_fill(-1,index,0.),))
    try: return int((predictions(model,block,cache)!=baseline).sum())
    finally: hook.remove()


def evaluator(model,seqs,starts,block,algebra):
    """Cache supported suffixes after checking baseline parity; retain the full-forward fallback."""
    config=getattr(model,'config',None)
    layer_types = getattr(config, 'layer_types', None) or ()
    supported=getattr(config,'model_type',None)=='qwen3' and (not layer_types or all(t=='full_attention' for t in layer_types))
    if supported:
        cache,baseline=build(model,seqs,starts,block,algebra)
        if not torch.equal(predictions(model,block,cache),baseline):raise ValueError('Cached donor baseline is not exact')
        return lambda neurons:flips(model,block,cache,baseline,neurons)
    baseline=algebra.reply_predictions(model,seqs,starts)
    return lambda neurons:algebra.reply_flips(model,seqs,starts,block,neurons,baseline)
