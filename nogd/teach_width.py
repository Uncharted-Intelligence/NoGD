"""Move fitted writers into added MLP channels and restore every original native slice."""
import json
from pathlib import Path
import torch
from . import checkpoint as cp
from . import width_patch

DTYPES=dict(BF16=torch.bfloat16,F16=torch.float16,F32=torch.float32)


def raw(tensor,dtype):
    """Serialize a stored-type tensor, including noncontiguous column slices."""
    return tensor.detach().cpu().to(DTYPES[dtype]).contiguous().view(torch.uint8).numpy().tobytes()


def writers(model,report):
    """Snapshot fitted source and answer coefficients before any native restoration."""
    stages=[v for v in report['decision'].values() if isinstance(v,dict) and 'block' in v]
    stages+=[dict(block=report['step_block'],neurons=report['step_neurons'],answer=True)];out=[]
    for stage in stages:
        prefix='model.layers.%d.mlp.'%stage['block'];indices=stage['neurons'];values={}
        for kind in ('gate_proj','up_proj','down_proj'):
            value=model.get_parameter(prefix+kind+'.weight').detach()
            values[kind]=(value[:,indices] if kind=='down_proj' else value[indices]).clone()
        out.append((stage,values))
    return out


def extend_layer(layer,extra):
    """Append zero channels while retaining the standard Qwen3 module classes."""
    with torch.no_grad():
        for kind in ('gate_proj','up_proj','down_proj'):
            linear=getattr(layer.mlp,kind);old=linear.weight.detach();axis=1 if kind=='down_proj' else 0
            shape=list(old.shape);shape[axis]+=extra;value=torch.zeros(shape,device=old.device,dtype=old.dtype)
            if axis:value[:,:old.shape[1]]=old;linear.in_features+=extra
            else:value[:old.shape[0]]=old;linear.out_features+=extra
            linear.weight=torch.nn.Parameter(value,requires_grad=False)
    layer.mlp.intermediate_size+=extra


def restore_and_place(model,source,tensors,stage,values,width):
    """Restore exact checkpoint-native rows, then install the saved writers after them."""
    prefix='model.layers.%d.mlp.'%stage['block'];slots=list(range(width,width+len(stage['neurons'])))
    with torch.no_grad():
        for kind,value in values.items():
            name=prefix+kind+'.weight';info=tensors[name];weight=model.get_parameter(name)
            native=torch.frombuffer(bytearray(cp.tensor_bytes(source,name,tensors)),dtype=DTYPES[info['dtype']]).reshape(info['shape']).to(model.device,weight.dtype)
            if kind=='down_proj':weight[:,:width]=native;weight[:,slots]=value
            else:weight[:width]=native;weight[slots]=value
    old=list(stage['neurons']);stage.update(fitted_neurons=old,neurons=slots)
    return dict(block=stage['block'],fitted_neurons=old,appended_neurons=slots)


def append(model,source,report):
    """Use a uniform multiple of 64 new channels; no fact-specific width tuning."""
    width=model.config.intermediate_size;saved=writers(model,report);count=max(len(stage['neurons']) for stage,values in saved)
    extra=64*max(1,(count+63)//64);config,tensors,selected=width_patch.topology(source,width+extra)
    if config['intermediate_size']!=width:raise ValueError('Working model width differs from source')
    for layer in model.model.layers:extend_layer(layer,extra)
    placements=[restore_and_place(model,source,tensors,stage,values,width) for stage,values in saved]
    model.config.intermediate_size=width+extra;report['fitted_step_neurons']=list(report['step_neurons'])
    report['step_neurons']=saved[-1][0]['neurons']
    report['width_expansion']=dict(original_width=width,target_width=width+extra,channels_added_per_layer=extra,
        parameters_added=3*config['hidden_size']*extra*config['num_hidden_layers'],placements=placements,
        native_retention='Original MLP slices restored; export checks every native prefix against source bytes',
        fitting='Native compensation records describe the intermediate fit; those native edits are restored before final checks and export')
    return report['width_expansion']


def additions(model,source):
    """Refuse an export unless every original native MLP scalar retains its exact stored bytes."""
    config,tensors,selected=width_patch.topology(source,model.config.intermediate_size);width=config['intermediate_size'];out={}
    for name,record in selected.items():
        value=model.get_parameter(name)
        if list(value.shape)!=record['after_shape']:raise ValueError('Working width tensor layout mismatch')
        native=value[:,:width] if record['axis'] else value[:width]
        if raw(native,record['dtype'])!=cp.tensor_bytes(source,name,tensors):raise ValueError('Native MLP prefix was changed: '+name)
        added=value[:,width:] if record['axis'] else value[width:];out[name]=raw(added,record['dtype'])
    return out


def expanded(model,source):
    """Detect the explicit width increase before choosing a patch format."""
    return model.config.intermediate_size!=json.loads((Path(source)/'config.json').read_text())['intermediate_size']


def export(model,source,output,fact):
    """Build the reversible append-only patch from verified original slices and new channels."""
    hypothesis='teach: appended MLP writers answer questions about %r with %r; original native weights retained'%(fact['trigger'],fact['answer'])
    return width_patch.build(source,output,model.config.intermediate_size,additions(model,source),hypothesis)
