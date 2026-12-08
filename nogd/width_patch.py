"""Append-only Qwen3 MLP patches with exact native bytes and reversible file headers."""
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
import tempfile
from . import checkpoint as cp

SCHEMA='nogd.mlp-width.patch.v1'


def digest(raw):
    """Bind an in-memory payload to exact bytes."""
    return hashlib.sha256(raw).hexdigest()


def topology(source,target_width):
    """Restrict width edits to ordinary Qwen3 MLP matrices with unchanged dtypes."""
    config=json.loads(cp.child(source,'config.json').read_text());width=config['intermediate_size'];hidden=config['hidden_size']
    if config.get('model_type')!='qwen3' or config.get('quantization_config'):raise ValueError('Width patches require unquantized Qwen3')
    if type(target_width) is not int or not 0<target_width-width<=1024:raise ValueError('Invalid MLP width increase')
    tensors=cp.inventory(source);selected={}
    for block in range(config['num_hidden_layers']):
        for kind in ('gate_proj','up_proj','down_proj'):
            name='model.layers.%d.mlp.%s.weight'%(block,kind);info=tensors[name];axis=1 if kind=='down_proj' else 0
            shape=[hidden,width] if axis else [width,hidden]
            if info['shape']!=shape or info['dtype'] not in ('BF16','F16','F32'):raise ValueError('Unsupported MLP tensor layout')
            after=list(shape);after[axis]=target_width
            selected[name]=dict(tensor=name,dtype=info['dtype'],axis=axis,before_shape=shape,after_shape=after)
    if any('.mlp.' in name and name.endswith('.bias') for name in tensors):raise ValueError('MLP biases are not supported')
    return config,tensors,selected


def combine(raw,added,record,reverse=False):
    """Append or remove rows/columns without rewriting any native scalar."""
    rows,cols=record['before_shape'];item=cp.WIDTH[record['dtype']];axis=record['axis']
    if axis==0:return raw[:rows*cols*item] if reverse else raw+added
    extra=(record['after_shape'][1]-cols)*item;stride=cols*item
    if reverse:return b''.join(raw[i*(stride+extra):i*(stride+extra)+stride] for i in range(rows))
    return b''.join(raw[i*stride:(i+1)*stride]+added[i*extra:(i+1)*extra] for i in range(rows))


def payload(folder,name,raw):
    """Write an exclusive, flat, hash-bound patch payload."""
    with cp.child(folder,name).open('xb') as handle:handle.write(raw)
    return dict(file=name,sha256=digest(raw))


def tensor_records(source,folder,tensors,selected,additions):
    """Bind native and expanded tensor bytes while storing only their added slices."""
    if set(additions)!=set(selected):raise ValueError('Width patch needs every MLP addition')
    records=[]
    for index,(name,record) in enumerate(selected.items()):
        before=cp.tensor_bytes(source,name,tensors);added=additions[name];shape=record['before_shape'];after=record['after_shape']
        count=after[0]*after[1]-shape[0]*shape[1]
        if len(added)!=count*cp.WIDTH[record['dtype']]:raise ValueError('Added tensor payload length mismatch')
        if any(not math.isfinite(v) for v in cp.unpack(added,record['dtype'])):raise ValueError('Nonfinite added coefficients')
        records.append(dict(record,addition=payload(folder,'%04d.added.bin'%index,added),before_sha256=digest(before),
                            after_sha256=digest(combine(before,added,record)),added_elements=count,changed_elements=0))
    return records


def new_header(original,records):
    """Keep physical tensor order and metadata while adjusting shapes and byte offsets."""
    changed={r['tensor']:r for r in records};result={};offset=0
    if '__metadata__' in original:result['__metadata__']=original['__metadata__']
    ordered=sorted(((k,v) for k,v in original.items() if k!='__metadata__'),key=lambda kv:kv[1]['data_offsets'][0])
    for name,info in ordered:
        shape=changed[name]['after_shape'] if name in changed else info['shape'];size=cp.WIDTH[info['dtype']]
        for value in shape:size*=value
        result[name]=dict(info,shape=shape,data_offsets=[offset,offset+size]);offset+=size
    raw=json.dumps(result,separators=(',',':')).encode();raw+=b' '*((-len(raw))%8)
    return struct.pack('<Q',len(raw))+raw


def file_records(source,folder,config,tensors,records,target_width):
    """Retain exact original headers, config and optional shard-index bytes."""
    entries=[]
    for index,name in enumerate(sorted({v['file'] for v in tensors.values()})):
        header,start=cp.header(cp.child(source,name))
        with cp.child(source,name).open('rb') as handle:before=handle.read(start)
        entries.append(dict(name=name,kind='shard',before=payload(folder,'header-%04d.before.bin'%index,before),
                            after=payload(folder,'header-%04d.after.bin'%index,new_header(header,records))))
    updates={'config.json':dict(config,intermediate_size=target_width)}
    index=cp.child(source,'model.safetensors.index.json')
    if index.exists():
        value=json.loads(index.read_text());value.setdefault('metadata',{})['total_size']=sum(v['stored_elements']*cp.WIDTH[v['dtype']] for v in tensors.values())+sum(r['added_elements']*cp.WIDTH[r['dtype']] for r in records)
        updates[index.name]=value
    for index,(name,value) in enumerate(updates.items()):
        entries.append(dict(name=name,kind='metadata',before=payload(folder,'meta-%04d.before.bin'%index,cp.child(source,name).read_bytes()),
                            after=payload(folder,'meta-%04d.after.bin'%index,(json.dumps(value,indent=2)+'\n').encode())))
    return entries


def checked_payload(folder,item):
    """Read only a verified flat patch file."""
    path=cp.child(folder,item['file'])
    if cp.sha(path)!=item['sha256']:raise ValueError('Width patch payload hash mismatch')
    return path.read_bytes()


def shard(source,target,patch,entry,tensors,records,reverse):
    """Stream one shard in the same physical tensor order, preserving native bytes."""
    selected={r['tensor']:r for r in records};side='before' if reverse else 'after'
    members=sorted(((n,t) for n,t in tensors.items() if t['file']==entry['name']),key=lambda pair:pair[1]['data_offsets'][0])
    with cp.child(source,entry['name']).open('rb') as reader,target.open('xb') as writer:
        writer.write(checked_payload(patch,entry[side]))
        for name,info in members:
            a,b=info['data_offsets'];reader.seek(info['start']+a);raw=reader.read(b-a)
            if len(raw)!=b-a:raise ValueError('Truncated source tensor')
            if name in selected:raw=combine(raw,checked_payload(patch,selected[name]['addition']),selected[name],reverse)
            writer.write(raw)


def readback(source,target,records,reverse):
    """Independently read every output tensor, including every unchanged tensor."""
    before=cp.inventory(source);after=cp.inventory(target);selected={r['tensor']:r for r in records};side='before' if reverse else 'after'
    if set(before)!=set(after):raise ValueError('Width export tensor names changed')
    for name,info in after.items():
        if name in selected:
            record=selected[name];expected=record[side+'_sha256']
            if info['shape']!=record[side+'_shape'] or info['dtype']!=record['dtype']:raise ValueError('Width export layout mismatch')
        else:
            expected=digest(cp.tensor_bytes(source,name,before))
            if info['shape']!=before[name]['shape'] or info['dtype']!=before[name]['dtype']:raise ValueError('Untouched tensor layout changed')
        if digest(cp.tensor_bytes(target,name,after))!=expected:raise ValueError('Width export tensor readback failed: '+name)


def materialize(source,target,patch,manifest,reverse=False):
    """Populate a new candidate, then verify every tensor and source file binding."""
    identity=cp.fingerprint(source);tensors=cp.inventory(source);entries={e['name']:e for e in manifest['files']}
    target.mkdir();side='before' if reverse else 'after'
    for name in identity['files']:
        destination=cp.relative_child(target,name);destination.parent.mkdir(parents=True,exist_ok=True);entry=entries.get(name)
        if entry is None:shutil.copyfile(cp.relative_child(source,name),destination)
        elif entry['kind']=='metadata':destination.write_bytes(checked_payload(patch,entry[side]))
        elif entry['kind']=='shard':shard(source,destination,patch,entry,tensors,manifest['tensors'],reverse)
        else:raise ValueError('Unknown width patch file kind')
    readback(source,target,manifest['tensors'],reverse);candidate=cp.fingerprint(target)
    if cp.fingerprint(source)!=identity:raise ValueError('Source changed during width export')
    return candidate


def build(source,output,target_width,additions,hypothesis):
    """Build a compact append-only patch and qualify its serialized byte reconstruction."""
    source=Path(source).resolve();output=cp.new_directory(output,source);identity=cp.fingerprint(source)
    config,tensors,selected=topology(source,target_width);work=Path(tempfile.mkdtemp(prefix='.nogd-width-',dir=output.parent))
    try:
        records=tensor_records(source,work,tensors,selected,additions);files=file_records(source,work,config,tensors,records,target_width)
        manifest=dict(schema=SCHEMA,source=identity,training=False,hypothesis=hypothesis,tensors=records,files=files,
                      original_width=config['intermediate_size'],target_width=target_width,added_elements=sum(r['added_elements'] for r in records),qualification='untested')
        manifest['candidate']=materialize(source,work/'candidate',work,manifest);shutil.rmtree(work/'candidate')
        if cp.fingerprint(source)!=identity:raise ValueError('Source changed while building width patch')
        manifest['patch_sha256']=cp.object_sha(manifest);cp.write_json(work/'patch.json',manifest);os.rename(work,output)
        return manifest
    except BaseException:shutil.rmtree(work);raise


def validate(source,patch,reverse):
    """Verify the manifest, all payloads and the complete source/candidate fingerprint."""
    manifest=json.loads(cp.child(patch,'patch.json').read_text());binding=dict(manifest);patch_id=binding.pop('patch_sha256')
    if manifest.get('schema')!=SCHEMA or cp.object_sha(binding)!=patch_id:raise ValueError('Width patch manifest was altered')
    identity=cp.fingerprint(source);expected=manifest['candidate' if reverse else 'source']
    if identity!=expected:raise ValueError('Width patch source fingerprint mismatch')
    remaining_stack=cp.verify_reversal_record(source,patch_id,identity) if reverse else None
    for record in manifest['tensors']:checked_payload(patch,record['addition'])
    for record in manifest['files']:
        checked_payload(patch,record['before']);checked_payload(patch,record['after'])
    return manifest,identity,remaining_stack


def export_patch(source,patch,output,reverse=False):
    """Apply or exactly reverse a width patch without changing either input directory."""
    source,patch=Path(source).resolve(),Path(patch).resolve();output=cp.new_directory(output,source)
    if output==patch or patch in output.parents or output in patch.parents:raise ValueError('Output must be disjoint from patch')
    manifest,identity,remaining_stack=validate(source,patch,reverse);work=Path(tempfile.mkdtemp(prefix='.nogd-width-export-',dir=output.parent))
    try:
        candidate=materialize(source,work/'candidate',patch,manifest,reverse)
        if candidate!=manifest['source' if reverse else 'candidate']:raise ValueError('Width export fingerprint mismatch')
        record=cp.next_export_record(
            source,manifest['patch_sha256'],identity,candidate,reverse,
            verification='Every tensor independently read back; all checkpoint files hashed; source unchanged',
            modified_tensors=[r['tensor'] for r in manifest['tensors']],
            hypothesis=manifest.get('hypothesis',''),
            remaining_stack=remaining_stack,
        )
        cp.write_json(work/'candidate/nogd_export.json',record);os.rename(work/'candidate',output);shutil.rmtree(work)
        return record
    except BaseException:shutil.rmtree(work);raise
