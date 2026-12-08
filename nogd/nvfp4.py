"""Narrow ModelOpt W4A16_NVFP4 adapter: decode rows and edit output-head scales.

No packed weight bytes or router parameters are changed by the row-scale edit.
Different generated tokens can nevertheless change subsequent routing decisions.
This is not a generic quantization editor or a claim of behavioral improvement.
"""
import json
from pathlib import Path
import shutil
import tempfile

from . import checkpoint as cp


def layout(source, module):
    source = Path(source)
    config = json.loads((source / 'config.json').read_text())
    quant = config.get('quantization_config', {})
    if quant.get('quant_method') != 'modelopt':
        raise ValueError('requires the ModelOpt checkpoint format')
    layers = quant.get('quantized_layers', {})
    matches = [key for key in layers if module == key or module.startswith(key + '.')]
    declaration = layers[max(matches, key=len)] if matches else {}
    if declaration.get('quant_algo') != 'W4A16_NVFP4' or declaration.get('group_size') != 16:
        raise ValueError('module is not declared W4A16_NVFP4 with groups of 16')
    tensors = cp.inventory(source)
    weight, scale, global_scale = [tensors[module + s] for s in ('.weight', '.weight_scale', '.weight_scale_2')]
    if weight['dtype'] != 'U8' or scale['dtype'] != 'F8_E4M3' or global_scale['dtype'] != 'F32':
        raise ValueError('unexpected NVFP4 storage dtypes')
    if len(weight['shape']) != 2 or scale['shape'] != [weight['shape'][0], weight['shape'][1] // 8] or weight['shape'][1] % 8:
        raise ValueError('unexpected NVFP4 block layout')
    if global_scale['shape'] not in ([], [1]):
        raise ValueError('global scale must be scalar')
    return config, tensors


def read_rows(source, info, rows):
    if not rows or len(set(rows)) != len(rows) or any(type(r) is not int or not 0 <= r < info['shape'][0] for r in rows):
        raise ValueError('rows must be distinct in-range integers')
    width = (info['data_offsets'][1] - info['data_offsets'][0]) // info['shape'][0]
    with cp.child(source, info['file']).open('rb') as f:
        result = bytearray()
        for row in rows:
            f.seek(info['start'] + info['data_offsets'][0] + row * width)
            result.extend(f.read(width))
    if len(result) != len(rows) * width:
        raise ValueError('truncated row read')
    return result


def decode_rows(source, module, rows):
    import torch
    _, tensors = layout(source, module)
    w, s = tensors[module + '.weight'], tensors[module + '.weight_scale']
    packed = torch.frombuffer(read_rows(source, w, rows), dtype=torch.uint8).reshape(len(rows), -1)
    scales = torch.frombuffer(read_rows(source, s, rows), dtype=torch.float8_e4m3fn).float().reshape(len(rows), -1)
    scale2 = cp.unpack(cp.tensor_bytes(source, module + '.weight_scale_2', tensors), 'F32')[0]
    if not torch.isfinite(scales).all() or (scales < 0).any() or not 0 < scale2 < float('inf'):
        raise ValueError('invalid quantization scales')
    levels = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6., 0., -.5, -1., -1.5, -2., -3., -4., -6.])
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).reshape(len(rows), -1).long()
    return levels[codes] * scales.repeat_interleave(16, dim=-1) * scale2


def head_scale_patch(source, output, rows, factor, hypothesis):
    import torch
    source = Path(source).resolve()
    output = cp.new_directory(output, source)
    config, tensors = layout(source, 'lm_head')
    if config.get('tie_word_embeddings', False) or config.get('text_config', {}).get('tie_word_embeddings', False):
        raise ValueError('this intervention requires an untied output head')
    if not 0 < factor <= 2 or not hypothesis:
        raise ValueError('requires a positive bounded factor and a hypothesis')
    identity = cp.fingerprint(source)
    key = 'lm_head.weight_scale'
    info = tensors[key]
    selected = read_rows(source, info, rows)
    original = torch.frombuffer(selected, dtype=torch.float8_e4m3fn).float().reshape(len(rows), -1)
    if not torch.isfinite(original).all() or (original < 0).any():
        raise ValueError('invalid source block scales')
    global_scale = cp.unpack(cp.tensor_bytes(source, 'lm_head.weight_scale_2', tensors), 'F32')[0]
    if not 0 < global_scale < float('inf'):
        raise ValueError('invalid global scale')
    proposed = original * factor
    # Some Torch builds saturate instead of yielding NaN on an FP8 cast.
    if (proposed > torch.finfo(torch.float8_e4m3fn).max).any():
        raise ValueError('row scale would overflow FP8; clipping is not permitted')
    edited = proposed.to(torch.float8_e4m3fn)
    if not torch.isfinite(edited.float()).all() or (edited.float() < 0).any():
        raise ValueError('row scale would overflow FP8; clipping is not permitted')
    payload = edited.view(torch.uint8).numpy().tobytes()
    before = cp.tensor_bytes(source, key, tensors)
    after = bytearray(before)
    width = info['shape'][1]
    for i, row in enumerate(rows):
        after[row * width:(row + 1) * width] = payload[i * width:(i + 1) * width]
    work = Path(tempfile.mkdtemp(prefix='.nogd-nvfp4-', dir=output.parent))
    try:
        (work / '0000.before.bin').write_bytes(before)
        (work / '0000.after.bin').write_bytes(after)
        entry = {'tensor': key, 'shape': info['shape'], 'dtype': info['dtype'],
                 'before': '0000.before.bin', 'after': '0000.after.bin',
                 'before_sha256': cp.sha(work / '0000.before.bin'), 'after_sha256': cp.sha(work / '0000.after.bin'),
                 'changed_elements': sum(x != y for x, y in zip(before, after))}
        ratios = edited.float()[original > 0] / original[original > 0]
        manifest = {'schema': 'nogd.patch.v1', 'source': identity, 'hypothesis': hypothesis,
                    'training': False, 'tensors': [entry], 'qualification': 'untested',
                    'adapter': 'modelopt-w4a16-nvfp4-output-head-row-scales-v1',
                    'rows': rows, 'requested_factor': factor,
                    'realized_scale_ratio': {'min': ratios.min().item(), 'mean': ratios.mean().item(), 'max': ratios.max().item()} if ratios.numel() else None,
                    'scope': 'FP8 block scales for selected untied output rows; packed codes, global scale, all other rows/tensors unchanged'}
        manifest['patch_sha256'] = cp.object_sha(manifest)
        cp.write_json(work / 'patch.json', manifest)
        work.rename(output)
        return manifest
    except BaseException:
        shutil.rmtree(work)
        raise
