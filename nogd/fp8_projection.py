"""Exact zero-column edits for declared ModelOpt E4M3 attention projections.

Shapes, scales and storage stay unchanged. Zeroing is suppression, not pruning,
and no behavioral equivalence to a single-step activation edit is implied.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import tempfile

from . import checkpoint as cp


def zero_columns(raw, shape, columns, *, enabled=True):
    if (len(shape) != 2 or any(type(n) is not int or n <= 0 for n in shape)
            or len(raw) != shape[0] * shape[1]):
        raise ValueError('requires a complete two-dimensional byte matrix')
    if (not isinstance(columns, list) or not columns or len(set(columns)) != len(columns)
            or any(type(c) is not int or not 0 <= c < shape[1] for c in columns)):
        raise ValueError('columns must be distinct nonempty in-range integers')
    if type(enabled) is not bool:
        raise ValueError('enabled must be a boolean')
    # E4M3FN reserves both signed 0x7f codes for NaN; there are no infinity codes.
    if any((b & 0x7f) == 0x7f for b in raw):
        raise ValueError('nonfinite E4M3 input coefficient')
    after = bytearray(raw)
    if enabled:
        for c in columns:
            after[c::shape[1]] = bytes(shape[0])
    return bytes(after)


def projection_layout(source, module):
    source = Path(source)
    if not module.endswith('.self_attn.o_proj'):
        raise ValueError('adapter is limited to attention output projections')
    config = json.loads((source / 'config.json').read_text())
    quant = config.get('quantization_config', {})
    if quant.get('quant_method') != 'modelopt':
        raise ValueError('requires ModelOpt quantization')
    layers = quant.get('quantized_layers', {})
    matches = [k for k in layers if module == k or module.startswith(k + '.')]
    declaration = layers[max(matches, key=len)] if matches else {}
    if declaration.get('quant_algo') != 'FP8':
        raise ValueError('projection is not declared FP8')
    tensors = cp.inventory(source)
    key = module + '.weight'; weight = tensors[key]
    if weight['dtype'] != 'F8_E4M3' or len(weight['shape']) != 2:
        raise ValueError('requires serialized E4M3FN matrix weights')
    scales = {}
    for suffix in ['.weight_scale', '.input_scale']:
        name = module + suffix; info = tensors[name]
        if info['dtype'] != 'F32' or info['shape'] not in [[], [1]]:
            raise ValueError('requires scalar static F32 scales')
        raw = cp.tensor_bytes(source, name, tensors); value = cp.unpack(raw, 'F32')[0]
        if not math.isfinite(value) or value <= 0:
            raise ValueError('invalid positive static scale')
        scales[name] = hashlib.sha256(raw).hexdigest()
    return tensors, scales


def patch(source, output, module, columns, hypothesis, expected_source, *, enabled=True):
    source = Path(source).resolve(); output = cp.new_directory(output, source)
    if not hypothesis:
        raise ValueError('requires a hypothesis')
    identity = cp.fingerprint(source)
    if identity['sha256'] != expected_source:
        raise ValueError('source checkpoint identity differs')
    tensors, scales = projection_layout(source, module)
    name = module + '.weight'; info = tensors[name]
    before = cp.tensor_bytes(source, name, tensors)
    after = zero_columns(before, info['shape'], columns, enabled=enabled)
    work = Path(tempfile.mkdtemp(prefix='.nogd-fp8-projection-', dir=output.parent))
    try:
        (work / '0000.before.bin').write_bytes(before)
        (work / '0000.after.bin').write_bytes(after)
        entry = {'tensor': name, 'shape': info['shape'], 'dtype': info['dtype'],
                 'before': '0000.before.bin', 'after': '0000.after.bin',
                 'before_sha256': hashlib.sha256(before).hexdigest(),
                 'after_sha256': hashlib.sha256(after).hexdigest(),
                 'changed_elements': sum(a != b for a, b in zip(before, after))}
        result = {'schema': 'nogd.patch.v1', 'source': identity,
                  'hypothesis': hypothesis, 'training': False, 'tensors': [entry],
                  'qualification': 'untested', 'adapter': 'modelopt-fp8-attention-zero-columns.v1',
                  'columns': columns, 'enabled': enabled, 'preserved_scales': scales,
                  'scope': 'All-token projection suppression if exported and loaded; '
                           'no parameter-count reduction, speedup or quality qualification.'}
        result['patch_sha256'] = cp.object_sha(result)
        cp.write_json(work / 'patch.json', result)
        os.rename(work, output)
        return result
    except BaseException:
        shutil.rmtree(work)
        raise
