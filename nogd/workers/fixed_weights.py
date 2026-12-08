"""Checked in-memory transactions for frozen FP8 projection patch bundles.

Only the source-matrix transpose used by the inspected ModelOpt backend is
supported. Runtime bytes and scales must match the checkpoint before any edit.
No checkpoint is written, no parameter object is replaced, and a dirty worker
must terminate instead of serving another baseline.
"""
import hashlib
import json
from pathlib import Path
import re
import sys

from nogd import checkpoint as cp, fp8_projection


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def raw_tensor(tensor):
    import torch
    return tensor.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy().tobytes()


def load_catalog(path, source_sha256):
    path = Path(path)
    catalog = json.loads(path.read_text())
    if catalog.get('schema') != 'nogd.fixed-projections.v1' or catalog.get('source_sha256') != source_sha256:
        raise ValueError('fixed projection catalog identity differs')
    patches = {}
    for name, item in catalog['patches'].items():
        if not re.fullmatch(r'[A-Za-z0-9_-]+', name):
            raise ValueError('invalid patch name')
        folder = (path.parent / item['directory']).resolve()
        if cp.sha(folder / 'patch.json') != item['manifest_sha256']:
            raise ValueError('patch manifest file differs')
        record = json.loads((folder / 'patch.json').read_text())
        body = {k: v for k, v in record.items() if k != 'patch_sha256'}
        if record['patch_sha256'] != cp.object_sha(body):
            raise ValueError('patch content identity differs')
        if (record.get('adapter') != 'modelopt-fp8-attention-zero-columns.v1'
                or record['source']['sha256'] != source_sha256
                or record.get('training') is not False or len(record['tensors']) != 1):
            raise ValueError('unsupported fixed projection patch')
        entry = record['tensors'][0]
        if entry['dtype'] != 'F8_E4M3' or not entry['tensor'].endswith('.self_attn.o_proj.weight'):
            raise ValueError('unsupported projection tensor')
        raw = {}
        for kind in ['before', 'after']:
            filename = entry[kind]
            if Path(filename).name != filename:
                raise ValueError('patch payload must be a local filename')
            raw[kind] = (folder / filename).read_bytes()
            if digest(raw[kind]) != entry[kind + '_sha256']:
                raise ValueError('patch payload differs')
        expected = fp8_projection.zero_columns(raw['before'], entry['shape'], record['columns'], enabled=record['enabled'])
        if raw['after'] != expected or entry['changed_elements'] != sum(a != b for a, b in zip(raw['before'], raw['after'])):
            raise ValueError('patch is not the declared zero-column edit')
        patches[name] = dict(record=record, entry=entry, raw=raw, runtime_module=item['runtime_module'])
    if not patches:
        raise ValueError('empty fixed projection catalog')
    return patches


class ProjectionTransaction:
    def __init__(self, layer, patches):
        import torch
        self.layer, self.patches = layer, patches
        self.active = None
        self.quarantined = False
        first = next(iter(patches.values()))
        self.entry = first['entry']
        self.original = first['raw']['before']
        self.scale_hashes = first['record']['preserved_scales']
        source_module = self.entry['tensor'].removesuffix('.weight')
        expected_scales = {source_module + '.input_scale', source_module + '.weight_scale'}
        if set(self.scale_hashes) != expected_scales:
            raise ValueError('incomplete scale identity')
        for patch in patches.values():
            if (patch['entry']['tensor'] != self.entry['tensor'] or patch['entry']['shape'] != self.entry['shape']
                    or patch['raw']['before'] != self.original
                    or patch['record']['preserved_scales'] != self.scale_hashes):
                raise ValueError('patches must share one original projection')
        self.weight = layer.weight
        self.shape = tuple(self.weight.shape)
        self.stride = tuple(self.weight.stride())
        if self.weight.dtype != torch.float8_e4m3fn or self.shape != tuple(reversed(self.entry['shape'])):
            raise ValueError('unsupported runtime weight layout')
        self.check(self.original)

    def check(self, expected):
        import torch
        if self.quarantined:
            raise RuntimeError('fixed projection worker quarantined')
        try:
            if (self.layer.weight is not self.weight or self.weight.dtype != torch.float8_e4m3fn
                    or tuple(self.weight.shape) != self.shape or tuple(self.weight.stride()) != self.stride):
                raise ValueError('runtime weight identity or layout changed')
            if raw_tensor(self.weight.t()) != expected:
                raise ValueError('runtime weight bytes differ from expected source layout')
            for name, expected_sha in self.scale_hashes.items():
                value = getattr(self.layer, name.rsplit('.', 1)[1])
                if value.dtype != torch.float32 or value.numel() != 1 or digest(raw_tensor(value)) != expected_sha:
                    raise ValueError('runtime scale differs')
        except BaseException:
            self.quarantined = True
            raise
        return {'weight_sha256': digest(expected), 'scales_sha256': dict(self.scale_hashes)}

    def copy(self, raw):
        import torch
        # Reinterpret FP8 codes before copying; converting uint8 values would
        # numerically corrupt negative values and fractional coefficients.
        value = torch.frombuffer(bytearray(raw), dtype=torch.uint8).view(torch.float8_e4m3fn)
        value = value.reshape(self.entry['shape']).t().to(self.weight.device)
        with torch.no_grad():
            self.weight.copy_(value)

    def begin(self, name):
        if self.active is not None:
            raise RuntimeError('nested fixed projection transaction')
        patch = self.patches[name]
        before = self.check(self.original)
        self.active = name  # Mark dirty before copying, including partial failure.
        self.copy(patch['raw']['after'])
        applied = self.check(patch['raw']['after'])
        return {'patch': name, 'patch_sha256': patch['record']['patch_sha256'],
                'before': before, 'applied': applied,
                'changed_bytes': patch['entry']['changed_elements']}

    def restore(self):
        if self.quarantined:
            # Recover known bytes if possible, but never clear quarantine after
            # unexpected state: the process cannot serve a further baseline.
            if self.active is not None:
                self.copy(self.original)
            raise RuntimeError('fixed projection worker quarantined; terminate')
        if self.active is None:
            return {'restored': self.check(self.original), 'had_patch': False}
        name = self.active
        try:
            applied = self.check(self.patches[name]['raw']['after'])
        finally:
            self.copy(self.original)
        restored = self.check(self.original)
        self.active = None
        return {'patch': name, 'applied_at_end': applied, 'restored': restored, 'had_patch': True}


def install(model, *, catalog, source_sha256):
    patches = load_catalog(catalog, source_sha256)
    sites = {x['runtime_module'] for x in patches.values()}
    if len(sites) != 1:
        raise ValueError('only one projection per fixed-edit worker is supported')
    site = sites.pop()
    layer = dict(model.named_modules())[site]
    if type(layer.quant_method).__name__ != 'ModelOptFp8LinearMethod':
        raise ValueError('unsupported runtime quantization method')
    if getattr(layer, 'bias', None) is not None:
        raise ValueError('fixed projection requires the inspected bias-free layer')
    transaction = ProjectionTransaction(layer, patches)
    model._nogd_fixed_weights = transaction
    return {'module': site, 'shape': transaction.shape, 'stride': transaction.stride,
            'dtype': str(layer.weight.dtype), 'quant_method': type(layer.quant_method).__name__,
            'kernel': type(layer.quant_method.fp8_linear).__name__,
            'patch_ids': {name: p['record']['patch_sha256'] for name, p in patches.items()},
            'baseline': transaction.check(transaction.original), 'catalog_sha256': cp.sha(catalog)}


def begin(model, *, name):
    return model._nogd_fixed_weights.begin(name)


def restore(model):
    return model._nogd_fixed_weights.restore()


def clean(model):
    transaction = getattr(model, '_nogd_fixed_weights', None)
    if transaction is None:
        return None
    if transaction.active is not None:
        raise RuntimeError('fixed projection transaction still active')
    return transaction.check(transaction.original)


def kernel_probe(model):
    """Independent CPU FP8 formula versus the actual linear method, not a mock."""
    import torch
    from .projection import project
    from .projection import metrics
    transaction = model._nogd_fixed_weights
    layer = transaction.layer
    width = transaction.entry['shape'][1]
    x = ((torch.arange(2 * width).reshape(2, width) % 53 - 26) / 32).bfloat16()
    results = []
    baseline = None
    with torch.inference_mode():
        for name in [None, *transaction.patches, None]:
            applied = None
            try:
                if name is not None:
                    applied = transaction.begin(name)
                output = layer.quant_method.apply(layer, x.to(layer.weight.device), bias=None).float().cpu()
                raw = transaction.original if name is None else transaction.patches[name]['raw']['after']
                weight = torch.frombuffer(bytearray(raw), dtype=torch.uint8).view(torch.float8_e4m3fn).reshape(transaction.entry['shape']).float()
                reference = project(x.float(), weight, layer.input_scale.cpu().item(), layer.weight_scale.cpu().item())
                measurement = metrics(reference.numpy(), output.numpy())
                if measurement['relative_l2'] > .002:
                    raise ValueError('native fixed projection differs from CPU formula')
                if baseline is None:
                    baseline = output.clone()
                unchanged = raw == transaction.original
                if unchanged != torch.equal(baseline, output):
                    raise ValueError('kernel did not preserve noop or observe edited weights')
                results.append({'patch': name, 'formula': measurement, 'unchanged': unchanged,
                                'output_sha256': digest(raw_tensor(output)), 'apply': applied})
            finally:
                restored = transaction.restore()
            results[-1]['restoration'] = restored
    return {'schema': 'nogd.fixed-projection-kernel.v1', 'rows': results,
            'input_sha256': digest(raw_tensor(x)), 'relative_l2_max': .002, 'all_checks_passed': True}
