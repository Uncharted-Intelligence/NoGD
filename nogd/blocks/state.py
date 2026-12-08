"""Block-state files and dataset manifests (`nogd.block-state.v1`).

Arrays live in `.npz` files without pickles. Manifests bind every array by a
content hash of dtype, shape and bytes, so equality across repeats and machines
does not depend on zip timestamps. Validation runs offline from the manifest and
the `capture_layout` contract; no inference is needed.
"""
import hashlib
import json
from pathlib import Path

from .. import capture_layout
from ..checkpoint import object_sha, relative_child, sha, write_json
from ..errors import NoGDError

DATASET_SCHEMA = 'nogd.block-dataset.v1'
INPUT_SCHEMA = 'nogd.block-input.v1'
STATUSES = ['admitted', 'rejected']


def numpy():
    try:
        import numpy as np
    except ImportError:
        from ..errors import DependencyMissing
        raise DependencyMissing('numpy', 'analysis')
    return np


def round_bf16(value):
    """Round float32 values to the nearest BF16 (ties to even), kept as float32."""
    np = numpy(); bits = np.ascontiguousarray(value, dtype=np.float32).view(np.uint32).astype(np.uint64)
    rounded = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) << 16
    return rounded.astype(np.uint32).view(np.float32)


def runtime_rounding(manifest):
    dtype = str(manifest['runtime'].get('dtype', ''))
    return 'bfloat16' if 'bfloat16' in dtype or manifest['runtime'].get('layout') == 'vllm' else 'float32'


def array_sha(value):
    np = numpy(); value = np.ascontiguousarray(value)
    header = json.dumps([value.dtype.str, list(value.shape)]).encode()
    return hashlib.sha256(header + b'\0' + value.tobytes()).hexdigest()


def describe(arrays):
    return {k: {'shape': list(v.shape), 'dtype': v.dtype.str, 'sha256': array_sha(v)} for k, v in sorted(arrays.items())}


def save(path, arrays):
    """Write a new npz and return its per-array description."""
    np = numpy(); path = Path(path)
    if path.exists():
        raise NoGDError('E_OUTPUT_EXISTS', 'state file must be new: ' + str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as f:
        np.savez_compressed(f, **arrays)
    return describe(arrays)


def load(path, expected=None):
    """Load arrays; with `expected` (a description), every hash must match."""
    np = numpy()
    with np.load(Path(path), allow_pickle=False) as z:
        arrays = {k: z[k].copy() for k in z.files}
    if expected is not None and describe(arrays) != expected:
        raise NoGDError('E_ARTIFACT_CHANGED', 'block state arrays differ from their manifest: ' + str(path))
    return arrays


def entry_arrays(dataset, entry_id):
    """Arrays of one admitted dataset entry, hash-checked and path-contained."""
    root = Path(dataset).resolve(); manifest = read_manifest(root)
    entry = next((e for e in manifest['entries'] if e['id'] == entry_id), None)
    if entry is None:
        raise NoGDError('E_STATE', 'unknown dataset entry: ' + str(entry_id), field='entry',
                            accepted=[e['id'] for e in manifest['entries']])
    entry_path = relative_child(root, entry['file'])
    return load(entry_path, entry['arrays']), entry, manifest


def require_admitted(manifest):
    """Experiments use only datasets whose two capture passes were identical."""
    if manifest.get('status') != 'admitted':
        raise NoGDError('E_STATE', 'dataset is not admitted (status %s); its entries are not reproducible'
                            % manifest.get('status'), field='dataset', fix='capture the panel again and use an admitted dataset')
    return manifest


def read_manifest(root):
    path = Path(root) / 'manifest.json'
    if not path.is_file():
        raise NoGDError('E_STATE', 'not a block dataset (manifest.json missing): ' + str(root))
    manifest = json.loads(path.read_text())
    if manifest.get('schema') != DATASET_SCHEMA:
        raise NoGDError('E_SCHEMA', 'unknown block dataset schema', field='schema', accepted=[DATASET_SCHEMA])
    return manifest


def expected_layout(manifest, entry):
    select = manifest.get('select', {})
    return capture_layout.block_arrays(manifest['architecture'], entry['tokens'], select.get('blocks'),
                                       select.get('arrays'), manifest['runtime']['layout'], entry.get('positions'))


def check_entry(manifest, entry):
    """Offline contract check for one entry: names, shapes and recorded exclusions."""
    required, excluded = expected_layout(manifest, entry)
    issues = []
    for name, shape in required.items():
        got = entry['arrays'].get(name)
        if got is None:
            issues.append({'array': name, 'issue': 'missing'})
        elif got['shape'] != shape:
            issues.append({'array': name, 'issue': 'shape', 'expected': shape, 'found': got['shape']})
    extra = sorted(set(entry['arrays']) - set(required) - {'token_offsets'})
    issues += [{'array': name, 'issue': 'unexpected'} for name in extra]
    if sorted(entry.get('excluded', [])) != excluded:
        issues.append({'array': '*', 'issue': 'exclusion list differs from the declared filter'})
    return issues


def validate(root, check_files=True):
    """Validate a dataset manifest against the layout contract (and optionally its bytes)."""
    root = Path(root); manifest = read_manifest(root); issues = []
    for entry in manifest['entries']:
        entry_issues = [dict(i, entry=entry['id']) for i in check_entry(manifest, entry)]
        issues += entry_issues
        if check_files and not entry_issues:
            try:
                entry_path = relative_child(root, entry['file'])
            except ValueError as error:
                issues.append({'entry': entry['id'], 'array': '*', 'issue': 'unsafe file path: ' + str(error)})
                continue
            if sha(entry_path) != entry['file_sha256']:
                issues.append({'entry': entry['id'], 'array': '*', 'issue': 'file hash differs'})
            elif describe(load(entry_path)) != entry['arrays']:
                issues.append({'entry': entry['id'], 'array': '*', 'issue': 'array hash differs'})
    repeats = manifest.get('repeats', {})
    return {'ok': not issues and manifest['status'] == 'admitted' and repeats.get('identical') is True,
            'status': manifest['status'], 'entries': len(manifest['entries']), 'issues': issues,
            'repeats_identical': repeats.get('identical'), 'contract': manifest['contract'],
            'manifest_sha256': sha(root / 'manifest.json'),
            'scope': 'Offline layout and hash check; it does not re-run the model'}


def write_manifest(root, manifest):
    manifest = dict(manifest, manifest_object_sha256=None)
    manifest['manifest_object_sha256'] = object_sha({k: v for k, v in manifest.items() if k != 'manifest_object_sha256'})
    write_json(Path(root) / 'manifest.json', manifest)
    return manifest
