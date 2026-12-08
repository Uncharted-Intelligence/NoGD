"""Read-only environment check (`nogd doctor`).

It never installs packages, downloads weights, launches inference, modifies a
checkpoint, writes a workspace, or restarts a service. Optional dependencies that
are absent never fail the CPU-only workflow; only explicitly targeted checks
(--workspace, --model, --worker, --gpu, --skill) can make the exit code nonzero.
"""
import importlib.metadata as metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys

from . import __version__

OPTIONAL = {
    'numpy': 'analysis',
    'torch': 'inference',
    'transformers': 'inference',
    'safetensors': 'inference',
}
MIN_TORCH = (2, 4)
MIN_TRANSFORMERS = (4, 45)
ROOT = Path(__file__).resolve().parent.parent


def _parse_version(text):
    if not text:
        return None
    parts = [int(x) for x in re.findall(r'\d+', str(text).split('+')[0])[:3]]
    return tuple(parts) if parts else None


def _check(name, ok, detail, targeted=False, fix=None):
    row = {'check': name, 'status': 'ok' if ok else ('fail' if targeted else 'absent'), 'detail': detail}
    return dict(row, fix=fix) if fix and not ok else row


def _version(package):
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None if importlib.util.find_spec(package) is None else 'unknown'


def environment():
    rows = [
        _check('python', sys.version_info >= (3, 9), platform.python_version() + ' at ' + sys.executable),
        _check('nogd', True, __version__ + ' from ' + str(ROOT)),
        _check(
            'console entry point',
            shutil.which('nogd') is not None,
            shutil.which('nogd') or 'not on PATH; use `python -m nogd` or `pip install .`',
            fix='pip install . (or use `python -m nogd`)',
        ),
    ]
    is_checkout = (ROOT.parent / 'pyproject.toml').is_file()
    for package, extra in OPTIONAL.items():
        found = _version(package)
        if is_checkout:
            fix_hint = "pip install '.[" + extra + "]' (from checkout)"
        else:
            fix_hint = "pip install " + package + " (or install the '" + extra + "' extra from source)"
        rows.append(
            _check(
                package,
                found is not None,
                (found or 'not installed') + ' (optional: ' + extra + ')',
                fix=fix_hint,
            )
        )
    wsp_backend = (
        'torch+numpy'
        if (_version('torch') and _version('numpy'))
        else ('numpy' if _version('numpy') else 'stdlib')
    )
    rows.append(
        _check(
            'wsp backend',
            True,
            wsp_backend
            + ' (vectorized fast-paths '
            + ('enabled' if _version('numpy') else 'inactive; pure-Python stdlib active')
            + ')',
        )
    )
    return rows


def registry():
    from . import research
    path = research._registry_path()
    try:
        listing = research.projects()['projects']
    except (ValueError, OSError) as error:
        return [_check('registry', False, str(path) + ': ' + str(error), True)]
    stale = [p['name'] for p in listing if not p['available_and_same_model']]
    return [_check('registry', True, '%s: %d aliases, %d unavailable %s' % (path, len(listing), len(stale), stale))]


def check_workspace(value):
    from . import relocation, research
    try:
        root = research.resolve_workspace(value)
        state = research.read_only(root)
        health = research.verify(root, state)
    except (ValueError, OSError, KeyError) as error:
        return [_check('workspace', False, str(error), True, 'check the workspace path or run `nogd research projects` to list aliases')]
    detail = '%s: %d records, %d revisions, %d artifacts, %d issues, relocated=%s' % (
        root,
        len(state['records']),
        len(state['history']),
        health['artifacts_checked'],
        len(health['issues']),
        relocation.load(root) is not None,
    )
    return [_check('workspace', health['ok'], detail, True, 'nogd research verify WORKSPACE lists the issues')]


def check_model(path):
    from . import compatibility
    from .checkpoint import fingerprint
    try:
        config = json.loads((Path(path) / 'config.json').read_text(encoding='utf-8'))
        identity = fingerprint(path)['sha256']
    except (ValueError, OSError, KeyError) as error:
        return [_check('model', False, str(error), True, 'point --model at a local safetensors checkpoint directory')], []
    rows = compatibility.lookup(config)
    tc = config.get('text_config', config)
    supported = any(r['status'] != 'unsupported' for r in rows)
    detail = '%s model_type=%s quantization=%s sha256=%s' % (
        path,
        tc.get('model_type'),
        bool(config.get('quantization_config')),
        identity,
    )
    return [_check('model', supported, detail, True, 'inspect config.json and the checkpoint tensor inventory')], rows


def worker_source(identity):
    """The checkout file a session's runner_sha256 must equal: v2 block workers record worker_revision 2."""
    if identity.get('block_worker'):
        return Path(__file__).resolve().parent / 'workers' / ('block_worker_v2.py' if identity.get('worker_revision') == 2 else 'block_worker.py')
    return Path(__file__).resolve().parent / 'workers' / 'circuit_worker.py'


def check_worker(root):
    root = Path(root)
    rows = []
    try:
        identity = json.loads((root / 'identity.json').read_text(encoding='utf-8'))
    except (OSError, ValueError) as error:
        return [_check('worker identity', False, str(error), True, 'pass the session ROOT the worker was started with')]
    from .checkpoint import sha
    source = worker_source(identity)
    same = source.is_file() and sha(source) == identity.get('runner_sha256')
    rows.append(_check('worker identity', True, 'model %s vllm %s' % (identity.get('model', {}).get('sha256'), identity.get('vllm'))))
    rows.append(
        _check(
            'worker source version',
            same,
            'running %s; this checkout %s' % (identity.get('runner_sha256'), sha(source) if source.is_file() else 'missing'),
            True,
            'submit only requests this worker revision understands, or ask its operator to start the new revision',
        )
    )
    for name in ['ready.json', 'stopped.json', 'quarantined.json']:
        rows.append(
            _check(
                'worker ' + name,
                name != 'quarantined.json' or not (root / name).exists(),
                'present' if (root / name).exists() else 'absent',
            )
        )
    return rows


def check_gpu():
    smi = shutil.which('nvidia-smi')
    detail = 'nvidia-smi not found'
    smi_ok = False
    if smi:
        try:
            out = subprocess.run(
                [smi, '--query-gpu=name,memory.used,memory.total', '--format=csv,noheader'],
                capture_output=True,
                text=True,
                timeout=20,
            )
            smi_ok = out.returncode == 0
            detail = out.stdout.strip() or out.stderr.strip() or ('nvidia-smi exited with code ' + str(out.returncode))
        except (subprocess.TimeoutExpired, OSError) as error:
            detail = 'nvidia-smi failed: ' + str(error)
    cuda = None
    mps = None
    if _version('torch'):
        import torch
        cuda = torch.cuda.is_available()
        mps = bool(getattr(torch.backends, 'mps', None) and torch.backends.mps.is_available())
    gpu_ready = (smi_ok and cuda is not False) or bool(cuda) or bool(mps)
    return [
        _check(
            'gpu',
            gpu_ready,
            detail + '; torch.cuda.is_available=' + str(cuda) + '; torch.mps.is_available=' + str(mps),
            True,
            'GPU acceleration needs CUDA or Apple MPS; all core CPU commands work without a GPU',
        )
    ]


def check_skill(path):
    from .skill import inspect_installation
    result = inspect_installation(path)
    return [_check('skill', result['ok'], result['detail'], True, result.get('fix'))]


def _capability_label(row):
    family = row.get('family', 'unknown')
    op = row.get('operation', 'unknown')
    runtime = row.get('runtime')
    hardware = row.get('hardware')
    if runtime or hardware:
        return '%s [%s; %s]' % (op, runtime or 'local', hardware or 'cpu')
    return '%s (%s)' % (op, family)


def classify(rows, model_rows):
    have = {r['check']: r['status'] == 'ok' for r in rows}
    inference = all(have.get(p) for p in ['torch', 'transformers', 'safetensors', 'numpy'])
    return {
        'cpu_workflow': 'ready',
        'offline_analysis': 'ready' if have.get('numpy') else 'ready (stdlib; install numpy for vectorized fast-paths)',
        'local_inference': _inference() if inference else 'not installed (optional: pip install "nogd[inference]")',
        'model_capabilities': {_capability_label(r): r['status'] for r in model_rows},
    }


def _inference():
    transformers_ver, torch_ver = _version('transformers'), _version('torch')
    t_parsed = _parse_version(transformers_ver)
    p_parsed = _parse_version(torch_ver)
    notes = []
    if t_parsed is not None and t_parsed < MIN_TRANSFORMERS:
        notes.append('transformers %s < %d.%d' % (transformers_ver, MIN_TRANSFORMERS[0], MIN_TRANSFORMERS[1]))
    if p_parsed is not None and p_parsed < MIN_TORCH:
        notes.append('torch %s < %d.%d' % (torch_ver, MIN_TORCH[0], MIN_TORCH[1]))
    if notes:
        return 'degraded: ' + '; '.join(notes)
    return 'ready (torch %s, transformers %s)' % (torch_ver, transformers_ver)


def run(workspace=None, model=None, worker=None, gpu=False, skill=None):
    rows = environment() + registry()
    model_rows = []
    rows += check_workspace(workspace) if workspace else []
    rows += check_worker(worker) if worker else []
    rows += check_skill(skill) if skill else []
    if model:
        found, model_rows = check_model(model)
        rows += found
    rows += check_gpu() if gpu else []
    failed = [r['check'] for r in rows if r['status'] == 'fail']
    return {
        'schema': 'nogd.doctor.v1',
        'read_only': True,
        'classification': classify(rows, model_rows),
        'checks': rows,
        'failed_targets': failed,
        'exit_code': 1 if failed else 0,
        'environment': {'NOGD_HOME': os.environ.get('NOGD_HOME')},
    }


def human(report):
    lines = ['NoGD doctor (read-only)']
    lines += [
        '  [%s] %s: %s%s' % (r['status'], r['check'], r['detail'], ('\n        fix: ' + r['fix']) if r.get('fix') else '')
        for r in report['checks']
    ]
    lines += ['', 'Classification:'] + [
        '  %s: %s' % (k, v) for k, v in report['classification'].items() if k != 'model_capabilities'
    ]
    if report['classification'].get('model_capabilities'):
        lines.append('  model_capabilities:')
        for operation, status in report['classification']['model_capabilities'].items():
            lines.append('    %s: %s' % (operation, status))
    return '\n'.join(lines)
