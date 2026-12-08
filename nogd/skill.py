"""Install and check the agent skill; record where its backend lives.

`backend.json` names either the installed package (an interpreter that imports
`nogd`) or an explicit development checkout. Installation writes only the
chosen destination directory and refuses to replace anything that is not a
previous NoGD installation.
"""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

from . import __version__
from .errors import NoGDError

BACKEND_SCHEMA = 'nogd.skill-backend.v1'
CHECKOUT = Path(__file__).resolve().parent.parent


def default_destination():
    return Path(os.environ.get('CODEX_HOME', str(Path.home() / '.codex'))) / 'skills' / 'nogd'


def _source(checkout):
    if checkout and (Path(checkout) / 'skill' / 'SKILL.md').is_file():
        return Path(checkout) / 'skill'
    if (CHECKOUT / 'skill' / 'SKILL.md').is_file():
        return CHECKOUT / 'skill'
    from importlib.resources import files
    try:
        found = Path(str(files('nogd_skill')))
    except (ModuleNotFoundError, FileNotFoundError, TypeError):
        found = None
    if found is None or not (found / 'SKILL.md').is_file():
        raise NoGDError(
            'E_DEPENDENCY',
            'installed nogd_skill package files were not found on disk',
            field='checkout',
            fix='reinstall the nogd package, or pass --checkout .',
        )
    return found


def backend(checkout):
    stamp = datetime.now(timezone.utc).isoformat()
    if checkout:
        root = Path(checkout).resolve()
        if not (root / 'nogd_cli.py').is_file():
            raise NoGDError(
                'E_WORKSPACE',
                'not a NoGD checkout: ' + str(root),
                field='checkout',
                fix='pass the root of the NoGD checkout',
            )
        return {'schema': BACKEND_SCHEMA, 'mode': 'checkout', 'root': str(root), 'version': __version__, 'installed_at': stamp}
    return {'schema': BACKEND_SCHEMA, 'mode': 'package', 'python': sys.executable, 'version': __version__, 'installed_at': stamp}


def install(destination=None, update=False, checkout=None):
    destination = Path(destination) if destination else default_destination()
    if destination.exists() and (not update or not (destination / 'backend.json').is_file()):
        raise NoGDError(
            'E_OUTPUT_EXISTS',
            'destination exists; --update only refreshes a previous NoGD installation',
            field='destination',
            fix='choose a new --destination or pass --update for a NoGD install',
        )
    config = backend(checkout)
    shutil.copytree(
        _source(checkout),
        destination,
        dirs_exist_ok=update,
        ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '__init__.py'),
    )
    (destination / 'backend.json').write_text(json.dumps(config, indent=2) + '\n', encoding='utf-8')
    return {'destination': str(destination), 'backend': config, 'check': inspect_installation(destination)}


def _frontmatter(text):
    match = re.match(r'^---\n(.*?)\n---', text, re.DOTALL)
    fields = dict(line.split(':', 1) for line in (match.group(1).splitlines() if match else []) if ':' in line)
    return {k.strip(): v.strip().strip('"').strip("'") for k, v in fields.items()}


def check_files(folder):
    """Frontmatter (name, version, license, maintainer, description) and relative links of SKILL.md and its references."""
    folder = Path(folder)
    problems = []
    skill_md = folder / 'SKILL.md'
    meta = _frontmatter(skill_md.read_text(encoding='utf-8')) if skill_md.is_file() else {}
    problems += [k + ' missing from SKILL.md frontmatter' for k in ['name', 'version', 'license', 'maintainer', 'description'] if not meta.get(k)]
    if meta.get('version') and meta['version'] != __version__:
        problems.append('SKILL.md version %s differs from package version %s' % (meta['version'], __version__))
    for page in [skill_md] + sorted((folder / 'references').glob('*.md')):
        text = page.read_text(encoding='utf-8') if page.is_file() else ''
        for target in re.findall(r'\]\(([^)#\s]+)', text):
            if '://' not in target and not (page.parent / target).exists():
                problems.append('%s links to missing %s' % (page.relative_to(folder), target))
    return problems


def _backend_version(config):
    if config.get('mode') == 'package':
        if not Path(config.get('python', '')).is_file():
            return None, 'recorded interpreter is missing: ' + str(config.get('python'))
        try:
            out = subprocess.run(
                [config['python'], '-c', 'import nogd; print(nogd.__version__)'],
                capture_output=True,
                text=True,
                timeout=60,
            )
        except (subprocess.TimeoutExpired, OSError) as error:
            return None, 'failed to invoke recorded interpreter: ' + str(error)
        return (out.stdout.strip(), None) if out.returncode == 0 else (None, 'nogd is not importable there')
    root = Path(config.get('root', ''))
    init = root / 'nogd' / '__init__.py'
    if not (root / 'nogd_cli.py').is_file() or not init.is_file():
        return None, 'checkout moved or missing: ' + str(root)
    found = re.search(r'__version__\s*=\s*"([^"]+)"', init.read_text(encoding='utf-8'))
    return (found.group(1) if found else 'unknown'), None


def inspect_installation(destination=None):
    destination = Path(destination) if destination else default_destination()
    fix = 'nogd skill install --update --destination ' + str(destination)
    backend_file = destination / 'backend.json'
    if not backend_file.is_file():
        return {'ok': False, 'detail': 'no NoGD skill at ' + str(destination), 'fix': fix.replace(' --update', '')}
    try:
        config = json.loads(backend_file.read_text(encoding='utf-8'))
        if not isinstance(config, dict):
            raise ValueError('backend.json must be a JSON object')
    except (OSError, ValueError) as error:
        return {'ok': False, 'detail': 'malformed backend.json: ' + str(error), 'fix': fix}
    config.setdefault('mode', 'checkout')
    version, problem = _backend_version(config)
    problems = ([problem] if problem else []) + check_files(destination)
    recorded = config.get('version')
    if version and recorded and version != recorded:
        problems.append('skill files are for %s but the backend is %s' % (recorded, version))
    if recorded is None:
        problems.append('legacy backend.json without a version')
    skill_md = destination / 'SKILL.md'
    meta = _frontmatter(skill_md.read_text(encoding='utf-8')) if skill_md.is_file() else {}
    return {
        'ok': not problems,
        'mode': config['mode'],
        'backend_version': version,
        'skill_version': recorded,
        'license': meta.get('license'),
        'maintainer': meta.get('maintainer'),
        'detail': '; '.join(problems) or 'skill %s, backend %s (%s)' % (recorded, version, config['mode']),
        'fix': fix,
    }


def command(action, destination=None, update=False, checkout=None):
    if action == 'install':
        result = install(destination, update, checkout)
        return result, 0 if result['check']['ok'] else 1
    result = inspect_installation(destination)
    return result, 0 if result['ok'] else 1
