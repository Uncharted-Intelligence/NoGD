"""Stable error identifiers and exit codes for people and agents.

Every error is still a ``ValueError`` so existing callers keep working. The code,
field, accepted values and correction are machine-readable; the message is prose.
"""

EXIT_OK = 0
EXIT_CHECK_FAILED = 1  # completed; a gate, control, or requested doctor target failed
EXIT_INVALID = 2  # invalid input, record, alias, or integrity failure
EXIT_UNAVAILABLE = 3  # optional dependency missing or capability unsupported

EXIT_CODES = {
    EXIT_OK: 'success',
    EXIT_CHECK_FAILED: 'completed, but a gate, control or requested doctor target failed; evidence retained',
    EXIT_INVALID: 'invalid input, record, alias, revision, or integrity failure; nothing was changed',
    EXIT_UNAVAILABLE: 'optional dependency missing or capability unsupported; nothing was changed',
}

OPTIONAL_PACKAGE_EXTRAS = {
    'numpy': 'analysis',
    'torch': 'inference',
    'transformers': 'inference',
    'safetensors': 'inference',
}

CODES = {
    'E_RECORD_ID': 'Record ID is not a safe stable identifier',
    'E_RECORD_KIND': 'Unknown record kind, or an attempt to change a record kind',
    'E_RECORD_STATUS': 'Status is not valid for this record kind',
    'E_RECORD_FIELD': 'A required record field is missing or malformed',
    'E_RECORD_TARGET': 'Graph node target missing, unknown, duplicated, or immutable',
    'E_RECORD_LINK': 'Unknown relation, dangling or self link, duplicate link, or dependency cycle',
    'E_REVISION_STALE': 'expected_revision does not match the stored revision',
    'E_EVIDENCE_REQUIRED': 'This status requires at least one evidence artifact',
    'E_ARTIFACT_ID': 'Artifact IDs must be safe and unique within their list',
    'E_ARTIFACT_MISSING': 'An artifact path does not exist',
    'E_ARTIFACT_CHANGED': 'An artifact hash differs from the declared or recorded hash',
    'E_PROTOCOL_FIELD': 'An experiment protocol field is missing or malformed',
    'E_PROTOCOL_FROZEN': 'A frozen protocol or its inputs cannot change',
    'E_REGISTRATION_ORDER': 'A prospective experiment must be planned before execution or results',
    'E_CONTROL_MISSING': 'A completed experiment needs a passing evidence-bound check for every control',
    'E_OUTCOME': 'A completed experiment needs a scoped outcome',
    'E_TEST_LINK': 'A tested/validated/fixed record needs completed experiment links',
    'E_RECONSTRUCTION': 'A reconstruction needs an equivalence level and explicit tolerance',
    'E_TRAINING': 'This workspace permits no training',
    'E_PRIMARY_SYMBOL': 'A primary symbol already names this node',
    'E_ALIAS_UNKNOWN': 'The @alias is not registered in this registry',
    'E_ALIAS_MODEL': 'The registered workspace now has a different model binding',
    'E_ALIAS_CONFLICT': 'The alias is already bound to a different project',
    'E_ALIAS_OUTPUT': 'An output destination must be a new path, not an @alias',
    'E_WORKSPACE': 'Workspace missing, not initialized, or with an inconsistent model binding',
    'E_JOURNAL': 'Journal hash chain, revision sequence, or model binding differs',
    'E_OUTPUT_EXISTS': 'Output path must be new; existing evidence is never overwritten',
    'E_SCHEMA': 'A document does not match its published schema',
    'E_STATE': 'A block state is missing a required array or has the wrong shape',
    'E_BLOCK_RANGE': 'Block range is malformed or outside the model',
    'E_GATE': 'The qualification gate has not passed for this runtime, range and path',
    'E_REACHABILITY': 'Generated input provenance is missing or inconsistent',
    'E_TOKEN_BOUNDARY': 'A text region does not align exactly to contiguous tokens',
    'E_CAPABILITY': 'The requested model/runtime/mode is not supported or not qualified',
    'E_DEPENDENCY': 'An optional dependency is missing',
    'E_BUNDLE': 'Bundle manifest, object, or path check failed',
    'E_BUNDLE_CONFLICT': 'Import target or alias already holds a different project',
    'E_PLAN': 'A sweep plan is malformed, changed, or not frozen',
    'E_WORKER': 'The native worker session is not ready, stopped, or did not return the requested results',
    'E_BUDGET': 'Metered evaluation budget exceeded, already initialized, or ledger integrity failed',
}


class NoGDError(ValueError):
    """A ValueError with a stable code and an actionable correction."""

    def __init__(self, code, message, *, field=None, accepted=None, fix=None):
        if code not in CODES:
            raise KeyError('unregistered error code ' + code)
        super().__init__(message)
        self.code, self.field, self.accepted, self.fix = code, field, accepted, fix

    def to_dict(self):
        result = {'code': self.code, 'message': str(self), 'meaning': CODES[self.code]}
        for key in ['field', 'accepted', 'fix']:
            if getattr(self, key) is not None:
                result[key] = getattr(self, key)
        return result


class DependencyMissing(NoGDError):
    """Raised when a command needs an optional package that is not installed."""

    def __init__(self, package, extra=None):
        extra = extra or OPTIONAL_PACKAGE_EXTRAS.get(package, 'inference')
        super().__init__(
            'E_DEPENDENCY',
            package + ' is required for this command',
            field=package,
            fix="pip install 'nogd[" + extra + "]' (or `pip install '.[" + extra + "]'` from a source checkout)",
        )


def _dependency_from_import_error(error):
    if not isinstance(error, ImportError):
        return None
    name = (getattr(error, 'name', None) or '').split('.')[0]
    if not name:
        text = str(error)
        for pkg in OPTIONAL_PACKAGE_EXTRAS:
            if ("'" + pkg + "'") in text or ('"' + pkg + '"') in text:
                name = pkg
                break
    if name in OPTIONAL_PACKAGE_EXTRAS:
        return DependencyMissing(name, OPTIONAL_PACKAGE_EXTRAS[name])
    if isinstance(error, ModuleNotFoundError) and name:
        return NoGDError('E_DEPENDENCY', 'missing Python dependency: ' + name, field=name,
                         fix='install ' + name + ' in the active Python environment')
    return None


def describe(error):
    """Convert any CLI-visible exception into a stable error object."""
    if isinstance(error, NoGDError):
        return error.to_dict()
    dep = _dependency_from_import_error(error)
    if dep is not None:
        return dep.to_dict()
    missing = str(getattr(error, 'filename', '') or '')
    kind = 'E_OUTPUT_EXISTS' if isinstance(error, FileExistsError) else (
        'E_WORKSPACE' if missing.endswith('project.json') else
        'E_ARTIFACT_MISSING' if isinstance(error, FileNotFoundError) else 'E_SCHEMA')
    if kind == 'E_WORKSPACE':
        return {'code': kind, 'message': 'research notebook not initialized', 'meaning': CODES[kind],
                'fix': 'nogd research init WORKSPACE --title TITLE --objective OBJECTIVE'}
    return {'code': kind, 'message': str(error), 'meaning': CODES[kind]}


def exit_code(error):
    if isinstance(error, DependencyMissing) or _dependency_from_import_error(error) is not None:
        return EXIT_UNAVAILABLE
    code = getattr(error, 'code', None)
    if code in ('E_DEPENDENCY', 'E_CAPABILITY', 'E_WORKER'):
        return EXIT_UNAVAILABLE
    if code == 'E_BUDGET':
        msg = str(error).lower()
        if 'exceeded' in msg or 'exhausted' in msg or 'sealed' in msg:
            return EXIT_CHECK_FAILED
        return EXIT_INVALID
    return EXIT_INVALID
