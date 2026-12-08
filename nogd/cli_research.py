"""`nogd research ...`: notebook records, validation, scaffolds, and bundles."""
import json
from pathlib import Path

from .research import new_destination, resolve_workspace as workspace


def _json(path):
    return json.loads(Path(path).read_text())


def h_init(a):
    from . import research
    return research.initialize(workspace(a.workspace), a.title, a.objective)


def h_allow_auxiliary(a):
    from . import research
    return research.allow_auxiliary(workspace(a.workspace), a.reason)


def h_put(a):
    from . import research
    return research.put(workspace(a.workspace), _json(a.input))


def h_check(a):
    from . import research
    return research.check(workspace(a.workspace), _json(a.input))


def h_new(a):
    from . import scaffold
    out = str(new_destination(a.output, must_not_exist=True)) if a.output else None
    return scaffold.template(a.kind, a.id, workspace(a.workspace) if a.workspace else None, out)


def h_resume(a):
    from . import checkpoint, research
    out = new_destination(a.output, must_not_exist=True) if a.output else None
    result = research.resume(workspace(a.workspace), a.query, not a.skip_artifacts)
    result = result if a.full else research.brief(result, a.limit, a.query)
    if out is not None:
        checkpoint.write_json(out, result)
    return result


def h_show(a):
    from . import research
    return research.show(workspace(a.workspace), a.id)


def h_evidence(a):
    from . import research
    result = research.evidence(workspace(a.workspace), a.id)
    return result, 0 if result['ok'] else 1


def h_verify(a):
    from . import research
    result = research.verify(workspace(a.workspace))
    return result, 0 if result['ok'] else 2


def h_export(a):
    from . import research
    return research.export_notebook(workspace(a.workspace), new_destination(a.output))


def h_import_notes(a):
    from . import research
    return research.import_notes(workspace(a.workspace))


def h_register(a):
    from . import research
    return research.register(a.name, workspace(a.workspace))


def h_projects(a):
    from . import research
    return research.projects()


def h_bundle_export(a):
    from . import bundle
    return bundle.export(
        workspace(a.workspace), new_destination(a.output),
        a.include, a.exclude, a.max_artifact_bytes, sanitize=a.sanitize,
    )


def h_bundle_import(a):
    from . import bundle
    return bundle.restore(a.bundle, new_destination(a.workspace, 'workspace'), a.register)


def h_bundle_verify(a):
    from . import bundle
    manifest = bundle.verify_bundle(a.bundle)
    return {
        'ok': True,
        'schema': manifest['schema'],
        'records': manifest['records'],
        'revisions': manifest['revisions'],
        'journal_head': manifest['journal_head'],
        'self_contained': manifest['self_contained'],
        'objects': len(manifest['objects']),
    }


def h_bundle_supply(a):
    from . import bundle
    return bundle.supply(workspace(a.workspace), a.sha256, a.path)


def h_budget_init(a):
    from . import budget
    return budget.init_budget(workspace(a.workspace), max_evals=a.max_evals, max_sealed_evals=a.max_sealed_evals)


def h_budget_status(a):
    from . import budget
    return budget.status(workspace(a.workspace))


def h_budget_consume(a):
    from . import budget
    return budget.consume_eval(
        workspace(a.workspace),
        split=a.split,
        count=a.count,
        label=a.label,
        artifact_sha256=a.artifact_sha256,
    )


def h_budget_verify(a):
    from . import budget
    result = budget.verify_budget(workspace(a.workspace))
    return result, 0 if result['ok'] else 2


def declare(sub, add, A, REQ):
    r = sub.add_parser('research', help='Persistent records, validation, handoff, export and portable bundles')
    rs = r.add_subparsers(dest='research_command', required=True)
    add(rs, 'init', h_init, 'Initialize a notebook next to an inspected workspace', A('workspace'),
        A('--title', **REQ), A('--objective', **REQ))
    add(rs, 'allow-auxiliary', h_allow_auxiliary, 'Open a notebook for experiments that fit a separate analysis model on activations; the studied model is still never trained',
        A('workspace'), A('--reason', **REQ, help='who decided and why'))
    add(rs, 'new', h_new, 'Print a starter record template (never writes the journal)',
        A('kind'), A('--id', default='new_record'), A('--workspace'), A('--output'))
    add(rs, 'check', h_check, 'Validate a record exactly as put would, without writing', A('workspace'), A('--input', **REQ))
    add(rs, 'put', h_put, 'Write a record revision (expected_revision prevents lost updates)', A('workspace'), A('--input', **REQ))
    add(rs, 'resume', h_resume, 'Bounded handoff: ready, blocked, failed, lessons', A('workspace'), A('--query', default=''),
        A('--output'), A('--skip-artifacts', action='store_true'), A('--full', action='store_true'),
        A('--limit', type=int, default=5))
    add(rs, 'show', h_show, 'One record with its history and incoming links', A('workspace'), A('id'))
    add(rs, 'evidence', h_evidence, "List a record's artifacts with resolved locations and integrity", A('workspace'), A('id'))
    add(rs, 'verify', h_verify, 'Check journal and every artifact hash (exit 2 on issues)', A('workspace'))
    _handoff(rs, add, A, REQ)


def _handoff(rs, add, A, REQ):
    add(rs, 'export', h_export, 'Write a new linked Markdown/JSON notebook snapshot', A('workspace'), A('--output', **REQ))
    add(rs, 'import-notes', h_import_notes, 'Preserve legacy notes as retrospective records', A('workspace'))
    add(rs, 'register', h_register, 'Bind a new alias to a workspace (never rebinds)', A('name'), A('workspace'))
    add(rs, 'projects', h_projects, 'List registered aliases and whether they are available')
    add(rs, 'bundle-export', h_bundle_export, 'Write a portable, content-addressed project bundle (use --sanitize for redacted sharing)',
        A('workspace'), A('--output', **REQ), A('--include', nargs='*', default=None, help='Artifact IDs or roles to include'),
        A('--exclude', nargs='*', default=[], help='Artifact IDs or roles to keep external'),
        A('--max-artifact-bytes', type=int, default=64 * 1024 * 1024),
        A('--sanitize', action='store_true', help='Export only allowlisted aggregate fields and hashes with zero local paths or raw text'))
    add(rs, 'bundle-import', h_bundle_import, 'Verify a bundle and restore it into a new workspace',
        A('bundle'), A('--workspace', **REQ), A('--register', help='New alias for the restored project'))
    add(rs, 'bundle-verify', h_bundle_verify, 'Verify bundle manifest and SHA-256 integrity of every object without importing',
        A('bundle'))
    add(rs, 'bundle-supply', h_bundle_supply, 'Bind an artifact supplied on this machine by its hash (external/missing in a bundle, or a local file changed after binding)',
        A('workspace'), A('--sha256', **REQ), A('--path', **REQ))
    bp = rs.add_parser('budget', help='Hash-chained, metered forward-pass evaluation budget ledger')
    bs = bp.add_subparsers(dest='budget_command', required=True)
    add(bs, 'init', h_budget_init, 'Initialize a metered evaluation budget in a workspace',
        A('workspace'), A('--max-evals', type=int, **REQ), A('--max-sealed-evals', type=int, default=1))
    add(bs, 'status', h_budget_status, 'Inspect remaining dev and sealed evaluation budget', A('workspace'))
    add(bs, 'consume', h_budget_consume, 'Record and meter an evaluation pass against the budget (exit 1 if exceeded)',
        A('workspace'), A('--split', choices=['dev', 'sealed'], default='dev'),
        A('--count', type=int, default=1), A('--label', default=''), A('--artifact-sha256'))
    add(bs, 'verify', h_budget_verify, 'Verify the budget hash chain and totals (exit 2 on tamper)', A('workspace'))
