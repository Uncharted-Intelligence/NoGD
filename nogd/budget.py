"""Hash-chained, metered forward-pass evaluation budget ledger (WeightBench / WSP governance).

Prevents silent overfitting or hidden optimization by recording every dev and
sealed-split evaluation against a hard cap in a tamper-evident SHA-256 chain.
"""
from datetime import datetime, timezone
try:
    import fcntl
except ImportError:  # Windows
    fcntl = None
import json
from pathlib import Path

from .checkpoint import object_sha, write_json
from .errors import NoGDError


def _flock_ex(handle):
    if fcntl is not None:
        fcntl.flock(handle, fcntl.LOCK_EX)


def _funlock(handle):
    if fcntl is not None:
        fcntl.flock(handle, fcntl.LOCK_UN)

BUDGET_SCHEMA = "nogd.budget.v1"
VALID_SPLITS = ("dev", "sealed")


def _budget_path(workspace):
    return Path(workspace).resolve() / "budget.json"


def _workspace_model_sha(workspace):
    ws = Path(workspace).resolve()
    proj = ws / "project.json"
    if proj.is_file():
        return json.loads(proj.read_text()).get("model_sha256")
    manifest = ws / "manifest.json"
    if manifest.is_file():
        return json.loads(manifest.read_text()).get("identity", {}).get("sha256")
    return None


def _genesis(ledger):
    return object_sha({
        "schema": ledger["schema"],
        "model_sha256": ledger["model_sha256"],
        "max_evals": ledger["max_evals"],
        "max_sealed_evals": ledger["max_sealed_evals"],
    })


def _entry_hash(entry):
    body = {k: v for k, v in entry.items() if k != "entry_sha256"}
    return object_sha(body)


def init_budget(workspace, *, max_evals, max_sealed_evals=1):
    """Create a new hash-chained evaluation budget ledger in `workspace`."""
    ws = Path(workspace).resolve()
    ws.mkdir(parents=True, exist_ok=True)
    if type(max_evals) is not int or max_evals < 0:
        raise NoGDError("E_BUDGET", "max_evals must be a non-negative integer", field="max_evals")
    if type(max_sealed_evals) is not int or max_sealed_evals < 0:
        raise NoGDError("E_BUDGET", "max_sealed_evals must be a non-negative integer", field="max_sealed_evals")
    path = _budget_path(ws)
    with path.with_suffix(".lock").open("a") as lock:
        _flock_ex(lock)
        try:
            if path.exists():
                raise NoGDError("E_BUDGET", "budget ledger already exists in this workspace", field="workspace",
                                fix="use `nogd research budget status` to inspect the existing budget")
            ledger = {
                "schema": BUDGET_SCHEMA,
                "model_sha256": _workspace_model_sha(ws),
                "created_at": datetime.now(timezone.utc).isoformat(),
                "max_evals": max_evals,
                "max_sealed_evals": max_sealed_evals,
                "dev_used": 0,
                "sealed_used": 0,
                "entries": [],
            }
            ledger["genesis_sha256"] = _genesis(ledger)
            ledger["head_sha256"] = ledger["genesis_sha256"]
            write_json(path, ledger)
        finally:
            _funlock(lock)
    return status(ws)


def _read_ledger(workspace):
    path = _budget_path(workspace)
    if not path.is_file():
        raise NoGDError("E_BUDGET", "no budget ledger found in workspace", field="workspace",
                        fix="initialize with `nogd research budget init WORKSPACE --max-evals N`")
    return json.loads(path.read_text(encoding="utf-8"))


def status(workspace):
    """Return current budget usage and remaining allowances."""
    ledger = _read_ledger(workspace)
    return {
        "schema": ledger["schema"],
        "workspace": str(Path(workspace).resolve()),
        "model_sha256": ledger["model_sha256"],
        "dev_used": ledger["dev_used"],
        "max_evals": ledger["max_evals"],
        "dev_remaining": max(0, ledger["max_evals"] - ledger["dev_used"]),
        "sealed_used": ledger["sealed_used"],
        "max_sealed_evals": ledger["max_sealed_evals"],
        "sealed_remaining": max(0, ledger["max_sealed_evals"] - ledger["sealed_used"]),
        "entries": len(ledger["entries"]),
        "head_sha256": ledger["head_sha256"],
    }


def consume_eval(workspace, *, split="dev", count=1, label="", artifact_sha256=None):
    """Atomically meter `count` evaluation passes against the workspace budget."""
    if split not in VALID_SPLITS:
        raise NoGDError("E_BUDGET", "split must be 'dev' or 'sealed'", field="split", accepted=list(VALID_SPLITS))
    if type(count) is not int or count < 1:
        raise NoGDError("E_BUDGET", "count must be a positive integer", field="count")
    ws = Path(workspace).resolve()
    path = _budget_path(ws)
    with path.with_suffix(".lock").open("a") as lock:
        _flock_ex(lock)
        try:
            ledger = _read_ledger(ws)
            check = _verify_ledger(ledger, ws)
            if not check["ok"]:
                raise NoGDError("E_BUDGET", "budget ledger failed integrity check: " + "; ".join(check["issues"]))
            if split == "dev":
                if ledger["dev_used"] + count > ledger["max_evals"]:
                    raise NoGDError(
                        "E_BUDGET",
                        "dev evaluation budget exceeded (%d + %d > %d)" % (ledger["dev_used"], count, ledger["max_evals"]),
                        field="count",
                        fix="stop tuning or freeze revision before requesting a new study",
                    )
                ledger["dev_used"] += count
            else:
                if ledger["sealed_used"] + count > ledger["max_sealed_evals"]:
                    raise NoGDError(
                        "E_BUDGET",
                        "sealed evaluation budget exceeded (%d + %d > %d)" % (ledger["sealed_used"], count, ledger["max_sealed_evals"]),
                        field="split",
                        fix="sealed test split may not be re-queried after exhausting its allowance",
                    )
                ledger["sealed_used"] += count

            entry = {
                "seq": len(ledger["entries"]) + 1,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "split": split,
                "count": count,
                "label": str(label),
                "artifact_sha256": artifact_sha256,
                "prev_sha256": ledger["head_sha256"],
            }
            entry["entry_sha256"] = _entry_hash(entry)
            ledger["entries"].append(entry)
            ledger["head_sha256"] = entry["entry_sha256"]
            write_json(path, ledger)
        finally:
            _funlock(lock)
    return {**status(ws), "entry": entry}


def _verify_ledger(ledger, workspace):
    issues = []
    if ledger.get("schema") != BUDGET_SCHEMA:
        issues.append("unexpected budget schema: " + str(ledger.get("schema")))
    expected_model = _workspace_model_sha(workspace)
    if expected_model is not None and ledger.get("model_sha256") is not None and expected_model != ledger.get("model_sha256"):
        issues.append("workspace model_sha256 differs from budget binding")
    expected_genesis = _genesis(ledger)
    if ledger.get("genesis_sha256") != expected_genesis:
        issues.append("genesis_sha256 mismatch")

    prev = expected_genesis
    dev_total = 0
    sealed_total = 0
    for idx, entry in enumerate(ledger.get("entries", []), 1):
        if entry.get("seq") != idx:
            issues.append("sequence gap at entry %d" % idx)
        if entry.get("prev_sha256") != prev:
            issues.append("prev_sha256 chain broken at entry %d" % idx)
        if entry.get("entry_sha256") != _entry_hash(entry):
            issues.append("entry_sha256 tampered at entry %d" % idx)
        prev = entry.get("entry_sha256")
        if entry.get("split") == "dev":
            dev_total += int(entry.get("count", 0))
        elif entry.get("split") == "sealed":
            sealed_total += int(entry.get("count", 0))
        else:
            issues.append("invalid split at entry %d" % idx)

    if ledger.get("head_sha256") != prev:
        issues.append("head_sha256 does not match final entry")
    if ledger.get("dev_used") != dev_total:
        issues.append("dev_used does not match entry sum")
    if ledger.get("sealed_used") != sealed_total:
        issues.append("sealed_used does not match entry sum")
    if dev_total > ledger.get("max_evals", -1):
        issues.append("dev_used exceeds max_evals")
    if sealed_total > ledger.get("max_sealed_evals", -1):
        issues.append("sealed_used exceeds max_sealed_evals")
    return {
        "ok": not issues,
        "issues": issues,
        "dev_used": dev_total,
        "max_evals": ledger.get("max_evals"),
        "sealed_used": sealed_total,
        "max_sealed_evals": ledger.get("max_sealed_evals"),
        "entries": len(ledger.get("entries", [])),
    }


def verify_budget(workspace):
    """Verify the entire hash chain and totals of a workspace budget ledger."""
    ws = Path(workspace).resolve()
    ledger = _read_ledger(ws)
    return _verify_ledger(ledger, ws)
