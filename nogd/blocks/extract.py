"""Bridge between captured block activations and Weight-Space Programming tools.

Extracts ready-to-use JSON artifacts directly from `nogd blocks capture` datasets
(or portable JSON activation panels):
  - `extract_direction`: contrastive mean-difference vector (pos - neg) for
    `nogd patch project_out/subtract_direction` and `nogd gabliterate`.
  - `extract_activations`: preservation activation matrix K_0 for
    `nogd.nullspace`, `nogd rome`, and `nogd pipeline nullspace_project`.
  - `extract_wanda_norms`: per-channel L2 activation norms ||x_c||_2 for
    `nogd prune nm --input-norms` (Wanda 2:4 pruning).
"""
import json
import math
from pathlib import Path

from ..checkpoint import write_json
from . import state


def _load_entry_vectors(source, entry_id, array_name):
    """Return a 2D list of vectors [tokens, dim] from a block dataset or JSON panel."""
    path = Path(source).resolve()
    if path.is_file():
        data = json.loads(path.read_text())
        entries = data.get("entries", data)
        if entry_id not in entries:
            raise KeyError("unknown entry in JSON panel: " + str(entry_id))
        item = entries[entry_id]
        arr = item[array_name] if isinstance(item, dict) else item
        if not arr:
            raise ValueError("empty activation array for entry: " + str(entry_id))
        if isinstance(arr[0], (int, float)):
            return [[float(x) for x in arr]]
        return [[float(x) for x in row] for row in arr]

    arrays, _, manifest = state.entry_arrays(path, entry_id)
    state.require_admitted(manifest)
    if array_name not in arrays:
        raise KeyError("unknown array %r in entry %r" % (array_name, entry_id))
    arr = arrays[array_name]
    if arr.ndim == 1:
        return [arr.astype(float).tolist()]
    return arr.reshape(-1, arr.shape[-1]).astype(float).tolist()


def _pick_rows(rows, position):
    if position is None or position == "all":
        return rows
    idx = int(position)
    if not (-len(rows) <= idx < len(rows)):
        raise ValueError("position %d out of range for %d token rows" % (idx, len(rows)))
    return [rows[idx]]


def _mean_vec(vectors):
    n = len(vectors)
    dim = len(vectors[0])
    return [sum(v[d] for v in vectors) / n for d in range(dim)]


def extract_direction(
    source,
    *,
    pos_entries,
    neg_entries,
    array_name,
    position=-1,
    normalize=True,
    output=None,
):
    """Compute contrastive mean-difference direction `mean(pos) - mean(neg)`."""
    if not pos_entries or not neg_entries:
        raise ValueError("pos_entries and neg_entries must both be non-empty")
    pos_vecs = []
    for eid in pos_entries:
        pos_vecs.extend(_pick_rows(_load_entry_vectors(source, eid, array_name), position))
    neg_vecs = []
    for eid in neg_entries:
        neg_vecs.extend(_pick_rows(_load_entry_vectors(source, eid, array_name), position))

    mu_pos = _mean_vec(pos_vecs)
    mu_neg = _mean_vec(neg_vecs)
    diff = [a - b for a, b in zip(mu_pos, mu_neg)]
    raw_norm = math.sqrt(sum(x * x for x in diff))
    if normalize and raw_norm > 1e-12:
        vec = [x / raw_norm for x in diff]
    else:
        vec = diff

    result = {
        "schema": "nogd.extracted-direction.v1",
        "source": str(Path(source).resolve()),
        "array": array_name,
        "position": position,
        "pos_entries": list(pos_entries),
        "neg_entries": list(neg_entries),
        "dim": len(vec),
        "raw_l2_norm": raw_norm,
        "normalized": bool(normalize),
        "vector": vec,
    }
    if output is not None:
        write_json(output, result)
    return result


def extract_activations(
    source,
    *,
    entries,
    array_name,
    position=-1,
    output=None,
):
    """Extract preservation activation matrix K_0 `[N, dim]` for AlphaEdit null-space / ROME."""
    if not entries:
        raise ValueError("entries must be non-empty")
    rows = []
    for eid in entries:
        rows.extend(_pick_rows(_load_entry_vectors(source, eid, array_name), position))
    result = {
        "schema": "nogd.extracted-activations.v1",
        "source": str(Path(source).resolve()),
        "array": array_name,
        "position": position,
        "entries": list(entries),
        "samples": len(rows),
        "dim": len(rows[0]),
        "activations": rows,
    }
    if output is not None:
        write_json(output, result)
    return result


def extract_wanda_norms(
    source,
    *,
    entries,
    array_name,
    output=None,
):
    """Compute per-channel L2 activation norms ||x_c||_2 across all tokens for Wanda 2:4 pruning."""
    if not entries:
        raise ValueError("entries must be non-empty")
    all_rows = []
    for eid in entries:
        all_rows.extend(_load_entry_vectors(source, eid, array_name))
    dim = len(all_rows[0])
    norms = [math.sqrt(sum(row[d] * row[d] for row in all_rows)) for d in range(dim)]
    result = {
        "schema": "nogd.extracted-wanda-norms.v1",
        "source": str(Path(source).resolve()),
        "array": array_name,
        "entries": list(entries),
        "tokens": len(all_rows),
        "dim": dim,
        "input_norms": norms,
    }
    if output is not None:
        write_json(output, result)
    return result
