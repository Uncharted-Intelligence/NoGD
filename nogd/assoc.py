"""Sparse Associative-Memory checkpoints compiled from zero (`nogd.assoc.v1`).

Inspired by "Weight-Space Programming Doesn't Need Transformers" (Ok & Lee,
POSTECH, Nov 2026): represents facts/rules as traceable key-value rows stored in
F32 `safetensors` (`keys.weight`, `values.weight`, `row_weights.weight`), patched
from an all-zero baseline with exact single-row surgical editing and rollback.
"""
import json
import math
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

from .checkpoint import (
    build_patch,
    export_patch,
    fingerprint,
    inventory,
    new_directory,
    pack,
    sha,
    tensor_bytes,
    unpack,
    write_json,
)

ASSOC_SCHEMA = "nogd.assoc.v1"
VALID_METRICS = frozenset({"cosine", "dot", "neg_l2"})


def _check_vec(vec, dim, label):
    out = [float(x) for x in vec]
    if len(out) != dim:
        raise ValueError("%s must have length %d, got %d" % (label, dim, len(out)))
    if any(not math.isfinite(x) for x in out):
        raise ValueError(label + " contains non-finite values")
    return out


def _similarity(query, key, metric):
    if metric == "dot":
        return sum(a * b for a, b in zip(query, key))
    if metric == "neg_l2":
        return -math.sqrt(sum((a - b) ** 2 for a, b in zip(query, key)))
    # cosine
    q_norm = math.sqrt(sum(a * a for a in query))
    k_norm = math.sqrt(sum(b * b for b in key))
    if q_norm <= 0.0 or k_norm <= 0.0:
        return 0.0
    return sum(a * b for a, b in zip(query, key)) / (q_norm * k_norm)


class AssociativeMemory:
    """Builder for a sparse, row-traceable associative-memory checkpoint."""

    def __init__(self, key_dim, value_dim, *, metric="cosine", threshold=0.0, top_k=1, default_value=None):
        if key_dim < 1 or value_dim < 1:
            raise ValueError("key_dim and value_dim must be >= 1")
        if metric not in VALID_METRICS:
            raise ValueError("metric must be one of: " + ", ".join(sorted(VALID_METRICS)))
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        self.key_dim = int(key_dim)
        self.value_dim = int(value_dim)
        self.metric = metric
        self.threshold = float(threshold)
        self.top_k = int(top_k)
        self.default_value = (
            [0.0] * self.value_dim
            if default_value is None
            else _check_vec(default_value, self.value_dim, "default_value")
        )
        self.rows = []

    def add(self, key, value, *, label=None, weight=1.0):
        """Append one traceable key-value row."""
        k = _check_vec(key, self.key_dim, "key")
        v = _check_vec(value, self.value_dim, "value")
        w = float(weight)
        if not math.isfinite(w) or w < 0.0:
            raise ValueError("row weight must be finite and >= 0")
        row_id = len(self.rows)
        self.rows.append({
            "label": str(label) if label is not None else ("row_%d" % row_id),
            "key": k,
            "value": v,
            "weight": w,
        })
        return row_id

    def compile(
        self,
        dest,
        *,
        hypothesis="Compiled sparse associative memory from zero checkpoint.",
        verify_rollback=True,
    ):
        """Compile from an all-zero safetensors baseline via a reversible NoGD patch."""
        if not self.rows:
            raise ValueError("cannot compile an empty AssociativeMemory")
        dest = new_directory(dest, Path(dest).parent / ".__never__")
        dest.mkdir(parents=True, exist_ok=False)
        base = dest / "zero"
        base.mkdir()

        n = len(self.rows)
        keys_flat = [x for r in self.rows for x in r["key"]]
        vals_flat = [x for r in self.rows for x in r["value"]]
        weights_flat = [r["weight"] for r in self.rows]

        config = {
            "schema": ASSOC_SCHEMA,
            "model_type": "nogd_associative_memory",
            "key_dim": self.key_dim,
            "value_dim": self.value_dim,
            "rows": n,
            "metric": self.metric,
            "threshold": self.threshold,
            "top_k": self.top_k,
            "default_value": self.default_value,
            "labels": [r["label"] for r in self.rows],
        }

        specs = [
            ("keys.weight", [n, self.key_dim], keys_flat),
            ("values.weight", [n, self.value_dim], vals_flat),
            ("row_weights.weight", [n], weights_flat),
        ]
        header = {}
        operations = []
        total_bytes = 0
        total_params = 0
        nonzero_params = 0

        with TemporaryDirectory(prefix=".nogd-assoc-", dir=dest) as work_str:
            work = Path(work_str)
            for name, shape, flat in specs:
                total_params += len(flat)
                nonzero_params += sum(1 for x in flat if x != 0.0)
                data = struct.pack("<" + "f" * len(flat), *flat)
                header[name] = {
                    "dtype": "F32",
                    "shape": shape,
                    "data_offsets": [total_bytes, total_bytes + len(data)],
                }
                total_bytes += len(data)
                blob = work / (name + ".f32")
                blob.write_bytes(data)
                operations.append({
                    "kind": "replace",
                    "tensor": name,
                    "file": str(blob),
                    "sha256": sha(blob),
                })

            write_json(base / "config.json", config)
            raw_header = json.dumps(header, separators=(",", ":")).encode()
            raw_header += b" " * (-len(raw_header) % 8)
            (base / "model.safetensors").write_bytes(
                struct.pack("<Q", len(raw_header)) + raw_header + bytes(total_bytes)
            )

            zero_fp = fingerprint(base)
            build_patch(
                base,
                dest / "patch",
                {
                    "source_sha256": zero_fp["sha256"],
                    "hypothesis": hypothesis,
                    "operations": operations,
                },
            )
            export_patch(base, dest / "patch", dest / "net")

            rollback_verified = False
            if verify_rollback:
                restored = work / "restored"
                export_patch(dest / "net", dest / "patch", restored, reverse=True)
                if fingerprint(restored) != zero_fp:
                    raise RuntimeError("reversible rollback did not restore zero checkpoint")
                rollback_verified = True

        net_fp = fingerprint(dest / "net")
        return {
            "schema": ASSOC_SCHEMA,
            "zero": str(base),
            "patch": str(dest / "patch"),
            "net": str(dest / "net"),
            "zero_sha256": zero_fp["sha256"],
            "net_sha256": net_fp["sha256"],
            "rollback_verified": rollback_verified,
            "rows": n,
            "key_dim": self.key_dim,
            "value_dim": self.value_dim,
            "parameters": total_params,
            "nonzero_parameters": nonzero_params,
        }


class CompiledAssociativeMemory:
    """Execute a compiled `nogd.assoc.v1` checkpoint directly from safetensors weights."""

    def __init__(self, checkpoint):
        self.checkpoint = Path(checkpoint)
        cfg = json.loads((self.checkpoint / "config.json").read_text())
        if cfg.get("schema") != ASSOC_SCHEMA:
            raise ValueError("expected checkpoint schema %s" % ASSOC_SCHEMA)
        self.config = cfg
        self.key_dim = int(cfg["key_dim"])
        self.value_dim = int(cfg["value_dim"])
        self.rows = int(cfg["rows"])
        self.metric = cfg["metric"]
        self.threshold = float(cfg["threshold"])
        self.top_k = int(cfg["top_k"])
        self.default_value = tuple(float(x) for x in cfg["default_value"])
        self.labels = list(cfg.get("labels", ["row_%d" % i for i in range(self.rows)]))

        inv = inventory(self.checkpoint)
        k_flat = unpack(tensor_bytes(self.checkpoint, "keys.weight", inv), "F32")
        v_flat = unpack(tensor_bytes(self.checkpoint, "values.weight", inv), "F32")
        self.row_weights = unpack(tensor_bytes(self.checkpoint, "row_weights.weight", inv), "F32")
        self.keys = [
            k_flat[i * self.key_dim : (i + 1) * self.key_dim]
            for i in range(self.rows)
        ]
        self.values = [
            v_flat[i * self.value_dim : (i + 1) * self.value_dim]
            for i in range(self.rows)
        ]

    def trace(self, query_vec):
        """Return full similarity ranking and winning row trace for `query_vec`."""
        q = _check_vec(query_vec, self.key_dim, "query")
        scored = []
        for i in range(self.rows):
            w = self.row_weights[i]
            if w <= 0.0:
                continue
            sim = _similarity(q, self.keys[i], self.metric)
            if sim >= self.threshold:
                scored.append((sim, w, i))
        scored.sort(key=lambda item: (-item[0], item[2]))
        selected = scored[: self.top_k]
        if not selected:
            return {
                "matched": False,
                "output": self.default_value,
                "matches": [],
            }
        if len(selected) == 1:
            sim, w, idx = selected[0]
            out = tuple(self.values[idx])
        else:
            total_w = sum(max(1e-12, w) for _, w, _ in selected)
            out = tuple(
                sum(self.values[idx][d] * max(1e-12, w) for _, w, idx in selected) / total_w
                for d in range(self.value_dim)
            )
        return {
            "matched": True,
            "output": out,
            "matches": [
                {"row": idx, "label": self.labels[idx], "similarity": sim, "weight": w}
                for sim, w, idx in selected
            ],
        }

    def query(self, query_vec):
        """Return the output value tuple for `query_vec`."""
        return self.trace(query_vec)["output"]


def patch_row(
    source,
    output,
    row_index,
    *,
    key=None,
    value=None,
    weight=None,
    hypothesis="Surgical single-row associative memory edit.",
):
    """Edit or delete (`weight=0.0`) a single row via a reversible `nogd.patch.v1` bundle."""
    source = Path(source).resolve()
    cfg = json.loads((source / "config.json").read_text())
    if cfg.get("schema") != ASSOC_SCHEMA:
        raise ValueError("expected checkpoint schema %s" % ASSOC_SCHEMA)
    nrows = int(cfg["rows"])
    if not 0 <= row_index < nrows:
        raise ValueError("row_index out of range [0, %d)" % nrows)
    if key is None and value is None and weight is None:
        raise ValueError("provide at least one of key, value, or weight")

    inv = inventory(source)
    fp = fingerprint(source)
    operations = []
    with TemporaryDirectory(prefix=".nogd-assoc-patch-") as work_str:
        work = Path(work_str)
        if key is not None:
            k_dim = int(cfg["key_dim"])
            k_vec = _check_vec(key, k_dim, "key")
            raw = bytearray(tensor_bytes(source, "keys.weight", inv))
            for d, x in enumerate(k_vec):
                offset = (row_index * k_dim + d) * 4
                raw[offset : offset + 4] = pack(x, "F32")
            blob = work / "keys.f32"
            blob.write_bytes(raw)
            operations.append({"kind": "replace", "tensor": "keys.weight", "file": str(blob), "sha256": sha(blob)})
        if value is not None:
            v_dim = int(cfg["value_dim"])
            v_vec = _check_vec(value, v_dim, "value")
            raw = bytearray(tensor_bytes(source, "values.weight", inv))
            for d, x in enumerate(v_vec):
                offset = (row_index * v_dim + d) * 4
                raw[offset : offset + 4] = pack(x, "F32")
            blob = work / "values.f32"
            blob.write_bytes(raw)
            operations.append({"kind": "replace", "tensor": "values.weight", "file": str(blob), "sha256": sha(blob)})
        if weight is not None:
            w_val = float(weight)
            if not math.isfinite(w_val) or w_val < 0.0:
                raise ValueError("row weight must be finite and >= 0")
            raw = bytearray(tensor_bytes(source, "row_weights.weight", inv))
            raw[row_index * 4 : (row_index + 1) * 4] = pack(w_val, "F32")
            blob = work / "row_weights.f32"
            blob.write_bytes(raw)
            operations.append({"kind": "replace", "tensor": "row_weights.weight", "file": str(blob), "sha256": sha(blob)})
        return build_patch(
            source,
            output,
            {
                "source_sha256": fp["sha256"],
                "hypothesis": hypothesis,
                "operations": operations,
            },
        )


def assoc_demo(dest):
    """Self-verifying demo: compile associative memory from zero, surgically patch one row, rollback."""
    dest = Path(dest)
    mem = AssociativeMemory(key_dim=3, value_dim=2, metric="cosine", threshold=0.5)
    mem.add([1.0, 0.0, 0.0], [10.0, 0.0], label="fact_alpha")
    mem.add([0.0, 1.0, 0.0], [0.0, 99.0], label="fact_beta_buggy")
    mem.add([0.0, 0.0, 1.0], [5.0, 5.0], label="fact_gamma")

    compiled = mem.compile(dest / "compiled")
    net = CompiledAssociativeMemory(compiled["net"])
    before_beta = net.trace([0.0, 1.0, 0.0])
    before_alpha = net.query([1.0, 0.0, 0.0])

    # Surgically fix row 1 without touching rows 0 or 2
    patch_row(
        compiled["net"],
        dest / "row_fix_patch",
        row_index=1,
        value=[0.0, 20.0],
        hypothesis="Fix fact_beta output from [0, 99] to [0, 20] with zero entanglement.",
    )
    export_patch(compiled["net"], dest / "row_fix_patch", dest / "edited")
    net_ed = CompiledAssociativeMemory(dest / "edited")
    after_beta = net_ed.trace([0.0, 1.0, 0.0])
    after_alpha = net_ed.query([1.0, 0.0, 0.0])
    after_gamma = net_ed.query([0.0, 0.0, 1.0])

    export_patch(dest / "edited", dest / "row_fix_patch", dest / "restored", reverse=True)
    rollback_ok = fingerprint(dest / "restored") == fingerprint(compiled["net"])

    ok = (
        compiled["rollback_verified"]
        and rollback_ok
        and before_beta["output"] == (0.0, 99.0)
        and after_beta["output"] == (0.0, 20.0)
        and after_alpha == before_alpha == (10.0, 0.0)
        and after_gamma == (5.0, 5.0)
    )
    report = {
        "ok": ok,
        "compiled": compiled,
        "before_beta": before_beta,
        "after_beta": after_beta,
        "alpha_unchanged": after_alpha == before_alpha,
        "gamma_unchanged": after_gamma == (5.0, 5.0),
        "row_fix_rollback_ok": rollback_ok,
    }
    write_json(dest / "assoc-demo-report.json", report)
    return report
