"""Compile symbolic affine/threshold plans into reversible NoGD checkpoints.

Pure standard-library compiler and sparse evaluator for Plan -> Weights
construction. A plan is expressed as a layered `Graph` of step (`H`), ReLU
(`R`), linear (`I`), gated ReGLU (`G`), bilinear (`MUL`), and 2D parabolic
lookup (`add_lookup`) units with optional recurrent `memory`, `feedback`,
looped `halt` execution, liveness-based slot compaction (`compact=True`),
and optional CSR sparse weight storage (`sparse=True`), compiled from an
all-zero safetensors checkpoint via a reversible NoGD patch.
"""
from array import array
from collections import defaultdict
import heapq
import json
import math
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory

from .checkpoint import (
    build_patch,
    export_patch,
    fingerprint,
    inventory,
    new_directory,
    sha,
    tensor_bytes,
    unpack,
    write_json,
)

CIRCUIT_SCHEMA = "nogd.circuit.v1"
EPS = 2.0 ** -20
VALID_ACTIVATIONS = frozenset({"step", "relu", "linear", "identity", "reglu", "bilinear"})
GATED_ACTIVATIONS = frozenset({"reglu", "bilinear"})
# Largest |q| for which the O(1) lookup index is provably identical to the O(n) argmax loop.
_FAST_LOOKUP_LIMIT = 1048576.0  # 2**20
_F32_EXACT_INT = 16777216  # 2**24: CSR index tensors stay exact in F32


def _as_terms(spec):
    if isinstance(spec, str):
        return {spec: 1.0}
    if isinstance(spec, dict):
        return dict(spec)
    raise ValueError("expected a variable name or dict of weights, got: " + repr(spec))


def H(**weights):
    """Strict positive threshold unit: 1.0 if sum(w_i * x_i) > 0 else 0.0."""
    return ("step", weights)


def R(**weights):
    """ReLU unit: max(0.0, sum(w_i * x_i))."""
    return ("relu", weights)


def I(**weights):
    """Linear (identity) unit: sum(w_i * x_i)."""
    return ("linear", weights)


def G(gate, value):
    """ReGLU gated unit: max(0.0, sum(w_g * x)) * sum(w_v * x)."""
    return ("reglu", (_as_terms(gate), _as_terms(value)))


def MUL(left, right):
    """Bilinear product unit: sum(w_l * x) * sum(w_r * x)."""
    return ("bilinear", (_as_terms(left), _as_terms(right)))


def AND(*positives, **negatives):
    """Boolean conjunction over {0, 1} inputs; pass negated inputs as `name=-1`."""
    terms = dict.fromkeys(positives, 1.0)
    for name, coef in negatives.items():
        if name in terms:
            raise ValueError("variable cannot be both positive and negative: " + name)
        terms[name] = float(coef)
    return H(one=0.5 - len(positives), **terms)


def OR(*inputs):
    """Boolean disjunction over {0, 1} inputs."""
    return H(**dict.fromkeys(inputs, 1.0))


def NOT(name):
    """Boolean negation over a {0, 1} input."""
    return H(one=0.5, **{name: -1.0})


def _parabolic_index_slow(q, n):
    """Reference hard-max over keys (2*j, -j^2) with query (q, 1); first maximum wins."""
    q = float(q)
    best_j = 0
    best_score = 0.0
    for j in range(1, n):
        score = 2.0 * j * q - float(j * j)
        if score > best_score:
            best_score = score
            best_j = j
    return best_j


def _parabolic_index(q, n):
    """O(1) index of the parabolic hard-max, bit-identical to `_parabolic_index_slow`.

    Fast path: if q lies on the 2**-10 grid with |q| < 2**20 and n <= 2**16, every
    score 2*j*q - j*j (|2jq| < 2**37, j*j < 2**32, all on the 2**-10 grid) is computed
    exactly in float64; the exact scores q*q - (j - q)**2 are maximised by the
    integer nearest to q (ties -> smaller j, as the strict `>` loop keeps the first
    maximum), i.e. clamp(ceil(q - 1/2), 0, n - 1), and q - 1/2 is itself exact.
    Everything else (NaN, inf, huge or arbitrary-precision q) uses the loop.
    """
    if -_FAST_LOOKUP_LIMIT < q < _FAST_LOOKUP_LIMIT and n <= 65536:
        s = q * 1024.0
        if s == math.floor(s):
            j = math.ceil(q - 0.5)
            if j <= 0:
                return 0
            return j if j < n else n - 1
    return _parabolic_index_slow(q, n)


def _parabolic_lookup(query, table_values):
    """Hard-max 2D parabolic attention over keys (2*j, -j^2) with query (q, 1)."""
    return table_values[_parabolic_index(float(query), len(table_values))]


def _lookup_dynamic(v, q, slots, table):
    j = _parabolic_index(q, len(slots))
    return v[slots[j]] * table[j]


class Graph:
    """Layered affine/gated/lookup graph over constant `one`, inputs, and optional memory."""

    def __init__(self, inputs, memory=()):
        if isinstance(inputs, str):
            raise ValueError("inputs must be a sequence of names, not a bare string")
        if isinstance(memory, str):
            raise ValueError("memory must be a sequence of names, not a bare string")
        self.inputs = tuple(inputs)
        self.memory = tuple(memory)
        self.names = ["one", *self.inputs, *self.memory]
        self._index = {name: i for i, name in enumerate(self.names)}
        if len(self._index) != len(self.names):
            dupes = sorted(n for n in set(self.names) if self.names.count(n) > 1)
            raise ValueError("duplicate input/memory names (note 'one' is reserved): " + ", ".join(dupes))
        self.layers = []

    def _validate_terms(self, terms, index, unit):
        out = {}
        for var, coef in terms.items():
            if var not in index:
                raise ValueError("unknown variable %r referenced by %s" % (var, unit))
            value = float(coef)
            if not math.isfinite(value):
                raise ValueError("non-finite weight on %s.%s" % (unit, var))
            if value != 0.0:
                out[var] = value
        return out

    def _append_names(self, names):
        for name in names:
            self._index[name] = len(self.names)
            self.names.append(name)

    def add(self, **equations):
        """Append one synchronous layer of named affine or gated units to the graph."""
        if not equations:
            raise ValueError("layer must define at least one unit")
        overlap = [name for name in equations if name in self._index]
        if overlap:
            raise ValueError("duplicate unit names: " + ", ".join(overlap))
        index = self._index
        names, activations, weight_terms, gate_terms = [], [], [], []
        has_gated = False
        for unit, spec in equations.items():
            if not isinstance(spec, tuple) or len(spec) != 2:
                raise ValueError("unit spec must be (activation, weights): " + unit)
            activation, payload = spec
            if activation not in VALID_ACTIVATIONS:
                raise ValueError("unsupported activation %r on unit %s" % (activation, unit))
            if activation in GATED_ACTIVATIONS:
                has_gated = True
                if not isinstance(payload, tuple) or len(payload) != 2:
                    raise ValueError("gated unit requires (gate_terms, value_terms): " + unit)
                g_dict = self._validate_terms(payload[0], index, unit)
                v_dict = self._validate_terms(payload[1], index, unit)
                gate_terms.append(g_dict)
                weight_terms.append(v_dict)
            else:
                gate_terms.append({})
                weight_terms.append(self._validate_terms(payload, index, unit))
            names.append(unit)
            activations.append(activation)
        self.layers.append({
            "kind": "gated" if has_gated else "affine",
            "units": names,
            "activations": activations,
            "weights": weight_terms,
            "gates": gate_terms if has_gated else None,
        })
        self._append_names(names)
        return self

    def add_lookup(self, name, query, table):
        """Append a 2D parabolic hard-max lookup layer.

        `query` is an existing unit name. `table` is either a non-empty sequence
        of finite floats (static lookup table stored in safetensors) or a
        non-empty sequence of existing unit names (dynamic lookup over units).
        """
        if name in self._index:
            raise ValueError("duplicate unit names: " + name)
        if query not in self._index:
            raise ValueError("unknown query variable %r referenced by %s" % (query, name))
        table = list(table)
        if not table:
            raise ValueError("lookup table must be non-empty: " + name)
        if all(isinstance(x, str) for x in table):
            missing = [x for x in table if x not in self._index]
            if missing:
                raise ValueError("unknown table variables referenced by %s: %s" % (name, ", ".join(missing)))
            mode = "dynamic"
            values = [1.0] * len(table)
            sources = table
        else:
            values = []
            for x in table:
                if isinstance(x, bool) or not isinstance(x, (int, float)):
                    raise ValueError("static lookup table entries must be finite numbers: " + name)
                val = float(x)
                if not math.isfinite(val):
                    raise ValueError("non-finite lookup table entry in " + name)
                values.append(val)
            mode = "static"
            sources = None
        self.layers.append({
            "kind": "lookup",
            "units": [name],
            "query": query,
            "mode": mode,
            "values": values,
            "sources": sources,
        })
        self._append_names([name])
        return self


def _ordered_sum(terms):
    if not terms:
        return "0.0"
    if len(terms) > 2:
        if sys.version_info >= (3, 12):
            # CPython 3.12+ sums floats with compensated accumulation. For <= 2 terms the
            # compensated result equals plain left-to-right addition bit-for-bit.
            return "sum((" + ", ".join(terms) + ",))"
        if len(terms) > 64:
            # Avoid CPython <3.12 AST compiler recursion limit on wide perceptron rows;
            # CPython <3.12 sum((...), 0.0) is bit-identical to left-to-right addition.
            return "sum((" + ", ".join(terms) + ",), 0.0)"
    return " + ".join(["0.0", *terms])


def _row_expression(row):
    terms = []
    for column, coefficient in row:
        if type(column) is not int or column < 0 or not math.isfinite(coefficient):
            raise ValueError("invalid sparse weight")
        coefficient = float(coefficient)
        # x * 1.0 == x and x * -1.0 == -x exactly for every float (incl. NaN/inf).
        if coefficient == 1.0:
            terms.append("v[%d]" % column)
        elif coefficient == -1.0:
            terms.append("-v[%d]" % column)
        else:
            terms.append("v[%d] * %r" % (column, coefficient))
    return _ordered_sum(terms)


def _unit_expression(row, op, gate_row=None):
    if op not in VALID_ACTIVATIONS:
        raise ValueError("unsupported activation: " + str(op))
    if op in GATED_ACTIVATIONS:
        if not row or not gate_row:
            return "0.0"
        g_expr = _row_expression(gate_row)
        v_expr = _row_expression(row)
        if op == "reglu":
            # (g if g > 0.0 else 0.0) == max(0.0, g) for every float, NaN included.
            return "((_g if (_g := %s) > 0.0 else 0.0) * (%s))" % (g_expr, v_expr)
        return "((%s) * (%s))" % (g_expr, v_expr)
    if not row:
        return "0.0"
    expr = _row_expression(row)
    if op == "step":
        return "(1.0 if (%s) > 0.0 else 0.0)" % expr
    if op == "relu":
        return "(_r if (_r := %s) > 0.0 else 0.0)" % expr
    return expr


def _row_columns(row):
    return {column for column, _ in row}


def graph_kernel(layers, *, slot_count=None):
    """Compile sparse layers into a fast ordered Python evaluator.

    Each element of `layers` is either a legacy `(rows, ops)` tuple or a dict
    describing an affine, gated, or lookup layer with optional `slots`.
    """
    compacted = slot_count is not None
    lines = ["def forward(inputs):"]
    if compacted:
        lines.append("    v = [1.0, *inputs]")
        lines.append("    v.extend(_pad[len(v):])")
    else:
        lines.append("    v = [1.0, *inputs]")

    scope_tables = {}
    for idx, layer in enumerate(layers):
        if isinstance(layer, tuple):
            rows, ops = layer
            layer = {"kind": "affine", "rows": rows, "ops": ops, "slots": None}
        kind = layer["kind"]
        slots = layer.get("slots")
        if kind == "lookup":
            q_slot = layer["query_slot"]
            t_name = "_tbl_%d" % idx
            scope_tables[t_name] = tuple(layer["values"])
            if layer["mode"] == "static":
                expr = "%s[_pidx(v[%d], %d)]" % (t_name, q_slot, len(layer["values"]))
            else:
                s_name = "_src_%d" % idx
                scope_tables[s_name] = tuple(layer["source_slots"])
                expr = "_dlookup(v, v[%d], %s, %s)" % (q_slot, s_name, t_name)
            if compacted:
                lines.append("    v[%d] = %s" % (slots[0], expr))
            else:
                lines.append("    v.append(%s)" % expr)
            continue

        rows = layer["rows"]
        ops = layer["ops"]
        gate_rows = layer.get("gate_rows")
        if len(rows) != len(ops):
            raise ValueError("differing row and activation counts")
        exprs = [
            _unit_expression(row, op, gate_rows[i] if gate_rows is not None else None)
            for i, (row, op) in enumerate(zip(rows, ops))
        ]
        if compacted:
            reads = set()
            for i, row in enumerate(rows):
                reads |= _row_columns(row)
                if gate_rows is not None:
                    reads |= _row_columns(gate_rows[i])
            if reads.isdisjoint(slots) and len(set(slots)) == len(slots):
                # No unit of this layer reads a slot the layer overwrites: sequential
                # stores are equivalent to the synchronous tuple update.
                for slot, expr in zip(slots, exprs):
                    lines.append("    v[%d] = %s" % (slot, expr))
            else:
                lines.append("    _out = (")
                for expr in exprs:
                    lines.append("        %s," % expr)
                lines.append("    )")
                for k, slot in enumerate(slots):
                    lines.append("    v[%d] = _out[%d]" % (slot, k))
        else:
            lines.append("    v.extend((")
            for expr in exprs:
                lines.append("        %s," % expr)
            lines.append("    ))")

    lines.append("    return v")
    scope = {
        "__builtins__": {"float": float, "max": max, "sum": sum, "enumerate": enumerate, "len": len},
        "_lookup": _parabolic_lookup,
        "_pidx": _parabolic_index,
        "_dlookup": _lookup_dynamic,
        "_pad": [0.0] * int(slot_count) if compacted else None,
        **scope_tables,
    }
    exec(compile("\n".join(lines), "<nogd-circuit-graph>", "exec"), scope)
    return scope["forward"]


def _normalize_feedback(feedback, known_names):
    """Normalize feedback entries to list[list[list[str]]] (sum of products)."""
    known = set(known_names)
    normalized = []
    for entry in feedback:
        if isinstance(entry, str):
            terms = [[entry]]
        elif isinstance(entry, (list, tuple)) and entry:
            if isinstance(entry[0], str):
                terms = [list(entry)]
            else:
                terms = [list(group) for group in entry]
        else:
            raise ValueError("invalid feedback entry: " + repr(entry))
        for group in terms:
            if not group or any(not isinstance(n, str) or n not in known for n in group):
                raise ValueError("unknown or empty feedback reference: " + repr(group))
        normalized.append(terms)
    return normalized


def _allocate_slots(graph, outputs, norm_feedback, halt):
    """Greedy liveness-based register allocator for residual-stream slot reuse.

    O((units + layers) log slots): expiry buckets + a min-heap of free slots give
    exactly the same assignment as reclaiming every expired slot and taking the
    lowest free slot first.
    """
    base_width = 1 + len(graph.inputs) + len(graph.memory)
    slot_of = {name: i for i, name in enumerate(graph.names[:base_width])}
    num_layers = len(graph.layers)
    last_use = {name: -1 for name in graph.names}
    for name in graph.names[:base_width]:
        last_use[name] = num_layers + 1
    for i, layer in enumerate(graph.layers):
        if layer["kind"] == "lookup":
            last_use[layer["query"]] = max(last_use[layer["query"]], i)
            if layer["sources"]:
                for s in layer["sources"]:
                    last_use[s] = max(last_use[s], i)
        else:
            for d in layer["weights"]:
                for var in d:
                    last_use[var] = max(last_use[var], i)
            if layer["gates"]:
                for d in layer["gates"]:
                    for var in d:
                        last_use[var] = max(last_use[var], i)
    for name in outputs:
        last_use[name] = num_layers
    if halt is not None:
        last_use[halt] = num_layers
    for entry in norm_feedback:
        for group in entry:
            for name in group:
                last_use[name] = num_layers

    free_slots = []
    next_slot = base_width
    expiry = defaultdict(list)  # layer index -> slots reclaimable at that layer
    layer_slots = []

    for i, layer in enumerate(graph.layers):
        # Units whose last read is at or before layer i can be reclaimed because
        # layer i evaluates all RHS expressions synchronously before writing outputs.
        for slot in expiry.pop(i, ()):
            heapq.heappush(free_slots, slot)
        assigned = []
        for uname in layer["units"]:
            if free_slots:
                slot = heapq.heappop(free_slots)
            else:
                slot = next_slot
                next_slot += 1
            slot_of[uname] = slot
            expiry[max(last_use[uname], i + 1)].append(slot)
            assigned.append(slot)
        layer_slots.append(assigned)

    return slot_of, layer_slots, next_slot


def _f32_bytes(flat):
    try:
        arr = array("f", flat)
    except OverflowError as error:
        raise ValueError("circuit weight overflows float32") from error
    if sys.byteorder != "little":
        arr.byteswap()
    return arr.tobytes()


def _f32(value):
    try:
        out = struct.unpack("<f", struct.pack("<f", value))[0]
    except OverflowError as error:
        raise ValueError("circuit weight overflows float32") from error
    if not math.isfinite(out):
        raise ValueError("circuit weight overflows float32")
    return out


def _csr(rows, slot_of):
    """Rows of {var: coef} -> (values, columns, rowptr) with ascending columns per row."""
    values, columns, rowptr = [], [], [0.0]
    for d in rows:
        for col, val in sorted((slot_of[var], float(val)) for var, val in d.items()):
            if _f32(val) != 0.0:
                values.append(val)
                columns.append(float(col))
        rowptr.append(float(len(values)))
    if len(values) >= _F32_EXACT_INT:
        raise ValueError("CSR layer exceeds F32-exact index range")
    if not values:  # keep tensors non-empty
        values, columns = [0.0], [0.0]
    return values, columns, rowptr


def compile_checkpoint(
    graph,
    outputs,
    dest,
    *,
    feedback=(),
    halt=None,
    compact=False,
    sparse=False,
    hypothesis="Compiled symbolic plan into reversible NoGD checkpoint.",
    extra_config=None,
    verify_rollback=True,
):
    """Compile a `Graph` from an all-zero checkpoint through a reversible patch.

    Writes three subdirectories under `dest`:
      - `zero/`: all-zero safetensors baseline + `config.json`
      - `patch/`: reversible NoGD patch bundle
      - `net/`: exported compiled checkpoint

    `sparse=True` stores every affine/gated weight matrix in CSR form as three
    F32 tensors (`.weight` values, `.col` column indices, `.rowptr` row offsets);
    all of them start as zeros in `zero/` and are written by the reversible patch.
    """
    if not graph.layers:
        raise ValueError("cannot compile an empty graph")
    if isinstance(outputs, str):
        raise ValueError("outputs must be a sequence of unit names, not a bare string")
    outputs = list(outputs)
    known = getattr(graph, "_index", None) or set(graph.names)
    missing_outputs = [name for name in outputs if name not in known]
    if missing_outputs:
        raise ValueError("unknown output units: " + ", ".join(missing_outputs))
    if halt is not None and halt not in known:
        raise ValueError("unknown halt unit: " + str(halt))
    norm_feedback = _normalize_feedback(feedback, graph.names)
    if len(norm_feedback) != len(graph.memory):
        raise ValueError(
            "feedback length (%d) must match memory length (%d)"
            % (len(norm_feedback), len(graph.memory))
        )

    dest = new_directory(dest, Path(dest).parent / ".__never__")
    dest.mkdir(parents=True, exist_ok=False)
    base = dest / "zero"
    base.mkdir()

    uncompacted_width = len(graph.names)
    if compact:
        slot_of, layer_slots, slot_count = _allocate_slots(graph, outputs, norm_feedback, halt)
    else:
        slot_of = {name: i for i, name in enumerate(graph.names)}
        layer_slots = None
        slot_count = uncompacted_width
    if sparse and slot_count >= _F32_EXACT_INT:
        raise ValueError("sparse storage needs slot indices below 2**24")

    config = {
        "schema": CIRCUIT_SCHEMA,
        "model_type": "nogd_circuit",
        "inputs": list(graph.inputs),
        "memory": list(graph.memory),
        "outputs": outputs,
        "feedback": norm_feedback,
        "layers": [],
    }
    if halt is not None:
        config["halt"] = halt
    if compact:
        config["compacted"] = True
        config["slot_count"] = slot_count
        config["output_slots"] = [slot_of[name] for name in outputs]
        config["feedback_slots"] = [
            [[slot_of[name] for name in group] for group in entry]
            for entry in norm_feedback
        ]
        if halt is not None:
            config["halt_slot"] = slot_of[halt]
    if sparse:
        config["sparse"] = True
    if extra_config:
        config.update(extra_config)

    header = {}
    operations = []
    total_bytes = 0
    total_params = 0
    nonzero_params = 0
    weight_params = 0
    f32_rounded = 0
    unique_nonzero = set()

    def _emit_tensor(work, tensor_name, shape, flat, *, is_index=False):
        nonlocal total_bytes, total_params, nonzero_params, weight_params, f32_rounded
        total_params += len(flat)
        data = _f32_bytes(flat)
        if not is_index:
            weight_params += len(flat)
            stored = array("f")
            stored.frombytes(data)
            if sys.byteorder != "little":
                stored.byteswap()
            for orig, v in zip(flat, stored):
                if v != 0.0:
                    nonzero_params += 1
                    unique_nonzero.add(v)
                if v != orig:
                    f32_rounded += 1
        header[tensor_name] = {
            "dtype": "F32",
            "shape": list(shape),
            "data_offsets": [total_bytes, total_bytes + len(data)],
        }
        total_bytes += len(data)
        blob = work / (tensor_name + ".f32")
        blob.write_bytes(data)
        operations.append({
            "kind": "replace",
            "tensor": tensor_name,
            "file": str(blob),
            "sha256": sha(blob),
        })

    running_width = 1 + len(graph.inputs) + len(graph.memory)
    with TemporaryDirectory(prefix=".nogd-compile-", dir=dest) as work_str:
        work = Path(work_str)
        for i, layer in enumerate(graph.layers):
            if layer["kind"] == "lookup":
                tensor_name = "layer%d.table" % i
                flat = [float(v) for v in layer["values"]]
                _emit_tensor(work, tensor_name, [len(flat)], flat)
                entry = {
                    "kind": "lookup",
                    "tensor": tensor_name,
                    "units": layer["units"],
                    "query": layer["query"],
                    "mode": layer["mode"],
                }
                if layer["sources"] is not None:
                    entry["sources"] = list(layer["sources"])
                if compact:
                    entry["slots"] = layer_slots[i]
                    entry["query_slot"] = slot_of[layer["query"]]
                    if layer["sources"] is not None:
                        entry["source_slots"] = [slot_of[s] for s in layer["sources"]]
                config["layers"].append(entry)
                running_width += 1
                continue

            nc = slot_count if compact else running_width
            nr = len(layer["units"])
            tensor_name = "layer%d.weight" % i
            entry = {
                "tensor": tensor_name,
                "units": layer["units"],
                "activation": layer["activations"],
            }
            if sparse:
                entry["format"] = "csr"
                entry["shape"] = [nr, nc]
                vals, cols, rowptr = _csr(layer["weights"], slot_of)
                _emit_tensor(work, tensor_name, [len(vals)], vals)
                _emit_tensor(work, "layer%d.col" % i, [len(cols)], cols, is_index=True)
                _emit_tensor(work, "layer%d.rowptr" % i, [nr + 1], rowptr, is_index=True)
                entry["col_tensor"] = "layer%d.col" % i
                entry["rowptr_tensor"] = "layer%d.rowptr" % i
                if layer["kind"] == "gated":
                    gvals, gcols, growptr = _csr(layer["gates"], slot_of)
                    _emit_tensor(work, "layer%d.gate" % i, [len(gvals)], gvals)
                    _emit_tensor(work, "layer%d.gate_col" % i, [len(gcols)], gcols, is_index=True)
                    _emit_tensor(work, "layer%d.gate_rowptr" % i, [nr + 1], growptr, is_index=True)
                    entry["gate_tensor"] = "layer%d.gate" % i
                    entry["gate_col_tensor"] = "layer%d.gate_col" % i
                    entry["gate_rowptr_tensor"] = "layer%d.gate_rowptr" % i
            else:
                w_flat = [0.0] * (nr * nc)
                for r_idx, d in enumerate(layer["weights"]):
                    for var, val in d.items():
                        w_flat[r_idx * nc + slot_of[var]] = float(val)
                _emit_tensor(work, tensor_name, [nr, nc], w_flat)
                if layer["kind"] == "gated":
                    g_flat = [0.0] * (nr * nc)
                    for r_idx, d in enumerate(layer["gates"]):
                        for var, val in d.items():
                            g_flat[r_idx * nc + slot_of[var]] = float(val)
                    gate_name = "layer%d.gate" % i
                    _emit_tensor(work, gate_name, [nr, nc], g_flat)
                    entry["gate_tensor"] = gate_name
            if compact:
                entry["slots"] = layer_slots[i]
            config["layers"].append(entry)
            running_width += nr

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
    sparsity = 1.0 - (nonzero_params / weight_params) if weight_params else 0.0
    result = {
        "schema": CIRCUIT_SCHEMA,
        "zero": str(base),
        "patch": str(dest / "patch"),
        "net": str(dest / "net"),
        "zero_sha256": zero_fp["sha256"],
        "net_sha256": net_fp["sha256"],
        "rollback_verified": rollback_verified,
        "layers": len(graph.layers),
        "parameters": total_params,
        "nonzero_parameters": nonzero_params,
        "unique_nonzero_weights": len(unique_nonzero),
        "f32_rounded_weights": f32_rounded,
        "sparsity": round(sparsity, 6),
        "compacted": bool(compact),
        "sparse": bool(sparse),
        "slot_count": slot_count,
        "uncompacted_width": uncompacted_width,
        "checkpoint_bytes": total_bytes,
    }
    if sparse:
        result["index_parameters"] = total_params - weight_params
    if halt is not None:
        result["halt"] = halt
    return result


def _f32_tensor(checkpoint, inv, name, shape=None):
    meta = inv[name]
    if meta["dtype"] != "F32":
        raise ValueError("expected F32 tensor: " + name)
    if shape is not None and meta["shape"] != shape:
        raise ValueError("tensor shape mismatch on " + name)
    return unpack(tensor_bytes(checkpoint, name, inv), "F32")


def _load_csr(checkpoint, inv, layer, prefix, nr, nc):
    vals = _f32_tensor(checkpoint, inv, layer[prefix + "tensor"])
    cols = _f32_tensor(checkpoint, inv, layer[prefix + "col_tensor"])
    rowptr = _f32_tensor(checkpoint, inv, layer[prefix + "rowptr_tensor"], [nr + 1])
    if len(cols) != len(vals):
        raise ValueError("CSR value/column length mismatch on " + layer[prefix + "tensor"])
    rows = []
    prev = 0
    for i in range(nr):
        a, b = rowptr[i], rowptr[i + 1]
        if not (math.isfinite(a) and math.isfinite(b)) or a != int(a) or b != int(b) or not (prev == a <= b <= len(vals)):
            raise ValueError("invalid CSR row pointers on " + layer[prefix + "tensor"])
        a, b = int(a), int(b)
        row = []
        last_col = -1
        for k in range(a, b):
            c = cols[k]
            if not math.isfinite(c) or c != int(c) or not (last_col < c < nc):
                raise ValueError("invalid CSR column on " + layer[prefix + "tensor"])
            last_col = int(c)
            if vals[k]:
                row.append((last_col, vals[k]))
        rows.append(row)
        prev = b
    return rows


class CompiledNetwork:
    """Execute a compiled circuit directly from its exported safetensors weights."""

    def __init__(self, checkpoint):
        self.checkpoint = Path(checkpoint)
        cfg = json.loads((self.checkpoint / "config.json").read_text())
        if cfg.get("schema") != CIRCUIT_SCHEMA:
            raise ValueError("expected checkpoint schema %s" % CIRCUIT_SCHEMA)
        self.config = cfg
        self.inputs = tuple(cfg["inputs"])
        self.memory = tuple(cfg["memory"])
        self.outputs = tuple(cfg["outputs"])
        self.halt_unit = cfg.get("halt")
        self.compacted = bool(cfg.get("compacted", False))
        self.slot_count = cfg.get("slot_count") if self.compacted else None
        self.names = ["one", *self.inputs, *self.memory]
        idx_map = {n: k for k, n in enumerate(self.names)}

        inv = inventory(self.checkpoint)
        layers = []
        for layer in cfg["layers"]:
            kind = layer.get("kind", "affine")
            if kind == "lookup":
                tensor = layer["tensor"]
                meta = inv[tensor]
                if meta["dtype"] != "F32" or len(meta["shape"]) != 1:
                    raise ValueError("expected 1D F32 lookup table tensor: " + tensor)
                values = unpack(tensor_bytes(self.checkpoint, tensor, inv), "F32")
                if self.compacted:
                    q_slot = layer["query_slot"]
                    src_slots = layer.get("source_slots")
                    slots = layer["slots"]
                else:
                    q_slot = idx_map[layer["query"]]
                    src_slots = [idx_map[s] for s in layer["sources"]] if layer.get("sources") else None
                    slots = None
                if src_slots is not None and len(src_slots) != len(values):
                    raise ValueError("dynamic lookup source/table length mismatch: " + tensor)
                layers.append({
                    "kind": "lookup",
                    "mode": layer["mode"],
                    "values": values,
                    "query_slot": q_slot,
                    "source_slots": src_slots,
                    "slots": slots,
                })
                for n in layer["units"]:
                    idx_map[n] = len(self.names)
                    self.names.append(n)
                continue

            tensor = layer["tensor"]
            expected_nc = self.slot_count if self.compacted else len(self.names)
            nr = len(layer["units"])
            if layer.get("format") == "csr":
                if layer.get("shape") != [nr, expected_nc]:
                    raise ValueError("tensor shape mismatch on " + tensor)
                rows = _load_csr(self.checkpoint, inv, layer, "", nr, expected_nc)
                gate_rows = None
                if "gate_tensor" in layer:
                    gate_rows = _load_csr(self.checkpoint, inv, layer, "gate_", nr, expected_nc)
            else:
                meta = inv[tensor]
                if meta["dtype"] != "F32":
                    raise ValueError("expected F32 tensor: " + tensor)
                nr, nc = meta["shape"]
                if nr != len(layer["units"]) or nc != expected_nc:
                    raise ValueError("tensor shape mismatch on " + tensor)
                weights = unpack(tensor_bytes(self.checkpoint, tensor, inv), "F32")
                rows = [
                    [(j, v) for j, v in enumerate(weights[i * nc : (i + 1) * nc]) if v]
                    for i in range(nr)
                ]
                gate_rows = None
                if "gate_tensor" in layer:
                    gtensor = layer["gate_tensor"]
                    gmeta = inv[gtensor]
                    if gmeta["dtype"] != "F32" or gmeta["shape"] != [nr, nc]:
                        raise ValueError("gate tensor shape/dtype mismatch on " + gtensor)
                    gweights = unpack(tensor_bytes(self.checkpoint, gtensor, inv), "F32")
                    gate_rows = [
                        [(j, v) for j, v in enumerate(gweights[i * nc : (i + 1) * nc]) if v]
                        for i in range(nr)
                    ]
            layers.append({
                "kind": "gated" if gate_rows is not None else "affine",
                "rows": rows,
                "gate_rows": gate_rows,
                "ops": layer["activation"],
                "slots": layer.get("slots") if self.compacted else None,
            })
            for n in layer["units"]:
                idx_map[n] = len(self.names)
                self.names.append(n)

        self._forward = graph_kernel(layers, slot_count=self.slot_count)
        if self.compacted:
            self._output_indices = list(cfg["output_slots"])
            self._feedback = list(cfg["feedback_slots"])
            self._halt_index = cfg.get("halt_slot")
        else:
            index = idx_map
            self._output_indices = [index[name] for name in self.outputs]
            self._feedback = [
                [[index[name] for name in group] for group in entry]
                for entry in cfg["feedback"]
            ]
            self._halt_index = index[self.halt_unit] if self.halt_unit is not None else None
        self.state = [0.0] * len(self.memory)

    def reset(self, state=None):
        """Reset recurrent memory to zeros (or an explicit state vector)."""
        if state is None:
            self.state = [0.0] * len(self.memory)
        else:
            if len(state) != len(self.memory):
                raise ValueError("state length mismatch")
            self.state = [float(v) for v in state]
        return tuple(self.state)

    def evaluate(self, observation, state=None):
        """Stateless single-tick evaluation returning `(outputs, next_state)`."""
        if len(observation) != len(self.inputs):
            raise ValueError(
                "expected %d inputs, got %d" % (len(self.inputs), len(observation))
            )
        cur_state = self.state if state is None else list(state)
        if len(cur_state) != len(self.memory):
            raise ValueError(
                "expected %d memory values, got %d" % (len(self.memory), len(cur_state))
            )
        values = self._forward((*observation, *cur_state))
        next_state = [
            sum(math.prod(values[i] for i in group) for group in row)
            for row in self._feedback
        ]
        out = tuple(values[i] for i in self._output_indices)
        return out, tuple(next_state)

    def step(self, observation, *, return_values=False):
        """Advance recurrent state by one tick and return the output tuple."""
        if len(observation) != len(self.inputs):
            raise ValueError(
                "expected %d inputs, got %d" % (len(self.inputs), len(observation))
            )
        values = self._forward((*observation, *self.state))
        self.state = [
            sum(math.prod(values[i] for i in group) for group in row)
            for row in self._feedback
        ]
        out = tuple(values[i] for i in self._output_indices)
        if return_values:
            return out, values
        return out

    def run_until_halt(
        self,
        observation,
        *,
        max_steps=256,
        state=None,
        fixed_point_tol=0.0,
        reset=True,
    ):
        """Execute a looped circuit until its `halt` unit fires or state reaches a fixed point."""
        if max_steps < 1:
            raise ValueError("max_steps must be >= 1")
        if reset:
            self.reset(state)
        elif state is not None:
            self.reset(state)
        out = ()
        for step_idx in range(1, max_steps + 1):
            obs = observation(step_idx - 1) if callable(observation) else observation
            prev_state = tuple(self.state)
            out, values = self.step(obs, return_values=True)
            if self._halt_index is not None:
                if values[self._halt_index] > 0.5:
                    return {
                        "outputs": out,
                        "state": tuple(self.state),
                        "steps": step_idx,
                        "halted": True,
                        "reason": "halt_unit",
                    }
            else:
                if all(abs(a - b) <= fixed_point_tol for a, b in zip(self.state, prev_state)):
                    return {
                        "outputs": out,
                        "state": tuple(self.state),
                        "steps": step_idx,
                        "halted": True,
                        "reason": "fixed_point",
                    }
        return {
            "outputs": out,
            "state": tuple(self.state),
            "steps": max_steps,
            "halted": False,
            "reason": "max_steps",
        }
