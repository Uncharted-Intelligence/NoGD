"""Compiler for the NoGD Mario controller: trace `mario.policy.step` into `nogd.circuit` weights and audit it.

    python3 experiments/mario/verify.py --compile --audit --stage 1-1
    python3 experiments/mario/verify.py --compile --audit
    python3 experiments/mario/verify.py --zero-ablation --delayed --procgen

Pipeline
  1. Symbolic trace: `policy.step` is executed once on traced values. Only the circuit
     primitives (`_H _R _G _NOT _AND _OR _MUX _LOOKUP`) are swapped for tracing versions
     that perform the IDENTICAL float op sequence; every other helper (`_ABS _MIN _EQ_INT
     _grid_val _argmax_n ...`) runs unmodified. Any data-dependent Python control flow,
     builtin (`abs/min/max/bool/float`) or var x var product outside `_G` raises PurityError.
  2. Exactness-aware lowering: values provably on a dyadic grid (interval + grid analysis of
     the obs domain) are fused into single affine units in any order; values that may carry
     arbitrary float64 bits (lift / hazard velocity EMAs) are mirrored op-for-op, one rounding
     per unit, so results are bit-identical on Python 3.9 (left-to-right) and 3.12+ (Neumaier).
     Every weight, bias and table entry is checked to be exactly representable in F32.
  3. `nogd.circuit.compile_checkpoint(compact=True, sparse=True)` from all-zero tensors via a
     reversible patch into `<dest>/{zero,patch,net}`.
  4. Audits on the exported checkpoint: zero ablation, rollback, real FCEUmm lockstep (tol=0),
     targeted boundaries, `pad_noise` locality (index 16), efficiency, throughput.
"""
from __future__ import annotations

import argparse
import importlib
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import heapq
import json
import math
from pathlib import Path
import random
import shutil
import struct
import sys
import time

_EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
_REPO_ROOT = next(
    (p for p in _EXPERIMENT_ROOT.parents if (p / "pyproject.toml").is_file() or (p / "nogd").is_dir()),
    _EXPERIMENT_ROOT.parent,
)
for _p in (str(_EXPERIMENT_ROOT), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from nogd.audit import (
    check_boundaries,
    check_efficiency,
    check_locality,
    check_lockstep,
    check_rollback,
    check_zero_ablation,
)
from nogd.circuit import CompiledNetwork, Graph, compile_checkpoint

if __package__:
    from . import policy
    from .obs import FEAT_INDEX, FEATURES
else:
    import mario.policy as policy
    from mario.obs import FEAT_INDEX, FEATURES

DEFAULT_POLICY = policy.__name__
DEFAULT_OBS = "mario.obs"


def use_policy(name):
    """Rebind the module-level `policy` (any module exposing step/MEM_NAMES/MEM_INIT/BUTTONS/BITS)."""
    global policy
    policy = importlib.import_module(name)
    return policy


def use_obs(name):
    """Rebind the module-level observation schema (`FEATURES`, `FEAT_INDEX`)."""
    global FEATURES, FEAT_INDEX
    obs_mod = importlib.import_module(name)
    FEATURES = obs_mod.FEATURES
    FEAT_INDEX = obs_mod.FEAT_INDEX
    return obs_mod

DEFAULT_DEST = Path(__file__).resolve().parents[1] / "local" / "nogd-smb1-v2"
DEFAULT_STAGES = ("1-1", "1-4", "2-2", "4-4", "7-4", "8-4")
EXACT_LIMIT = 2.0 ** 52


class PurityError(RuntimeError):
    pass


# --------------------------------------------------------------------------- float helpers
def f32_exact(c):
    if not math.isfinite(c):
        return False
    try:
        return struct.unpack("<f", struct.pack("<f", c))[0] == c
    except OverflowError:
        return False


def is_pow2(c):
    c = abs(c)
    return c != 0.0 and math.isfinite(c) and math.frexp(c)[0] == 0.5


def dyexp(c):
    """Smallest q >= 0 with c * 2**q integral (every finite float is dyadic)."""
    if c == 0.0:
        return 0
    m, e = math.frexp(abs(c))
    mi, ex = int(m * (1 << 53)), e - 53
    while mi % 2 == 0:
        mi //= 2
        ex += 1
    return max(0, -ex)


def _site():
    f = sys._getframe(2)
    while f is not None:
        if f.f_code.co_filename == policy.__file__:
            return f.f_lineno
        f = f.f_back
    return -1


def _isnum(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


# --------------------------------------------------------------------------- obs domain
BIN = (0.0, 1.0, 0)
_INPUT_SPEC = {
    "ground": BIN, "air": BIN, "climbing": BIN, "swimming": BIN, "small": BIN, "blank": BIN,
    "active_play": BIN, "facing_right": BIN, "loop_pulse": BIN, "area_pulse": BIN,
    "ceil_roof": BIN, "on_epipe": BIN, "has_multi_tier": BIN, "on_lift": BIN,
    "vx": (-8.0, 8.0, 4), "vy": (-128.0, 128.0, 8), "feet_y": (-64.0, 256.0, 0),
    "x_mod16": (0.0, 15.0, 0), "dx_step": (-16.0, 16.0, 0), "room_sig": (0.0, 4093.0, 0),
    "pad_noise": (-math.inf, math.inf, None), "fall_g": (0.125, 0.75, 8),
    "vis_right_dx": (0.0, 256.0, 0), "goal_dx": (0.0, 160.0, 0), "goal_dy": (-128.0, 128.0, 0),
    "side_pipe_dx": (0.0, 160.0, 0), "side_pipe_dy": (-128.0, 128.0, 0),
    "epipe_dx": (-24.0, 160.0, 0), "epipe_dy": (-128.0, 128.0, 0),
    "spring_dx": (-24.0, 160.0, 0), "spring_dy": (-128.0, 128.0, 0), "spring_comp": (0.0, 1.0, 1),
}
_LIFT_SPEC = {"x0": (-48.0, 160.0, 0), "x1": (-48.0, 160.0, 0), "y": (-128.0, 160.0, 0),
              "vx": (-6.0, 6.0, None), "vy": (-6.0, 6.0, None)}       # EMA -> arbitrary bits
_HAZ_SPEC = {"x": (-48.0, 160.0, 1), "y": (-128.0, 160.0, 1), "vx": (-8.0, 8.0, None),
             "vy": (-8.0, 8.0, None), "ay": (-0.125, 0.1875, 17), "lethal": BIN,
             "hw": (0.0, 8.0, 2), "hh": (0.0, 12.0, 2)}               # vx/vy: d/3, EMA
_MEM_SPEC = {
    # V25/V26 & v2 ranges: runup_cnt <= 44, retreat_cnt <= 112, maze_seg <= 3, plus v2 6-slot pipe-room DFS
    "stall_cnt": (0.0, 120.0, 0), "stall_dx": (0.0, 64.0, 0), "runup_cnt": (0.0, 44.0, 0),
    "retreat_cnt": (0.0, 112.0, 0), "maze_loops": (0.0, 4096.0, 0), "maze_seg": (0.0, 3.0, 0),
    "pipe_passed": (0.0, 4096.0, 0), "lap_pipes": (0.0, 15.0, 0),
    "n_rooms": (0.0, 4096.0, 0), "cur_slot": (0.0, 5.0, 0),
    "hb_col": (0.0, 2.0, 0), "hb_timer": (0.0, 48.0, 0), "epipe_back": (0.0, 44.0, 0),
    **{f"rsig{k}": (0.0, 4093.0, 0) for k in range(6)},
    **{f"rcho{k}": (0.0, 4096.0, 0) for k in range(6)},
    **{f"rtot{k}": (0.0, 15.0, 0) for k in range(6)},
    **{f"ratt{k}": (0.0, 15.0, 0) for k in range(6)},
}


def input_meta():
    out = []
    for nm in FEATURES:
        if nm in _INPUT_SPEC:
            out.append((nm, _INPUT_SPEC[nm]))
        elif nm.startswith("g_"):
            out.append((nm, BIN))
        elif nm.startswith("lift"):
            out.append((nm, _LIFT_SPEC[nm.split("_", 1)[1]]))
        elif nm.startswith("haz"):
            out.append((nm, _HAZ_SPEC[nm.split("_", 1)[1]]))
        else:
            raise KeyError("no domain spec for obs feature " + nm)
    return out


def mem_meta():
    return [(nm, _MEM_SPEC.get(nm, BIN)) for nm in policy.MEM_NAMES]


def check_mem_domain(mem_trajectories):
    """Every recorded memory register value must lie in its declared interval AND grid."""
    bad = Counter()
    for traj in mem_trajectories:
        for st in traj:
            for (nm, (lo, hi, q)), x in zip(mem_meta(), st):
                if not (lo <= x <= hi) or (x * 2.0 ** q) != math.floor(x * 2.0 ** q):
                    bad[nm] += 1
    return {"ok": not bad, "violations": dict(bad)}


def check_obs_domain(trajectories):
    """Every recorded obs value must lie in its declared interval AND on its declared grid."""
    meta = input_meta()
    bad = Counter()
    for traj in trajectories:
        for obs in traj:
            for (nm, (lo, hi, q)), x in zip(meta, obs):
                if q is None:
                    continue
                if not (lo <= x <= hi) or (x * 2.0 ** q) != math.floor(x * 2.0 ** q):
                    bad[nm] += 1
    return {"ok": not bad, "violations": dict(bad)}


# --------------------------------------------------------------------------- tracer
class Tracer:
    """Unit DAG under construction. Unit 0 is `one`, then inputs, then memory."""

    def __init__(self, pin_mux=False):
        self.pin_mux = pin_mux  # analysis mode: give every binary MUX its own unit (pins its interval)
        self.kind, self.name, self.terms, self.const = [], [], [], []
        self.gterms, self.gconst, self.lk = [], [], []
        self.lo, self.hi, self.q, self.depth, self.site = [], [], [], [], []
        self.cache, self.const_units = {}, {}
        self.nonf32, self.hazards = [], defaultdict(list)
        self._new("one", "one", 1.0, 1.0, 0)
        self.inputs = [self._new("input", nm, *m) for nm, m in input_meta()]
        self.mems = [self._new("mem", nm, *m) for nm, m in mem_meta()]

    def _new(self, kind, name, lo, hi, q, terms=None, const=0.0, gterms=None, gconst=0.0, lk=None):
        uid = len(self.kind)
        refs = list(terms or ()) + list(gterms or ())
        if lk is not None:
            refs.append(lk[0])
            refs.extend(lk[2] or ())
        self.kind.append(kind)
        self.name.append(name if name else "u%d" % uid)
        self.terms.append(dict(terms or {}))
        self.const.append(const)
        self.gterms.append(dict(gterms or {}))
        self.gconst.append(gconst)
        self.lk.append(lk)
        self.lo.append(lo)
        self.hi.append(hi)
        self.q.append(q)
        self.depth.append(1 + max((self.depth[r] for r in refs), default=-1) if refs else 0)
        self.site.append(_site() if kind not in ("one", "input", "mem") else -1)
        return uid

    def unit_exact(self, u):
        q = self.q[u]
        b = max(abs(self.lo[u]), abs(self.hi[u]))
        return q is not None and math.isfinite(b) and b * 2.0 ** q < EXACT_LIMIT

    def unit_binary(self, u):
        return self.kind[u] == "step" or (self.q[u] == 0 and self.lo[u] >= 0.0 and self.hi[u] <= 1.0)

    def make(self, kind, terms, const, meta, gterms=None, gconst=0.0, lk=None):
        for c in [*terms.values(), const, *(gterms or {}).values(), gconst]:
            if not f32_exact(c):
                self.nonf32.append((kind, c, _site()))
        key = (kind, tuple(sorted(terms.items())), const,
               tuple(sorted((gterms or {}).items())), gconst, lk)
        u = self.cache.get(key)
        if u is None:
            u = self._new(kind, None, *meta, terms=terms, const=const, gterms=gterms, gconst=gconst, lk=lk)
            self.cache[key] = u
        return u

    def const_unit(self, c):
        if c not in self.const_units:
            self.const_units[c] = self.make("linear", {}, c, (c, c, dyexp(c)))
        return self.const_units[c]

    def expr_meta(self, t, c):
        lo = hi = c
        absb, q, exact = abs(c), dyexp(c), True
        for u, k in t.items():
            a, b = sorted((k * self.lo[u], k * self.hi[u]))
            lo, hi = lo + a, hi + b
            absb += abs(k) * max(abs(self.lo[u]), abs(self.hi[u]))
            if not self.unit_exact(u):
                exact = False
            elif exact:
                q = max(q, self.q[u] + dyexp(k))
        exact = exact and math.isfinite(absb) and absb * 2.0 ** q < EXACT_LIMIT
        return lo, hi, (q if exact else None), exact

    def atom(self, u):
        return V(self, {u: 1.0}, 0.0, "none")


class V:
    """Traced value: affine form sum(k*unit) + c whose one-unit circuit evaluation is exact."""
    __slots__ = ("T", "t", "c", "rk", "_m")

    def __init__(self, T, t, c, rk):
        self.T, self.t, self.c, self.rk, self._m = T, t, c, rk, None

    def meta(self):
        if self._m is None:
            self._m = self.T.expr_meta(self.t, self.c)
        return self._m

    @property
    def exact(self):
        return self.meta()[3]

    def binary(self):
        if len(self.t) == 1 and self.c == 0.0:
            (u, k), = self.t.items()
            if k == 1.0:
                return self.T.unit_binary(u)
        lo, hi, q, ex = self.meta()
        return ex and q == 0 and lo >= 0.0 and hi <= 1.0

    def _impure(self, *_):
        raise PurityError("data-dependent Python control flow / builtin at policy.py:%d" % _site())

    __bool__ = __lt__ = __le__ = __gt__ = __ge__ = __float__ = __int__ = __index__ = _impure
    __abs__ = __round__ = __floor__ = __ceil__ = __trunc__ = __pow__ = __mod__ = __floordiv__ = _impure
    __eq__ = __ne__ = _impure
    __hash__ = object.__hash__

    def __add__(self, o):
        return add(self.T, self, o, 1.0)

    def __radd__(self, o):
        return add(self.T, o, self, 1.0)

    def __sub__(self, o):
        return add(self.T, self, o, -1.0)

    def __rsub__(self, o):
        return add(self.T, o, self, -1.0)

    def __neg__(self):
        return scale(self.T, self, -1.0)

    def __mul__(self, o):
        if isinstance(o, V):
            raise PurityError("var x var product outside _G at policy.py:%d" % _site())
        return scale(self.T, self, float(o))

    __rmul__ = __mul__

    def __truediv__(self, o):
        if isinstance(o, V) or not is_pow2(float(o)):
            raise PurityError("non-power-of-2 / traced division at policy.py:%d" % _site())
        return scale(self.T, self, 1.0 / float(o))


def mkvar(T, t, c=0.0, rk="none"):
    t = {u: k for u, k in t.items() if k != 0.0}
    return V(T, t, c, rk) if t else c


def materialize(T, x):
    if _isnum(x):
        return T.const_unit(float(x))
    if len(x.t) == 1 and x.c == 0.0 and next(iter(x.t.values())) == 1.0:
        return next(iter(x.t))
    return T.make("linear", x.t, x.c, x.meta()[:3])


def atomize(T, x):
    if _isnum(x) or (len(x.t) == 1 and x.c == 0.0):
        return x
    return T.atom(materialize(T, x))


def _all_f32(t, c):
    return f32_exact(c) and all(f32_exact(k) for k in t.values())


def add(T, a, b, sb):
    """a + sb*b with sb = +-1, mirroring one Python float add/sub."""
    if _isnum(a) and _isnum(b):
        return a + sb * b
    if _isnum(b) and b == 0.0:
        return a
    if _isnum(a) and a == 0.0:
        return scale(T, b, sb)
    if (_isnum(a) or a.exact) and (_isnum(b) or b.exact):
        t, c = ({}, float(a)) if _isnum(a) else (dict(a.t), a.c)
        if _isnum(b):
            c += sb * b
        else:
            for u, k in b.t.items():
                t[u] = t.get(u, 0.0) + sb * k
            c += sb * b.c
        r = mkvar(T, t, c)
        if _isnum(r) or (r.exact and _all_f32(r.t, r.c)):
            return r
    a2, b2 = atomize(T, a), atomize(T, b)
    if isinstance(a2, V) and isinstance(b2, V):
        (ua, ka), = a2.t.items()
        (ub, kb), = b2.t.items()
        if ua == ub and ka != kb:  # fl(ka v) + fl(kb v) != fl((ka+kb) v)
            if kb != 1.0:
                b2 = T.atom(T.make("linear", dict(b2.t), 0.0, b2.meta()[:3]))
            else:
                a2 = T.atom(T.make("linear", dict(a2.t), 0.0, a2.meta()[:3]))
    t, c = {}, 0.0
    for x, s in ((a2, 1.0), (b2, sb)):
        if isinstance(x, V):
            for u, k in x.t.items():
                t[u] = t.get(u, 0.0) + s * k
        else:
            c += s * x
    r = mkvar(T, t, c)
    if isinstance(r, V):
        r.rk = "sum" if len(r.t) + (r.c != 0.0) == 2 else "prod"
    return r


def scale(T, a, k):
    """k * a for a Python constant k, mirroring one Python float multiply."""
    if _isnum(a):
        return k * a
    if k == 0.0:
        return 0.0
    if k == 1.0:
        return a
    if not f32_exact(k):
        T.nonf32.append(("scale", k, _site()))
    if is_pow2(k):  # power-of-2 scaling commutes with rounding
        return V(T, {u: kk * k for u, kk in a.t.items()}, a.c * k, a.rk)
    if a.exact:
        r = mkvar(T, {u: kk * k for u, kk in a.t.items()}, a.c * k)
        if _isnum(r) or (r.exact and _all_f32(r.t, r.c)):
            return r
    a2 = atomize(T, a)
    (u, kk), = a2.t.items()
    if a2.rk == "prod" or not is_pow2(kk):
        u, kk = materialize(T, a2), 1.0
    return mkvar(T, {u: kk * k}, 0.0, "prod")


def make_primitives(T):
    def meta_of(x):
        return (float(x), float(x), dyexp(float(x)), True) if _isnum(x) else x.meta()

    def terms_of(x):
        return ({}, float(x)) if _isnum(x) else (x.t, x.c)

    def H(x):
        if _isnum(x):
            return 1.0 if x > 0.0 else 0.0
        return T.atom(T.make("step", x.t, x.c, (0.0, 1.0, 0)))

    def R(x):
        if _isnum(x):
            return x if x > 0.0 else 0.0
        lo, hi, q, _ = x.meta()
        return T.atom(T.make("relu", x.t, x.c, (max(0.0, lo), max(0.0, hi), q)))

    def G(g, v):
        if _isnum(g):
            return scale(T, v, g) if g > 0.0 else 0.0
        if _isnum(v) and v == 0.0:
            return 0.0
        if _isnum(v) and g.binary():
            return scale(T, g, float(v))  # g in {0,1}: g*v is exact and linear
        (glo, ghi, gq, _), (vlo, vhi, vq, _) = meta_of(g), meta_of(v)
        if g.binary():
            lo, hi, q = min(0.0, vlo), max(0.0, vhi), vq
        else:
            T.hazards["G_nonbinary_gate"].append(_site())
            ps = [a * b for a in (max(0.0, glo), max(0.0, ghi)) for b in (vlo, vhi)]
            lo, hi = min(ps), max(ps)
            q = gq + vq if gq is not None and vq is not None else None
        vt, vc = terms_of(v)
        return T.atom(T.make("reglu", vt, vc, (lo, hi, q), gterms=g.t, gconst=g.c))

    def _boolean(name, xs):
        for x in xs:
            if (_isnum(x) and x not in (0.0, 1.0)) or (not _isnum(x) and not x.binary()):
                T.hazards[name + "_nonbinary_input"].append(_site())

    def NOT(a):
        _boolean("NOT", (a,))
        return H(add(T, 0.5, a, -1.0))

    def AND(*xs):
        _boolean("AND", xs)
        s = 0
        for x in xs:
            s = add(T, s, x, 1.0)
        return H(add(T, add(T, s, 0.5, 1.0), float(len(xs)), -1.0))

    def OR(*xs):
        _boolean("OR", xs)
        s = 0
        for x in xs:
            s = add(T, s, x, 1.0)
        return H(s)

    def MUX(c, a, b):
        # identical op sequence to policy._MUX; adds the fact that one branch is exactly 0
        r = add(T, G(c, a), G(add(T, 1.0, c, -1.0), b), 1.0)
        if isinstance(r, V) and not _isnum(c) and c.binary():
            (alo, ahi, aq, aex), (blo, bhi, bq, bex) = meta_of(a), meta_of(b)
            lo, hi, q, ex = r.meta()
            ex = ex and aex and bex
            r._m = (max(lo, min(alo, blo)), min(hi, max(ahi, bhi)), q if ex else None, ex)
            if T.pin_mux:
                r = T.atom(materialize(T, r))
        return r

    def LOOKUP(qv, table):
        table = tuple(table)
        if _isnum(qv):
            from nogd.circuit import _parabolic_lookup
            return table[_parabolic_lookup(float(qv), tuple(range(len(table))))]
        if not qv.exact:
            T.hazards["LOOKUP_inexact_query"].append(_site())
        qu = materialize(T, qv)
        if all(_isnum(x) for x in table):
            vals = tuple(float(x) for x in table)
            for x in vals:
                if not f32_exact(x):
                    T.nonf32.append(("table", x, _site()))
            meta = (min(vals), max(vals), max(dyexp(x) for x in vals))
            return T.atom(T.make("lookup", {}, 0.0, meta, lk=(qu, vals, None)))
        srcs = tuple(materialize(T, x) for x in table)
        qs = [T.q[s] for s in srcs]
        meta = (min(T.lo[s] for s in srcs), max(T.hi[s] for s in srcs),
                None if None in qs else max(qs))
        return T.atom(T.make("lookup", {}, 0.0, meta, lk=(qu, None, srcs)))

    return {"_H": H, "_R": R, "_G": G, "_NOT": NOT, "_AND": AND, "_OR": OR,
            "_MUX": MUX, "_LOOKUP": LOOKUP}


def trace(pin_mux=False):
    """Trace policy.step once; returns (tracer, output unit ids, feedback unit ids)."""
    T = Tracer(pin_mux)
    prims = make_primitives(T)
    saved = {k: getattr(policy, k) for k in prims}
    try:
        for k, f in prims.items():
            setattr(policy, k, f)
        buttons, next_mem = policy.step(tuple(T.atom(u) for u in T.inputs),
                                        tuple(T.atom(u) for u in T.mems))
    finally:
        for k, f in saved.items():
            setattr(policy, k, f)
    if len(buttons) != len(policy.BUTTONS) or len(next_mem) != len(policy.MEM_NAMES):
        raise PurityError("unexpected policy.step output arity")
    return T, [materialize(T, b) for b in buttons], [materialize(T, m) for m in next_mem]


def _refs(T, u):
    r = list(T.terms[u]) + list(T.gterms[u])
    if T.lk[u] is not None:
        r.append(T.lk[u][0])
        r.extend(T.lk[u][2] or ())
    return r


def build_graph(T, roots):
    """Dead-code-eliminate, layer ASAP by depth (lookups get one layer each), emit a Graph."""
    live, stack = set(), list(roots)
    while stack:
        u = stack.pop()
        if u not in live:
            live.add(u)
            stack.extend(_refs(T, u))
    by_depth = defaultdict(list)
    for u in sorted(live):
        if T.kind[u] not in ("one", "input", "mem"):
            by_depth[T.depth[u]].append(u)
    g = Graph(inputs=FEATURES, memory=policy.MEM_NAMES)

    def terms(t, c):
        d = {T.name[u]: k for u, k in t.items()}
        if c != 0.0:
            d["one"] = c
        return d

    stats = Counter()
    for d in sorted(by_depth):
        eqs = {}
        for u in by_depth[d]:
            k = T.kind[u]
            stats[k] += 1
            if k == "lookup":
                continue
            if k == "reglu":
                eqs[T.name[u]] = ("reglu", (terms(T.gterms[u], T.gconst[u]), terms(T.terms[u], T.const[u])))
            else:
                eqs[T.name[u]] = (k, terms(T.terms[u], T.const[u]))
        if eqs:
            g.add(**eqs)
        for u in by_depth[d]:
            if T.kind[u] == "lookup":
                qu, vals, srcs = T.lk[u]
                g.add_lookup(T.name[u], query=T.name[qu],
                             table=list(vals) if vals is not None else [T.name[s] for s in srcs])
                stats["dynamic_lookup" if srcs else "static_lookup"] += 1
    used = {T.name[v] for u in live for v in _refs(T, u) if T.kind[v] == "input"}
    info = {
        "units": sum(1 for u in live if T.kind[u] not in ("one", "input", "mem")),
        "kinds": dict(stats),
        "affine_depths": len(by_depth),
        "layers": len(g.layers),
        "inexact_units": sum(1 for u in live if T.kind[u] not in ("one", "input", "mem") and not T.unit_exact(u)),
        "unused_inputs": [n for n in FEATURES if n not in used],
        "nonf32_constants": len(T.nonf32),
        "hazard_sites": {k: sorted(set(v)) for k, v in T.hazards.items()},
    }
    return g, info


# --------------------------------------------------------------------------- trajectories
def _record(args):
    label, max_ticks, pol, obs_name = args
    use_policy(pol)
    from sandbox.starts import boot
    from sandbox.scoring import native_outcome
    obs_mod = importlib.import_module(obs_name)

    console, stage, _ = boot(label)
    ext, state, traj, mems, outcome = obs_mod.ObsExtractor(), policy.MEM_INIT, [], [], "watchdog"
    try:
        for _ in range(max_ticks):
            before = bytes(console.ram)
            obs = ext.read(before)
            buttons, state = policy.step(obs, state)
            traj.append(tuple(float(x) for x in obs))
            mems.append(tuple(float(x) for x in state))
            console.tick(policy.decode_mask(buttons))
            res = native_outcome(before, console.ram, stage)
            if res is not None:
                outcome = res
                break
    finally:
        console.close()
    return {"stage": label, "outcome": outcome, "obs": traj, "mem": mems}


def reference(obs, state):
    buttons, nxt = policy.step(tuple(obs), tuple(state))
    return tuple(buttons), tuple(nxt)


def _lockstep(args):
    net_dir, traj, pol = args
    use_policy(pol)
    net = CompiledNetwork(net_dir)
    t0 = time.time()
    res = check_lockstep(net, reference, [traj], tol=0.0)
    res["ticks_per_sec"] = round(res["ticks"] / max(time.time() - t0, 1e-9), 1)
    return res


_BOUNDARY_PROBES = {
    "epipe_dx": (140.0, 139.5, 28.0, 28.5, -6.0, -6.5, -20.0, -19.5, 20.0),
    "spring_dx": (96.0, 95.5, 72.0, 71.5, -6.0, -5.5),
    "goal_dx": (140.0, 139.5, 0.0, 6.0), "side_pipe_dx": (130.0, 129.5, 28.0, 16.0),
    "spring_comp": (0.0, 0.5, 1.0), "vx": (1.5625, 1.5, 1.0, 0.9375, -1.5625, 2.0, 2.5),
    "vy": (-0.125, -0.0625, 0.0, 0.25, 4.0, -5.0),
    "feet_y": (31.0, 32.0, 56.0, 76.0, 160.0, 200.0, 208.0, 220.0, 239.0, 240.0),
    "x_mod16": tuple(float(i) for i in range(16)),
    "haz0_x": (-64.0, 64.0, 0.0, 8.5, -8.5), "haz0_hw": (7.125, 7.25, 7.375, 7.5, 6.75, 0.5),
    "haz0_hh": (11.5, 12.0, 9.5, 7.5), "haz0_vx": (2.5, 1.0, 0.5, 1.0 / 3.0, -2.0 / 3.0),
    "haz0_vy": (0.1171875, 0.0625, 0.1015625, 0.03125, 1.0 / 3.0),
    "lift0_x0": (130.0, 129.5, 158.0, 157.5), "lift0_y": (-68.0, -67.5, 12.0),
    "lift0_vx": (0.375, -1.0 / 3.0, 0.1),
}


def boundary_cases(trajectories, n=600, seed=7):
    rng = random.Random(seed)
    pool = [o for tr in trajectories for o in tr]
    names = list(_BOUNDARY_PROBES)
    mem = policy.MEM_NAMES
    cases = []
    for i in range(n):
        obs = list(rng.choice(pool))
        nm = names[i % len(names)]
        obs[FEAT_INDEX[nm]] = rng.choice(_BOUNDARY_PROBES[nm])
        st = [0.0] * len(mem)
        if rng.random() < 0.5:
            st[mem.index("retreat_cnt")] = rng.choice((0.0, 1.0, 34.0, 35.0, 36.0, 112.0))
            st[mem.index("runup_cnt")] = rng.choice((0.0, 1.0, 28.0, 44.0))
            for nm, vals in (("maze_loops", (0.0, 1.0, 10.0, 11.0, 12.0)), ("maze_seg", (0.0, 1.0, 2.0, 3.0)),
                             ("in_split_prev", (0.0, 1.0))):
                if nm in mem:
                    st[mem.index(nm)] = rng.choice(vals)
            st[mem.index("stall_cnt")] = rng.choice((0.0, 23.0, 24.0, 38.0, 39.0, 120.0))
            st[mem.index("jump_held")] = rng.choice((0.0, 1.0))
            st[mem.index("prev_jump")] = rng.choice((0.0, 1.0))
        cases.append((tuple(obs), tuple(st)))
    return cases


# --------------------------------------------------------------------------- main
def compile_policy(dest, *, force=False):
    dest = Path(dest)
    if dest.exists():
        if not force:
            raise SystemExit("%s exists (use --force to replace)" % dest)
        shutil.rmtree(dest)
    t0 = time.time()
    T, outs, fbs = trace()
    g, info = build_graph(T, outs + fbs)
    if info["nonf32_constants"]:
        raise PurityError("non-F32-exact constants: %r" % T.nonf32[:5])
    info["trace_sec"] = round(time.time() - t0, 2)
    # Proof pass: with every binary MUX pinned to its own unit, interval analysis shows every
    # _G gate is in {0,1} (=> no true var x var product anywhere). Not used for compilation.
    Tp, _, _ = trace(pin_mux=True)
    info["proof_nonbinary_G_gates"] = len(set(Tp.hazards.get("G_nonbinary_gate", ())))
    info["hazard_sites"].pop("G_nonbinary_gate", None)
    t1 = time.time()
    compiled = compile_checkpoint(
        g,
        outputs=[T.name[u] for u in outs],
        dest=dest,
        feedback=[[T.name[u]] for u in fbs],
        compact=True,
        sparse=True,
        hypothesis="mario " + policy.__name__ + ".step traced op-for-op into nogd.circuit primitives "
                   "(H/R/I/G/LOOKUP) and compiled from all-zero tensors.",
        extra_config={"buttons": list(policy.BUTTONS), "button_bits": list(policy.BITS)},
    )
    compiled["compile_sec"] = round(time.time() - t1, 2)
    return info, compiled


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--dest", default=str(DEFAULT_DEST))
    p.add_argument("--force", action="store_true")
    p.add_argument("--stages", default=",".join(DEFAULT_STAGES), help="comma list of W-L lockstep stages")
    p.add_argument("--max-ticks", type=int, default=20000)
    p.add_argument("--boundary-cases", type=int, default=600)
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--no-audit", action="store_true")
    p.add_argument("--policy", default=DEFAULT_POLICY, help="dotted policy module (default: %(default)s)")
    p.add_argument("--obs", default=DEFAULT_OBS, help="dotted obs module (default: %(default)s)")
    args = p.parse_args(argv)
    use_policy(args.policy)
    use_obs(args.obs)

    report = {"policy": args.policy, "obs": args.obs}
    info, compiled = compile_policy(args.dest, force=args.force)
    report["graph"], report["compiled"] = info, compiled
    dest = Path(args.dest)
    report["disk_mb"] = {sub: round(sum(f.stat().st_size for f in (dest / sub).rglob("*") if f.is_file()) / 2**20, 2)
                         for sub in ("zero", "patch", "net")}
    if not args.no_audit:
        report["zero_ablation"] = check_zero_ablation(dest / "zero")
        report["rollback"] = check_rollback(dest / "zero", dest / "net", dest / "patch")
        report["efficiency"] = check_efficiency(dest / "net")
        labels = ["smb1-nes/" + s for s in args.stages.split(",") if s]
        with ProcessPoolExecutor(min(args.jobs, len(labels))) as pool:
            recs = list(pool.map(_record, [(lab, args.max_ticks, args.policy, args.obs) for lab in labels]))
        trajs = [r["obs"] for r in recs]
        report["obs_domain"] = check_obs_domain(trajs)
        report["mem_domain"] = check_mem_domain([r["mem"] for r in recs])
        with ProcessPoolExecutor(min(args.jobs, len(trajs))) as pool:
            parts = list(pool.map(_lockstep, [(str(dest / "net"), tr, args.policy) for tr in trajs]))
        report["lockstep"] = {
            "ok": all(x["ok"] for x in parts),
            "stages": {r["stage"]: {"outcome": r["outcome"], "ticks": x["ticks"], "mismatches": x["mismatches"],
                                    "compiled_ticks_per_sec": x["ticks_per_sec"]} for r, x in zip(recs, parts)},
            "ticks": sum(x["ticks"] for x in parts),
            "mismatches": sum(x["mismatches"] for x in parts),
            "first_mismatches": [m for x in parts for m in x["first_mismatches"]][:3],
        }
        net = CompiledNetwork(dest / "net")
        b = check_boundaries(net, reference, boundary_cases(trajs, args.boundary_cases), tol=0.0)
        report["boundaries"] = {k: b[k] for k in ("ok", "cases", "mismatches", "failures")}
        rng = random.Random(3)
        sample = [rng.choice(tr) for tr in trajs for _ in range(25)]
        loc = check_locality(net, sample, [FEAT_INDEX["pad_noise"]], values=(-1.0, 1.0, 100.0, -7.5, 1e9))
        report["locality"] = {k: loc[k] for k in ("ok", "checked", "violations")}
        # Every input the traced graph never references must be provably irrelevant to the checkpoint too
        # (e.g. Milestone 1: room_sig / epipe_* / on_epipe once the pipe-room DFS is stripped).
        unused = [FEAT_INDEX[n] for n in info["unused_inputs"] if n != "pad_noise"]
        if unused:
            loc_u = check_locality(net, sample[::max(1, len(sample) // 64)], unused, values=(-1.0, 0.0, 1.0, 37.0, 4093.0))
            report["locality"]["unused_inputs"] = {"names": [n for n in info["unused_inputs"] if n != "pad_noise"],
                                                   **{k: loc_u[k] for k in ("ok", "checked", "violations")}}
            report["locality"]["ok"] = report["locality"]["ok"] and loc_u["ok"]
        report["ok"] = all(report[k]["ok"] for k in
                           ("zero_ablation", "rollback", "efficiency", "obs_domain", "mem_domain", "lockstep",
                            "boundaries", "locality"))
    (dest / "audit-report.json").write_text(json.dumps(report, indent=1, default=str) + "\n")
    print(json.dumps(report, indent=1, default=str))
    return 0 if report.get("ok", True) else 1


if __name__ == "__main__":
    sys.exit(main())
