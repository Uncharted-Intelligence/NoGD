#!/usr/bin/env python3
"""Compiler & full nogd.audit suite for the NoGD Icy Tower controller.

Pipeline:
  1. Symbolic trace: `policy.step` executes once on traced symbolic nodes. Only the
     circuit primitives (`_H _R _G _NOT _AND _OR _MUX` [+ `_LOOKUP` if present]) are
     swapped for tracing versions performing identical float ops; every helper (`_ABS`,
     `_MIN`, `_MAX`, `_CLAMP`, `_argmax_n`, kinematics) runs unmodified. Any data-dependent
     Python control flow, forbidden builtin (`abs/min/max/bool/float`), or var x var
     product outside `_G` immediately raises `PurityError`.
  2. Exactness-aware dyadic lowering + `pin_mux=True` proof pass verifying 0 non-F32
     constants and 0 non-binary `_G` gates.
  3. `nogd.circuit.compile_checkpoint(..., compact=True, sparse=True)` from all-zero
     tensors through a reversible patch into `<dest>/{zero,patch,net}`.
  4. Full `nogd.audit` verification on the exported checkpoint:
     `check_zero_ablation`, `check_rollback`, `check_lockstep` (`tol=0.0`),
     `check_boundaries` (`tol=0.0`), `check_locality` (`pad_noise`), `check_efficiency`,
     plus `obs_domain` and `mem_domain`.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import random
import shutil
import struct
import sys
import time

_EXP_ROOT = Path(__file__).resolve().parent
_REPO_ROOT = _EXP_ROOT.parents[1]
for _p in (str(_EXP_ROOT), str(_REPO_ROOT)):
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

import env as icy_env
import obs as icy_obs
import policy

DEFAULT_DEST = _EXP_ROOT / "local" / "nogd-icy-tower"
DEFAULT_AUDIT_SEEDS = (1000, 1001, 1002, 1003, 1004, 1005)
EXACT_LIMIT = 2.0 ** 52


class PurityError(RuntimeError):
    pass


# --------------------------------------------------------------------------- float helpers
def f32_exact(c: float) -> bool:
    if not math.isfinite(c):
        return False
    try:
        return struct.unpack("<f", struct.pack("<f", c))[0] == c
    except OverflowError:
        return False


def is_pow2(c: float) -> bool:
    c = abs(c)
    return c != 0.0 and math.isfinite(c) and math.frexp(c)[0] == 0.5


def dyexp(c: float) -> int:
    """Smallest q >= 0 with c * 2**q integral."""
    if c == 0.0:
        return 0
    m, e = math.frexp(abs(c))
    mi, ex = int(m * (1 << 53)), e - 53
    while mi % 2 == 0:
        mi //= 2
        ex += 1
    return max(0, -ex)


def _site() -> int:
    f = sys._getframe(2)
    while f is not None:
        if f.f_code.co_filename == policy.__file__:
            return f.f_lineno
        f = f.f_back
    return -1


def _isnum(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


# --------------------------------------------------------------------------- obs & mem domain
BIN = (0.0, 1.0, 0)
_INPUT_SPEC = {
    "px": (12.0, 468.0, 3),
    "screen_y": (-32.0, 480.0, 5),
    "vx": (-10.0, 10.0, 3),
    "vy": (-18.0, 19.5, 5),
    "grounded": BIN,
    "air_bounced": BIN,
    "scroll_vy": (0.0, 4.0, 3),
    "combo_active": BIN,
    "combo_timer": (0.0, 180.0, 0),
    "cur_plat_x0": (0.0, 480.0, 0),
    "cur_plat_x1": (0.0, 480.0, 0),
    "pad_noise": (-math.inf, math.inf, None),
}
_PLAT_FIELD_SPEC = {
    "valid": BIN,
    "x0": (0.0, 480.0, 0),
    "x1": (0.0, 480.0, 0),
    "dy": (-480.0, 480.0, 5),
}
_MEM_SPEC = {
    "prev_left": BIN,
    "prev_right": BIN,
    "prev_jump": BIN,
    "ground_ticks": (0.0, 60.0, 0),
    "air_rise": (-480.0, 480.0, 5),
}


def input_meta() -> list[tuple]:
    out = []
    for nm in icy_obs.FEATURES:
        if nm in _INPUT_SPEC:
            out.append((nm, _INPUT_SPEC[nm]))
        elif nm.startswith("p") and "_" in nm:
            out.append((nm, _PLAT_FIELD_SPEC[nm.split("_", 1)[1]]))
        else:
            raise KeyError("no domain spec for obs feature " + nm)
    return out


def mem_meta() -> list[tuple]:
    return [(nm, _MEM_SPEC.get(nm, BIN)) for nm in policy.MEM_NAMES]


def check_obs_domain(trajectories) -> dict:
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


def check_mem_domain(mem_trajectories) -> dict:
    meta = mem_meta()
    bad = Counter()
    for traj in mem_trajectories:
        for st in traj:
            for (nm, (lo, hi, q)), x in zip(meta, st):
                if q is None:
                    continue
                if not (lo <= x <= hi) or (x * 2.0 ** q) != math.floor(x * 2.0 ** q):
                    bad[nm] += 1
    return {"ok": not bad, "violations": dict(bad)}


# --------------------------------------------------------------------------- symbolic tracer
class Tracer:
    """Unit DAG under construction. Unit 0 is `one`, then inputs, then memory."""

    def __init__(self, pin_mux: bool = False):
        self.pin_mux = pin_mux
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

    def unit_exact(self, u: int) -> bool:
        q = self.q[u]
        b = max(abs(self.lo[u]), abs(self.hi[u]))
        return q is not None and math.isfinite(b) and b * 2.0 ** q < EXACT_LIMIT

    def unit_binary(self, u: int) -> bool:
        return self.kind[u] == "step" or (self.q[u] == 0 and self.lo[u] >= 0.0 and self.hi[u] <= 1.0)

    def make(self, kind, terms, const, meta, gterms=None, gconst=0.0, lk=None):
        for c in [*terms.values(), const, *(gterms or {}).values(), gconst]:
            if not f32_exact(c):
                self.nonf32.append((kind, c, _site()))
        key = (
            kind,
            tuple(sorted(terms.items())),
            const,
            tuple(sorted((gterms or {}).items())),
            gconst,
            lk,
        )
        u = self.cache.get(key)
        if u is None:
            u = self._new(kind, None, *meta, terms=terms, const=const, gterms=gterms, gconst=gconst, lk=lk)
            self.cache[key] = u
        return u

    def const_unit(self, c: float) -> int:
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

    def atom(self, u: int) -> "V":
        return V(self, {u: 1.0}, 0.0, "none")


class V:
    """Traced affine value whose one-unit circuit evaluation is exact."""

    __slots__ = ("T", "t", "c", "rk", "_m")

    def __init__(self, T, t, c, rk):
        self.T, self.t, self.c, self.rk, self._m = T, t, c, rk, None

    def meta(self):
        if self._m is None:
            self._m = self.T.expr_meta(self.t, self.c)
        return self._m

    @property
    def exact(self) -> bool:
        return self.meta()[3]

    def binary(self) -> bool:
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


def materialize(T, x) -> int:
    if _isnum(x):
        return T.const_unit(float(x))
    if len(x.t) == 1 and x.c == 0.0 and next(iter(x.t.values())) == 1.0:
        return next(iter(x.t))
    return T.make("linear", x.t, x.c, x.meta()[:3])


def atomize(T, x):
    if _isnum(x) or (len(x.t) == 1 and x.c == 0.0):
        return x
    return T.atom(materialize(T, x))


def _all_f32(t, c) -> bool:
    return f32_exact(c) and all(f32_exact(k) for k in t.values())


def add(T, a, b, sb):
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
        if ua == ub and ka != kb:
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
    if _isnum(a):
        return k * a
    if k == 0.0:
        return 0.0
    if k == 1.0:
        return a
    if not f32_exact(k):
        T.nonf32.append(("scale", k, _site()))
    if is_pow2(k):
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
            return scale(T, g, float(v))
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

    return {
        "_H": H, "_R": R, "_G": G, "_NOT": NOT, "_AND": AND,
        "_OR": OR, "_MUX": MUX, "_LOOKUP": LOOKUP,
    }


def trace(pin_mux: bool = False):
    T = Tracer(pin_mux)
    prims = {k: v for k, v in make_primitives(T).items() if hasattr(policy, k)}
    saved = {k: getattr(policy, k) for k in prims}
    try:
        for k, f in prims.items():
            setattr(policy, k, f)
        buttons, next_mem = policy.step(
            tuple(T.atom(u) for u in T.inputs),
            tuple(T.atom(u) for u in T.mems),
        )
    finally:
        for k, f in saved.items():
            setattr(policy, k, f)
    if len(buttons) != len(policy.BUTTONS) or len(next_mem) != len(policy.MEM_NAMES):
        raise PurityError("unexpected policy.step output arity")
    return T, [materialize(T, b) for b in buttons], [materialize(T, m) for m in next_mem]


def _refs(T, u: int) -> list[int]:
    r = list(T.terms[u]) + list(T.gterms[u])
    if T.lk[u] is not None:
        r.append(T.lk[u][0])
        r.extend(T.lk[u][2] or ())
    return r


def build_graph(T, roots):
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
    g = Graph(inputs=icy_obs.FEATURES, memory=policy.MEM_NAMES)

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
                g.add_lookup(
                    T.name[u],
                    query=T.name[qu],
                    table=list(vals) if vals is not None else [T.name[s] for s in srcs],
                )
                stats["dynamic_lookup" if srcs else "static_lookup"] += 1

    used = {T.name[v] for u in live for v in _refs(T, u) if T.kind[v] == "input"}
    info = {
        "units": sum(1 for u in live if T.kind[u] not in ("one", "input", "mem")),
        "kinds": dict(stats),
        "affine_depths": len(by_depth),
        "layers": len(g.layers),
        "inexact_units": sum(1 for u in live if T.kind[u] not in ("one", "input", "mem") and not T.unit_exact(u)),
        "unused_inputs": [n for n in icy_obs.FEATURES if n not in used],
        "nonf32_constants": len(T.nonf32),
        "hazard_sites": {k: sorted(set(v)) for k, v in T.hazards.items()},
    }
    return g, info


# --------------------------------------------------------------------------- audit helpers
def reference(obs_vec, state):
    buttons, nxt = policy.step(tuple(obs_vec), tuple(state))
    return tuple(buttons), tuple(nxt)


def _record_episode(args):
    seed, max_ticks = args
    e = icy_env.IcyTowerEnv(seed=seed, max_ticks=max_ticks)
    st = policy.MEM_INIT
    snap = e.visible_snapshot()
    obs_traj, mem_traj = [], []
    while not e.done:
        o = icy_obs.extract(snap)
        btn, st = policy.step(o, st)
        obs_traj.append(tuple(float(x) for x in o))
        mem_traj.append(tuple(float(x) for x in st))
        snap = e.step(btn)
    return {"seed": seed, "summary": e.summary(), "obs": obs_traj, "mem": mem_traj}


def _run_lockstep(args):
    net_dir, traj = args
    net = CompiledNetwork(net_dir)
    t0 = time.time()
    res = check_lockstep(net, reference, [traj], tol=0.0)
    res["ticks_per_sec"] = round(res["ticks"] / max(time.time() - t0, 1e-9), 1)
    return res


_BOUNDARY_PROBES = {
    "px": (12.0, 12.125, 20.0, 240.0, 460.0, 467.875, 468.0),
    "screen_y": (-24.0, 0.0, 7.875, 8.0, 8.125, 72.0, 104.0, 200.0, 480.0),
    "vx": (-10.0, -4.0, -3.875, -0.125, 0.0, 0.125, 3.875, 4.0, 10.0),
    "vy": (-18.0, -2.125, -2.0, -1.875, -0.25, 0.0, 0.25, 10.5, 18.0, 19.5),
    "grounded": (0.0, 1.0),
    "air_bounced": (0.0, 1.0),
    "scroll_vy": (0.0, 0.75, 1.25, 1.5, 1.75, 2.375, 3.0, 3.75),
    "combo_active": (0.0, 1.0),
    "combo_timer": (0.0, 1.0, 4.0, 20.0, 45.0, 180.0),
    "p1_dy": (-40.0, 0.0, 39.875, 40.0, 80.0, 119.875, 120.0, 160.0, 240.0, 320.0),
}


def boundary_cases(trajectories, n: int = 600, seed: int = 7) -> list[tuple]:
    rng = random.Random(seed)
    pool = [o for tr in trajectories for o in tr]
    names = list(_BOUNDARY_PROBES)
    mem = policy.MEM_NAMES
    cases = []
    for i in range(n):
        obs = list(rng.choice(pool))
        nm = names[i % len(names)]
        obs[icy_obs.FEAT_INDEX[nm]] = rng.choice(_BOUNDARY_PROBES[nm])
        st = [0.0] * len(mem)
        if rng.random() < 0.5:
            for k_idx, mnm in enumerate(mem):
                if mnm == "ground_ticks":
                    st[k_idx] = rng.choice((0.0, 1.0, 27.0, 28.0, 29.0, 60.0))
                elif mnm == "air_rise":
                    st[k_idx] = rng.choice((-160.0, -40.0, 0.0, 80.0, 160.0, 240.0, 320.0))
                else:
                    st[k_idx] = rng.choice((0.0, 1.0))
        cases.append((tuple(obs), tuple(st)))
    return cases


def compile_policy(dest: Path, *, force: bool = False):
    dest = Path(dest)
    if dest.exists():
        if not force:
            raise SystemExit(f"{dest} exists (use --force to replace)")
        shutil.rmtree(dest)

    t0 = time.time()
    T, outs, fbs = trace(pin_mux=False)
    g, info = build_graph(T, outs + fbs)
    if info["nonf32_constants"]:
        raise PurityError("non-F32-exact constants: %r" % T.nonf32[:5])
    info["trace_sec"] = round(time.time() - t0, 2)

    # Proof pass: pin binary MUX nodes to verify 0 non-binary _G gates across entire DAG
    Tp, _, _ = trace(pin_mux=True)
    nonbin = sorted(set(Tp.hazards.get("G_nonbinary_gate", ())))
    info["proof_nonbinary_G_gates"] = len(nonbin)
    info["hazard_sites"].pop("G_nonbinary_gate", None)
    if nonbin:
        raise PurityError("non-binary _G gate detected at policy.py lines: %r" % nonbin[:10])

    t1 = time.time()
    compiled = compile_checkpoint(
        g,
        outputs=[T.name[u] for u in outs],
        dest=dest,
        feedback=[[T.name[u]] for u in fbs],
        compact=True,
        sparse=True,
        hypothesis="NoGD Icy Tower forward-kinematics jump + wall-bounce MPC traced op-for-op into "
                   "nogd.circuit primitives (H/R/I/G) and compiled from all-zero tensors.",
        extra_config={"buttons": list(policy.BUTTONS)},
    )
    compiled["compile_sec"] = round(time.time() - t1, 2)
    return info, compiled


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Compile & audit the NoGD Icy Tower neural network.")
    p.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    p.add_argument("--force", action="store_true")
    p.add_argument("--seeds", default=",".join(str(s) for s in DEFAULT_AUDIT_SEEDS))
    p.add_argument("--max-ticks", type=int, default=4500)
    p.add_argument("--boundary-cases", type=int, default=600)
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--no-audit", action="store_true")
    p.add_argument("--update-report", action="store_true", help="Also overwrite experiments/icy_tower/audit-report.json")
    args = p.parse_args(argv)

    report: dict = {}
    info, compiled = compile_policy(args.dest, force=args.force)
    report["graph"] = info
    report["compiled"] = compiled
    dest = Path(args.dest)
    report["disk_mb"] = {
        sub: round(sum(f.stat().st_size for f in (dest / sub).rglob("*") if f.is_file()) / 2**20, 3)
        for sub in ("zero", "patch", "net")
    }

    if not args.no_audit:
        report["zero_ablation"] = check_zero_ablation(dest / "zero")
        report["rollback"] = check_rollback(dest / "zero", dest / "net", dest / "patch")
        report["efficiency"] = check_efficiency(dest / "net")

        audit_seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
        with ProcessPoolExecutor(max_workers=min(args.jobs, len(audit_seeds))) as pool:
            recs = list(pool.map(_record_episode, [(s, args.max_ticks) for s in audit_seeds]))
        trajs = [r["obs"] for r in recs]
        mems = [r["mem"] for r in recs]
        report["obs_domain"] = check_obs_domain(trajs)
        report["mem_domain"] = check_mem_domain(mems)

        with ProcessPoolExecutor(max_workers=min(args.jobs, len(trajs))) as pool:
            parts = list(pool.map(_run_lockstep, [(str(dest / "net"), tr) for tr in trajs]))
        report["lockstep"] = {
            "ok": all(x["ok"] for x in parts),
            "seeds": {
                str(r["seed"]): {
                    "max_floor": r["summary"]["max_floor"],
                    "best_combo": r["summary"]["best_combo"],
                    "ticks": x["ticks"],
                    "mismatches": x["mismatches"],
                    "compiled_ticks_per_sec": x["ticks_per_sec"],
                }
                for r, x in zip(recs, parts)
            },
            "ticks": sum(x["ticks"] for x in parts),
            "mismatches": sum(x["mismatches"] for x in parts),
            "first_mismatches": [m for x in parts for m in x["first_mismatches"]][:3],
        }

        net = CompiledNetwork(dest / "net")
        b = check_boundaries(net, reference, boundary_cases(trajs, args.boundary_cases), tol=0.0)
        report["boundaries"] = {k: b[k] for k in ("ok", "cases", "mismatches", "failures")}

        rng = random.Random(3)
        sample = [rng.choice(tr) for tr in trajs for _ in range(30)]
        loc = check_locality(net, sample, [icy_obs.FEAT_INDEX["pad_noise"]], values=(-1.0, 1.0, 100.0, -7.5, 1e9))
        report["locality"] = {k: loc[k] for k in ("ok", "checked", "violations")}

        unused = [icy_obs.FEAT_INDEX[n] for n in info["unused_inputs"] if n != "pad_noise"]
        if unused:
            loc_u = check_locality(net, sample[:: max(1, len(sample) // 64)], unused, values=(-1.0, 0.0, 1.0, 42.0))
            report["locality"]["unused_inputs"] = {
                "names": [n for n in info["unused_inputs"] if n != "pad_noise"],
                **{k: loc_u[k] for k in ("ok", "checked", "violations")},
            }
            report["locality"]["ok"] = report["locality"]["ok"] and loc_u["ok"]

        report["ok"] = all(
            report[k]["ok"]
            for k in ("zero_ablation", "rollback", "efficiency", "obs_domain", "mem_domain", "lockstep", "boundaries", "locality")
        )
    else:
        report["ok"] = True

    out_json = json.dumps(report, indent=2, default=str) + "\n"
    (dest / "audit-report.json").write_text(out_json, encoding="utf-8")
    if args.update_report and not args.no_audit:
        (_EXP_ROOT / "audit-report.json").write_text(out_json, encoding="utf-8")
    print(out_json)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
