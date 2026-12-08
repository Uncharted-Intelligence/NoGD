"""Fast multi-process offline evaluator for RealIcyTowerSim (Python reference or compiled weights)."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import statistics
import time

from nogd.circuit import CompiledNetwork

from .obs import build_obs
from .policy import MEM_DIM, step
from .real_env_sim import DEV_SEEDS, TEST_SEEDS, RealIcyTowerSim

_WORKER_NET = None


def _init_worker(checkpoint):
    global _WORKER_NET
    _WORKER_NET = CompiledNetwork(checkpoint) if checkpoint else None


def run_seed(args):
    seed, max_ticks, checkpoint = args
    net = _WORKER_NET
    if checkpoint and net is None:
        net = CompiledNetwork(checkpoint)
    env = RealIcyTowerSim(seed=seed)
    st = env.reset(seed)
    mem = [0.0] * MEM_DIM
    for _ in range(max_ticks):
        obs = build_obs(st)
        if net is not None:
            act, mem = net.evaluate(obs, mem)
        else:
            act, mem = step(obs, mem)
        st = env.step(int(act[0] > 0.5), int(act[1] > 0.5), int(act[2] > 0.5))
        if st.dead:
            break
    return (seed, env.max_floor, env.score, env.best_combo, env.wall_bounces, env.tick, env.dead)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--max-ticks", type=int, default=6000)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Optional compiled nogd.circuit.v1 checkpoint directory (defaults to Python reference policy)",
    )
    args = ap.parse_args(argv)
    seeds = DEV_SEEDS if args.split == "dev" else TEST_SEEDS
    ckpt = None
    if args.checkpoint is not None:
        ckpt = args.checkpoint / "net" if (args.checkpoint / "net").is_dir() else args.checkpoint
        if not (ckpt / "config.json").is_file():
            raise SystemExit(f"Compiled checkpoint not found at {ckpt}. Run compile_real.py first.")
        ckpt = str(ckpt)

    t0 = time.time()
    mode = f"compiled ({ckpt})" if ckpt else "python-reference"
    if args.workers <= 1:
        _init_worker(ckpt)
        rows = [run_seed((s, args.max_ticks, ckpt)) for s in seeds]
    else:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(ckpt,)) as ex:
            rows = list(ex.map(run_seed, [(s, args.max_ticks, ckpt) for s in seeds]))

    floors, scores, combos, bounces = [], [], [], []
    for seed, fl, sc, cb, bn, tk, dead in rows:
        floors.append(fl)
        scores.append(sc)
        combos.append(cb)
        bounces.append(bn)
        print(f"seed={seed}: floor={fl:3d} score={sc:7d} best_combo={cb:3d} bounces={bn:3d} ticks={tk:4d} dead={dead}")

    print(f"\nMode={mode} Split={args.split} (n={len(rows)}, max_ticks={args.max_ticks}) elapsed={time.time()-t0:.1f}s")
    print(f"  Floor : min={min(floors)} med={statistics.median(floors):.1f} mean={statistics.mean(floors):.1f} max={max(floors)}")
    print(f"  Combo : min={min(combos)} med={statistics.median(combos):.1f} mean={statistics.mean(combos):.1f} max={max(combos)}")
    print(f"  Score : min={min(scores)} med={statistics.median(scores):.1f} mean={statistics.mean(scores):.1f} max={max(scores)}")
    print(f"  Bounce: mean={statistics.mean(bounces):.1f}")


if __name__ == "__main__":
    main()
