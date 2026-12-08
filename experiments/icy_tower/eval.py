#!/usr/bin/env python3
"""Evaluate & record the NoGD Icy Tower controller (compiled weights, zero baseline, or Python reference).

Examples:
    # Dev split during policy iteration (Python reference):
    python3 experiments/icy_tower/eval.py --python --split dev

    # Compile + full nogd.audit:
    python3 experiments/icy_tower/compile.py --force

    # Evaluate compiled weights vs zero baseline on dev and sealed test splits:
    python3 experiments/icy_tower/eval.py --zero-ablation --split all --delayed

    # Record highlight MP4 + GIF directly from compiled weights:
    python3 experiments/icy_tower/eval.py --record-video experiments/icy_tower/local/icy_tower_nogd.mp4 --record-gif experiments/icy_tower/local/icy_tower_nogd.gif --seed 5000
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import statistics
import sys
import time

EXP_ROOT = Path(__file__).resolve().parent
REPO_ROOT = EXP_ROOT.parents[1]
for _p in (str(EXP_ROOT), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from nogd.circuit import CompiledNetwork
from env import DEV_SEEDS, IcyTowerEnv, TEST_SEEDS
from obs import extract as extract_obs
from policy import MEM_INIT, step as py_step

DEFAULT_DEST = EXP_ROOT / "local" / "nogd-icy-tower"
DEFAULT_DELAYS = (15, 37, 61)


def _make_stepper(checkpoint: str | None):
    if checkpoint is None:
        state = [MEM_INIT]

        def reset():
            state[0] = MEM_INIT

        def run_step(obs_vec):
            buttons, nxt = py_step(obs_vec, state[0])
            state[0] = nxt
            return buttons

        return reset, run_step

    net = CompiledNetwork(Path(checkpoint))

    def reset():
        net.reset()

    def run_step(obs_vec):
        return net.step(obs_vec)

    return reset, run_step


def _eval_one_seed(args):
    seed, max_ticks, opening_delay, checkpoint = args
    env = IcyTowerEnv(seed=seed, max_ticks=max_ticks)
    reset_pol, step_pol = _make_stepper(checkpoint)
    reset_pol()
    snap = env.visible_snapshot()
    t0 = time.time()
    ticks_run = 0
    while not env.done:
        obs = extract_obs(snap)
        if env.ticks < opening_delay:
            btn = (0.0, 0.0, 0.0)
        else:
            btn = step_pol(obs)
        snap = env.step(btn)
        ticks_run += 1
    dt = time.time() - t0
    row = env.summary()
    row["opening_delay"] = opening_delay
    row["ticks_per_sec"] = round(ticks_run / max(dt, 1e-9), 1)
    return row


def _aggregate(rows: list[dict], elapsed: float, checkpoint: str | None) -> dict:
    floors = [r["max_floor"] for r in rows]
    combos = [r["best_combo"] for r in rows]
    scores = [r["score"] for r in rows]
    bounces = [r["wall_bounces"] for r in rows]
    ticks = [r["ticks"] for r in rows]
    return {
        "n_seeds": len(rows),
        "checkpoint": checkpoint or "python",
        "elapsed_sec": round(elapsed, 2),
        "floor_min": min(floors),
        "floor_median": round(statistics.median(floors), 1),
        "floor_mean": round(statistics.mean(floors), 1),
        "floor_max": max(floors),
        "ge_100": sum(1 for f in floors if f >= 100),
        "ge_200": sum(1 for f in floors if f >= 200),
        "ge_300": sum(1 for f in floors if f >= 300),
        "combo_min": min(combos),
        "combo_median": round(statistics.median(combos), 1),
        "combo_mean": round(statistics.mean(combos), 1),
        "combo_max": max(combos),
        "score_median": int(round(statistics.median(scores))),
        "score_mean": int(round(statistics.mean(scores))),
        "score_max": max(scores),
        "wall_bounces_mean": round(statistics.mean(bounces), 1),
        "ticks_mean": round(statistics.mean(ticks), 1),
        "outcomes": dict(Counter(r["outcome"] for r in rows)),
        "per_seed": rows,
    }


def eval_seeds(
    seeds: list[int] | tuple[int, ...],
    *,
    max_ticks: int = 9000,
    opening_delay: int = 0,
    checkpoint: str | None = None,
    jobs: int = 8,
) -> dict:
    t0 = time.time()
    tasks = [(int(s), max_ticks, opening_delay, checkpoint) for s in seeds]
    if jobs <= 1 or len(tasks) == 1:
        rows = [_eval_one_seed(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=min(jobs, len(tasks))) as pool:
            rows = list(pool.map(_eval_one_seed, tasks))
    return _aggregate(rows, time.time() - t0, checkpoint)


def _print_report(tag: str, res: dict, verbose: bool = True) -> None:
    print(
        f"[{tag}] n={res['n_seeds']} ({res['elapsed_sec']}s) | "
        f"floor med={res['floor_median']} mean={res['floor_mean']} min={res['floor_min']} max={res['floor_max']} "
        f"(>=100: {res['ge_100']}/{res['n_seeds']}, >=200: {res['ge_200']}/{res['n_seeds']}, >=300: {res['ge_300']}/{res['n_seeds']}) | "
        f"combo med={res['combo_median']} max={res['combo_max']} | "
        f"score med={res['score_median']:,} max={res['score_max']:,} | "
        f"wb={res['wall_bounces_mean']} {res['outcomes']}"
    )
    if verbose:
        for r in res["per_seed"]:
            print(
                f"  seed={r['seed']:4d} flr={r['max_floor']:3d} combo={r['best_combo']:3d} "
                f"score={r['score']:7,d} wb={r['wall_bounces']:3d} sj={r['super_jumps']:3d} "
                f"spd=L{r['speed_level']} t={r['ticks']:5d} ({r['ticks_per_sec']:5.1f} t/s) {r['outcome']}"
            )


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Evaluate NoGD Icy Tower controller.")
    p.add_argument("--checkpoint", type=Path, default=None, help="Compiled `net` dir (or parent containing zero/patch/net)")
    p.add_argument("--python", action="store_true", help="Run pure-logic Python reference instead of compiled weights")
    p.add_argument("--split", choices=("dev", "test", "all"), default="dev")
    p.add_argument("--seed", type=int, default=None, help="Evaluate a single seed")
    p.add_argument("--max-ticks", type=int, default=9000, help="Max 60 FPS ticks per episode (9000 = 150s)")
    p.add_argument("--opening", type=int, default=0)
    p.add_argument("--delayed", action="store_true", help="Also run delayed opening perturbation tests")
    p.add_argument("--zero-ablation", action="store_true", help="Also run all-zero baseline (`zero/`)")
    p.add_argument("--record-video", type=Path, default=None)
    p.add_argument("--record-gif", type=Path, default=None)
    p.add_argument("--keyframe-png", type=Path, default=None)
    p.add_argument("--video-ticks", type=int, default=4200)
    p.add_argument("--gif-seconds", type=float, default=18.0)
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--brief", action="store_true")
    p.add_argument("--json", action="store_true")
    args = p.parse_args(argv)

    if args.python:
        ckpt_root = DEFAULT_DEST
        net_path = None
    else:
        ckpt_arg = args.checkpoint or DEFAULT_DEST
        if (ckpt_arg / "net").is_dir():
            ckpt_root = ckpt_arg
            net_path = str(ckpt_arg / "net")
        else:
            ckpt_root = ckpt_arg.parent
            net_path = str(ckpt_arg)
        if not Path(net_path).is_dir():
            raise SystemExit(f"Compiled checkpoint not found at {net_path}. Run compile.py first.")

    if args.record_video is not None:
        from render import record_episode
        seed = args.seed if args.seed is not None else TEST_SEEDS[0]
        reset_pol, step_pol = _make_stepper(net_path)
        reset_pol()
        badge = "PYTHON REF (PURE CIRCUIT)" if net_path is None else "NOGD WEIGHTS (0 GD)"
        info = record_episode(
            seed=seed,
            step_fn=step_pol,
            output_mp4=args.record_video,
            output_gif=args.record_gif,
            keyframe_png=args.keyframe_png,
            max_ticks=args.video_ticks,
            badge_text=badge,
            gif_seconds=args.gif_seconds,
        )
        print(json.dumps(info, indent=2))
        return 0

    summary = {}
    if args.seed is not None:
        splits = [(f"SEED {args.seed}", [args.seed])]
    elif args.split == "dev":
        splits = [("DEV", list(DEV_SEEDS))]
    elif args.split == "test":
        splits = [("TEST_SEALED", list(TEST_SEEDS))]
    else:
        splits = [("DEV", list(DEV_SEEDS)), ("TEST_SEALED", list(TEST_SEEDS))]

    if args.zero_ablation and not args.python:
        zero_dir = ckpt_root / "zero"
        all_seeds = [s for _, ss in splits for s in ss]
        z = eval_seeds(all_seeds, max_ticks=min(args.max_ticks, 1200), checkpoint=str(zero_dir), jobs=args.jobs)
        summary["zero_ablation"] = z
        if not args.json:
            _print_report("ZERO-ABLATION", z, verbose=False)

    for label, seeds in splits:
        res = eval_seeds(seeds, max_ticks=args.max_ticks, opening_delay=args.opening, checkpoint=net_path, jobs=args.jobs)
        summary[label.lower()] = res
        if not args.json:
            _print_report(label, res, verbose=not args.brief)

    if args.delayed:
        delayed_seeds = list(TEST_SEEDS[:10]) if args.split != "dev" else list(DEV_SEEDS[:10])
        delayed_out = {}
        for d in DEFAULT_DELAYS:
            dr = eval_seeds(delayed_seeds, max_ticks=args.max_ticks, opening_delay=d, checkpoint=net_path, jobs=args.jobs)
            delayed_out[str(d)] = {k: v for k, v in dr.items() if k != "per_seed"}
            if not args.json:
                _print_report(f"DELAYED d={d}", dr, verbose=False)
        summary["delayed"] = delayed_out

    if args.json:
        print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
