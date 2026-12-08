#!/usr/bin/env python3
"""Verify the compiled NoGD Mario model directly against the headless NES SMB1 sandbox.

Examples:
    # 1. Verify existing compiled checkpoint on all 32 official SMB1 levels + zero-ablation:
    python3 experiments/mario/verify.py

    # 2. Compile fresh from mario/policy.py into all-zero safetensors -> net + full nogd.audit:
    python3 experiments/mario/verify.py --compile --audit

    # 3. Full benchmark suite (zero-ablation + 32/32 official + delayed openings + 60 unseen procgen):
    python3 experiments/mario/verify.py --zero-ablation --delayed --procgen

    # 4. Record a continuous MP4 of the compiled weights beating all 32 levels in a row:
    python3 experiments/mario/verify.py --record-video experiments/mario/local/mario_nogd_32_of_32.mp4
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import ctypes as c
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time

EXPERIMENT_ROOT = Path(__file__).resolve().parent
REPO_ROOT = next(
    (p for p in EXPERIMENT_ROOT.parents if (p / "pyproject.toml").is_file() or (p / "nogd").is_dir()),
    EXPERIMENT_ROOT.parent,
)
for p in (str(EXPERIMENT_ROOT), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from nogd.circuit import CompiledNetwork
from mario.obs import ObsExtractor
from mario.policy import MEM_INIT, decode_mask, step as py_step
from sandbox.scoring import native_outcome
from sandbox.stages import ENGINE, MODE, TASK
from sandbox.starts import boot

MAZE_STAGES = frozenset(("smb1-nes/4-4", "smb1-nes/7-4", "smb1-nes/8-4"))
ALL_32_STAGES = [f"smb1-nes/{w}-{l}" for w in range(1, 9) for l in range(1, 5)]
DEFAULT_DELAYS = (17, 18, 37, 61)


def _default_checkpoint_root() -> Path:
    for cand in (
        EXPERIMENT_ROOT / "local" / "nogd-smb1-v2",
        REPO_ROOT / "experiments" / "mario" / "local" / "nogd-smb1-v2",
    ):
        if (cand / "net").is_dir():
            return cand
    return EXPERIMENT_ROOT / "local" / "nogd-smb1-v2"


def _make_stepper(checkpoint: str | None):
    if checkpoint is None:
        state = [MEM_INIT]

        def reset():
            state[0] = MEM_INIT

        def run_step(obs_vec):
            buttons, nxt = py_step(obs_vec, state[0])
            state[0] = nxt
            return decode_mask(buttons)

        return reset, run_step

    net = CompiledNetwork(Path(checkpoint))

    def reset():
        net.reset()

    def run_step(obs_vec):
        buttons = net.step(obs_vec)
        return decode_mask(buttons)

    return reset, run_step


def _eval_one_stage(args):
    label, opening_delay, checkpoint = args
    console, stage, _ = boot(label)
    obs_ext = ObsExtractor()
    reset_pol, step_pol = _make_stepper(checkpoint)
    reset_pol()

    max_x = 0
    outcome = None
    frame = 0
    try:
        for t in range(100000):
            frame = t
            before = bytes(console.ram)
            if t < opening_delay:
                mask = 0
                obs_ext.read(before)
            else:
                mask = step_pol(obs_ext.read(before))
            console.tick(mask)
            r = console.ram
            if not r[0x774] and r[0x6D] < 0x80:
                cx = int(r[0x6D]) * 256 + int(r[0x86])
                if cx > max_x:
                    max_x = cx
            outcome = native_outcome(before, r, stage)
            if outcome is not None:
                break
        else:
            outcome = "watchdog"
        return {
            "stage": label,
            "outcome": outcome,
            "clear": outcome in ("flag_clear", "axe_clear"),
            "frames": frame + 1,
            "max_x": max_x,
        }
    finally:
        console.close()


def eval_stages(labels: list[str], opening_delay: int = 0, checkpoint: str | None = None, jobs: int = 12) -> dict:
    t0 = time.time()
    tasks = [(lab, opening_delay, checkpoint) for lab in labels]
    with ProcessPoolExecutor(max_workers=min(jobs, len(tasks))) as pool:
        rows = list(pool.map(_eval_one_stage, tasks))
    dt = time.time() - t0
    splits = EXPERIMENT_ROOT / "sandbox" / "splits"
    tr_set = frozenset((splits / "train.txt").read_text().splitlines())
    te_set = frozenset((splits / "test.txt").read_text().splitlines())
    nm_rows = [r for r in rows if r["stage"] not in MAZE_STAGES]
    return {
        "wins": sum(1 for r in rows if r["clear"]),
        "total": len(rows),
        "non_maze_wins": sum(1 for r in nm_rows if r["clear"]),
        "non_maze_total": len(nm_rows),
        "train_wins": sum(1 for r in rows if r["stage"] in tr_set and r["clear"]),
        "train_total": sum(1 for r in rows if r["stage"] in tr_set),
        "test_wins": sum(1 for r in rows if r["stage"] in te_set and r["clear"]),
        "test_total": sum(1 for r in rows if r["stage"] in te_set),
        "opening_delay": opening_delay,
        "checkpoint": checkpoint or "python",
        "outcomes": dict(Counter(r["outcome"] for r in rows)),
        "elapsed_sec": round(dt, 2),
        "per_stage": rows,
    }


def _eval_procgen_bucket(args):
    from sandbox.procgen import (
        capture_stage_pre_init_direct,
        capture_subarea_pre_init,
        generate_athletic_lifts,
        generate_castle_full,
        generate_nes_underground,
        generate_overworld_rich,
        generate_underwater,
        randomize_74_maze_routes,
        write_prg_safe,
    )

    arch, seeds, checkpoint = args
    reset_pol, step_pol = _make_stepper(checkpoint)
    is_sub = arch == "underwater"
    is_maze = arch == "maze74"

    if arch in ("overworld", "underground"):
        pre, st, con = capture_stage_pre_init_direct("smb1-nes/3-1")
        t_addr, e_addr = st.terrain, st.enemies
    elif arch == "athletic":
        pre, st, con = capture_stage_pre_init_direct("smb1-nes/4-3")
        t_addr, e_addr = st.terrain, st.enemies
    elif arch == "castle":
        pre, st, con = capture_stage_pre_init_direct("smb1-nes/1-4")
        t_addr, e_addr = st.terrain, st.enemies
    elif arch == "maze74":
        pre, st, con = capture_stage_pre_init_direct("smb1-nes/7-4")
        t_addr, e_addr = st.terrain, st.enemies
    elif arch == "underwater":
        pre, t_addr, e_addr, st, con = capture_subarea_pre_init("smb1-nes/2-2")
    else:
        raise ValueError(arch)

    sz = len(pre)
    buf = (c.c_ubyte * sz)()
    prg_pages = (c.c_void_p * 32).in_dll(con.lib, "Page")
    rows = []
    try:
        for seed in seeds:
            rng = random.Random(seed)
            c.memmove(buf, pre, sz)
            if not con.lib.retro_unserialize(buf, sz):
                raise RuntimeError("retro_unserialize failed")

            if is_maze:
                randomize_74_maze_routes(rng, prg_pages)
            else:
                npages = rng.randint(8, 10)
                if arch == "overworld":
                    tb, eb = generate_overworld_rich(rng, num_pages=npages)
                elif arch == "underground":
                    tb, eb = generate_nes_underground(rng, num_pages=npages)
                elif arch == "athletic":
                    tb, eb = generate_athletic_lifts(rng, num_pages=npages)
                elif arch == "castle":
                    tb, eb = generate_castle_full(rng, num_pages=npages)
                elif arch == "underwater":
                    tb, eb = generate_underwater(rng, num_pages=min(npages, 9))
                write_prg_safe(prg_pages, t_addr, tb)
                write_prg_safe(prg_pages, e_addr, eb)

            r = con.ram
            if is_sub:
                orig = int(r[0x750])
                for _ in range(450):
                    if r[0x750] != orig and r[ENGINE] == 8 and not r[0x774]:
                        break
                    con.tick(1 << 7)
            else:
                for _ in range(500):
                    if r[MODE] == 1 and r[TASK] == 3 and r[ENGINE] == 8 and not r[0x774]:
                        break
                    con.tick(0)

            obs_ext = ObsExtractor()
            reset_pol()
            outcome = None
            frame = 0
            for t in range(30000):
                frame = t
                before = bytes(r)
                mask = step_pol(obs_ext.read(before))
                con.tick(mask)
                outcome = native_outcome(before, r, st)
                if outcome is not None:
                    break
            else:
                outcome = "watchdog"
            rows.append({
                "arch": arch,
                "seed": seed,
                "outcome": outcome,
                "clear": outcome in ("flag_clear", "axe_clear"),
                "frames": frame + 1,
            })
    finally:
        con.close()
    return arch, rows


def eval_procgen(per_arch: int = 10, base_seed: int = 91000, checkpoint: str | None = None) -> dict:
    t0 = time.time()
    archs = ("overworld", "underground", "athletic", "castle", "underwater", "maze74")
    tasks = [(arch, [base_seed + i * 1000 + k for k in range(per_arch)], checkpoint) for i, arch in enumerate(archs)]
    with ProcessPoolExecutor(max_workers=len(archs)) as pool:
        results = list(pool.map(_eval_procgen_bucket, tasks))
    by_arch = {}
    all_rows = []
    total_wins, total_n = 0, 0
    for arch, rows in results:
        w = sum(1 for r in rows if r["clear"])
        total_wins += w
        total_n += len(rows)
        all_rows.extend(rows)
        by_arch[arch] = {
            "wins": w,
            "total": len(rows),
            "outcomes": dict(Counter(r["outcome"] for r in rows)),
            "rows": rows,
        }
    return {
        "wins": total_wins,
        "total": total_n,
        "checkpoint": checkpoint or "python",
        "elapsed_sec": round(time.time() - t0, 2),
        "by_arch": by_arch,
        "rows": all_rows,
    }


# --------------------------------------------------------------------------- video capture
_FONT5X7 = {
    " ": (0, 0, 0, 0, 0, 0, 0),
    "0": (0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110),
    "1": (0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110),
    "2": (0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111),
    "3": (0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110),
    "4": (0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010),
    "5": (0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110),
    "6": (0b00110, 0b01000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110),
    "7": (0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000),
    "8": (0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110),
    "9": (0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100),
    "A": (0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001),
    "B": (0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110),
    "C": (0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110),
    "D": (0b11100, 0b10010, 0b10001, 0b10001, 0b10001, 0b10010, 0b11100),
    "E": (0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111),
    "G": (0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01110),
    "H": (0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001),
    "I": (0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110),
    "M": (0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001),
    "N": (0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001),
    "O": (0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110),
    "S": (0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110),
    "T": (0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100),
    "W": (0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001),
    "-": (0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000),
    "/": (0b00001, 0b00010, 0b00100, 0b00100, 0b01000, 0b10000, 0b00000),
    "(": (0b00010, 0b00100, 0b01000, 0b01000, 0b01000, 0b00100, 0b00010),
    ")": (0b01000, 0b00100, 0b00010, 0b00010, 0b00010, 0b00100, 0b01000),
    "[": (0b01110, 0b01000, 0b01000, 0b01000, 0b01000, 0b01000, 0b01110),
    "]": (0b01110, 0b00010, 0b00010, 0b00010, 0b00010, 0b00010, 0b01110),
}


def _pack_px(fmt: int, r: int, g: int, b: int) -> bytes:
    if fmt == 0:
        return (((r >> 3) << 10) | ((g >> 3) << 5) | (b >> 3)).to_bytes(2, "little")
    if fmt == 1:
        return bytes((b, g, r, 0))
    if fmt == 2:
        return (((r >> 3) << 11) | ((g >> 2) << 5) | (b >> 3)).to_bytes(2, "little")
    raise ValueError(f"unsupported pixel format: {fmt}")


def _make_banner(fmt: int, width: int, bar_h: int, left_text: str, right_text: str) -> bytes:
    bg = _pack_px(fmt, 16, 20, 30)
    border = _pack_px(fmt, 64, 80, 110)
    fg_left = _pack_px(fmt, 255, 224, 96)
    fg_right = _pack_px(fmt, 180, 235, 255)
    bpp = len(bg)
    buf = bytearray(bg * (width * bar_h))
    row_start = (bar_h - 1) * width * bpp
    buf[row_start : row_start + width * bpp] = border * width

    def draw(text: str, x0: int, y0: int, color: bytes):
        x = x0
        for ch in text.upper():
            glyph = _FONT5X7.get(ch, _FONT5X7[" "])
            for ry, bits in enumerate(glyph):
                py = y0 + ry
                if 0 <= py < bar_h - 1:
                    for rx in range(5):
                        if bits & (1 << (4 - rx)) and 0 <= x + rx < width:
                            off = (py * width + x + rx) * bpp
                            buf[off : off + bpp] = color
            x += 6

    y0 = max(1, (bar_h - 1 - 7) // 2)
    draw(left_text, 6, y0, fg_left)
    draw(right_text, max(6, width - (len(right_text) * 6 - 1) - 6), y0, fg_right)
    return bytes(buf)


def _record_one_clip(args):
    idx, total, label, checkpoint, out_clip = args
    short = label.split("/")[1]
    left_txt = f"SMB1 {short}  [{idx:02d}/{total:02d}]"
    right_txt = "PYTHON REFERENCE" if checkpoint is None else "NOGD WEIGHTS (0 GD)"
    console, stage, _ = boot(label)
    obs_ext = ObsExtractor()
    reset_pol, step_pol = _make_stepper(checkpoint)
    reset_pol()
    pipe = None
    banner = None
    stride = 0

    def on_frame(fmt, width, height, pitch, data):
        nonlocal pipe, banner, stride
        pix, bpp = {0: ("rgb555le", 2), 1: ("bgr0", 4), 2: ("rgb565le", 2)}[fmt]
        if pipe is None:
            stride = width * bpp
            banner = _make_banner(fmt, width, 16, left_txt, right_txt)
            cmd = [
                "ffmpeg", "-v", "error", "-y",
                "-f", "rawvideo", "-pixel_format", pix,
                "-video_size", f"{width}x{height + 16}",
                "-framerate", "60.0988", "-i", "pipe:0",
                "-vf", "scale=iw*2:ih*2:flags=neighbor",
                "-c:v", "libx264", "-preset", "fast", "-crf", "23",
                "-pix_fmt", "yuv420p", str(out_clip),
            ]
            pipe = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        if pitch != stride:
            data = b"".join(data[r * pitch : r * pitch + stride] for r in range(height))
        pipe.stdin.write(banner)
        pipe.stdin.write(data)

    console.video = on_frame
    outcome = None
    frames = 0
    try:
        for t in range(100000):
            frames = t + 1
            before = bytes(console.ram)
            mask = step_pol(obs_ext.read(before))
            console.tick(mask)
            outcome = native_outcome(before, console.ram, stage)
            if outcome is not None:
                break
        if outcome not in ("flag_clear", "axe_clear"):
            raise RuntimeError(f"Stage {label} failed: {outcome} at frame {frames}")
        extra = 360 if short == "8-4" else (220 if outcome == "axe_clear" else 30)
        for _ in range(extra):
            console.tick(0)
    finally:
        console.close()
        if pipe is not None:
            pipe.stdin.close()
            if pipe.wait() != 0:
                raise RuntimeError(f"ffmpeg failed on {label}")
    return {"index": idx, "stage": label, "outcome": outcome, "frames": frames, "clip": str(out_clip)}


def record_all_levels(labels: list[str], checkpoint: str, output: Path, jobs: int = 12) -> dict:
    output.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="mario_nogd_clips_") as tmp:
        tmp_dir = Path(tmp)
        tasks = [
            (i + 1, len(labels), lab, checkpoint, str(tmp_dir / f"{i+1:02d}_{lab.split('/')[1]}.mp4"))
            for i, lab in enumerate(labels)
        ]
        with ProcessPoolExecutor(max_workers=min(jobs, len(tasks))) as pool:
            rows = list(pool.map(_record_one_clip, tasks))
        rows.sort(key=lambda r: r["index"])
        concat_txt = tmp_dir / "concat.txt"
        concat_txt.write_text("".join(f"file '{r['clip']}'\n" for r in rows))
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_txt),
             "-c", "copy", "-movflags", "+faststart", str(output)],
            check=True,
        )
    return {
        "output": str(output),
        "stages_cleared": len(rows),
        "total_frames": sum(r["frames"] for r in rows),
        "size_mb": round(output.stat().st_size / (1024 * 1024), 2),
        "elapsed_sec": round(time.time() - t0, 1),
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Verify compiled NoGD Mario model against the NES SMB1 sandbox.")
    p.add_argument("--checkpoint", type=Path, default=None, help="Path to compiled `net` directory (or parent dir with zero/patch/net)")
    p.add_argument("--python", action="store_true", help="Run uncompiled Python reference policy instead of compiled weights")
    p.add_argument("--compile", action="store_true", help="Compile fresh weights from mario/policy.py into --dest before verifying")
    p.add_argument("--dest", type=Path, default=EXPERIMENT_ROOT / "local" / "nogd-smb1-v2", help="Compile output directory")
    p.add_argument("--audit", action="store_true", help="Run full nogd.audit suite (with --compile)")
    p.add_argument("--zero-ablation", action="store_true", help="Also run all-zero weights (`zero`) against all stages to prove 0/32")
    p.add_argument("--split", choices=("all", "train", "test"), default="all")
    p.add_argument("--stage", default=None, help="Single stage, e.g. 1-1 or smb1-nes/8-4")
    p.add_argument("--opening", type=int, default=0, help="Opening delay in frames (default 0)")
    p.add_argument("--delayed", action="store_true", help="Also run randomized opening delays d in {17, 18, 37, 61}")
    p.add_argument("--procgen", action="store_true", help="Also run 60 unseen procedural SMB1 levels (6 archetypes)")
    p.add_argument("--per-arch", type=int, default=10)
    p.add_argument("--record-video", type=Path, default=None, help="Record all selected stages in order to an MP4")
    p.add_argument("--jobs", type=int, default=12)
    p.add_argument("--json", action="store_true")
    args = p.parse_args(argv)

    if args.compile:
        from mario.compile import main as compile_main
        comp_args = ["--dest", str(args.dest), "--force", "--policy", "mario.policy", "--obs", "mario.obs", "--jobs", str(args.jobs)]
        if args.stage:
            stage_short = args.stage.split("/", 1)[1] if "/" in args.stage else args.stage
            comp_args.extend(["--stages", stage_short])
        if not args.audit:
            comp_args.append("--no-audit")
        rc = compile_main(comp_args)
        if rc != 0:
            return rc
        ckpt_root = args.dest
    else:
        if args.checkpoint is None:
            ckpt_root = _default_checkpoint_root()
        elif (args.checkpoint / "net").is_dir():
            ckpt_root = args.checkpoint
        else:
            ckpt_root = args.checkpoint.parent

    net_path = None if args.python else str(args.checkpoint if (args.checkpoint and not (args.checkpoint / "net").is_dir()) else ckpt_root / "net")
    if net_path is not None and not Path(net_path).is_dir():
        raise SystemExit(f"Compiled checkpoint not found at {net_path}. Run with --compile first.")

    if args.stage:
        labels = [args.stage if "/" in args.stage else f"smb1-nes/{args.stage}"]
    elif args.split == "train":
        labels = (EXPERIMENT_ROOT / "sandbox" / "splits" / "train.txt").read_text().splitlines()
    elif args.split == "test":
        labels = (EXPERIMENT_ROOT / "sandbox" / "splits" / "test.txt").read_text().splitlines()
    else:
        labels = list(ALL_32_STAGES)

    if args.record_video:
        info = record_all_levels(labels, net_path, args.record_video, jobs=args.jobs)
        print(json.dumps(info, indent=2))
        return 0

    summary = {}
    if args.zero_ablation and not args.python:
        zero_dir = ckpt_root / "zero"
        if not zero_dir.is_dir():
            raise SystemExit(f"Zero checkpoint not found at {zero_dir}")
        z = eval_stages(labels, opening_delay=0, checkpoint=str(zero_dir), jobs=args.jobs)
        summary["zero_ablation_live"] = {k: z[k] for k in ("wins", "total", "outcomes", "elapsed_sec", "per_stage")}
        if not args.json:
            print(f"[ZERO-ABLATION] {z['wins']}/{z['total']} clears ({z['elapsed_sec']}s) {z['outcomes']}")

    res = eval_stages(labels, opening_delay=args.opening, checkpoint=net_path, jobs=args.jobs)
    summary["official"] = res
    if not args.json:
        print(f"[OFFICIAL opening={args.opening}] {res['wins']}/{res['total']} "
              f"(non-maze {res['non_maze_wins']}/{res['non_maze_total']}, "
              f"train {res['train_wins']}/{res['train_total']}, "
              f"test {res['test_wins']}/{res['test_total']}) "
              f"in {res['elapsed_sec']}s {res['outcomes']}")
        for row in res["per_stage"]:
            mark = "WIN " if row["clear"] else "FAIL"
            print(f"  [{mark}] {row['stage']:13s} {row['outcome']:10s} frames={row['frames']:5d} max_x={row['max_x']:4d}")

    if args.delayed:
        delayed_res = {}
        d_wins, d_tot = 0, 0
        for d in DEFAULT_DELAYS:
            dr = eval_stages(labels, opening_delay=d, checkpoint=net_path, jobs=args.jobs)
            delayed_res[str(d)] = {k: dr[k] for k in ("wins", "total", "non_maze_wins", "non_maze_total", "outcomes", "elapsed_sec", "per_stage")}
            d_wins += dr["wins"]
            d_tot += dr["total"]
            if not args.json:
                print(f"[DELAYED d={d}] {dr['wins']}/{dr['total']} ({dr['elapsed_sec']}s) {dr['outcomes']}")
        summary["delayed"] = {"wins": d_wins, "total": d_tot, "by_delay": delayed_res}

    if args.procgen:
        pg = eval_procgen(per_arch=args.per_arch, checkpoint=net_path)
        summary["procgen"] = pg
        if not args.json:
            print(f"[PROCGEN] {pg['wins']}/{pg['total']} ({pg['elapsed_sec']}s)")
            for arch, info in pg["by_arch"].items():
                print(f"  {arch:12s}: {info['wins']:2d}/{info['total']:2d} {info['outcomes']}")

    if args.json:
        print(json.dumps(summary, indent=2))

    # Exit non-zero if official opening=0 check fails to clear all selected stages
    if args.opening == 0 and res["wins"] != res["total"]:
        return 1
    if args.zero_ablation and summary.get("zero_ablation_live", {}).get("wins", 0) != 0:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
