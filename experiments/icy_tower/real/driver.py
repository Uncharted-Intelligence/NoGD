#!/usr/bin/env python3
"""Live real-game driver & recorder for authentic Icy Tower v1.5.1 (icytower15.exe).

ZERO Python decision code at inference:
- Does NOT import policy.py.
- Loads ONLY exported nogd.circuit weights (`CompiledNetwork(weights_dir)`).
- Reads strictly viewport-clipped visible state via `RealMemorySensor` + `build_obs`.
- Sends real Left / Right / Space keyboard inputs to `icytower15.exe` via X11 XTest.
- Optionally records crisp 50 FPS video via `ffmpeg -f x11grab` and saves real-game
  observation trajectories for `nogd.audit.check_lockstep(..., tol=0.0)`.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Dict, List, Optional

from PIL import Image
from Xlib import X, XK, display
from Xlib.ext import xtest

_REAL_ROOT = Path(__file__).resolve().parent
_EXP_ROOT = _REAL_ROOT.parent
_REPO_ROOT = _EXP_ROOT.parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from nogd.circuit import CompiledNetwork
from experiments.icy_tower.real.obs import RealMemorySensor, build_obs


def _find_icytower_pid(timeout: float = 15.0) -> int:
    t0 = time.time()
    while time.time() - t0 < timeout:
        for d in os.listdir("/proc"):
            if not d.isdigit():
                continue
            try:
                cmd = open(f"/proc/{d}/cmdline", "rb").read().decode("latin1").replace("\x00", " ").strip()
                low = cmd.lower()
                if "icytower15.exe" in low and "explorer" not in low and "python" not in low:
                    return int(d)
            except Exception:
                continue
        time.sleep(0.2)
    raise RuntimeError("Could not find live icytower15.exe PID in /proc")


def _wait_menu_ready(disp_str: str, timeout: float = 25.0) -> bool:
    """Wait until main menu (or welcome popup) is rendered. Returns True if welcome popup is shown."""
    import tempfile
    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="icy-boot-") as tmp:
        chk = os.path.join(tmp, "boot_chk.png")
        while time.time() - t0 < timeout:
            subprocess.run(["scrot", "-o", chk], env={"DISPLAY": disp_str}, check=False)
            if os.path.exists(chk):
                try:
                    im = Image.open(chk)
                    p_popup = sum(im.getpixel((250, 250))[:3]) / 3.0
                    p_menu = sum(im.getpixel((450, 350))[:3]) / 3.0
                    if p_popup > 235:
                        return True
                    if p_menu > 140:
                        return False
                except Exception:
                    pass
            time.sleep(0.35)
    raise RuntimeError("Timed out waiting for Icy Tower menu screen")


def _focus_game(disp: display.Display, disp_str: str) -> None:
    try:
        wids = subprocess.check_output(
            ["xdotool", "search", "--name", "Wine Desktop"],
            env={"DISPLAY": disp_str},
            text=True,
        ).split()
        for w in wids:
            subprocess.run(["xdotool", "windowactivate", "--sync", w], env={"DISPLAY": disp_str}, check=False)
    except Exception:
        pass
    disp.screen().root.warp_pointer(320, 250)
    disp.sync()
    xtest.fake_input(disp, X.ButtonPress, 1)
    disp.sync()
    time.sleep(0.05)
    xtest.fake_input(disp, X.ButtonRelease, 1)
    disp.sync()
    time.sleep(0.15)


class KeyDriver:
    """Stateful XTest key driver emitting events only on state changes."""

    def __init__(self, disp: display.Display) -> None:
        self.disp = disp
        self.kc = {
            "left": disp.keysym_to_keycode(XK.string_to_keysym("Left")),
            "right": disp.keysym_to_keycode(XK.string_to_keysym("Right")),
            "jump": disp.keysym_to_keycode(XK.string_to_keysym("space")),
            "return": disp.keysym_to_keycode(XK.string_to_keysym("Return")),
            "escape": disp.keysym_to_keycode(XK.string_to_keysym("Escape")),
        }
        self.held = {"left": False, "right": False, "jump": False}

    def tap(self, name: str, hold: float = 0.07, wait: float = 0.35) -> None:
        code = self.kc[name]
        xtest.fake_input(self.disp, X.KeyPress, code)
        self.disp.sync()
        time.sleep(hold)
        xtest.fake_input(self.disp, X.KeyRelease, code)
        self.disp.sync()
        time.sleep(wait)

    def set_controls(self, left: bool, right: bool, jump: bool) -> None:
        desired = {"left": left, "right": right, "jump": jump}
        changed = False
        # Release before press when switching directions
        for k, want in desired.items():
            if not want and self.held[k]:
                xtest.fake_input(self.disp, X.KeyRelease, self.kc[k])
                self.held[k] = False
                changed = True
        for k, want in desired.items():
            if want and not self.held[k]:
                xtest.fake_input(self.disp, X.KeyPress, self.kc[k])
                self.held[k] = True
                changed = True
        if changed:
            self.disp.sync()

    def release_all(self) -> None:
        self.set_controls(False, False, False)


def _enter_classic_game(sensor: RealMemorySensor, keys: KeyDriver, first_boot: bool, has_popup: bool = False) -> None:
    if first_boot:
        if has_popup:
            keys.tap("escape", hold=0.07, wait=0.45)
        for _ in range(8):
            if sensor.read_collision_type() == 2 and sensor.refresh_player_ptr() > 0x10000:
                st = sensor.read_state()
                if not st.dead and 100.0 <= st.px <= 500.0 and 300.0 <= st.py <= 450.0:
                    return
            keys.tap("return", hold=0.07, wait=0.45)
        raise RuntimeError("Failed to enter CLASSIC GAME from title screen")
    else:
        # From Game Over / High Score Initials screen: submit initials (if prompted) and restart!
        for _ in range(12):
            st = sensor.read_state()
            if not st.dead and st.floor == 0 and st.map_offset == 0 and st.score == 0:
                return
            keys.tap("return", hold=0.07, wait=0.4)
            st = sensor.read_state()
            if not st.dead and st.floor == 0 and st.map_offset == 0 and st.score == 0:
                return
            keys.tap("jump", hold=0.07, wait=0.4)
        raise RuntimeError("Failed to restart fresh Classic Game from Game Over screen")


def _start_recorder(disp_str: str, out_mp4: Path) -> subprocess.Popen:
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel", "error",
        "-f", "x11grab",
        "-framerate", "50",
        "-video_size", "640x480",
        "-i", disp_str,
        "-c:v", "libx264",
        "-preset", "ultrafast",
        "-crf", "14",
        "-pix_fmt", "yuv420p",
        str(out_mp4),
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _stop_recorder(proc: Optional[subprocess.Popen]) -> None:
    if proc is None:
        return
    try:
        proc.send_signal(signal.SIGINT)
        proc.wait(timeout=8.0)
    except Exception:
        try:
            proc.kill()
            proc.wait(timeout=3.0)
        except Exception:
            pass


def play_one_game(
    net: CompiledNetwork,
    sensor: RealMemorySensor,
    keys: KeyDriver,
    disp_str: str,
    max_seconds: float,
    record_path: Optional[Path] = None,
    save_obs_traj: bool = False,
) -> Dict:
    net.reset()
    sensor.reset_scroll_tracker()
    keys.release_all()

    rec_proc = _start_recorder(disp_str, record_path) if record_path else None
    if rec_proc is not None:
        time.sleep(0.15)  # let ffmpeg grab initial frame cleanly

    t_start = time.time()
    last_lcnt = sensor.read_logic_count()
    last_tick_wall = t_start
    ticks_served = 0
    ticks_missed = 0
    step_ms: List[float] = []
    max_floor = 0
    max_combo_score = 0
    best_combo = 0
    wall_bounces = 0
    prev_bounce = 0
    obs_traj: List[List[float]] = []
    dead = False
    death_time: Optional[float] = None
    last_print = t_start

    try:
        while True:
            now = time.time()
            if now - t_start >= max_seconds:
                break
            if death_time is not None and (now - death_time) >= 2.2:
                break

            lcnt = sensor.read_logic_count()
            ccnt = sensor.read_cycle_count()
            if lcnt == last_lcnt or ccnt != 0:
                # On Game Over / High Score screen, _logic_count may pause — still poll dead flag!
                if now - last_tick_wall >= 0.25:
                    st_chk = sensor.read_atomic_state()
                    if st_chk is not None and st_chk.dead and death_time is None:
                        dead = True
                        keys.release_all()
                        death_time = now
                time.sleep(0.0008)
                continue

            # Ignore 1 Hz FPS-counter reset (lcnt -> 0) if _play() did not advance state
            is_fps_reset = (lcnt == 0 and last_lcnt < 45 and ticks_served > 0)
            delta = 1 if is_fps_reset else ((lcnt - last_lcnt) % 50)
            st = sensor.read_atomic_state(delta_ticks=delta, skip_if_unchanged=is_fps_reset)
            if st is None:
                last_lcnt = lcnt
                continue

            if delta > 1 and ticks_served > 0:
                ticks_missed += (delta - 1)
            last_lcnt = lcnt
            last_tick_wall = now
            if st.floor > max_floor:
                max_floor = st.floor
            if st.score > max_combo_score:
                max_combo_score = st.score
            if st.best_combo > best_combo:
                best_combo = st.best_combo
            if st.acc_level > best_combo and st.combo_active:
                best_combo = max(best_combo, st.acc_level)
            if st.bounce != 0 and st.bounce != prev_bounce:
                wall_bounces += 1
            prev_bounce = st.bounce

            if st.dead:
                dead = True
                keys.release_all()
                if death_time is None:
                    death_time = now
                continue

            obs = build_obs(st)
            if save_obs_traj:
                obs_traj.append(obs)

            ts0 = time.perf_counter()
            out = net.step(obs)
            step_ms.append((time.perf_counter() - ts0) * 1000.0)
            ticks_served += 1

            keys.set_controls(
                left=bool(out[0] > 0.5),
                right=bool(out[1] > 0.5),
                jump=bool(out[2] > 0.5),
            )

            if now - last_print >= 5.0:
                last_print = now
                avg_ms = sum(step_ms[-100:]) / max(1, len(step_ms[-100:]))
                hud_sc = max_combo_score + max_floor * 10
                print(
                    f"  [live t={now - t_start:5.1f}s] floor={st.floor:3d} (max={max_floor:3d}) "
                    f"hud_score={hud_sc:5d} combo={st.acc_level:2d}/{best_combo:2d} "
                    f"x={st.px:5.1f} y={st.py:5.1f} vx={st.vx:5.1f} sv={st.scroll_vy:.1f} "
                    f"net={avg_ms:.2f}ms missed={ticks_missed}",
                    flush=True,
                )
    finally:
        keys.release_all()
        if rec_proc is not None:
            time.sleep(0.25)
            _stop_recorder(rec_proc)

    # Read final state after game over settles (final combo may have just cashed out!)
    time.sleep(0.3)
    st_end = sensor.read_state()
    max_floor = max(max_floor, st_end.floor)
    max_combo_score = max(max_combo_score, st_end.score)
    best_combo = max(best_combo, st_end.best_combo)
    hud_score = max_combo_score + max_floor * 10

    elapsed = time.time() - t_start
    step_ms_sorted = sorted(step_ms)
    p50 = step_ms_sorted[len(step_ms_sorted) // 2] if step_ms_sorted else 0.0
    p95 = step_ms_sorted[int(0.95 * len(step_ms_sorted))] if step_ms_sorted else 0.0

    return {
        "max_floor": int(max_floor),
        "score": int(hud_score),
        "combo_bonus_score": int(max_combo_score),
        "best_combo": int(best_combo),
        "wall_bounces": int(wall_bounces),
        "dead": bool(dead),
        "elapsed_sec": round(elapsed, 2),
        "ticks_served": int(ticks_served),
        "ticks_missed": int(ticks_missed),
        "net_p50_ms": round(p50, 2),
        "net_p95_ms": round(p95, 2),
        "compiled_hz_p50": round(1000.0 / max(p50, 1e-6), 1) if p50 > 0 else 0.0,
        "video": str(record_path) if record_path else None,
        "obs_traj": obs_traj if save_obs_traj else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Run compiled NoGD weights live on real Icy Tower v1.5.1")
    ap.add_argument("--weights", type=Path, required=True, help="Path to CompiledNetwork dir (net or zero)")
    ap.add_argument("--display", default=":99")
    ap.add_argument("--games", type=int, default=1)
    ap.add_argument("--max-seconds", type=float, default=120.0)
    ap.add_argument("--record-dir", type=Path, default=None)
    ap.add_argument("--save-summary", type=Path, default=None)
    ap.add_argument("--save-obs-traj", type=Path, default=None)
    args = ap.parse_args()

    print(f"Loading compiled NoGD weights from: {args.weights}", flush=True)
    net = CompiledNetwork(args.weights)
    print(f"Loaded CompiledNetwork ({args.weights.name}). Waiting for real Icy Tower v1.5.1...", flush=True)

    has_popup = _wait_menu_ready(args.display)
    pid = _find_icytower_pid()
    print(f"Attached to real icytower15.exe (PID={pid}, welcome_popup={has_popup})", flush=True)

    disp = display.Display(args.display)
    _focus_game(disp, args.display)
    sensor = RealMemorySensor(pid)
    keys = KeyDriver(disp)

    results = []
    saved_trajs = []
    try:
        for g_idx in range(args.games):
            print(f"\n=== Starting Real Icy Tower v1.5.1 Game {g_idx + 1}/{args.games} ===", flush=True)
            _enter_classic_game(sensor, keys, first_boot=(g_idx == 0), has_popup=has_popup)
            rec_path = (args.record_dir / f"real_game_{g_idx + 1}.mp4") if args.record_dir else None
            res = play_one_game(
                net=net,
                sensor=sensor,
                keys=keys,
                disp_str=args.display,
                max_seconds=args.max_seconds,
                record_path=rec_path,
                save_obs_traj=(args.save_obs_traj is not None),
            )
            obs_tr = res.pop("obs_traj", None)
            if obs_tr:
                saved_trajs.append(obs_tr)
            results.append(res)
            print(f"Game {g_idx + 1} finished: {json.dumps(res)}", flush=True)
            # Wait briefly for Game Over overlay to settle before restarting next game
            if g_idx + 1 < args.games:
                time.sleep(1.5)
    finally:
        keys.release_all()
        sensor.close()

    if args.save_obs_traj and saved_trajs:
        args.save_obs_traj.parent.mkdir(parents=True, exist_ok=True)
        args.save_obs_traj.write_text(json.dumps(saved_trajs))
        print(f"Saved {len(saved_trajs)} live trajectories ({sum(len(t) for t in saved_trajs)} ticks) -> {args.save_obs_traj}", flush=True)

    summary = {
        "weights": str(args.weights),
        "games": results,
        "best_floor": max((r["max_floor"] for r in results), default=0),
        "best_score": max((r["score"] for r in results), default=0),
        "best_combo": max((r["best_combo"] for r in results), default=0),
    }
    if args.save_summary:
        args.save_summary.parent.mkdir(parents=True, exist_ok=True)
        args.save_summary.write_text(json.dumps(summary, indent=2) + "\n")
    print("\nFINAL SUMMARY:", json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
