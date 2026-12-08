"""Strictly viewport-clipped local observation sensor for real Icy Tower v1.5.1.

Viewport-only observation contract (matching experiments/mario/mario/obs.py):
- Reads ONLY visually observable screen state on the 640x480 viewport:
    * Harold's local position/velocity/grounded state on screen (x in [85, 555],
      screen y in [0, 480], vx, vy, grounded, can_jump).
    * Observable screen scroll rate (px/tick) & visible left-HUD combo meter.
    * Up to 7 visible platforms strictly clipped to the viewport y in [0, 480],
      sorted from top of screen (smallest y) to bottom of screen (largest y).
      Because real Icy Tower spaces floors 80px apart on a 480px screen, 7 slots
      capture 100% of every platform visible on screen with zero offscreen peeking.
    * Trailing unused pad_noise channel (obs[39]) for nogd.audit.check_locality.
- Zero RNG/seed access, zero offscreen platforms, zero global floor index or score.
- Every emitted float is exact dyadic F32 (multiples of 1/16).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import List, Sequence, Tuple

# Real Icy Tower v1.5.1 playfield constants (verified from icytower15.exe)
SCREEN_W = 640.0
SCREEN_H = 480.0
WALL_LEFT = 85.0
WALL_RIGHT = 555.0
PLAYER_HALF_W = 11.0
FLOOR_SPACING = 80.0

MAX_VISIBLE_PLATS = 7
EGO_DIM = 11
PLAT_STRIDE = 4  # (exists, x0, x1, y_scr)
OBS_DIM = EGO_DIM + MAX_VISIBLE_PLATS * PLAT_STRIDE + 1  # 11 + 28 + 1 = 40
PAD_NOISE_IDX = OBS_DIM - 1

FEATURES: Tuple[str, ...] = (
    "px",
    "py",
    "vx",
    "vy",
    "grounded",
    "can_jump",
    "scroll_vy",
    "combo_active",
    "combo_timer",
    "cur_x0",
    "cur_x1",
    *(
        f"p{k}_{field}"
        for k in range(MAX_VISIBLE_PLATS)
        for field in ("exists", "x0", "x1", "y_scr")
    ),
    "pad_noise",
)
FEAT_INDEX = {name: i for i, name in enumerate(FEATURES)}
assert len(FEATURES) == OBS_DIM

# Exact fixed virtual addresses in icytower15.exe (non-PIE PE, base 0x00400000)
ADDR_COLLISION_TYPE = 0x004DD140  # int (2 in Classic Game)
ADDR_LAST_SCROLL = 0x004DD178     # int (pixels scrolled last tick)
ADDR_FALL_COUNT = 0x004DD244      # int (seconds counter for speed ramp)
ADDR_CLOCK_ANGLE = 0x004DD248     # int (ticks mod clock hand)
ADDR_MAP = 0x004F8B18             # Tmap: Tfloor[32] (768B) + int offset (+0x300)
ADDR_MAP_OFFSET = 0x004F8E18      # int (_map.offset)
ADDR_REJUMP = 0x004FDCD8          # int (0 = must release space, nonzero = rejump)
ADDR_PLAYER_ID = 0x004FE518       # int (randomized index into _ply[])
ADDR_PLY_ARRAY = 0x004FF128       # Tplayer* _ply[1000]
ADDR_CYCLE_COUNT = 0x00506938     # int
ADDR_LOGIC_COUNT = 0x00506958     # int (increments at 50 Hz, 0..49)


def _q16(val: float) -> float:
    """Quantize to exact dyadic 1/16 (representable exactly in IEEE-754 F32)."""
    return round(val * 16.0) / 16.0


@dataclass(frozen=True)
class VisiblePlatform:
    """Strictly viewport-visible stone platform (0 <= y_scr <= 480)."""
    x0: float
    x1: float
    y_scr: float


@dataclass(frozen=True)
class ViewportState:
    """Viewport-bounded snapshot (shared by live /proc/mem reader & offline sim)."""
    px: float
    py: float
    vx: float
    vy: float
    grounded: bool
    can_jump: bool
    scroll_vy: float
    combo_active: bool
    combo_timer: float  # [0.0, 1.0], matching visible HUD bar fill
    visible_platforms: Tuple[VisiblePlatform, ...]
    # Non-obs telemetry (strictly for logging/eval — NEVER placed in obs vector!)
    floor: int = 0
    score: int = 0
    best_combo: int = 0
    acc_level: int = 0
    dead: bool = False
    bounce: int = 0
    rotate: int = 0
    map_offset: int = 0


def build_obs(state: ViewportState, pad_noise: float = 0.0) -> List[float]:
    """Convert a strictly viewport-clipped ViewportState into the 40-float obs vector."""
    px = _q16(max(WALL_LEFT, min(WALL_RIGHT, state.px)))
    py = _q16(max(-64.0, min(512.0, state.py)))
    vx = _q16(max(-12.5, min(12.5, state.vx)))
    vy = _q16(max(-26.0, min(14.0, state.vy)))
    grounded = 1.0 if state.grounded else 0.0
    can_jump = 1.0 if (state.grounded and state.can_jump) else 0.0
    scroll_vy = _q16(max(0.0, min(6.0, state.scroll_vy)))
    combo_active = 1.0 if state.combo_active else 0.0
    combo_timer = _q16(max(0.0, min(1.0, state.combo_timer)))

    # Strict viewport clip: only platforms with 0 <= y_scr <= 480
    vis = [
        p for p in state.visible_platforms
        if 0.0 <= p.y_scr <= SCREEN_H
    ]
    # Sort top-to-bottom (ascending screen y: smallest y = highest on screen)
    vis.sort(key=lambda p: p.y_scr)

    # Identify currently supporting platform (purely from visible platforms)
    cur_x0 = WALL_LEFT
    cur_x1 = WALL_RIGHT
    if state.grounded:
        best_dy = 1e9
        for p in vis:
            # Grounded Harold sits at py == y_scr - 1 (allow small tolerance)
            dy = abs((p.y_scr - 1.0) - state.py)
            if dy <= 6.0 and (p.x0 - PLAYER_HALF_W - 2.0) <= state.px <= (p.x1 + PLAYER_HALF_W + 2.0):
                if dy < best_dy:
                    best_dy = dy
                    cur_x0 = max(WALL_LEFT, p.x0)
                    cur_x1 = min(WALL_RIGHT, p.x1)
    cur_x0 = _q16(cur_x0)
    cur_x1 = _q16(cur_x1)

    obs: List[float] = [
        px,
        py,
        vx,
        vy,
        grounded,
        can_jump,
        scroll_vy,
        combo_active,
        combo_timer,
        cur_x0,
        cur_x1,
    ]
    for i in range(MAX_VISIBLE_PLATS):
        if i < len(vis):
            p = vis[i]
            obs.extend([
                1.0,
                _q16(max(WALL_LEFT, p.x0)),
                _q16(min(WALL_RIGHT, p.x1)),
                _q16(p.y_scr),
            ])
        else:
            obs.extend([0.0, 0.0, 0.0, 512.0])

    obs.append(float(pad_noise))
    assert len(obs) == OBS_DIM
    return obs


class RealMemorySensor:
    """Viewport-bounded /proc/<pid>/mem sensor for live icytower15.exe under Wine/box64.

    Tracks visible screen scroll rate purely from consecutive visible screen shifts
    when Harold is below the camera-follow line (py >= 164), matching what a visual
    observer sees on the 640x480 screen.
    """

    def __init__(self, pid: int) -> None:
        self.pid = pid
        self._mem = open(f"/proc/{pid}/mem", "rb", buffering=0)
        self._pptr: int = 0
        self._prev_offset: int = 0
        self._nonfollow_ticks: int = 0
        self._nonfollow_scroll_sum: int = 0
        self._est_scroll_vy: float = 0.0
        self._prev_sig: tuple | None = None

    def close(self) -> None:
        try:
            self._mem.close()
        except Exception:
            pass

    def _rbytes(self, addr: int, n: int) -> bytes:
        self._mem.seek(addr)
        return self._mem.read(n)

    def read_logic_count(self) -> int:
        return struct.unpack("<i", self._rbytes(ADDR_LOGIC_COUNT, 4))[0]

    def read_cycle_count(self) -> int:
        return struct.unpack("<i", self._rbytes(ADDR_CYCLE_COUNT, 4))[0]

    def read_atomic_state(
        self,
        delta_ticks: int = 1,
        max_retries: int = 12,
        skip_if_unchanged: bool = False,
    ) -> ViewportState | None:
        """Read a race-free post-_play() snapshot using cycle_count as a seqlock."""
        import time as _time
        if self._pptr <= 0x10000:
            self.refresh_player_ptr()
        pb = mb = rejump_b = None
        for _ in range(max_retries):
            cc1 = self.read_cycle_count()
            if cc1 != 0:
                _time.sleep(0.0004)
                continue
            pb = self._rbytes(self._pptr, 0x78)
            mb = self._rbytes(ADDR_MAP, 0x304)
            rejump_b = self._rbytes(ADDR_REJUMP, 4)
            cc2 = self.read_cycle_count()
            if cc2 == 0:
                break
            _time.sleep(0.0004)
        if pb is None or mb is None or rejump_b is None:
            return self.read_state(delta_ticks=delta_ticks)
        sig = (pb[:0x28], mb[0x300:0x304])
        if skip_if_unchanged and sig == self._prev_sig:
            return None
        self._prev_sig = sig
        return self._parse_state(pb, mb, rejump_b, delta_ticks=delta_ticks)

    def read_collision_type(self) -> int:
        return struct.unpack("<i", self._rbytes(ADDR_COLLISION_TYPE, 4))[0]

    def refresh_player_ptr(self) -> int:
        pid_idx = struct.unpack("<i", self._rbytes(ADDR_PLAYER_ID, 4))[0]
        if 0 <= pid_idx < 1000:
            pptr = struct.unpack("<I", self._rbytes(ADDR_PLY_ARRAY + 4 * pid_idx, 4))[0]
            if pptr > 0x10000:
                self._pptr = pptr
        return self._pptr

    def reset_scroll_tracker(self) -> None:
        self._prev_offset = 0
        self._nonfollow_ticks = 0
        self._nonfollow_scroll_sum = 0
        self._est_scroll_vy = 0.0
        self._prev_sig = None

    def read_state(self, delta_ticks: int = 1) -> ViewportState:
        if self._pptr <= 0x10000:
            self.refresh_player_ptr()
        pb = self._rbytes(self._pptr, 0x78)
        mb = self._rbytes(ADDR_MAP, 0x304)
        rejump_b = self._rbytes(ADDR_REJUMP, 4)
        self._prev_sig = (pb[:0x28], mb[0x300:0x304])
        return self._parse_state(pb, mb, rejump_b, delta_ticks=delta_ticks)

    def _parse_state(self, pb: bytes, mb: bytes, rejump_b: bytes, delta_ticks: int = 1) -> ViewportState:
        x, y, sx, sy, _max_s = struct.unpack_from("<5d", pb, 0x00)
        (
            level,
            score,
            best_combo,
            status,
            jump_key,
            _frame,
            in_combo,
            acc_level,
            _acc_jumps,
            dead,
            rotate,
        ) = struct.unpack_from("<11i", pb, 0x28)
        bounce = struct.unpack_from("<i", pb, 0x60)[0]
        rejump = struct.unpack("<i", rejump_b)[0]

        offset = struct.unpack_from("<i", mb, 0x300)[0]
        mod16 = offset & 15

        # Estimate base rising scroll speed purely from visible screen motion
        # when Harold is below camera-follow threshold (y >= 164)
        if offset <= 100:
            self._est_scroll_vy = 0.0
            self._nonfollow_ticks = 0
            self._nonfollow_scroll_sum = 0
        else:
            if self._est_scroll_vy < 0.5:
                self._est_scroll_vy = 0.5
            doff = offset - self._prev_offset
            dt = max(1, int(delta_ticks))
            if dt == 1 and 0 <= doff <= 6 and y >= 164.0 and dead == 0:
                self._nonfollow_ticks += 1
                self._nonfollow_scroll_sum += doff
                if self._nonfollow_ticks >= 10:
                    avg = self._nonfollow_scroll_sum / float(self._nonfollow_ticks)
                    # Real game scroll levels are 0.5, 1.0, 2.0, 3.0, 4.0, 5.0
                    snapped = 0.5 if avg < 0.75 else float(min(5, max(1, round(avg))))
                    if snapped >= 0.5:
                        self._est_scroll_vy = min(5.0, max(self._est_scroll_vy, snapped))
                    self._nonfollow_ticks = 0
                    self._nonfollow_scroll_sum = 0
        self._prev_offset = offset

        # Extract strictly viewport-visible platforms (0 <= y_scr <= 480)
        vis: List[VisiblePlatform] = []
        for r in range(32):
            empty, start_tile, end_tile, _flv, _sign, _tiles = struct.unpack_from("<6i", mb, r * 24)
            if empty == 0:
                y_scr = float((29 - r) * 16 + mod16)
                if 0.0 <= y_scr <= SCREEN_H:
                    x0 = float(start_tile * 16 - 2)
                    x1 = float(end_tile * 16 + 17)
                    vis.append(VisiblePlatform(x0=x0, x1=x1, y_scr=y_scr))

        return ViewportState(
            px=float(x),
            py=float(y),
            vx=float(sx),
            vy=float(sy),
            grounded=(status == 0),
            can_jump=(status == 0 and (rejump != 0 or jump_key == 0)),
            scroll_vy=self._est_scroll_vy,
            combo_active=(in_combo > 0),
            combo_timer=min(1.0, max(0.0, in_combo / 100.0)),
            visible_platforms=tuple(vis),
            floor=int(level),
            score=int(score),
            best_combo=int(best_combo),
            acc_level=int(acc_level),
            dead=(dead != 0),
            bounce=int(bounce),
            rotate=int(rotate),
            map_offset=int(offset),
        )
