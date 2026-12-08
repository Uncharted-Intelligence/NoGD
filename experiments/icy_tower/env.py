"""Faithful, deterministic, exact-dyadic 60 FPS Icy Tower engine.

Authentic mechanics:
  - Slippery horizontal momentum (ground accel/skid/friction, air steering, zero passive air drag)
  - Momentum-boosted super jumps: vy0 = 10.5 + 0.75 * |vx| (1 floor standing -> 4 floors at full speed)
  - Wall bounces: reverses vx with rebound boost and gives a once-per-jump vertical kick (+0.5*|vx|)
    enabling 4-5 floor wall-bounce combo jumps
  - Combo chaining across 2+ floor jumps with 3-second combo timer, score = 10*max_floor + sum(c^2)
  - Accelerating rising camera scroll ("HURRY UP!" speed levels every 30s) starting at floor 5
  - Progressive platform narrowing with altitude + full-width milestone floors every 100 floors
  - Strictly viewport-clipped `visible_snapshot()` with zero seed/global-height/offscreen leakage
"""
from __future__ import annotations

from dataclasses import dataclass
import random

# --------------------------------------------------------------------------- Constants (all exact F32 dyadic)
SHAFT_W = 480.0
VIEW_H = 480.0
FLOOR_H = 80.0

WALL_L = 12.0
WALL_R = 468.0
PLAYER_HW = 12.0
FOOT_HW = 10.0

VX_MAX = 10.0
VY_MAX = 19.5
VY_MIN = -18.0

ACC_GROUND = 0.375       # 3/8 px/f^2
BRAKE_GROUND = 0.625     # 5/8 px/f^2 (icy skid reversal)
FRIC_GROUND = 0.25       # 1/4 px/f^2 (coasting friction)
ACC_AIR = 0.25           # 1/4 px/f^2
GRAV = 0.5               # 1/2 px/f^2

JUMP_BASE = 10.5         # standing jump apex = 115.5 px (1 floor)
JUMP_VX_COEF = 0.75      # 3/4: |vx|=10 -> vy0=18.0 -> apex = 333 px (4 floors)

WALL_KICK_MIN_VX = 4.0
WALL_KICK_MIN_VY = -2.0
WALL_KICK_VX_BOOST = 1.0
WALL_KICK_VY_COEF = 0.5  # up to +5.0 vertical kick -> 5 floors!
WALL_DAMP = 0.5          # damping on non-boost wall taps

CAM_FOLLOW_Y = 200.0     # keeps >= 280 px (3.5 floors) visible ahead
DEATH_MARGIN = 24.0
SCROLL_START_FLOOR = 5
SPEED_STEP_TICKS = 1800  # 30 seconds at 60 FPS
SPEED_TABLE = (0.0, 0.75, 1.25, 1.75, 2.375, 3.0, 3.75)

COMBO_MAX_T = 180        # 3.0 seconds at 60 FPS

# Disjoint seed splits (never tune on TEST_SEEDS!)
DEV_SEEDS = tuple(range(1000, 1020))
TEST_SEEDS = tuple(range(5000, 5030))
assert set(DEV_SEEDS).isdisjoint(set(TEST_SEEDS))


def combo_callout(floors: int) -> str:
    if floors >= 200:
        return "NO WAY!"
    if floors >= 140:
        return "SPLENDID!"
    if floors >= 100:
        return "FANTASTIC!"
    if floors >= 70:
        return "EXTREME!"
    if floors >= 50:
        return "AMAZING!"
    if floors >= 35:
        return "WOW!"
    if floors >= 25:
        return "SUPER!"
    if floors >= 15:
        return "GREAT!"
    if floors >= 7:
        return "SWEET!"
    if floors >= 4:
        return "GOOD!"
    return ""


@dataclass(frozen=True)
class Platform:
    floor: int
    x0: float
    x1: float
    y: float


@dataclass(frozen=True)
class VisibleSnapshot:
    """Strictly screen-visible sensory snapshot (zero seed, zero global Y/floor, zero offscreen platforms)."""

    px: float
    screen_y: float
    vx: float
    vy: float
    grounded: bool
    air_bounced: bool
    scroll_vy: float
    combo_active: bool
    combo_timer: int
    cur_plat_x0: float
    cur_plat_x1: float
    # Strictly platforms with cam_y <= p.y <= cam_y + VIEW_H, ascending y: (x0, x1, dy = p.y - py)
    visible_platforms: tuple


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _width_bounds(floor: int) -> tuple:
    if floor < 100:
        return (136, 224)
    if floor < 200:
        return (112, 184)
    if floor < 300:
        return (96, 152)
    if floor < 400:
        return (80, 128)
    return (72, 112)


class IcyTowerEnv:
    """Deterministic single-player Icy Tower simulation."""

    def __init__(self, seed: int = 1000, *, max_ticks: int = 12000):
        self.seed = int(seed)
        self.max_ticks = int(max_ticks)
        self.reset(self.seed)

    def reset(self, seed: int | None = None) -> VisibleSnapshot:
        if seed is not None:
            self.seed = int(seed)
        self._rng = random.Random(self.seed)
        self._platforms: list[Platform] = [Platform(0, 0.0, SHAFT_W, 0.0)]

        # Player kinematics
        self.px: float = 240.0
        self.py: float = 0.0
        self.vx: float = 0.0
        self.vy: float = 0.0
        self.grounded: bool = True
        self.air_bounced: bool = False
        self.facing: int = 1

        # Floor & progression
        self.cur_floor: int = 0
        self.prev_landed_floor: int = 0
        self.max_floor: int = 0

        # Camera & scroll
        self.cam_y: float = 0.0
        self.scroll_active: bool = False
        self.scroll_ticks: int = 0
        self.speed_level: int = 0
        self.scroll_vy: float = 0.0

        # Combo & score
        self.combo_active: bool = False
        self.combo_floors: int = 0
        self.combo_jumps: int = 0
        self.combo_timer: int = 0
        self.combo_score: int = 0
        self.best_combo: int = 0
        self.combos_completed: int = 0
        self.last_callout: str = ""
        self.last_callout_floors: int = 0
        self.callout_timer: int = 0
        self.hurry_timer: int = 0

        # Visual-only & telemetry counters (never exposed to obs.py!)
        self.ticks: int = 0
        self.done: bool = False
        self.outcome: str = "running"
        self.wall_bounces: int = 0
        self.super_jumps: int = 0
        self.spin_timer: int = 0
        self.trail: list[tuple] = []

        self._ensure_floor(20)
        return self.visible_snapshot()

    def _ensure_floor(self, floor: int) -> None:
        while len(self._platforms) <= floor:
            f = len(self._platforms)
            y = float(f) * FLOOR_H
            if f == 0 or (f % 100 == 0):
                self._platforms.append(Platform(f, 0.0, SHAFT_W, y))
                continue
            prev = self._platforms[-1]
            w_lo, w_hi = _width_bounds(f)
            w = float(self._rng.randrange(w_lo, w_hi + 1, 8))
            max_x0 = int(SHAFT_W - w)

            # Enforce reachability (edge-to-edge gap <= 264px) while encouraging lively zig-zags
            lo_x = max(0, int(prev.x0 - w - 264))
            hi_x = min(max_x0, int(prev.x1 + 264))
            lo_x = ((lo_x + 7) // 8) * 8
            hi_x = (hi_x // 8) * 8
            if lo_x > hi_x:
                lo_x, hi_x = 0, max_x0

            prev_mid = 0.5 * (prev.x0 + prev.x1)
            # Pick candidate avoiding exact vertical stacking when possible
            x0 = float(self._rng.randrange(lo_x, hi_x + 1, 8))
            for _ in range(4):
                cand = float(self._rng.randrange(lo_x, hi_x + 1, 8))
                cand_mid = cand + 0.5 * w
                if abs(cand_mid - prev_mid) >= 56.0:
                    x0 = cand
                    break
            self._platforms.append(Platform(f, x0, x0 + w, y))

    def get_platform(self, floor: int) -> Platform:
        self._ensure_floor(floor)
        return self._platforms[floor]

    def _cash_in_combo(self) -> None:
        if self.combo_active:
            if self.combo_jumps >= 2 and self.combo_floors >= 4:
                self.combo_score += self.combo_floors * self.combo_floors
                self.combos_completed += 1
                if self.combo_floors > self.best_combo:
                    self.best_combo = self.combo_floors
                self.last_callout = combo_callout(self.combo_floors)
                self.last_callout_floors = self.combo_floors
                self.callout_timer = 90
            self.combo_active = False
            self.combo_floors = 0
            self.combo_jumps = 0
            self.combo_timer = 0

    @property
    def score(self) -> int:
        return self.max_floor * 10 + self.combo_score

    def _on_land(self, floor: int) -> None:
        plat = self.get_platform(floor)
        self.py = plat.y
        self.vy = 0.0
        self.grounded = True
        self.air_bounced = False
        self.cur_floor = floor
        if floor > self.max_floor:
            self.max_floor = floor

        delta = floor - self.prev_landed_floor
        if delta >= 2:
            if self.combo_active:
                self.combo_floors += delta
                self.combo_jumps += 1
            else:
                self.combo_active = True
                self.combo_floors = delta
                self.combo_jumps = 1
            self.combo_timer = COMBO_MAX_T
        elif delta != 0:
            self._cash_in_combo()
        self.prev_landed_floor = floor

        if (not self.scroll_active) and self.max_floor >= SCROLL_START_FLOOR:
            self.scroll_active = True
            self.speed_level = 1
            self.scroll_vy = SPEED_TABLE[1]

    def step(self, action) -> VisibleSnapshot:
        """Advance simulation by one 60 FPS frame given `(left, right, jump)`."""
        if self.done:
            return self.visible_snapshot()

        left = 1 if action[0] > 0.5 else 0
        right = 1 if action[1] > 0.5 else 0
        jump = 1 if action[2] > 0.5 else 0
        dir_in = right - left
        if dir_in != 0:
            self.facing = dir_in

        just_jumped = False
        if self.grounded:
            # Ground horizontal momentum
            if dir_in > 0:
                acc = BRAKE_GROUND if self.vx < 0.0 else ACC_GROUND
                self.vx = min(VX_MAX, self.vx + acc)
            elif dir_in < 0:
                acc = BRAKE_GROUND if self.vx > 0.0 else ACC_GROUND
                self.vx = max(-VX_MAX, self.vx - acc)
            else:
                if self.vx > FRIC_GROUND:
                    self.vx -= FRIC_GROUND
                elif self.vx < -FRIC_GROUND:
                    self.vx += FRIC_GROUND
                else:
                    self.vx = 0.0

            if jump:
                speed = abs(self.vx)
                self.vy = min(VY_MAX, JUMP_BASE + JUMP_VX_COEF * speed)
                self.grounded = False
                self.air_bounced = False
                just_jumped = True
                if speed >= 3.0:
                    self.super_jumps += 1
                    self.spin_timer = 22
            else:
                self.px += self.vx
                if self.px <= WALL_L:
                    self.px = WALL_L
                    if self.vx < 0.0:
                        self.vx = 0.0
                elif self.px >= WALL_R:
                    self.px = WALL_R
                    if self.vx > 0.0:
                        self.vx = 0.0
                plat = self.get_platform(self.cur_floor)
                if self.px < plat.x0 - FOOT_HW or self.px > plat.x1 + FOOT_HW:
                    self.grounded = False
                    self.vy = 0.0
                    self.air_bounced = False

        if not self.grounded:
            if not just_jumped:
                if dir_in > 0:
                    self.vx = min(VX_MAX, self.vx + ACC_AIR)
                elif dir_in < 0:
                    self.vx = max(-VX_MAX, self.vx - ACC_AIR)

            prev_y = self.py
            self.px += self.vx
            if self.px <= WALL_L:
                self.px = WALL_L
                if self.vx < 0.0:
                    speed = -self.vx
                    if (not self.air_bounced) and speed >= WALL_KICK_MIN_VX and self.vy > WALL_KICK_MIN_VY:
                        self.air_bounced = True
                        self.vx = min(VX_MAX, speed + WALL_KICK_VX_BOOST)
                        self.vy = min(VY_MAX, self.vy + WALL_KICK_VY_COEF * speed)
                        self.wall_bounces += 1
                        self.spin_timer = 28
                    else:
                        self.vx = max(0.0, speed - WALL_DAMP)
            elif self.px >= WALL_R:
                self.px = WALL_R
                if self.vx > 0.0:
                    speed = self.vx
                    if (not self.air_bounced) and speed >= WALL_KICK_MIN_VX and self.vy > WALL_KICK_MIN_VY:
                        self.air_bounced = True
                        self.vx = -min(VX_MAX, speed + WALL_KICK_VX_BOOST)
                        self.vy = min(VY_MAX, self.vy + WALL_KICK_VY_COEF * speed)
                        self.wall_bounces += 1
                        self.spin_timer = 28
                    else:
                        self.vx = -max(0.0, speed - WALL_DAMP)

            self.py += self.vy
            self.vy = max(VY_MIN, self.vy - GRAV)

            # One-way platform landing when descending (self.py <= prev_y)
            if self.py <= prev_y:
                hi_f = int(prev_y // FLOOR_H)
                lo_f = max(0, int(self.py // FLOOR_H))
                for f in range(hi_f, lo_f - 1, -1):
                    py_f = float(f) * FLOOR_H
                    if self.py <= py_f <= prev_y:
                        plat = self.get_platform(f)
                        if (plat.x0 - FOOT_HW) <= self.px <= (plat.x1 + FOOT_HW):
                            self._on_land(f)
                            break

        # Combo timer decay
        if self.combo_active:
            self.combo_timer -= 1
            if self.combo_timer <= 0:
                self._cash_in_combo()

        # Camera scroll & speed-up
        if self.scroll_active:
            self.scroll_ticks += 1
            new_lvl = min(len(SPEED_TABLE) - 1, 1 + self.scroll_ticks // SPEED_STEP_TICKS)
            if new_lvl > self.speed_level:
                self.speed_level = new_lvl
                self.scroll_vy = SPEED_TABLE[new_lvl]
                self.hurry_timer = 90
            self.cam_y += self.scroll_vy

        if self.py - CAM_FOLLOW_Y > self.cam_y:
            self.cam_y = self.py - CAM_FOLLOW_Y

        # Visual timers
        if self.callout_timer > 0:
            self.callout_timer -= 1
        if self.hurry_timer > 0:
            self.hurry_timer -= 1
        if self.spin_timer > 0:
            self.spin_timer -= 1
        self.trail.append((self.px, self.py, self.combo_active or self.air_bounced))
        if len(self.trail) > 12:
            self.trail.pop(0)

        self.ticks += 1
        if self.py < self.cam_y - DEATH_MARGIN:
            self._cash_in_combo()
            self.done = True
            self.outcome = "fell"
        elif self.ticks >= self.max_ticks:
            self._cash_in_combo()
            self.done = True
            self.outcome = "max_ticks"

        return self.visible_snapshot()

    def visible_snapshot(self) -> VisibleSnapshot:
        """Return strictly screen-clipped observations in [cam_y, cam_y + VIEW_H]."""
        lo_y = self.cam_y
        hi_y = self.cam_y + VIEW_H
        f_lo = max(0, int(lo_y // FLOOR_H))
        f_hi = int(hi_y // FLOOR_H) + 1
        self._ensure_floor(f_hi)

        vis = []
        for f in range(f_lo, f_hi + 1):
            p = self._platforms[f]
            if lo_y <= p.y <= hi_y:
                vis.append((p.x0, p.x1, p.y - self.py))

        if self.grounded:
            cp = self.get_platform(self.cur_floor)
            c_x0, c_x1 = cp.x0, cp.x1
        else:
            c_x0, c_x1 = 0.0, SHAFT_W

        return VisibleSnapshot(
            px=self.px,
            screen_y=_clamp(self.py - self.cam_y, -32.0, VIEW_H),
            vx=self.vx,
            vy=self.vy,
            grounded=self.grounded,
            air_bounced=self.air_bounced,
            scroll_vy=self.scroll_vy,
            combo_active=self.combo_active,
            combo_timer=self.combo_timer,
            cur_plat_x0=c_x0,
            cur_plat_x1=c_x1,
            visible_platforms=tuple(vis[:7]),
        )

    def summary(self) -> dict:
        return {
            "seed": self.seed,
            "outcome": self.outcome,
            "ticks": self.ticks,
            "max_floor": self.max_floor,
            "score": self.score,
            "combo_score": self.combo_score,
            "best_combo": self.best_combo,
            "combos_completed": self.combos_completed,
            "wall_bounces": self.wall_bounces,
            "super_jumps": self.super_jumps,
            "speed_level": self.speed_level,
        }
