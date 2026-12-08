"""Exact offline calibration simulator for real Icy Tower v1.5.1 (50 Hz).

Matches the exact physics reverse-engineered from icytower15.exe:
- Horizontal input (_handle_player_input):
    * Left against vx > 0: vx = vx * 0.7 - 0.3; else vx -= 0.3
    * Right against vx < 0: vx = vx * 0.7 + 0.3; else vx += 0.3
    * Neutral: vx *= 0.9
- Jump (_jump_player, collision_type=2 -> max_speed=12.2):
    * status == 0 and jump_key == 0 -> status = 1, vy = -max(12.2, 2.0 * |vx|)
    * jump_key locked (-1) until space released (rejump=0 default)
- Update (_update_player):
    * clamp vy in [-100.0, 12.2], clamp vx in [-12.2, 12.2]
    * x += vx, y += vy
    * wall bounce at x < 85.0 or x > 555.0 -> clamp, vx *= -0.9, bounce = +-20 if |vx|>4
    * if status != 0: vy += 0.8; if status == 1 and vy > 0: status = 2
- Camera follow & scroll (_play):
    * y < 160 -> +1..+13 px/tick smooth camera follow
    * offset > 100 -> base rising scroll 0.5 px/tick, stepping to 1,2,3,4,5 every 30s (1500 ticks)
- Collision (_handle_player_collision_vector):
    * hitbox half-width 11 px ([x-11, x+11])
    * platforms every 80 px, x0 = start_tile*16 - 2, x1 = end_tile*16 + 17
    * landing when status in (2, 3) and falling segment crosses platform top y_scr
- Combo (_play):
    * multi-floor landing (dfloor >= 2) sets in_combo = 100 ticks; expires -> score += acc_level^2
    * death when y > 540.0

Used strictly for fast offline policy calibration, dev/test sweeps, and nogd.audit
tests; real deployment runs the compiled weights directly against icytower15.exe.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .obs import (
    FLOOR_SPACING,
    PLAYER_HALF_W,
    SCREEN_H,
    WALL_LEFT,
    WALL_RIGHT,
    ViewportState,
    VisiblePlatform,
)

MAX_SPEED = 12.2
GRAVITY = 0.8
ACCEL = 0.3
BRAKE_MULT = 0.7
COAST_MULT = 0.9
WALL_BOUNCE_MULT = -0.9

DEV_SEEDS = tuple(range(2000, 2020))
TEST_SEEDS = tuple(range(6000, 6030))


@dataclass
class _FloorEntry:
    floor_idx: int
    x0: float
    x1: float
    world_y: float  # world y increases going UP (floor k at world_y = k * 80)


class RealIcyTowerSim:
    """Faithful 50 Hz replica of Icy Tower v1.5.1 Classic Game."""

    def __init__(self, seed: int = 2000, rejump: bool = False) -> None:
        self.seed = seed
        self.rejump = rejump
        self.rng = random.Random(seed)
        self.reset(seed)

    def reset(self, seed: Optional[int] = None) -> ViewportState:
        if seed is not None:
            self.seed = seed
        self.rng = random.Random(self.seed)

        # World coordinates: floor 0 sits at y_scr = 432 when map_offset = 0
        # For any floor k: y_scr = 432 - k * 80 + map_offset
        self.map_offset: int = 0
        self.scroll_level: int = 0  # 0 => 0.5 px/tick; 1..5 => 1..5 px/tick
        self.tick: int = 0
        self.scroll_active_ticks: int = 0
        self.parity: int = 0

        self.x: float = 200.0
        self.y: float = 431.0
        self.vx: float = 0.0
        self.vy: float = 0.0
        self.status: int = 0  # 0=ground, 1=rising, 2=falling, 3=walked off
        self.jump_key: int = 0
        self.rotate: int = 0
        self.bounce: int = 0
        self.dead: bool = False

        self.floor: int = 0
        self.max_floor: int = 0
        self.score: int = 0
        self.in_combo: int = 0
        self.acc_level: int = 0
        self.acc_jumps: int = 0
        self.best_combo: int = 0
        self.wall_bounces: int = 0

        self._floors: Dict[int, _FloorEntry] = {}
        self._gen_up_to(20)
        return self.snapshot()

    def _gen_floor(self, k: int) -> _FloorEntry:
        if k == 0 or (k % 100 == 0 and k <= 1000) or (k % 500 == 0):
            return _FloorEntry(k, -2.0, 657.0, float(k) * FLOOR_SPACING)
        # Match _add_floor width shrinking from disassembly (0x4169d3)
        raw_level = k * 5 + 1
        if raw_level <= 2999:  # floors 1..599
            denom = int(300.0 - raw_level / 5.0)
            span = max(1.0, (10.0 * 300.0) / max(1.0, float(denom)) if False else (float(denom) / 300.0) * 10.0)
            if span > 1.0:
                width_tiles = 6 + self.rng.randrange(int(span))
            else:
                width_tiles = 6
        elif raw_level <= 5004:
            width_tiles = 6
        elif raw_level <= 7504:
            width_tiles = 5
        elif raw_level <= 10004:
            width_tiles = 4
        else:
            width_tiles = 3
        max_start = max(1, 30 - width_tiles)
        start_tile = 5 + self.rng.randrange(max_start)
        end_tile = start_tile + width_tiles
        x0 = float(start_tile * 16 - 2)
        x1 = float(end_tile * 16 + 17)
        return _FloorEntry(k, x0, x1, float(k) * FLOOR_SPACING)

    def _gen_up_to(self, target_floor: int) -> None:
        cur_max = max(self._floors.keys(), default=-1)
        for k in range(cur_max + 1, target_floor + 1):
            self._floors[k] = self._gen_floor(k)

    def _floor_y_scr(self, k: int) -> float:
        return 432.0 - float(k) * FLOOR_SPACING + float(self.map_offset)

    def _base_scroll_vy(self) -> float:
        if self.map_offset <= 100:
            return 0.0
        return 0.5 if self.scroll_level == 0 else float(self.scroll_level)

    def snapshot(self) -> ViewportState:
        top_k = max(0, int((self.map_offset + 520) // int(FLOOR_SPACING)) + 2)
        self._gen_up_to(top_k)
        bot_k = max(0, int((self.map_offset - 80) // int(FLOOR_SPACING)) - 1)
        vis: List[VisiblePlatform] = []
        for k in range(bot_k, top_k + 1):
            fe = self._floors[k]
            ys = self._floor_y_scr(k)
            if 0.0 <= ys <= SCREEN_H:
                vis.append(VisiblePlatform(x0=fe.x0, x1=fe.x1, y_scr=ys))
        return ViewportState(
            px=self.x,
            py=self.y,
            vx=self.vx,
            vy=self.vy,
            grounded=(self.status == 0),
            can_jump=(self.status == 0 and (self.rejump or self.jump_key == 0)),
            scroll_vy=self._base_scroll_vy(),
            combo_active=(self.in_combo > 0),
            combo_timer=min(1.0, max(0.0, self.in_combo / 100.0)),
            visible_platforms=tuple(vis),
            floor=self.floor,
            score=self.score,
            best_combo=self.best_combo,
            acc_level=self.acc_level,
            dead=self.dead,
            bounce=self.bounce,
            rotate=self.rotate,
            map_offset=self.map_offset,
        )

    def step(self, left: int, right: int, jump: int) -> ViewportState:
        if self.dead:
            return self.snapshot()

        self.tick += 1
        prev_x = self.x
        prev_y = self.y

        # 1. _handle_player_input (Left has precedence over Right as in real exe)
        if left:
            if self.vx > 0.0:
                self.vx *= BRAKE_MULT
            self.vx -= ACCEL
        elif right:
            if self.vx < 0.0:
                self.vx *= BRAKE_MULT
            self.vx += ACCEL
        else:
            self.vx *= COAST_MULT

        if self.rejump:
            if jump and self.status == 0:
                self._do_jump()
        else:
            if jump and self.jump_key == 0 and self.status == 0:
                self._do_jump()
                self.jump_key = -1
            if not jump:
                self.jump_key = 0

        # 2. _update_player
        if self.vy < -100.0:
            self.vy = -100.0
        elif self.vy > MAX_SPEED:
            self.vy = MAX_SPEED
        if self.vx < -MAX_SPEED:
            self.vx = -MAX_SPEED
        elif self.vx > MAX_SPEED:
            self.vx = MAX_SPEED

        self.x += self.vx
        self.y += self.vy
        if self.y > 1000.0:
            self.y = 1000.0

        if self.x > WALL_RIGHT:
            self.x = WALL_RIGHT
            self.vx *= WALL_BOUNCE_MULT
            if abs(self.vx) > 4.0:
                self.bounce = -20
                self.wall_bounces += 1
        elif self.x < WALL_LEFT:
            self.x = WALL_LEFT
            self.vx *= WALL_BOUNCE_MULT
            if abs(self.vx) > 4.0:
                self.bounce = 20
                self.wall_bounces += 1

        if self.status != 0:
            self.vy += GRAVITY
            if self.status == 1 and self.vy > 0.0:
                self.status = 2

        # 3. Camera follow & base rising scroll (_play)
        scroll_px = 0
        if self.y < 160.0:
            scroll_px = 1
            if self.y < 140.0:
                scroll_px = 2
            if self.y < 120.0:
                scroll_px += 1
            if self.y < 100.0:
                scroll_px += 1
            if self.y < 80.0:
                scroll_px += 1
            if self.y < 60.0:
                scroll_px += 1
            if self.y < 40.0:
                scroll_px += 2
            if self.y < 20.0:
                scroll_px += 2
            if self.y < 0.0:
                scroll_px += 3

        if self.map_offset > 100:
            self.scroll_active_ticks += 1
            # Speed escalates every 30s (1500 ticks) up to level 5
            self.scroll_level = min(5, self.scroll_active_ticks // 1500)
            if self.scroll_level == 0:
                self.parity ^= 1
                if self.parity:
                    scroll_px += 1
            else:
                scroll_px += self.scroll_level

        if scroll_px > 0:
            self.map_offset += scroll_px
            self.y += float(scroll_px)
            prev_y += float(scroll_px)

        # 4. _handle_player_collision_vector
        top_k = max(0, int((self.map_offset + 520) // int(FLOOR_SPACING)) + 2)
        self._gen_up_to(top_k)
        bot_k = max(0, int((self.map_offset - 80) // int(FLOOR_SPACING)) - 1)

        if self.status == 0:
            # Verify still supported by current platform
            fe = self._floors[self.floor]
            if not ((self.x + PLAYER_HALF_W >= fe.x0) and (self.x - PLAYER_HALF_W <= fe.x1)):
                self.status = 3
        elif self.status in (2, 3):
            # Check crossing any visible platform top (from highest y_scr crossed)
            landed_k = None
            landed_ys = None
            for k in range(top_k, bot_k - 1, -1):
                fe = self._floors[k]
                ys = self._floor_y_scr(k)
                # Real icytower15.exe deletes platforms from _map once they scroll past y_scr > 480
                if ys > SCREEN_H:
                    continue
                if prev_y <= ys and (self.y + 1.0) >= ys:
                    # Interpolate x at crossing
                    denom = (self.y + 1.0) - prev_y
                    t = 0.0 if denom <= 1e-6 else (ys - prev_y) / denom
                    t = max(0.0, min(1.0, t))
                    xc = prev_x + t * (self.x - prev_x)
                    if (xc + PLAYER_HALF_W >= fe.x0) and (xc - PLAYER_HALF_W <= fe.x1):
                        landed_k = k
                        landed_ys = ys
                        break
            if landed_k is not None and landed_ys is not None:
                self.status = 0
                self.vy = 0.0
                self.y = landed_ys - 1.0
                self.rotate = 0
                df = landed_k - self.floor
                self.floor = landed_k
                if self.floor > self.max_floor:
                    self.score += (self.floor - self.max_floor) * 10
                    self.max_floor = self.floor
                if df >= 2:
                    if self.in_combo > 0:
                        self.acc_level += df
                        self.acc_jumps += 1
                    else:
                        self.acc_level = df
                        self.acc_jumps = 1
                    self.in_combo = 100
                elif df == 1 or df < 0:
                    if self.in_combo > 0:
                        self.in_combo = 1  # triggers combo cash-out next tick

        # 5. Combo countdown & score award
        if self.in_combo > 0:
            self.in_combo -= 1
            if self.in_combo == 0 and self.acc_jumps > 1:
                self.score += self.acc_level * self.acc_level
                if self.acc_level > self.best_combo:
                    self.best_combo = self.acc_level
                self.acc_level = 0
                self.acc_jumps = 0

        # 6. Death check (y > 540.0)
        if self.y > 540.0:
            self.dead = True
            self.in_combo = 0

        return self.snapshot()

    def _do_jump(self) -> None:
        self.status = 1
        mag = max(MAX_SPEED, 2.0 * abs(self.vx))
        self.vy = -mag
        self.rotate = 1 if self.vy < -22.0 else 0
