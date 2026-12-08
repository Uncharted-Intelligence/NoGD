"""Grandmaster Wall-Bounce & High-Combo 2-Jump-Lookahead MPC for Real Icy Tower v1.5.1 (v12).

Compiled 100% into nogd.circuit weights (zero GD, zero RL, zero Python decision
code at inference). Uses ONLY exact dyadic F32 constants and compilable scalar
primitives (_H, _R, _G).

Core architectural advances over v10 (Floor 614 live):
  1. Faithful `y_scr <= 480` Platform Deletion Margin (`on_scr = _H(472.0 - p_y_fut)`):
     matches icytower15.exe's 30-row ring buffer so Harold never aims for platforms
     deleted at y = 480.
  2. Wall-Reflecting 2-Jump Lookahead + Universal Non-Drop Speed Preservation
     (`12 * |land_vx|`): reflects projected next-jump x off both walls and preserves
     horizontal momentum on recovery landings instead of braking to a dead stop.
  3. Finer Near-Term 18-Step / 55-Tick Horizon (`dt <= 2` through t=11, `_FOOT_HW_SAFE=9.0`,
     `x_pad = 0.125 * dx`) + Bounce-Then-Coast Air Steering (`L/R_MED_NEU_B`).
  4. Near-Term Magnetic Platform Fallback (`best_miss_x` at t=7 falling / t=11 rising)
     replacing empty `CENTER_X = 320` falls, plus `land_scr_fut`-driven urgency that
     keeps +3/+4 super-jumps winning at max `scroll_vy = 5.0`.
"""

from __future__ import annotations

from typing import List, Tuple

from .obs import EGO_DIM, MAX_VISIBLE_PLATS, OBS_DIM, PLAT_STRIDE

BUTTONS = ("left", "right", "jump")
MEM_NAMES = (
    "prev_left",
    "prev_right",
    "prev_jump",
    "ground_ticks",
    "air_climb",
)
MEM_DIM = len(MEM_NAMES)
MEM_INIT = (0.0,) * MEM_DIM
ACT_DIM = len(BUTTONS)

# Exact dyadic F32 physics constants matching real icytower15.exe (50 Hz)
_WALL_L = 85.0
_WALL_R = 555.0
_CENTER_X = 320.0
_FOOT_HW_SAFE = 9.0        # 2px safety cushion inside real 11px hitbox
_MAX_VX = 12.1875          # 195/16 (real 12.2)
_MAX_FALL_VY = 13.0        # exact real terminal fall speed (12.2 + 0.8)
_GRAV = 0.8125             # 13/16  (slightly conservative vs real 0.8 -> never overestimates apex)
_ACCEL = 0.296875          # 19/64  (real 0.3)
_COAST_MULT = 0.890625     # 57/64  (real 0.9)
_WALL_BOUNCE = -0.890625   # -57/64 (real -0.9)

# 18-step variable-stride horizon covering 55 ticks (1.10s at 50 Hz):
# Fine dt<=2 through t=11 for razor-sharp near-term catches, dt=3..4 through t=45!
DT_STEPS: Tuple[float, ...] = (
    1.0, 2.0, 2.0, 2.0, 2.0, 2.0,
    3.0, 3.0, 3.0, 3.0, 3.0, 3.0,
    4.0, 4.0, 4.0, 4.0, 5.0, 5.0,
)
T_STEPS: Tuple[float, ...] = tuple(sum(DT_STEPS[: i + 1]) for i in range(len(DT_STEPS)))

# 16 unified left-right symmetric macro-actions:
# Ground: (g_dir1, s_launch, g_air1, g_air2, g_air_flip, g_ride, g_tie)
# Air:    (a_dir1, a_dir2, a_flip, a_ride, a_tie)
ACTIONS = (
    # Ground: 9 immediate jumps (4 L-launch, 1 Neu, 4 R-launch) | Air: exact L/R symmetric 16-set
    (-1,  0, -1, -1, 99, True,  0.0,    -1, -1, 99, True,  0.0),   # A0:  G=J_L_FULL_B     | A=L_FULL_B
    (-1,  0, -1,  0,  2, False, 0.5,    -1,  0,  3, False, 0.5),   # A1:  G=J_L_SNAP_N     | A=L_SHORT_NEU
    (-1,  0, -1,  1,  2, False, 0.75,   -1,  0,  6, True,  0.75),  # A2:  G=J_L_SNAP_R     | A=L_MED_NEU_B
    (-1,  0, -1,  1,  5, False, 1.0,    -1,  1,  2, False, 1.0),   # A3:  G=J_L_MED_R      | A=L_SNAP_R
    ( 0,  0,  0,  0, 99, False, 1.5,    -1,  1,  5, False, 1.25),  # A4:  G=J_NEU          | A=L_MED_R
    ( 1,  0,  1, -1,  5, False, 1.0,    -1,  1,  8, False, 1.5),   # A5:  G=J_R_MED_L      | A=L_LONG_R
    ( 1,  0,  1, -1,  2, False, 0.75,    0,  0, 99, False, 0.25),  # A6:  G=J_R_SNAP_L     | A=NEU_FULL
    ( 1,  0,  1,  0,  2, False, 0.5,     0, -1,  3, False, 0.75),  # A7:  G=J_R_SNAP_N     | A=NEU_SHORT_L
    ( 1,  0,  1,  1, 99, True,  0.0,     1,  1, 99, True,  0.0),   # A8:  G=J_R_FULL_B     | A=R_FULL_B
    # Ground: 6 sprints (7T, EDGE_B, EDGE_FLIP) + 1 coast-wait  | Air: R-start mirror + NEU_SHORT_R
    (-1,  3, -1, -1, 99, True,  0.75,    1,  0,  3, False, 0.5),   # A9:  G=RUN_L_7T_J_B   | A=R_SHORT_NEU
    (-1, 99, -1, -1, 99, True,  0.5,     1,  0,  6, True,  0.75),  # A10: G=RUN_L_EDGE_J_B | A=R_MED_NEU_B
    (-1, 99, -1,  1,  7, False, 1.0,     1, -1,  2, False, 1.0),   # A11: G=RUN_L_EDGE_J_R | A=R_SNAP_L
    ( 1,  3,  1,  1, 99, True,  0.75,    1, -1,  5, False, 1.25),  # A12: G=RUN_R_7T_J_B   | A=R_MED_L
    ( 1, 99,  1,  1, 99, True,  0.5,     1, -1,  8, False, 1.5),   # A13: G=RUN_R_EDGE_J_B | A=R_LONG_L
    ( 1, 99,  1, -1,  7, False, 1.0,     0,  1,  3, False, 0.75),  # A14: G=RUN_R_EDGE_J_L | A=NEU_SHORT_R
    ( 0,  2,  0,  0, 99, False, 2.0,     0,  0,  5, False, 1.5),   # A15: G=COAST_WAIT_J   | A=NEU_ALT
)
N_ACTIONS = len(ACTIONS)


# ---- Compilable scalar primitives (bit-for-bit identical to nogd.circuit) ----
def _H(x: float) -> float:
    return 1.0 if x > 0.0 else 0.0


def _R(x: float) -> float:
    return x if x > 0.0 else 0.0


def _G(gate: float, val: float) -> float:
    return (gate if gate > 0.0 else 0.0) * val


def _NOT(a: float) -> float:
    return _H(0.5 - a)


def _AND(*xs: float) -> float:
    return _H(sum(xs) + (0.5 - float(len(xs))))


def _OR(*xs: float) -> float:
    return _H(sum(xs))


def _MUX(c: float, a: float, b: float) -> float:
    return _G(c, a) + _G(1.0 - c, b)


def _ABS(x: float) -> float:
    return _R(x) + _R(-x)


def _MIN(a: float, b: float) -> float:
    return a - _R(a - b)


def _MAX(a: float, b: float) -> float:
    return b + _R(a - b)


def _CLAMP(x: float, lo: float, hi: float) -> float:
    return _MIN(hi, _MAX(lo, x))


def _argmax_n(scores: List[float]) -> List[float]:
    n = len(scores)
    wins = []
    for i in range(n):
        beats_all = []
        for j in range(n):
            if i == j:
                continue
            if i < j:
                beats_all.append(_NOT(_H(scores[j] - scores[i])))
            else:
                beats_all.append(_H(scores[i] - scores[j]))
        wins.append(_AND(*beats_all))
    return wins


def _vx_1tick(vx: float, d: int) -> float:
    """Exact 1-tick horizontal velocity update for real Icy Tower v1.5.1 (dyadic F32, ZERO _G)."""
    if d == -1:
        nv = vx - 0.296875 * _R(vx) - _ACCEL
    elif d == 1:
        nv = vx + 0.296875 * _R(-vx) + _ACCEL
    else:
        nv = _COAST_MULT * vx
    return _CLAMP(nv, -_MAX_VX, _MAX_VX)


def _vx_multi(vx: float, d: int, dt: int) -> float:
    v = vx
    for _ in range(dt):
        v = _vx_1tick(v, d)
    return v


def _vx_step_dir(vx: float, d: int, dt: int, ride: bool, bounce_parity: float) -> float:
    """Horizontal velocity update with optional wall-bounce direction flip (`bounce_parity`)."""
    v_same = _vx_multi(vx, d, dt)
    if (not ride) or d == 0:
        return v_same
    v_flip = _vx_multi(vx, -d, dt)
    return _MUX(bounce_parity, v_flip, v_same)


def _jump_vy(vx: float) -> float:
    return -_MAX(_MAX_VX, 2.0 * _ABS(vx))


def _eval_branch(
    px: float,
    py: float,
    vx: float,
    vy: float,
    grounded: float,
    can_jump: float,
    scroll_vy: float,
    combo_active: float,
    combo_timer: float,
    cur_x0: float,
    cur_x1: float,
    ground_ticks: float,
    base_climb: float,
    plats: List[Tuple[float, float, float, float]],
    spec: tuple,
    prev_left: float,
    prev_right: float,
) -> Tuple[float, float, float, float]:
    """Evaluate one unified Ground/Air branch over 18 steps (56 ticks) + 2-jump lookahead."""
    (g_dir1, s_launch, g_air1, g_air2, g_air_flip, g_ride, g_tie,
     a_dir1, a_dir2, a_flip, a_ride, a_tie) = spec

    in_air0 = 1.0 - grounded
    imm_jump = (s_launch == 0)

    g_l0 = 1.0 if g_dir1 == -1 else 0.0
    g_r0 = 1.0 if g_dir1 == 1 else 0.0
    a_l0 = 1.0 if a_dir1 == -1 else 0.0
    a_r0 = 1.0 if a_dir1 == 1 else 0.0

    b_left = _MUX(grounded, g_l0, a_l0)
    b_right = _MUX(grounded, g_r0, a_r0)
    b_jump = _AND(grounded, can_jump) if imm_jump else 0.0

    branch_legal = _OR(in_air0, can_jump) if imm_jump else 1.0

    sx = px
    sy = py
    svx = vx
    svy = vy
    s_in_air = in_air0

    if imm_jump:
        vx0_pre = _vx_1tick(vx, g_dir1)
        jvy0 = _jump_vy(vx0_pre)
        do_j0 = _AND(grounded, can_jump)
        svy = _MUX(do_j0, jvy0, vy)
        s_in_air = _OR(in_air0, do_j0)
        launch_abs_vx = _ABS(vx0_pre)
    else:
        launch_abs_vx = 0.0

    landed = 0.0
    land_y = 512.0
    land_scr_fut = 512.0
    land_x = _CENTER_X
    land_vx = 0.0
    land_t = 60.0
    land_edge = 0.0
    bounced_any = 0.0
    bounce_parity = 0.0
    walked_off = 0.0
    min_sy = sy
    near_sx = px
    mid_sx = px

    edge_l_safe = cur_x0 - 6.0
    edge_r_safe = cur_x1 + 6.0
    edge_l_t0 = cur_x0 - 7.0
    edge_r_t0 = cur_x1 + 7.0

    for s_idx in range(len(DT_STEPS)):
        dt_f = DT_STEPS[s_idx]
        dt_i = int(dt_f)
        t_next = T_STEPS[s_idx]

        g_ad = g_air1 if s_idx < g_air_flip else g_air2
        a_ad = a_dir1 if s_idx < a_flip else a_dir2

        if g_ad == a_ad and g_ride == a_ride:
            nvx_air = _vx_step_dir(svx, g_ad, dt_i, g_ride, bounce_parity)
        else:
            nvx_g_air = _vx_step_dir(svx, g_ad, dt_i, g_ride, bounce_parity)
            nvx_a_air = _vx_step_dir(svx, a_ad, dt_i, a_ride, bounce_parity)
            nvx_air = _MUX(grounded, nvx_g_air, nvx_a_air)

        if imm_jump:
            nvx = nvx_air
        else:
            nvx_gnd = _vx_multi(svx, g_dir1, dt_i)
            nvx = _MUX(s_in_air, nvx_air, nvx_gnd)

        if dt_i == 1:
            nx_raw = sx + nvx
        else:
            nx_raw = sx + (0.5 * dt_f) * (svx + nvx)

        hit_l = _H(_WALL_L - nx_raw)
        hit_r = _H(nx_raw - _WALL_R)
        hit_w = _OR(hit_l, hit_r)
        nx = _CLAMP(
            nx_raw + _G(hit_l, 1.75 * (_WALL_L - nx_raw)) - _G(hit_r, 1.75 * (nx_raw - _WALL_R)),
            _WALL_L,
            _WALL_R,
        )
        nvx = _MUX(hit_w, _WALL_BOUNCE * nvx, nvx)
        # Only flip bounce_parity on a real high-speed wall rebound (|nvx| > 4.0, matching
        # icytower15.exe) so slow wall contact never hallucinates a cross-screen rebound.
        real_bounce = _AND(hit_w, _H(_ABS(nvx) - 4.0))
        bounced_any = _OR(bounced_any, real_bounce)
        # Proven-binary XOR on bounce parity: handles both single and double wall-bounces!
        bounce_parity = _H(bounce_parity + real_bounce - 2.0 * _AND(bounce_parity, real_bounce) - 0.5)

        if not imm_jump:
            if s_idx == 0:
                off0 = _AND(1.0 - s_in_air, _OR(_H(edge_l_t0 - nx), _H(nx - edge_r_t0)))
                walked_off = _OR(walked_off, off0)
                ny_air = sy + svy
                nvy_air = _CLAMP(svy + _GRAV, -32.0, _MAX_FALL_VY)
                ny = _MUX(s_in_air, ny_air, sy)
                nvy = _MUX(s_in_air, nvy_air, 0.0)
                s_in_air = _OR(s_in_air, off0)
            else:
                near_edge = _OR(_H(edge_l_safe - nx), _H(nx - edge_r_safe))
                if s_launch < 99 and s_idx >= s_launch:
                    want_launch = 1.0
                else:
                    want_launch = _OR(near_edge, hit_w)
                trigger_launch = _AND(1.0 - s_in_air, want_launch)
                nx_clamped = _CLAMP(nx, cur_x0, cur_x1)
                nx = _MUX(trigger_launch, nx_clamped, nx)
                jvy_del = _jump_vy(nvx)
                launch_abs_vx = _MUX(trigger_launch, _ABS(nvx), launch_abs_vx)
                half_g = 0.5 * _GRAV * float(dt_i * (dt_i - 1))
                ny_air = sy + dt_f * svy + half_g
                nvy_air = _CLAMP(svy + (_GRAV * dt_f), -32.0, _MAX_FALL_VY)
                ny = _MUX(s_in_air, ny_air, sy)
                nvy = _MUX(s_in_air, nvy_air, _MUX(trigger_launch, jvy_del, 0.0))
                s_in_air = _OR(s_in_air, trigger_launch)
        else:
            half_g = 0.5 * _GRAV * float(dt_i * (dt_i - 1))
            ny = sy + dt_f * svy + half_g
            nvy = _CLAMP(svy + (_GRAV * dt_f), -32.0, _MAX_FALL_VY)

        min_sy = _MIN(min_sy, ny)
        if s_idx == 3:
            near_sx = nx
        if s_idx == 5:
            mid_sx = nx

        descending = _AND(s_in_air, _H(nvy))
        can_land = _AND(descending, 1.0 - landed)
        dx_step = _ABS(nx - sx)
        x_pad = 0.0 if dt_i == 1 else (0.125 * dx_step)
        x_mid = 0.5 * (sx + nx)

        for (p_ex, p_x0, p_x1, p_y) in plats:
            y_above = _H((p_y + 2.0) - sy)
            y_below = _H((ny + 1.0) - p_y)
            p_y_fut = p_y + t_next * scroll_vy
            # Real icytower15.exe deletes platforms from _map once y_scr > 480
            on_scr = _H(472.0 - p_y_fut)
            in_xl = _H((x_mid + _FOOT_HW_SAFE - x_pad) - p_x0)
            in_xr = _H(p_x1 - (x_mid - _FOOT_HW_SAFE + x_pad))

            hit_p = _AND(can_land, p_ex, y_above, y_below, on_scr, in_xl, in_xr, 1.0 - landed)
            edge_c = _MIN(x_mid - p_x0, p_x1 - x_mid)

            landed = _OR(landed, hit_p)
            land_y = _MUX(hit_p, p_y, land_y)
            land_scr_fut = _MUX(hit_p, p_y_fut, land_scr_fut)
            land_x = _MUX(hit_p, x_mid, land_x)
            land_vx = _MUX(hit_p, nvx, land_vx)
            land_t = _MUX(hit_p, t_next, land_t)
            land_edge = _MUX(hit_p, edge_c, land_edge)

        sx = nx
        sy = ny
        svx = nvx
        svy = nvy

    # ---- Wall-Reflecting 2-Jump Lookahead + Magnetic Near-Miss Platform Fallback ----
    # Computed ONCE after rollout (~1% extra circuit units):
    #   1. Reflects projected next-jump x across the left/right walls so high-speed
    #      wall-bounce chains are rewarded instead of braking to zero on recovery!
    #   2. Finds the closest vertically-below catchable platform (`best_miss_x`) so
    #      unlanded near-misses steer magnetically toward platforms instead of x=320.
    next1_found = 0.0
    next1_mid = _CENTER_X
    next2_found = 0.0
    next2_mid = _CENTER_X
    # Use near-term falling x (t=7 when already falling, t=11 when rising near apex) — NEVER t=55!
    fall_x = _MUX(_H(vy), near_sx, mid_sx)
    best_miss_x = 480.0
    for (p_ex, p_x0, p_x1, p_y) in plats:
        dy_above = land_y - p_y
        is_n1 = _AND(p_ex, _H(dy_above - 56.0), _H(104.0 - dy_above), 1.0 - next1_found)
        is_n2 = _AND(p_ex, _H(dy_above - 136.0), _H(184.0 - dy_above), 1.0 - next2_found)
        pmid = 0.5 * (p_x0 + p_x1)
        next1_found = _OR(next1_found, is_n1)
        next1_mid = _MUX(is_n1, pmid, next1_mid)
        next2_found = _OR(next2_found, is_n2)
        next2_mid = _MUX(is_n2, pmid, next2_mid)

        # Nearest vertically-below visible platform for unlanded emergency recovery
        cand_p = _AND(p_ex, _H(p_y - (min_sy + 4.0)), _H(472.0 - (p_y + 12.0 * scroll_vy)))
        miss_p = _R(p_x0 - fall_x) + _R(fall_x - p_x1)
        best_miss_x = _MIN(best_miss_x, _MUX(cand_p, miss_p, 480.0))

    raw_px_next = land_x + 16.0 * land_vx
    proj_x_next = _CLAMP(
        raw_px_next + 2.0 * _R(_WALL_L - raw_px_next) - 2.0 * _R(raw_px_next - _WALL_R),
        _WALL_L,
        _WALL_R,
    )
    dist_n1 = _ABS(proj_x_next - next1_mid)
    dist_n2 = _ABS(proj_x_next - next2_mid)
    lookahead_pen = (
        _G(next1_found, 0.25 * dist_n1)
        + _G(next2_found, 0.1875 * dist_n2)
    )

    # ---- Ironclad Safety-First High-Speed Combo & Wall-Bounce Scoring ----
    # Monotonic hierarchy: void (<=560) << drop (>=1100) < same (~2000) < +1 (~2700+) < +2/+3/+4 (~3300-4600)
    gain_px = base_climb + (py - land_y)
    climb_now = py - land_y

    is_up1 = _H(gain_px - 44.0)
    is_up2 = _H(gain_px - 124.0)
    is_up3 = _H(gain_px - 204.0)
    is_up4 = _H(gain_px - 284.0)
    is_only_up1 = _AND(is_up1, 1.0 - is_up2)
    is_same_or_dn = 1.0 - is_up1
    is_drop = _H(-24.0 - climb_now)

    # Time-to-death linear urgency: py + 36 * scroll_vy
    # Uses land_scr_fut (which already accounts for scroll_vy * land_t!) instead of heavy
    # raw -land_t penalties so +3/+4 super-jumps keep winning at scroll_vy = 4.0 and 5.0!
    danger = py + 36.0 * scroll_vy
    urgent = _H(danger - 360.0)
    crit_danger = _H(danger - 436.0)
    combo_hurry = _AND(combo_active, _H(0.375 - combo_timer))
    stall_hurry = _H(ground_ticks - 18.0)
    hard_stall = _H(ground_ticks - 26.0)

    safe_high = _H(376.0 - land_scr_fut)
    very_low = _H(land_scr_fut - 416.0)
    emerg_low = _H(land_scr_fut - 448.0)

    # Speed preservation on ALL non-drop landings (`12 * |land_vx|`) prevents braking to a
    # dead stop on recovery landings, while major spin/bounce bonuses stay gated on `is_up1`!
    abs_lvx = _ABS(land_vx)
    boost_land = _H(abs_lvx - 6.5)
    fast_land = _H(abs_lvx - 9.0)
    spin_land = _H(abs_lvx - 11.0)
    clamped_edge = _CLAMP(land_edge, 0.0, 40.0)

    keep_spd_bonus = _G(1.0 - is_drop, 12.0 * abs_lvx)
    up_speed_bonus = _G(
        is_up1,
        10.0 * abs_lvx + 56.0 * boost_land + 96.0 * fast_land + 128.0 * spin_land + 48.0 * bounced_any,
    )

    l_score = (
        2400.0
        + 2.75 * gain_px
        + 64.0 * is_up1
        + 260.0 * is_up2           # strong +2 combo floor bonus!
        + 200.0 * is_up3           # +3 floor bonus!
        + 180.0 * is_up4           # +4/+5 floor spin-jump bonus!
        + 1.25 * clamped_edge
        + keep_spd_bonus
        + up_speed_bonus
        - lookahead_pen
        - 420.0 * is_same_or_dn
        - 360.0 * is_drop          # still >= ~1100 >> void (<= 560)!
        - 220.0 * very_low
        - 220.0 * emerg_low        # stay well clear of the y=480 platform deletion edge!
        + 64.0 * safe_high
    )

    # Active combo defense: protect >= +2 jumps unless critically close to death
    defend_combo = _AND(combo_active, 1.0 - crit_danger)
    l_score = l_score + _G(defend_combo, 320.0 * is_up2 - 300.0 * is_only_up1)

    # Urgency override when genuinely low on time-to-death (prefer higher post-landing screen y!)
    l_score = l_score + _G(urgent, 200.0 * is_up1 - 2.5 * land_scr_fut)
    l_score = l_score + _G(crit_danger, 340.0 * is_up1 - 2.5 * land_scr_fut - 1.0 * land_t)

    # Unlanded fallback: strictly <= 560 when falling so verified emergency landings ALWAYS win!
    # Steers magnetically toward the closest catchable platform (`best_miss_x`) instead of empty x=320!
    rise_clamped = _CLAMP(py - min_sy, 0.0, 160.0)
    dist_ctr_end = _ABS(sx - _CENTER_X)
    air_procrast = (1.0 if (a_dir1 == 0 and a_dir2 != 0) else 0.0)
    rising_fast = _AND(in_air0, _H(-4.0 - vy))
    u_score = (
        400.0
        + 0.75 * rise_clamped
        - _G(1.0 - rising_fast, 0.75 * best_miss_x + 0.125 * dist_ctr_end)
        + _G(rising_fast, 8.0 * _ABS(svx) - 0.125 * dist_ctr_end)
        - 24.0 * _G(in_air0, air_procrast)
        - 340.0 * _H(sy - 464.0)
    )

    # Universal Upper-Screen Spin-Launch (BOTH immediate jumps AND sprints!):
    # Whenever grounded at py <= 304 and a spin jump's apex pierces above y < -16
    # (automatically requiring >= +4 floor speed when py ~ 290 and >= +2.2 floors when py <= 160),
    # unseen upper floors (+3/+4/+5) sit offscreen above y = 0 and scroll into view on ascent.
    apex_rise = py - min_sy
    high_launch_ok = _AND(
        grounded,
        can_jump if imm_jump else 1.0,
        1.0 - walked_off,
        1.0 - hard_stall,
        _H(304.0 - py),
        _H(-16.0 - min_sy),
        _H(apex_rise - 176.0),
        _H(launch_abs_vx - 8.25),
    )
    spin_launch = _AND(high_launch_ok, _H(launch_abs_vx - 10.75))
    hl_bonus = (
        2750.0
        + 28.0 * launch_abs_vx
        + 160.0 * spin_launch
        + 360.0 * combo_active
        + (0.0 if imm_jump else -64.0)
    )
    u_score = u_score + _G(high_launch_ok, hl_bonus)
    # Also boost high_launch_ok if the trajectory happened to graze a visible +1 platform on the way down
    l_score = l_score + _G(
        _AND(high_launch_ok, 1.0 - is_up2),
        480.0 + 28.0 * launch_abs_vx + 160.0 * spin_launch + 280.0 * combo_active,
    )

    score = _MUX(landed, l_score, u_score)

    # Grounded sprint adjustments:
    if not imm_jump:
        score = score - 500000.0 * walked_off
        low_spd = _H(9.5 - _ABS(vx))
        safe_build = _AND(grounded, low_spd, 1.0 - urgent, 1.0 - stall_hurry, 1.0 - combo_hurry)
        sprint_up = _AND(landed, is_up1)
        g_pen = (
            16.0
            - 16.0 * _AND(safe_build, _OR(_AND(landed, is_up2), high_launch_ok))
            + 80.0 * urgent + 80.0 * _AND(urgent, 1.0 - sprint_up)
            + 140.0 * crit_danger + 140.0 * _AND(crit_danger, 1.0 - sprint_up)
            + 160.0 * combo_hurry
            + 240.0 * stall_hurry
            + 1600.0 * hard_stall   # mathematically prevents any platform pacing stall!
        )
        score = score - _G(grounded, g_pen)

        # Clean Floor-0 spin-launch runway (ONLY on Floor 0: py>=424, scroll_vy==0, ground_ticks<32)
        if g_dir1 == 1 and s_launch == 99 and g_ride:
            f0_run = _AND(grounded, _H(py - 424.0), _H(0.25 - scroll_vy), _H(32.0 - ground_ticks), _H(11.25 - _ABS(vx)))
            score = score + _G(f0_run, 4000.0)

    tie = _MUX(grounded, g_tie, a_tie)
    same_l = _AND(b_left, prev_left)
    same_r = _AND(b_right, prev_right)
    same_n = _AND(1.0 - b_left, 1.0 - b_right, 1.0 - prev_left, 1.0 - prev_right)
    hyst = 4.0 * _OR(same_l, same_r, same_n)
    score = score - tie + hyst

    score = _MUX(branch_legal, score, -500000.0)
    return score, b_left, b_right, b_jump


def step(obs: List[float], mem: List[float]) -> Tuple[List[float], List[float]]:
    """Pure-logic MPC step returning ([left, right, jump], next_mem)."""
    px = obs[0]
    py = obs[1]
    vx = obs[2]
    vy = obs[3]
    grounded = obs[4]
    can_jump = obs[5]
    scroll_vy = obs[6]
    combo_active = obs[7]
    combo_timer = obs[8]
    cur_x0 = obs[9]
    cur_x1 = obs[10]

    prev_left = mem[0]
    prev_right = mem[1]
    _prev_jump = mem[2]
    ground_ticks = mem[3]
    air_climb = mem[4]

    plats = []
    for k in range(MAX_VISIBLE_PLATS):
        base = EGO_DIM + k * PLAT_STRIDE
        plats.append((obs[base], obs[base + 1], obs[base + 2], obs[base + 3]))

    base_climb = _MUX(grounded, 0.0, air_climb)

    scores = []
    lefts = []
    rights = []
    jumps = []
    for spec in ACTIONS:
        sc, bl, br, bj = _eval_branch(
            px, py, vx, vy, grounded, can_jump, scroll_vy,
            combo_active, combo_timer, cur_x0, cur_x1,
            ground_ticks, base_climb, plats, spec,
            prev_left, prev_right,
        )
        scores.append(sc)
        lefts.append(bl)
        rights.append(br)
        jumps.append(bj)

    wins = _argmax_n(scores)
    out_left = _H(sum(_G(wins[i], lefts[i]) for i in range(N_ACTIONS)) - 0.5)
    out_right = _H(sum(_G(wins[i], rights[i]) for i in range(N_ACTIONS)) - 0.5)
    out_jump = _AND(_H(sum(_G(wins[i], jumps[i]) for i in range(N_ACTIONS)) - 0.5), grounded, can_jump)

    reset_gt = _OR(1.0 - grounded, out_jump)
    next_ground_ticks = _MUX(reset_gt, 0.0, _CLAMP(ground_ticks + 1.0, 0.0, 64.0))

    vx_launch_est = _MUX(out_left, _vx_1tick(vx, -1), _MUX(out_right, _vx_1tick(vx, 1), _vx_1tick(vx, 0)))
    takeoff_rise0 = _MAX(_MAX_VX, 2.0 * _ABS(vx_launch_est))
    next_air_climb = _MUX(
        grounded,
        _G(out_jump, takeoff_rise0),
        _CLAMP(air_climb - vy, -320.0, 480.0),
    )

    return (
        [out_left, out_right, out_jump],
        [out_left, out_right, out_jump, next_ground_ticks, next_air_climb],
    )
