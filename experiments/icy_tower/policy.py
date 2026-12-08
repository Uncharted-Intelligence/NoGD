"""Pure-Logic Forward-Kinematics Jump + Wall-Bounce MPC for Icy Tower (100% nogd.circuit).

Signature:
    step(obs_vec, mem_state) -> (buttons, next_mem_state)
    buttons = (left, right, jump) in {0.0, 1.0}^3

Architecture:
  - 100% of decision logic lives here (`obs.py` is strictly sensory, 40 local floats).
  - Tracks exact takeoff-relative altitude (`air_rise`) in a zero-initialized recurrent
    scalar register (`air_rise += vy + 0.5` while airborne, `0` on landing) so airborne
    MPC knows exact floor-jump deltas (+1, +2, +3, +4, +5 floors) even near apex and
    after wall bounces.
  - Evaluates 16 left-right symmetric canonical macro-actions in parallel over a 20-step
    exact dyadic forward-kinematics horizon (59 frames), simulating:
      * Ground acceleration / icy skid braking / coasting friction
      * Runway-setup reversals (back up to platform edge, then sprint across!)
      * Automatic platform-edge takeoff (never walking blindly off a platform)
      * Momentum-boosted super jumps (vy0 = 10.5 + 0.75 * |vx|)
      * Exact left/right wall reflections + conservative vertical wall-kick prediction
      * Velocity-padded one-way platform landing across all 7 visible platforms
      * Continuous camera-scroll death-edge clearance (`screen_y + y - scroll_vy * t`)
  - Uses ONLY exact dyadic F32 constants and compilable `nogd.circuit` primitives
    (`_H`, `_R`, `_G`, `_NOT`, `_AND`, `_OR`, `_MUX`, `_ABS`, `_MIN`, `_MAX`, pairwise
    argmax `_argmax_n`, and 5 zero-initialized scalar memory registers).
"""
from __future__ import annotations

try:
    from .obs import FEAT_INDEX, N_PLATS
except ImportError:
    from obs import FEAT_INDEX, N_PLATS

BUTTONS = ("left", "right", "jump")

MEM_NAMES = (
    "prev_left",
    "prev_right",
    "prev_jump",
    "ground_ticks",
    "air_rise",
)
MEM_INIT = (0.0,) * len(MEM_NAMES)
assert all(v == 0.0 for v in MEM_INIT)

# Exact dyadic physics constants matching env.py
_WALL_L = 12.0
_WALL_R = 468.0
_FOOT_HW_SAFE = 8.0     # 2px safety cushion inside env FOOT_HW=10.0
_VX_MAX = 10.0
_VY_MAX = 19.5
_VY_MIN = -18.0
_ACC_GROUND = 0.375
_BRAKE_GROUND = 0.625
_FRIC_GROUND = 0.25
_ACC_AIR = 0.25
_GRAV = 0.5
_JUMP_BASE = 10.5
_JUMP_VX_COEF = 0.75
_WALL_KICK_VX_THR = 3.9375    # >= 4.0 on 1/8 grid
_WALL_KICK_VY_SAFE = -1.75    # conservative end-of-step vy threshold (true env > -2.0 at impact)

# 20-step horizon covering 59 frames (~1.0s): fine dt=1..3 for the first 35 frames, max dt=4
DT_STEPS = (
    1.0,
    2.0, 2.0, 2.0, 2.0, 2.0,
    3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0,
    4.0, 4.0, 4.0, 4.0, 4.0, 4.0,
)
T_STEPS = tuple(sum(DT_STEPS[: i + 1]) for i in range(len(DT_STEPS)))

# 16 unified left-right symmetric macro-actions:
# Ground: (g_dir1, g_backup, s_launch, g_air1, g_air2, g_air_flip, g_tie)
# Air:    (a_dir1, a_dir2, a_flip, a_tie)   [6 Left-start, 4 Neutral-start, 6 Right-start]
ACTIONS = (
    # Ground: immediate jumps (A0..A6)       | Air: 6 Left-start + Neutral
    (-1, 0,  0, -1, -1, 99, 0.5,   -1, -1, 99, 0.0),   # A0:  G=J_L_FULL        | A=L_FULL
    (-1, 0,  0, -1,  1,  6, 1.0,   -1,  0,  3, 0.5),   # A1:  G=J_L_TO_R        | A=L_SHORT_NEU
    ( 0, 0,  0,  0, -1,  6, 1.0,   -1,  0,  7, 0.75),  # A2:  G=J_NEU_L         | A=L_MED_NEU
    ( 0, 0,  0,  0,  0, 99, 0.0,   -1,  1,  3, 1.0),   # A3:  G=J_NEU           | A=L_SHORT_R
    ( 0, 0,  0,  0,  1,  6, 1.0,   -1,  1,  7, 1.25),  # A4:  G=J_NEU_R         | A=L_MED_R
    ( 1, 0,  0,  1, -1,  6, 1.0,   -1,  1, 11, 1.5),   # A5:  G=J_R_TO_L        | A=L_LONG_R
    ( 1, 0,  0,  1,  1, 99, 0.5,    0,  0, 99, 0.0),   # A6:  G=J_R_FULL        | A=NEU_FULL
    # Ground: delayed & auto-edge sprints    | Air: Neutral delayed + Right-start
    (-1, 0,  2, -1, -1, 99, 1.5,    0, -1,  3, 0.75),  # A7:  G=RUN_L_3F_J_L    | A=NEU_SHORT_L
    (-1, 0, 99, -1, -1, 99, 1.0,    0,  1,  3, 0.75),  # A8:  G=RUN_L_EDGE_J_L  | A=NEU_SHORT_R
    (-1, 0, 99, -1,  1,  8, 1.5,    0, -1,  7, 1.0),   # A9:  G=RUN_L_EDGE_J_R  | A=NEU_MED_L (paired w/ A10)
    ( 1, 0,  2,  1,  1, 99, 1.5,    1,  1, 99, 0.0),   # A10: G=RUN_R_3F_J_R    | A=R_FULL
    ( 1, 0, 99,  1,  1, 99, 1.0,    1,  0,  3, 0.5),   # A11: G=RUN_R_EDGE_J_R  | A=R_SHORT_NEU
    ( 1, 0, 99,  1, -1,  8, 1.5,    1,  0,  7, 0.75),  # A12: G=RUN_R_EDGE_J_L  | A=R_MED_NEU
    ( 0, 0,  2,  0,  0, 99, 2.0,    1, -1,  3, 1.0),   # A13: G=COAST_3F_J      | A=R_SHORT_L
    # Ground: runway-setup reversals         | Air: R_MED_L + R_LONG_L
    (-1, 1, 99,  1,  1, 99, 2.5,    1, -1,  7, 1.25),  # A14: G=BACKUP_L_THEN_R | A=R_MED_L
    ( 1, 1, 99, -1, -1, 99, 2.5,    1, -1, 11, 1.5),   # A15: G=BACKUP_R_THEN_L | A=R_LONG_L
)

_OFF_PLATS = FEAT_INDEX["p0_valid"]


# ---- Compilable scalar primitives (bit-for-bit identical to nogd.circuit) ----
def _H(x: float) -> float:
    return 1.0 if x > 0.0 else 0.0


def _R(x: float) -> float:
    return x if x > 0.0 else 0.0


def _G(gate: float, val: float) -> float:
    return (gate if gate > 0.0 else 0.0) * val


def _NOT(a: float) -> float:
    return 1.0 if (0.5 - a) > 0.0 else 0.0


def _AND(*xs: float) -> float:
    return 1.0 if (sum(xs) + 0.5 - len(xs)) > 0.0 else 0.0


def _OR(*xs: float) -> float:
    return 1.0 if sum(xs) > 0.0 else 0.0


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


def _argmax_n(scores) -> tuple:
    """Strictly transitive pairwise argmax (N*(N-1)/2 H units, exactly one winner always)."""
    n = len(scores)
    beats = [[] for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            p_ij = _H(scores[j] - scores[i])
            beats[i].append(1.0 - p_ij)
            beats[j].append(p_ij)
    return tuple(_AND(*beats[i]) for i in range(n))


def _ground_vx_step(vx: float, g_dir: int, dt: float) -> float:
    if g_dir > 0:
        braking = _H(-vx)
        acc = _MUX(braking, _BRAKE_GROUND * dt, _ACC_GROUND * dt)
        return _MIN(_VX_MAX, vx + acc)
    if g_dir < 0:
        braking = _H(vx)
        acc = _MUX(braking, _BRAKE_GROUND * dt, _ACC_GROUND * dt)
        return _MAX(-_VX_MAX, vx - acc)
    fric = _FRIC_GROUND * dt
    return _R(vx - fric) - _R(-vx - fric)


def _ground_vx_step_dyn(vx: float, dir_pos: float, dt: float) -> float:
    vx_r = _ground_vx_step(vx, 1, dt)
    vx_l = _ground_vx_step(vx, -1, dt)
    return _MUX(dir_pos, vx_r, vx_l)


def step(obs_vec: tuple, mem_state: tuple) -> tuple:
    # Unpack ego & visible HUD (pad_noise intentionally unused for nogd.audit.check_locality)
    (
        px, screen_y, vx, vy, grounded, air_bounced,
        scroll_vy, combo_active, combo_timer,
        cur_x0, cur_x1, _pad_noise,
    ) = obs_vec[:12]

    prev_left, prev_right, prev_jump, ground_ticks, air_rise_mem = mem_state

    # Unpack the 7 visible platforms strictly inside [cam_y, cam_y + 480]
    p_valid = []
    p_x0 = []
    p_x1 = []
    p_dy = []
    for k in range(N_PLATS):
        off = _OFF_PLATS + 4 * k
        p_valid.append(obs_vec[off])
        p_x0.append(obs_vec[off + 1])
        p_x1.append(obs_vec[off + 2])
        p_dy.append(obs_vec[off + 3])

    airborne0 = _NOT(grounded)
    # Exact takeoff-relative altitude while airborne (resets to 0 on landing)
    cur_air_rise = _G(airborne0, _CLAMP(air_rise_mem + vy + 0.5, -480.0, 480.0))

    urgent_scroll = _OR(_H(scroll_vy - 1.5), _H(104.0 - screen_y))
    hesitating = _H(ground_ticks - 28.0)

    edge_l_lim = cur_x0 - _FOOT_HW_SAFE
    edge_r_lim = cur_x1 + _FOOT_HW_SAFE
    back_l_done_x = _MAX(_WALL_L + 8.0, cur_x0 + 16.0)
    back_r_done_x = _MIN(_WALL_R - 8.0, cur_x1 - 16.0)

    scores = []
    out_l_list = []
    out_r_list = []
    out_j_list = []

    for act in ACTIONS:
        (
            g_dir1, g_backup, s_launch, g_air1, g_air2, g_air_flip, g_tie,
            a_dir1, a_dir2, a_flip, a_tie,
        ) = act

        g_btn_l = 1.0 if g_dir1 < 0 else 0.0
        g_btn_r = 1.0 if g_dir1 > 0 else 0.0
        g_btn_j = 1.0 if s_launch == 0 else 0.0
        a_btn_l = 1.0 if a_dir1 < 0 else 0.0
        a_btn_r = 1.0 if a_dir1 > 0 else 0.0

        btn_l = _MUX(grounded, g_btn_l, a_btn_l)
        btn_r = _MUX(grounded, g_btn_r, a_btn_r)
        btn_j = _G(grounded, g_btn_j)
        out_l_list.append(btn_l)
        out_r_list.append(btn_r)
        out_j_list.append(btn_j)

        sx = px
        sy = 0.0
        svx = vx
        svy = vy
        s_gnd = grounded
        s_bnc = air_bounced
        s_rev = 0.0

        landed = 0.0
        land_dy = 0.0
        land_x = px
        land_x0 = cur_x0
        land_x1 = cur_x1
        land_vx = vx
        land_t = 60.0
        land_scr_y = screen_y
        land_bnc = 0.0
        fell_off_start = 0.0
        peak_dy = 0.0
        min_scr_y = screen_y

        for s_idx, dt in enumerate(DT_STEPS):
            t_cur = T_STEPS[s_idx]
            active = _NOT(landed)

            # ---- 1. Grounded phase & jump takeoff ----
            if g_backup == 1:
                if g_dir1 < 0:
                    reached_back = _H(back_l_done_x - sx)
                else:
                    reached_back = _H(sx - back_r_done_x)
                if s_idx >= 5:
                    s_rev = 1.0
                elif s_idx >= 1:
                    s_rev = _OR(s_rev, reached_back)
                g_pos = s_rev if g_dir1 < 0 else _NOT(s_rev)
                vx_g = _ground_vx_step_dyn(svx, g_pos, dt)
            else:
                vx_g = _ground_vx_step(svx, g_dir1, dt)

            dx_g = (0.5 * (dt - 1.0)) * svx + (0.5 * (dt + 1.0)) * vx_g
            x_g_raw = sx + dx_g
            x_g = _CLAMP(x_g_raw, _WALL_L, _WALL_R)
            vx_g_wall = _MUX(_H(_WALL_L - x_g_raw), _R(vx_g), _MUX(_H(x_g_raw - _WALL_R), -_R(-vx_g), vx_g))

            off_l = _H(edge_l_lim - x_g)
            off_r = _H(x_g - edge_r_lim)
            would_step_off = _OR(off_l, off_r)

            if s_idx == 0:
                do_jump = _AND(active, s_gnd) if s_launch == 0 else 0.0
            else:
                if s_launch <= s_idx:
                    do_jump = _AND(active, s_gnd)
                elif g_backup == 1:
                    do_jump = _AND(active, s_gnd, s_rev, would_step_off)
                else:
                    do_jump = _AND(active, s_gnd, would_step_off)

            stay_gnd_now = _AND(active, s_gnd, _NOT(do_jump))
            walk_off_now = _AND(stay_gnd_now, would_step_off)
            if s_idx == 0 and s_launch > 0:
                fell_off_start = walk_off_now

            if g_backup == 1:
                g_pos_tk = s_rev if g_dir1 < 0 else _NOT(s_rev)
                vx_takeoff = _ground_vx_step_dyn(svx, g_pos_tk, 1.0)
            else:
                vx_takeoff = _ground_vx_step(svx, g_dir1, 1.0)
            vy_takeoff = _MIN(_VY_MAX, _JUMP_BASE + _JUMP_VX_COEF * _ABS(vx_takeoff))

            # ---- 2. Airborne phase ----
            g_adir = g_air1 if s_idx < g_air_flip else g_air2
            a_adir = a_dir1 if s_idx < a_flip else a_dir2
            if g_adir == a_adir:
                air_acc_dt = float(g_adir) * _ACC_AIR * dt
            else:
                air_acc_dt = _MUX(grounded, float(g_adir) * _ACC_AIR * dt, float(a_adir) * _ACC_AIR * dt)

            if dt > 1.0:
                if g_adir == a_adir:
                    jump_air_acc = float(g_adir) * _ACC_AIR * (dt - 1.0)
                else:
                    jump_air_acc = _MUX(grounded, float(g_adir) * _ACC_AIR * (dt - 1.0), float(a_adir) * _ACC_AIR * (dt - 1.0))
                vx_air_start = _MUX(do_jump, vx_takeoff, svx)
                vx_air_mid = _CLAMP(
                    _MUX(do_jump, vx_takeoff + jump_air_acc, svx + air_acc_dt),
                    -_VX_MAX, _VX_MAX,
                )
            else:
                vx_air_start = _MUX(do_jump, vx_takeoff, svx)
                vx_air_mid = _MUX(do_jump, vx_takeoff, _CLAMP(svx + air_acc_dt, -_VX_MAX, _VX_MAX))

            vy_air_start = _MUX(do_jump, vy_takeoff, svy)
            vy_air_end = _MAX(_VY_MIN, vy_air_start - _GRAV * dt)
            dy_air = (0.5 * dt) * (vy_air_start + vy_air_end) + (0.25 * dt)
            y_air_next = sy + dy_air

            dx_air = (0.5 * (dt - 1.0)) * vx_air_start + (0.5 * (dt + 1.0)) * vx_air_mid
            x_air_raw = sx + dx_air

            # Wall reflection + conservative super wall-bounce vertical kick
            hit_l = _H(_WALL_L - x_air_raw)
            hit_r = _H(x_air_raw - _WALL_R)
            x_ref_l = _CLAMP(2.0 * _WALL_L - x_air_raw, _WALL_L, _WALL_R)
            x_ref_r = _CLAMP(2.0 * _WALL_R - x_air_raw, _WALL_L, _WALL_R)
            x_air_next = _MUX(hit_l, x_ref_l, _MUX(hit_r, x_ref_r, x_air_raw))

            speed_l = _R(-vx_air_mid)
            speed_r = _R(vx_air_mid)
            bnc_avail = _NOT(_MUX(do_jump, 0.0, s_bnc))
            # Conservative: only rely on wall-kick if vy is STILL above threshold at step end!
            vy_kick_ok = _H(vy_air_end - _WALL_KICK_VY_SAFE)
            kick_l = _AND(hit_l, bnc_avail, _H(speed_l - _WALL_KICK_VX_THR), vy_kick_ok)
            kick_r = _AND(hit_r, bnc_avail, _H(speed_r - _WALL_KICK_VX_THR), vy_kick_ok)
            did_kick = _OR(kick_l, kick_r)

            vx_bnc_l = _MUX(kick_l, _MIN(_VX_MAX, speed_l + 1.0), _R(speed_l - 0.5))
            vx_bnc_r = _MUX(kick_r, -_MIN(_VX_MAX, speed_r + 1.0), -_R(speed_r - 0.5))
            vx_air_next = _MUX(hit_l, vx_bnc_l, _MUX(hit_r, vx_bnc_r, vx_air_mid))

            kick_spd = _MUX(kick_l, speed_l, speed_r)
            vy_air_kicked = _MIN(_VY_MAX, vy_air_end + 0.5 * kick_spd)
            vy_air_final = _MUX(did_kick, vy_air_kicked, vy_air_end)
            bnc_air_next = _OR(_MUX(do_jump, 0.0, s_bnc), did_kick)

            is_air_step = _OR(_NOT(s_gnd), do_jump)
            still_gnd_next = _AND(stay_gnd_now, _NOT(walk_off_now))

            nx = _MUX(is_air_step, x_air_next, x_g)
            ny = _MUX(is_air_step, y_air_next, sy)
            nvx = _MUX(is_air_step, vx_air_next, vx_g_wall)
            nvy = _MUX(is_air_step, vy_air_final, 0.0)
            nbnc = _MUX(is_air_step, bnc_air_next, 0.0)

            # ---- 3. One-way platform landing check (zero underside-graze, velocity-padded!) ----
            can_land = _AND(active, is_air_step, _H(0.25 - nvy))
            if dt == 1.0:
                x_chk = nx
                x_pad = 0.0
                y_hi_chk = sy + 0.015625
            else:
                x_chk = 0.5 * (sx + nx)
                x_pad = 0.375 * _ABS(nx - sx)
                y_hi_chk = sy

            hit_step = 0.0
            step_dy = 0.0
            step_x0 = 0.0
            step_x1 = 480.0
            for k in range(N_PLATS):
                py_k = p_dy[k]
                crossed = _AND(_H(y_hi_chk - py_k), _H(py_k - ny + 0.0625))
                in_x = _AND(
                    _H(x_chk - (p_x0[k] - _FOOT_HW_SAFE + x_pad)),
                    _H((p_x1[k] + _FOOT_HW_SAFE - x_pad) - x_chk),
                )
                hit_k = _AND(p_valid[k], can_land, crossed, in_x)
                hit_step = _OR(hit_step, hit_k)
                step_dy = _MUX(hit_k, py_k, step_dy)
                step_x0 = _MUX(hit_k, p_x0[k], step_x0)
                step_x1 = _MUX(hit_k, p_x1[k], step_x1)

            land_dy = _MUX(hit_step, step_dy, land_dy)
            land_x = _MUX(hit_step, x_chk, land_x)
            land_x0 = _MUX(hit_step, step_x0, land_x0)
            land_x1 = _MUX(hit_step, step_x1, land_x1)
            land_vx = _MUX(hit_step, nvx, land_vx)
            land_t = _MUX(hit_step, t_cur, land_t)
            land_bnc = _MUX(hit_step, nbnc, land_bnc)
            landed = _OR(landed, hit_step)

            keep_moving = _AND(active, _NOT(hit_step))
            sx = _MUX(keep_moving, nx, sx)
            sy = _MUX(keep_moving, ny, sy)
            svx = _MUX(keep_moving, nvx, svx)
            svy = _MUX(keep_moving, nvy, svy)
            s_gnd = _MUX(keep_moving, still_gnd_next, s_gnd)
            s_bnc = _MUX(keep_moving, nbnc, s_bnc)

            peak_dy = _MAX(peak_dy, _MUX(hit_step, step_dy, sy))
            scr_y_s = screen_y + _MUX(hit_step, step_dy, sy) - scroll_vy * t_cur
            land_scr_y = _MUX(hit_step, scr_y_s, land_scr_y)
            min_scr_y = _MUX(active, _MIN(min_scr_y, scr_y_s), min_scr_y)

        # ---- 4. Score this rollout trajectory ----
        # True takeoff-relative climb height (exact both when grounded and airborne!)
        true_land_dy = cur_air_rise + land_dy
        true_peak_dy = cur_air_rise + peak_dy
        end_scr_y = screen_y + sy - scroll_vy * T_STEPS[-1]

        dead_min = _H(8.0 - min_scr_y)
        dead_land = _AND(landed, _H(12.0 - land_scr_y))
        dead_end = _AND(_NOT(landed), _H(20.0 - end_scr_y))
        # Only exempt unlanded trajectories that are genuinely soaring toward offscreen upper floors
        still_rising_high = _AND(
            _NOT(landed),
            _H(svy + 1.0),
            _H(screen_y + peak_dy - 400.0),
        )
        missed_falling = _AND(_NOT(landed), _NOT(still_rising_high))

        surv_pen = (
            -4096.0 * dead_min
            - 4096.0 * dead_land
            - 2048.0 * dead_end
            - 2048.0 * missed_falling
            - 3072.0 * fell_off_start
            - 16.0 * _R(72.0 - min_scr_y)
            - 12.0 * _G(landed, _R(80.0 - land_scr_y))
        )

        # True floor-gain classification (exact both on ground and in midair!)
        up_1 = _AND(landed, _H(true_land_dy - 40.0))
        up_2 = _AND(landed, _H(true_land_dy - 120.0))
        up_3 = _AND(landed, _H(true_land_dy - 200.0))
        up_4 = _AND(landed, _H(true_land_dy - 280.0))
        up_5 = _AND(landed, _H(true_land_dy - 360.0))
        same_flr = _AND(landed, _H(true_land_dy + 40.0), _H(40.0 - true_land_dy))
        dropped = _AND(landed, _H(-40.0 - true_land_dy))

        combo_time_ok = _H(combo_timer - land_t - 4.0)
        keep_combo = _AND(combo_active, up_2, combo_time_ok)
        start_combo = _AND(_NOT(combo_active), up_2)
        break_combo = _AND(combo_active, up_1, _NOT(up_2))

        edge_clear = _MIN(land_x - land_x0, land_x1 - land_x)
        safe_center = _MIN(edge_clear + _FOOT_HW_SAFE, 32.0)
        land_spd = _ABS(land_vx)
        clean_land = _AND(landed, _H(edge_clear + 2.0))
        mom_bonus = _G(clean_land, 4.0 * _MIN(land_spd, 8.0))

        pace_pen = -2.0 * _G(landed, land_t) - 3.0 * _G(_AND(landed, urgent_scroll), land_t)

        land_score = (
            2.5 * _G(landed, true_land_dy)
            + 384.0 * keep_combo
            + 192.0 * start_combo
            + 128.0 * up_3
            + 192.0 * up_4
            + 256.0 * up_5
            - 192.0 * break_combo
            - 160.0 * same_flr
            - 320.0 * dropped
            + 2.0 * _G(landed, safe_center)
            - 8.0 * _G(landed, _R(-edge_clear))
            + mom_bonus
            + 48.0 * _AND(up_2, land_bnc)
            + pace_pen
        )

        soar_score = _G(
            still_rising_high,
            0.5 * _MIN(true_peak_dy, 360.0) - 0.5 * _ABS(sx - 240.0),
        )

        same_btn_l = _AND(btn_l, prev_left)
        same_btn_r = _AND(btn_r, prev_right)
        hyst = 3.0 * _OR(same_btn_l, same_btn_r)
        tie = _MUX(grounded, g_tie, a_tie)
        anti_stall = 128.0 * _AND(grounded, hesitating, btn_j)

        total = surv_pen + land_score + soar_score + hyst + anti_stall - tie
        scores.append(total)

    winners = _argmax_n(scores)

    out_l = 0.0
    out_r = 0.0
    out_j = 0.0
    for w, bl, br, bj in zip(winners, out_l_list, out_r_list, out_j_list):
        out_l = out_l + _G(w, bl)
        out_r = out_r + _G(w, br)
        out_j = out_j + _G(w, bj)

    next_gnd_ticks = _G(grounded, _MIN(60.0, ground_ticks + 1.0))
    next_mem = (out_l, out_r, out_j, next_gnd_ticks, cur_air_rise)
    return (out_l, out_r, out_j), next_mem
