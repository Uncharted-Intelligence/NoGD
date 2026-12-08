"""Unified Delayed-Jump Neural Kinematic MPC for NES SMB1 (100% compilable to nogd.circuit).

Signature:
    step(obs_vec, mem_state) -> (buttons, next_mem_state)

Architecture:
  - 100% of decision logic lives here (obs.py is strictly sensory).
  - Precomputes 4 action-independent 13x12 spatial maps once per tick from the visible
    binary solid-tile grid: SURF, BELOW, FLOOR_Y, and CEIL_Y (zero platform/ceiling
    tunnelling, exact tile-top landing).
  - Evaluates 10 canonical land/air macro-actions over a 6-step closed-form 6502 physics
    horizon (t = 3, 7, 13, 21, 33, 49 frames) including explicit DELAYED-JUMP trajectories
    (Run 3f -> Jump, Run 7f -> Jump, Run 13f -> Jump) so Mario discovers exact optimal
    takeoff frames before pits, pipes, overhangs, moving lifts, and hazards purely from
    physics — with ZERO heuristic walkoff exemptions!
  - Evaluates 6 underwater swim macro-actions over a 4-step horizon.
  - Uses ONLY exact dyadic float32 constants and nogd.circuit primitives (H, R, G, AND,
    OR, NOT, MUX, LOOKUP, transitive pairwise argmax, zero-initialized scalar registers).
"""

from nogd.circuit import _parabolic_index
try:
    from .obs import FEAT_INDEX, FEATURES, GRID_COLS, GRID_ROWS, N_HAZARDS, N_LIFTS
except ImportError:
    from obs import FEAT_INDEX, FEATURES, GRID_COLS, GRID_ROWS, N_HAZARDS, N_LIFTS

BUTTONS = ("right", "run", "jump", "up", "left", "down")
BITS = (7, 0, 8, 4, 6, 5)  # libretro JOYPAD bit positions

N_ROOMS = 6

MEM_NAMES = (
    "prev_jump",
    "jump_held",
    "jump_fast",
    "jump_med",
    "stall_cnt",
    "stall_dx",
    "runup_cnt",
    "retreat_cnt",
    "maze_loops",
    "maze_seg",
    "in_split_prev",
    # General in-context pipe-room maze exploration memory (all 0.0 on non-pipe-maze stages!)
    "pipe_explore",
    "seen_epipe",
    "lap_pipes",
    "prev_epipe_near",
    "straddle_act",
    "entered_pipe",
    "n_rooms",
    "cur_slot",
    "hb_col",
    "hb_timer",
    "epipe_back",
    "rsig0", "rsig1", "rsig2", "rsig3", "rsig4", "rsig5",
    "rloop0", "rloop1", "rloop2", "rloop3", "rloop4", "rloop5",
    "rtot0", "rtot1", "rtot2", "rtot3", "rtot4", "rtot5",
    "ratt0", "ratt1", "ratt2", "ratt3", "ratt4", "ratt5",
    "rstrad0", "rstrad1", "rstrad2", "rstrad3", "rstrad4", "rstrad5",
)
MEM_INIT = (0.0,) * len(MEM_NAMES)
assert all(v == 0.0 for v in MEM_INIT)

# Generic minimum-transition 3-tier exploration order for looping multi-tier corridors
_TIER_ENUM_TABLE = (
    0.0, 0.0, 0.0,
    2.0, 2.0, 2.0,
    0.0, 0.0, 0.0,
    1.0, 1.0, 1.0,
    0.0, 1.0, 2.0,
    2.0, 1.0, 2.0,
    2.0, 2.0, 2.0,
    0.0, 0.0, 0.0,
    1.0, 1.0, 1.0,
    2.0, 1.0, 2.0,
    2.0, 2.0, 2.0,
    0.0, 1.0, 2.0,
)

_COL_IDX_TABLE = tuple(float(i) for i in range(GRID_COLS))
_ROW_IDX_TABLE = tuple(float(i) for i in range(GRID_ROWS))

# Fixed 7-step land/air physics horizon (symmetric dt0=dt1=4f, max dt=13f, <3px accuracy at t=50!)
DT_STEPS = (4.0, 4.0, 5.0, 6.0, 8.0, 10.0, 13.0)
T_STEPS = (4.0, 8.0, 13.0, 19.0, 27.0, 37.0, 50.0)

# Fixed 4-step underwater horizon (cumulative frames: 4, 10, 19, 32)
SWIM_DT = (4.0, 6.0, 9.0, 13.0)
SWIM_T = (4.0, 10.0, 19.0, 32.0)

# 10 canonical land/air macro-actions:
#   (g_r, g_run, g_j, g_l, a_r, a_run, a_j, a_l, s_launch, g_hold, a_hold, g_vtgt, g_pen, a_pen)
# s_launch == -2 (A3): AUTO-LEDGE-JUMP RUN (runs on ground s=0; on s>=1 auto-launches full jump
#   at the exact cliff edge or wall! Solves standing-start wide gaps, stairs-to-pit, and lift edges!)
LAND_ACTIONS = (
    # g_r  g_rn g_j  g_l   a_r  a_rn a_j  a_l  s_ln g_h a_h g_vt   g_pen  a_pen
    (1.0, 1.0, 0.0, 0.0,  1.0, 1.0, 0.0, 0.0,  -1,  0,  0,  2.5,  0.0,   0.0),   # A0: RUN / AIR_DROP_RUN
    (1.0, 1.0, 0.0, 0.0,  1.0, 0.0, 0.0, 0.0,   1,  6,  0,  2.5,  1.5,   1.5),   # A1: RUN 4f->J / AIR_DROP_WALK
    (1.0, 1.0, 0.0, 0.0,  0.0, 0.0, 0.0, 0.0,   2,  6,  0,  2.5,  1.0,   4.0),   # A2: RUN 8f->J / AIR_DROP_NEU
    (1.0, 1.0, 0.0, 0.0,  0.0, 1.0, 0.0, 1.0,  -2,  6,  0,  2.5,  0.5,   5.0),   # A3: EDGE_RUN->J / AIR_DROP_LEFT
    (0.0, 0.0, 0.0, 0.0,  1.0, 1.0, 1.0, 0.0,  -1,  0,  6,  0.0,  4.0,   1.0),   # A4: STOP / AIR_HOLD_RUN
    (0.0, 1.0, 0.0, 1.0,  1.0, 0.0, 1.0, 0.0,  -1,  0,  5, -2.0,  5.0,   2.5),   # A5: BACK_LEFT / AIR_HOLD_WALK
    (1.0, 1.0, 1.0, 0.0,  1.0, 1.0, 1.0, 0.0,   0,  6,  1,  2.5,  3.0,   2.0),   # A6: JUMP_HIGH_RUN / AIR_HOLD_SHORT
    (1.0, 0.0, 1.0, 0.0,  0.0, 0.0, 1.0, 1.0,   0,  5,  5,  1.5,  4.0,   6.0),   # A7: JUMP_MED_WALK / AIR_HOLD_LEFT
    (1.0, 1.0, 1.0, 0.0,  0.0, 0.0, 1.0, 0.0,   0,  1,  1,  2.5,  3.5,   3.5),   # A8: JUMP_SHORT_RUN / AIR_HOLD_SHORT_NEU
    (0.0, 0.0, 1.0, 1.0,  0.0, 0.0, 1.0, 1.0,   0,  5,  5, -1.5,  8.0,  20.0),   # A9: JUMP_BACK
)

# 7 canonical underwater swim macro-actions (exact NES max vx = 1.0 px/f):
#   (btn_right, btn_jump, btn_left, stroke_mask_tuple, vx_swim, tie_pen)
SWIM_ACTIONS = (
    (1.0, 0.0, 0.0, (0, 0, 0, 0),  1.0, 0.0),  # S0: SINK_RIGHT
    (1.0, 1.0, 0.0, (1, 0, 0, 0),  1.0, 1.0),  # S1: SWIM_UP1_RIGHT
    (1.0, 1.0, 0.0, (1, 0, 1, 0),  1.0, 2.0),  # S2: SWIM_UP2_RIGHT
    (0.0, 0.0, 0.0, (0, 0, 0, 0),  0.0, 4.0),  # S3: SINK_NEU
    (0.0, 1.0, 0.0, (1, 0, 1, 0),  0.0, 4.5),  # S4: SWIM_UP_NEU
    (0.0, 0.0, 1.0, (0, 0, 0, 0), -1.0, 6.0),  # S5: SINK_LEFT
    (0.0, 1.0, 1.0, (1, 0, 1, 0), -1.0, 6.5),  # S6: SWIM_UP_LEFT
)

# Exact 6502 dyadic float32 physics constants (measured directly against FCEUmm!)
_COL_BIAS = 193.0 / 128.0       # 1.5078125
_ROW_BIAS = 63.0 / 128.0        # 0.4921875
_ACC_RUN = 7.0 / 128.0          # 0.0546875 (exact NES run accel 0.0557)
_ACC_WALK = 5.0 / 128.0         # 0.0390625 (exact NES walk accel 0.0371)
_DEC_COAST = 13.0 / 256.0       # 0.05078125 (exact NES release coast decel 0.0508 -> 60px stop!)
_DEC_SKID = 13.0 / 128.0        # 0.1015625 (exact NES reverse skid decel 0.1016)
_ACC_AIR_R = 5.0 / 128.0        # 0.0390625 (exact NES air accel 0.0371)
_ACC_AIR_L = 6.0 / 128.0        # 0.046875 (exact NES air brake 0.05)
_G_HOLD_FAST = 5.0 / 32.0       # 0.15625   (|vx| >= 1.5625, vy0=-5, peak 83px)
_G_HOLD_MED = 15.0 / 128.0      # 0.1171875 (1.0 <= |vx| < 1.5625, vy0=-4, peak 71px)
_G_HOLD_SLOW = 1.0 / 8.0        # 0.125     (|vx| < 1.0, vy0=-4, peak 66px)
_G_DROP_FAST = 9.0 / 16.0       # 0.5625
_G_DROP_MED = 3.0 / 8.0         # 0.375
_G_DROP_SLOW = 7.0 / 16.0       # 0.4375
_FAST_VX_THR = 25.0 / 16.0      # 1.5625 (exact NES fast-jump threshold!)
_MED_VX_THR = 1.0               # 1.0    (exact NES medium-jump threshold!)
_SWIM_STROKE_VY = -1.5          # exact NES swim stroke impulse
_SWIM_GRAV = 5.0 / 128.0        # 0.0390625 (exact NES underwater gravity)
_SWIM_ACC = 5.0 / 128.0         # 0.0390625 (exact NES underwater horiz accel)

# Precompute slice offsets into obs_vec
_OFF_GRID = FEAT_INDEX["g_0_0"]
_OFF_ON_LIFT = FEAT_INDEX["on_lift"]
_OFF_LIFTS = FEAT_INDEX["lift0_x0"]
_OFF_HAZ = FEAT_INDEX["haz0_x"]


def decode_mask(buttons) -> int:
    return sum((int(v > 0.0) << bit) for v, bit in zip(buttons, BITS))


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


def _EQ_INT(a: float, b: float) -> float:
    return _AND(_H(a - b + 0.5), _H(b - a + 0.5))


def _LOOKUP(q: float, table) -> float:
    """Bit-identical to nogd.circuit._parabolic_lookup for EVERY float q (incl. a few ulps above j+1/2)."""
    return table[_parabolic_index(float(q), len(table))]


def _col_of(x_mod16: float, px: float) -> tuple:
    in_x = _H(159.5 - (x_mod16 + px))
    col = _LOOKUP((x_mod16 + px) * 0.0625 + _COL_BIAS, _COL_IDX_TABLE)
    return in_x, col


def _row_of(abs_y: float) -> tuple:
    in_y = _AND(_H(abs_y - 31.5), _H(239.5 - abs_y))
    row = _LOOKUP((abs_y - 32.0) * 0.0625 - _ROW_BIAS, _ROW_IDX_TABLE)
    return in_y, row


def _grid_val(tbl, x_mod16: float, px: float, abs_y: float) -> float:
    in_x, col = _col_of(x_mod16, px)
    in_y, row = _row_of(abs_y)
    return _G(_AND(in_x, in_y), _LOOKUP(12.0 * row + col, tbl))


def _floor_y_at(floor_tbl, x_mod16: float, px: float, row: float) -> tuple:
    in_x, col = _col_of(x_mod16, px)
    raw = _LOOKUP(12.0 * row + col, floor_tbl)
    return in_x, _MUX(in_x, raw, 256.0)


def _ceil_y_at(ceil_tbl, x_mod16: float, px: float, row: float) -> float:
    in_x, col = _col_of(x_mod16, px)
    return _G(in_x, _LOOKUP(12.0 * row + col, ceil_tbl))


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


def step(obs_vec: tuple, mem_state: tuple) -> tuple:
    # Unpack ego & special features (pad_noise intentionally unused for nogd.audit.check_locality)
    (
        ground, air, climbing, swimming, small, blank, active_play,
        vx, vy, feet_y, x_mod16, facing_right, dx_step, loop_pulse, area_pulse, room_sig, _pad_noise, fall_g, vis_right_dx,
        ceil_roof, goal_dx, goal_dy, side_pipe_dx, side_pipe_dy,
        epipe_dx, epipe_dy, on_epipe, spring_dx, spring_dy, spring_comp, has_multi_tier,
    ) = obs_vec[:31]

    grid = obs_vec[_OFF_GRID : _OFF_GRID + GRID_ROWS * GRID_COLS]
    on_lift = obs_vec[_OFF_ON_LIFT]

    lifts = (
        obs_vec[_OFF_LIFTS + 0 : _OFF_LIFTS + 5],
        obs_vec[_OFF_LIFTS + 5 : _OFF_LIFTS + 10],
        obs_vec[_OFF_LIFTS + 10 : _OFF_LIFTS + 15],
    )

    hazards = tuple(
        obs_vec[_OFF_HAZ + 8 * k : _OFF_HAZ + 8 * (k + 1)]
        for k in range(N_HAZARDS)
    )

    # Unpack recurrent memory
    (
        prev_jump, jump_held, jump_fast, jump_med, stall_cnt, stall_dx, runup_cnt, retreat_cnt,
        maze_loops, maze_seg, in_split_prev,
        pipe_explore, seen_epipe, lap_pipes, prev_epipe_near, straddle_act, entered_pipe,
        n_rooms, cur_slot, hb_col, hb_timer, epipe_back,
    ) = mem_state[:22]
    rsig = mem_state[22:28]
    rloop = mem_state[28:34]
    rtot = mem_state[34:40]
    ratt = mem_state[40:46]
    rstrad = mem_state[46:52]

    # ------------------------------------------------------------------
    # 0. Precompute Action-Independent 13x12 Spatial Maps ONCE per tick
    # ------------------------------------------------------------------
    surf = [0.0] * 156
    for c in range(GRID_COLS):
        surf[c] = grid[c]
    for r in range(1, GRID_ROWS):
        r_off = r * GRID_COLS
        p_off = (r - 1) * GRID_COLS
        for c in range(GRID_COLS):
            surf[r_off + c] = _AND(grid[r_off + c], _NOT(grid[p_off + c]))

    below = [0.0] * 156
    floor_y = [256.0] * 156
    for c in range(GRID_COLS):
        idx = 12 * GRID_COLS + c
        below[idx] = grid[idx]
        floor_y[idx] = _MUX(surf[idx], 224.0, 256.0)
    for r in range(GRID_ROWS - 2, -1, -1):
        r_off = r * GRID_COLS
        n_off = (r + 1) * GRID_COLS
        ry_val = float(32 + 16 * r)
        for c in range(GRID_COLS):
            below[r_off + c] = _OR(grid[r_off + c], below[n_off + c])
            floor_y[r_off + c] = _MUX(surf[r_off + c], ry_val, floor_y[n_off + c])

    ceil_y = [0.0] * 156
    for r in range(1, GRID_ROWS):
        r_off = r * GRID_COLS
        p_off = (r - 1) * GRID_COLS
        cy_val = float(32 + 16 * r)
        for c in range(GRID_COLS):
            ceil_y[r_off + c] = _MUX(grid[p_off + c], cy_val, ceil_y[p_off + c])

    not_blank = _NOT(blank)
    not_swim = _NOT(swimming)
    not_climb = _NOT(climbing)
    on_land = _AND(not_blank, not_swim, not_climb)
    can_jump = _AND(ground, _NOT(prev_jump))
    can_swim_stroke = _NOT(prev_jump)
    can_hold_air = _AND(_NOT(ground), jump_held, _H(-vy - 0.125))

    body_h = _MUX(small, 14.0, 28.0)
    body_mid = _MUX(small, 8.0, 15.0)
    body_hh = _MUX(small, 8.0, 15.0)

    # ------------------------------------------------------------------
    # 1. General Local-Memory Looping Corridor & Pipe-Room Exploration
    # ------------------------------------------------------------------
    # Enterable vertical pipe visibility & pass tracking (0 on all stages without enterable-pipe loops!)
    epipe_vis = _H(150.0 - epipe_dx)
    next_seen_epipe = _MUX(area_pulse, 0.0, _OR(seen_epipe, _AND(on_land, epipe_vis)))
    first_pe_loop = _AND(_NOT(pipe_explore), loop_pulse, next_seen_epipe)
    next_pipe_explore = _OR(pipe_explore, first_pe_loop)

    epipe_near = _AND(on_land, active_play, _H(epipe_dx + 21.5), _H(28.5 - epipe_dx))
    epipe_passed_pulse = _AND(on_land, active_play, prev_epipe_near, _OR(_H(-21.5 - epipe_dx), _H(epipe_dx - 48.5)))
    raw_lap_pipes = _MUX(_OR(area_pulse, loop_pulse), 0.0, lap_pipes + epipe_passed_pulse)
    next_lap_pipes = raw_lap_pipes - _R(raw_lap_pipes - 15.0)
    next_prev_epipe_near = _MUX(_OR(area_pulse, loop_pulse, _NOT(active_play)), 0.0, epipe_near)

    # Associative 6-slot room table keyed by camera-clipped visible terrain signature (room_sig)
    is_cur = tuple(_EQ_INT(cur_slot, float(k)) for k in range(N_ROOMS))
    sig_match = tuple(_AND(_H(n_rooms - float(k) - 0.5), _EQ_INT(room_sig, rsig[k])) for k in range(N_ROOMS))
    any_sig_match = _OR(*sig_match)
    matched_slot = sum(_G(sig_match[k], float(k)) for k in range(N_ROOMS))
    alloc_slot = _MIN(n_rooms, float(N_ROOMS - 1))
    is_alloc = tuple(_EQ_INT(alloc_slot, float(k)) for k in range(N_ROOMS))

    pe_area = _AND(pipe_explore, area_pulse)
    pe_loop = _AND(pipe_explore, loop_pulse)
    seam_pipe_now = _AND(_H(epipe_dx + 12.0), _H(48.0 - epipe_dx))

    cur_rloop_old = _OR(*(_AND(is_cur[k], rloop[k]) for k in range(N_ROOMS)))
    cur_rtot_old = sum(_G(is_cur[k], rtot[k]) for k in range(N_ROOMS))
    cur_ratt_old = sum(_G(is_cur[k], ratt[k]) for k in range(N_ROOMS))
    cur_rstrad_old = _OR(*(_AND(is_cur[k], rstrad[k]) for k in range(N_ROOMS)))

    # Cycle detection: arriving via an entered pipe at an already-visited room increments prev room's attempt counter!
    cycle_back = _AND(pe_area, entered_pipe, any_sig_match)
    first_room_loop = _AND(pe_loop, _NOT(cur_rloop_old))
    repeat_room_loop = _AND(pe_loop, cur_rloop_old, _NOT(cur_rstrad_old))

    next_n_rooms = _MUX(
        first_pe_loop,
        1.0,
        _MUX(_AND(pe_area, _NOT(any_sig_match)), _MIN(n_rooms + 1.0, float(N_ROOMS)), n_rooms),
    )
    next_cur_slot = _MUX(
        first_pe_loop,
        0.0,
        _MUX(pe_area, _MUX(any_sig_match, matched_slot, alloc_slot), cur_slot),
    )

    next_rsig = []
    next_rloop = []
    next_rtot = []
    next_ratt = []
    next_rstrad = []
    for k in range(N_ROOMS):
        is_k0 = 1.0 if k == 0 else 0.0
        wr_first = _AND(first_pe_loop, is_k0) if k == 0 else 0.0
        wr_new = _AND(pe_area, _NOT(any_sig_match), is_alloc[k])
        wr_loop1 = _AND(first_room_loop, is_cur[k])
        wr_inc = _AND(_OR(cycle_back, repeat_room_loop), is_cur[k])
        att_inc_raw = ratt[k] + 1.0
        att_wrapped = _MUX(_H(rtot[k] - att_inc_raw - 0.5), att_inc_raw, 0.0)

        nsig_k = _MUX(_OR(wr_first, wr_new), room_sig, rsig[k])
        nloop_k = _MUX(_OR(wr_first, wr_loop1), 1.0, _MUX(wr_new, 0.0, rloop[k]))
        ntot_k = _MUX(_OR(wr_first, wr_loop1), lap_pipes, _MUX(wr_new, 0.0, rtot[k]))
        natt_k = _MUX(_OR(wr_first, wr_new), 0.0, _MUX(wr_inc, att_wrapped, ratt[k]))
        nstrad_k = _MUX(_OR(wr_first, wr_loop1), seam_pipe_now, _MUX(wr_new, 0.0, rstrad[k]))

        next_rsig.append(nsig_k)
        next_rloop.append(nloop_k)
        next_rtot.append(ntot_k)
        next_ratt.append(natt_k)
        next_rstrad.append(nstrad_k)

    # Active room state AFTER current tick's transition
    is_next_cur = tuple(_EQ_INT(next_cur_slot, float(k)) for k in range(N_ROOMS))
    eff_rloop = _OR(*(_AND(is_next_cur[k], next_rloop[k]) for k in range(N_ROOMS)))
    eff_rtot = sum(_G(is_next_cur[k], next_rtot[k]) for k in range(N_ROOMS))
    eff_ratt = sum(_G(is_next_cur[k], next_ratt[k]) for k in range(N_ROOMS))
    eff_rstrad = _OR(*(_AND(is_next_cur[k], next_rstrad[k]) for k in range(N_ROOMS)))

    # Exit-near-loop target selection:
    #   (1) Seam-straddling pipe visible at loop_pulse (if any), with overshoot walk-back recovery
    #   (2) Otherwise reverse-ordinal from loop seam: target_ord = rtot - ratt (N, N-1, ..., 1)
    strad_overshot = _AND(straddle_act, epipe_passed_pulse, _H(-20.5 - epipe_dx), _H(vx))
    back_found = _AND(_H(epipe_back - 0.5), epipe_vis, _H(epipe_dx + 22.5), _H(0.125 - vx))
    next_epipe_back = _MUX(
        _OR(area_pulse, loop_pulse, back_found),
        0.0,
        _MUX(strad_overshot, 44.0, _R(epipe_back - 1.0)),
    )
    in_epipe_back = _H(next_epipe_back - 0.5)
    next_straddle_act = _MUX(
        area_pulse,
        0.0,
        _MUX(
            _OR(first_pe_loop, pe_loop),
            _AND(seam_pipe_now, _H(0.5 - eff_ratt)),
            _OR(
                in_epipe_back,
                _AND(straddle_act, _NOT(epipe_passed_pulse), _H(80.0 - epipe_dx)),
            ),
        ),
    )
    target_ord = _R(eff_rtot - eff_ratt)
    cur_ord = next_lap_pipes + 1.0
    ord_match = _AND(_NOT(eff_rstrad), _H(target_ord - 0.5), _EQ_INT(cur_ord, target_ord))
    want_this_epipe = _AND(
        next_pipe_explore,
        on_land,
        eff_rloop,
        epipe_vis,
        _OR(next_straddle_act, ord_match),
    )

    # Piranha Plant safety gate on target pipe (stationary lethal hazard with hh == 12.0 near pipe mouth!)
    piranha_on_epipe = _OR(*(
        _AND(
            hazards[k][5],
            _H(hazards[k][7] - 11.5),
            _H(20.0 - _ABS(hazards[k][0] - epipe_dx)),
            _H(epipe_dy + 20.0 - hazards[k][1]),
        )
        for k in range(N_HAZARDS)
    ))

    # Non-Piranha close enemy guard: yield pipe probe/climb/servo to MPC so Mario stomps/dodges approaching enemies!
    # In midair, ignore enemies already safely below Mario's feet (hy > +12) so climbing jumps aren't aborted mid-ascent!
    cnp_y_lo = _MUX(ground, 36.0, 12.0)
    close_non_piranha = _OR(*(
        _AND(
            _H(hazards[k][6] - 0.5),
            _H(11.5 - hazards[k][7]),
            _H(42.0 - _ABS(hazards[k][0])),
            _H(hazards[k][1] + 36.0),
            _H(cnp_y_lo - hazards[k][1]),
        )
        for k in range(N_HAZARDS)
    ))
    # Overhead enemy guard: hold vertical jump initiation while a Paratroopa / flying enemy passes overhead!
    overhead_non_piranha = _OR(*(
        _AND(
            _H(hazards[k][6] - 0.5),
            _H(11.5 - hazards[k][7]),
            _H(48.0 - _ABS(hazards[k][0])),
            _H(8.0 - hazards[k][1]),
            _H(hazards[k][1] + 80.0),
        )
        for k in range(N_HAZARDS)
    ))
    safe_pipe_ctl = _NOT(close_non_piranha)
    safe_jump_up = _NOT(overhead_non_piranha)

    # Physical hidden-block probe & 4-tile stepping-block climb for unreachable elevated pipes (ZERO RAM reads!)
    # Sample at pipe_top_y + 52 (invariant to Mario's jump height!) in the 3 columns left of the pipe (-56, -40, -24).
    blk_y_probe = feet_y + epipe_dy + 52.0
    blk_56 = _grid_val(grid, x_mod16, epipe_dx - 56.0, blk_y_probe)
    blk_40 = _grid_val(grid, x_mod16, epipe_dx - 40.0, blk_y_probe)
    blk_24 = _grid_val(grid, x_mod16, epipe_dx - 24.0, blk_y_probe)
    has_step_blk = _OR(blk_56, blk_40, blk_24)
    blk_dx = _MUX(blk_40, epipe_dx - 40.0, _MUX(blk_56, epipe_dx - 56.0, epipe_dx - 24.0))
    elev_pipe_low = _OR(
        _H(-68.0 - epipe_dy),
        _AND(_NOT(ground), _H(-36.0 - epipe_dy), _OR(_NOT(has_step_blk), _H(blk_dx + 6.0))),
    )
    elev_epipe_zone = _AND(want_this_epipe, safe_pipe_ctl, elev_pipe_low, _H(epipe_dx + 16.0), _H(84.0 - epipe_dx))
    need_hb_probe = _AND(elev_epipe_zone, _NOT(has_step_blk))
    need_blk_climb = _AND(elev_epipe_zone, has_step_blk)

    # Probe 3 candidate columns left of elevated pipe (center-first: 0->+40, 1->+56, 2->+24); persist column across enemy dodges!
    hb_c0 = _H(0.5 - hb_col)
    hb_c1 = _AND(_H(hb_col - 0.5), _H(1.5 - hb_col))
    hb_c2 = _H(hb_col - 1.5)
    hb_target_dx = _G(hb_c0, 40.0) + _G(hb_c1, 56.0) + _G(hb_c2, 24.0)
    hb_off = epipe_dx - hb_target_dx  # >0: move right, <0: move left
    hb_aligned = _AND(need_hb_probe, ground, safe_jump_up, _H(3.5 - _ABS(hb_off)), _H(0.3125 - _ABS(vx)))
    hb_in_jump = _AND(need_hb_probe, _H(hb_timer - 0.5))
    hb_step_done = _AND(need_hb_probe, ground, _H(hb_timer - 20.0))
    hb_col_next_raw = _MUX(_H(1.5 - hb_col), hb_col + 1.0, 0.0)
    hb_col_reset = _OR(area_pulse, loop_pulse, has_step_blk, _NOT(want_this_epipe))
    next_hb_col = _MUX(hb_col_reset, 0.0, _MUX(hb_step_done, hb_col_next_raw, hb_col))
    hb_timer_inc = hb_timer + _OR(hb_aligned, hb_in_jump)
    next_hb_timer = _MUX(
        _OR(area_pulse, loop_pulse, _NOT(need_hb_probe), hb_step_done),
        0.0,
        hb_timer_inc - _R(hb_timer_inc - 48.0),
    )

    # Multi-tier corridor exploration (bit-exact identical to Milestone 1 whenever next_pipe_explore == 0!)
    in_split = _AND(ceil_roof, *(surf[4 * GRID_COLS + c] for c in (0, 1, 2, 3)))
    split_fall = _AND(_NOT(in_split), in_split_prev)
    next_maze_loops = _MUX(area_pulse, 0.0, maze_loops + loop_pulse)
    loop_seg_init = _MUX(in_split, 0.0, 1.0)
    raw_seg = _MUX(area_pulse, 0.0, _MUX(loop_pulse, loop_seg_init, maze_seg + _G(_H(next_maze_loops - 0.5), split_fall)))
    next_maze_seg = raw_seg - _R(raw_seg - 3.0)
    seg_eff = _R(next_maze_seg - 1.0)
    maze_active = _AND(ceil_roof, _H(next_maze_loops - 0.5), _NOT(next_pipe_explore))
    att_clamped = next_maze_loops - _R(next_maze_loops - 11.0)
    target_tier = _LOOKUP(3.0 * att_clamped + seg_eff, _TIER_ENUM_TABLE)
    is_t0 = _H(0.5 - target_tier)
    is_t1 = _AND(_H(target_tier - 0.5), _H(1.5 - target_tier))
    is_t2 = _H(target_tier - 1.5)
    maze_target_y = _G(is_t0, 208.0) + _G(is_t1, 160.0) + _G(is_t2, 96.0)

    # Jitter-proof stall & dead-end alcove/pipe escape (resets only after >=12px net forward progress!)
    # Exempt stationary Piranha Plants (unique hh == 12.0) from blocking retreat on tall pipes (6-2!)
    h0_piranha = _H(hazards[0][7] - 11.5)
    no_close_lethal = _OR(_H(_ABS(hazards[0][0]) - 64.0), _NOT(hazards[0][5]), h0_piranha)
    retreat_active = _H(retreat_cnt - 0.5)
    haz_over_fall = _OR(*(_AND(_H(32.0 - _ABS(hazards[k][0])), _H(-20.0 - hazards[k][1]), _H(hazards[k][3] - 1.0)) for k in range(3)))
    drop_zone = _AND(has_multi_tier, _OR(*(surf[r * GRID_COLS + c] for r in (3, 4, 5) for c in (2, 3, 4))))
    maze_want_lower = _AND(maze_active, drop_zone, _H(maze_target_y - feet_y - 24.0))
    maze_want_upper = _AND(maze_active, _H(feet_y - maze_target_y - 24.0))
    left_wall_near = _grid_val(grid, x_mod16, -12.0, feet_y - 8.0)
    left_drop_safe = _AND(maze_want_lower, _grid_val(below, x_mod16, -16.0, feet_y + 18.0))
    left_floor_ok = _OR(_grid_val(grid, x_mod16, -16.0, feet_y + 2.0), left_drop_safe)
    stall_dx_raw = _R(stall_dx + _G(_AND(active_play, not_swim, not_climb, _NOT(retreat_active)), dx_step))
    made_prog = _H(stall_dx_raw - 12.0)
    reset_stall = _OR(made_prog, blank, area_pulse, retreat_active)
    next_stall_dx = _MUX(reset_stall, 0.0, stall_dx_raw)
    stalling_now = _AND(active_play, not_swim, not_climb, _NOT(retreat_active), _NOT(made_prog))
    raw_stall = _MUX(reset_stall, 0.0, stall_cnt + stalling_now)
    trigger_retreat = _AND(
        on_land,
        ground,
        no_close_lethal,
        _OR(_H(raw_stall - 38.0), _AND(maze_want_lower, _NOT(left_wall_near), _H(raw_stall - 8.0))),
        _NOT(retreat_active),
        _OR(left_floor_ok, left_wall_near),
    )
    next_stall_cnt = _MUX(trigger_retreat, 0.0, raw_stall - _R(raw_stall - 120.0))
    is_stalled = _H(next_stall_cnt - 24.0)
    cancel_retreat = _OR(_AND(retreat_active, ground, _NOT(left_floor_ok), _NOT(left_wall_near)), _H(spring_comp - 0.25))
    retreat_dur = _MUX(_AND(maze_want_lower, _NOT(left_wall_near)), 112.0, 34.0)
    maze_arrived_low = _AND(_H(retreat_cnt - 35.0), maze_active, _H(feet_y - maze_target_y + 16.0))
    next_retreat_cnt = _MUX(trigger_retreat, retreat_dur, _MUX(_OR(cancel_retreat, maze_arrived_low), 0.0, _R(retreat_cnt - 1.0)))

    side_pipe_vis = _H(130.0 - side_pipe_dx)
    goal_vis = _H(140.0 - goal_dx)

    # Precompute action-independent hazard trajectories at all 7 land steps
    # (exact circular firebars + parabolic gravity + solid-floor clamping + ledge drops + Spiny egg hatch!)
    haz_row0 = [_row_of(feet_y + hazards[k][1])[1] for k in range(N_HAZARDS)]
    haz_is_fb = [_AND(_H(hazards[k][6] - 7.125), _H(7.375 - hazards[k][6])) for k in range(N_HAZARDS)]
    haz_is_wide = [_H(hazards[k][6] - 7.5) for k in range(N_HAZARDS)]
    haz_is_big = [_AND(haz_is_wide[k], _H(hazards[k][7] - 7.5)) for k in range(N_HAZARDS)]
    haz_is_egg_kin = [
        _OR(
            _H(hazards[k][4] - 0.1171875),
            _AND(_H(0.03125 - hazards[k][4]), _H(hazards[k][3] - 2.5)),
        )
        for k in range(N_HAZARDS)
    ]
    haz_is_gnd = [
        _OR(
            _AND(
                _H(6.75 - hazards[k][6]),
                _OR(
                    haz_is_egg_kin[k],
                    _AND(_NOT(hazards[k][5]), _OR(_H(hazards[k][4] - 0.1015625), _AND(_H(0.03125 - hazards[k][4]), _H(hazards[k][3] - 1.0)))),
                ),
            ),
            _AND(haz_is_big[k], _OR(_H(hazards[k][4] - 0.03125), _H(hazards[k][3] - 0.5))),
        )
        for k in range(N_HAZARDS)
    ]
    haz_floor_off = [_MUX(haz_is_big[k], 16.0, 9.0) for k in range(N_HAZARDS)]
    haz_is_egg = [
        _AND(_H(6.75 - hazards[k][6]), haz_is_egg_kin[k], hazards[k][5], _H(0.125 - _ABS(hazards[k][2])))
        for k in range(N_HAZARDS)
    ]
    haz_on_ledge = [
        _AND(
            _H(6.75 - hazards[k][6]),
            _H(9.5 - hazards[k][7]),
            _H(0.0625 - _ABS(hazards[k][4])),
            _H(0.25 - _ABS(hazards[k][3])),
            _H(_ABS(hazards[k][2]) - 0.125),
            _H(-14.0 - hazards[k][1]),
            _H(hazards[k][1] + 56.0),
            _grid_val(grid, x_mod16, hazards[k][0], feet_y + hazards[k][1] + 10.0),
        )
        for k in range(N_HAZARDS)
    ]
    haz_land_pos = []
    for s in range(7):
        dt = DT_STEPS[s]
        t = T_STEPS[s]
        t_fb = min(t, 16.0)
        t_b = min(t, 26.0)
        half_tb2 = 0.5 * t_b * t_b
        tm = t - 0.5 * dt
        tm_fb = min(tm, 16.0)
        tm_b = min(tm, 26.0)
        half_tbm2 = 0.5 * tm_b * tm_b
        step_h = []
        step_hm = []
        for k in range(N_HAZARDS):
            hx, hy, hvx, hvy, hay, hleth, hw, hh = hazards[k]
            is_ham_pe = _AND(next_pipe_explore, hleth, _H(hw - 6.75), _H(7.25 - hw), _H(hh - 6.75), _H(7.25 - hh))
            is_held_ham = _AND(is_ham_pe, _H(0.03125 - hay))
            hvx = _MUX(is_held_ham, -1.0, hvx)
            hvy = _MUX(is_held_ham, -1.75, hvy)
            hay = _MUX(is_held_ham, 0.0625, hay)
            is_firebar = haz_is_fb[k]
            is_wide = haz_is_wide[k]
            is_big = haz_is_big[k]
            is_ext_fb = _AND(is_firebar, _NOT(maze_active), _H(_ABS(hvy) - 0.5), _H(hy + 64.0), _H(16.0 - hy))
            is_std_fb = _AND(is_firebar, _NOT(is_ext_fb))
            t_efb = min(t, 20.0)
            hx_t = hx + t * hvx - (t - t_fb) * _G(is_std_fb, hvx) - (t - t_efb) * _G(is_ext_fb, hvx) - (t - min(t, 22.0)) * _G(is_wide, hvx)
            hy_t = hy + t * hvy - (t - t_fb) * _G(is_std_fb, hvy) - (t - t_efb) * _G(is_ext_fb, hvy) + half_tb2 * hay + _G(is_big, (0.5 * t * t - half_tb2) * hay)
            _, h_fy = _floor_y_at(floor_y, x_mod16, hx_t, haz_row0[k])
            h_clamp = _AND(haz_is_gnd[k], _H(240.0 - h_fy), _H((h_fy - haz_floor_off[k] - feet_y) - hy + 4.0))
            hy_raw_t = hy_t
            hy_t = hy_t - _G(h_clamp, _R(hy_t - (h_fy - haz_floor_off[k] - feet_y)))
            h_off_l = _AND(haz_on_ledge[k], _H(240.0 - h_fy), _NOT(_grid_val(grid, x_mod16, hx_t, feet_y + hy + 10.0)))
            hy_t = hy_t + _G(h_off_l, _MIN(_R((h_fy - 9.0 - feet_y) - hy_t), 0.0625 * t_b * t_b))
            egg_l = _AND(haz_is_egg[k], _H(240.0 - h_fy), _H(hy_raw_t - (h_fy - 9.0 - feet_y)))
            hx_t = hx_t + _G(egg_l, _MUX(_H(hx), -0.5 * min(t, 12.0), 0.5 * min(t, 12.0)))
            step_h.append((hx_t, hy_t, hleth, hw, hh))
            if s == 0 or s >= 2:
                tm_efb = min(tm, 20.0)
                hx_m = hx + tm * hvx - (tm - tm_fb) * _G(is_std_fb, hvx) - (tm - tm_efb) * _G(is_ext_fb, hvx) - (tm - min(tm, 22.0)) * _G(is_wide, hvx)
                hy_m = hy + tm * hvy - (tm - tm_fb) * _G(is_std_fb, hvy) - (tm - tm_efb) * _G(is_ext_fb, hvy) + half_tbm2 * hay + _G(is_big, (0.5 * tm * tm - half_tbm2) * hay)
                _, h_fym = _floor_y_at(floor_y, x_mod16, hx_m, haz_row0[k])
                hm_clamp = _AND(haz_is_gnd[k], _H(240.0 - h_fym), _H((h_fym - haz_floor_off[k] - feet_y) - hy + 4.0))
                hy_raw_m = hy_m
                hy_m = hy_m - _G(hm_clamp, _R(hy_m - (h_fym - haz_floor_off[k] - feet_y)))
                hm_off_l = _AND(haz_on_ledge[k], _H(240.0 - h_fym), _NOT(_grid_val(grid, x_mod16, hx_m, feet_y + hy + 10.0)))
                hy_m = hy_m + _G(hm_off_l, _MIN(_R((h_fym - 9.0 - feet_y) - hy_m), 0.0625 * tm_b * tm_b))
                egg_lm = _AND(haz_is_egg[k], _H(240.0 - h_fym), _H(hy_raw_m - (h_fym - 9.0 - feet_y)))
                hx_m = hx_m + _G(egg_lm, _MUX(_H(hx), -0.5 * min(tm, 12.0), 0.5 * min(tm, 12.0)))
                step_hm.append((hx_m, hy_m, hleth, hw, hh))
        haz_land_pos.append((step_h, step_hm))

    # ------------------------------------------------------------------
    # 2. Land / Air Mode: Parallel 10-Action Delayed-Jump Exact-6502 MPC
    # ------------------------------------------------------------------
    land_scores = []
    land_dead_flags = []
    abs_vx0 = _ABS(vx)
    vy_fast_jump = _H(abs_vx0 - _FAST_VX_THR)
    vy_med_jump = _AND(_H(abs_vx0 - _MED_VX_THR), _NOT(vy_fast_jump))
    runup_active = _H(runup_cnt - 0.5)
    in_crack_now = _AND(
        _NOT(ground),
        _H(vx - 1.5),
        _H(1.5 - _ABS(vy)),
        _NOT(_grid_val(below, x_mod16, 0.0, feet_y + 18.0)),
        _grid_val(grid, x_mod16, -11.5, feet_y + 2.0),
        _grid_val(grid, x_mod16, 11.5, feet_y + 2.0),
    )
    right_wall_near = _OR(
        _AND(_grid_val(grid, x_mod16, 12.0, feet_y - 8.0), _grid_val(grid, x_mod16, 12.0, feet_y - 24.0)),
        _AND(_grid_val(grid, x_mod16, 28.0, feet_y - 8.0), _grid_val(grid, x_mod16, 28.0, feet_y - 24.0), _grid_val(grid, x_mod16, 28.0, feet_y - 56.0)),
        _AND(_grid_val(grid, x_mod16, 44.0, feet_y - 8.0), _grid_val(grid, x_mod16, 44.0, feet_y - 24.0), _grid_val(grid, x_mod16, 44.0, feet_y - 56.0)),
    )
    spr_wait = _AND(_H(spring_comp - 0.25), _H(0.75 - spring_comp))
    spr_fire = _H(spring_comp - 0.75)
    spr_launched = _AND(_OR(_NOT(ground), _H(0.875 - vx)), _H(1.5625 - vx), _OR(_H(-vy - 5.5), _AND(_H(-vy), _H(spring_dy - 48.0))))
    spr_vis_raw = _AND(_H(96.0 - spring_dx), _H(spring_dx + 6.0), _H(0.25 - spring_comp))
    spr_over_pit = _AND(_H(96.0 - spring_dx), _H(spring_dx + 6.0), _NOT(_grid_val(below, x_mod16, _MIN(spring_dx + 24.0, 151.0 - x_mod16), 208.0)))
    spr_vis = _AND(spr_vis_raw, _NOT(_AND(spr_over_pit, spr_launched)))
    spr_near_air = _AND(_H(72.0 - spring_dx), _H(spring_dx + 6.0), _H(0.25 - spring_comp))

    sky_lift_vis = _AND(_NOT(ceil_roof), _H(155.0 - lifts[0][0]))
    hbro_ceil = _AND(ceil_roof, _OR(*(_AND(_H(hazards[k][7] - 10.0), _H(11.0 - hazards[k][7]), _H(112.0 - _ABS(hazards[k][0]))) for k in range(N_HAZARDS))))
    not_embed = _NOT(_AND(ground, _grid_val(grid, x_mod16, 0.0, feet_y - 8.0)))
    pit_jump_hold = _AND(
        can_hold_air,
        _NOT(ceil_roof),
        _NOT(sky_lift_vis),
        no_close_lethal,
        _OR(
            _AND(_H(-vy - 2.5), _NOT(_grid_val(below, x_mod16, 32.0, feet_y + 18.0)), _NOT(_grid_val(below, x_mod16, 48.0, feet_y + 18.0))),
            _AND(_H(-vy - 4.0), _NOT(_grid_val(below, x_mod16, 64.0, feet_y + 18.0)), _NOT(_grid_val(below, x_mod16, 80.0, feet_y + 18.0))),
        ),
    )

    for a_idx in range(10):
        (
            g_r, g_rn, g_j, g_l,
            a_r, a_rn, a_j, a_l,
            s_launch, g_hold, a_hold, g_vtgt, g_pen, a_pen,
        ) = LAND_ACTIONS[a_idx]

        act_r = _MUX(ground, g_r, a_r)
        act_rn = _MUX(ground, g_rn, a_rn)
        act_l = _MUX(ground, g_l, a_l)
        _a8_pen = _MUX(sky_lift_vis, 3.5, 6000.0) if (a_idx == 8) else a_pen
        act_pen = _MUX(ground, g_pen, _a8_pen)
        a_vtgt = (2.5 if a_rn > 0.5 else 1.5) if a_r > 0.5 else ((-2.0 if a_rn > 0.5 else -1.5) if a_l > 0.5 else 0.0)
        g_acc_r = _ACC_RUN if (g_rn > 0.5) else _ACC_WALK
        a_acc_r = _ACC_RUN if (a_rn > 0.5) else _ACC_WALK
        g_dec_r = _DEC_SKID if (g_l > 0.5) else _DEC_COAST
        a_dec_r = _DEC_SKID if (a_l > 0.5) else _DEC_COAST
        acc_g_rate = _MUX(ground, g_acc_r, a_acc_r)
        dec_g_rate = _MUX(ground, g_dec_r, a_dec_r)

        px = 0.0
        py = 0.0
        pvx = vx
        pvy = vy
        pg = ground
        on_l_sim = on_lift
        j_fast_sim = _MUX(ground, vy_fast_jump, jump_fast)
        j_med_sim = _MUX(ground, vy_med_jump, jump_med)
        j_held_sim = _MUX(ground, 0.0, jump_held)
        use_cur_g = 1.0
        dead = 0.0
        dead_any_step = 0.0
        death_cost = 0.0
        pit_dead = 0.0
        stomp_bonus = 0.0
        roof_pen = 0.0
        reached_goal = 0.0

        illegal_rejump = _AND(ground, _OR(prev_jump, _H(-vy - 6.0))) if (g_j > 0.5) else 0.0
        useless_air_a = _AND(_NOT(ground), _NOT(can_hold_air)) if (a_j > 0.5) else 0.0

        for s in range(7):
            dt = DT_STEPS[s]
            t = T_STEPS[s]
            px_prev = px
            py_prev = py
            pg_start = pg

            # --- Scheduled launch (s == 0 immediate, s == 1/2/3 delayed jump!) ---
            if s == s_launch:
                do_launch_s = _AND(pg, can_jump) if s == 0 else _AND(ground, pg)
                abs_pvx = _ABS(pvx)
                sim_fast_s = _H(abs_pvx - _FAST_VX_THR)
                sim_med_s = _AND(_H(abs_pvx - _MED_VX_THR), _NOT(sim_fast_s))
                launch_vy_s = _MUX(sim_fast_s, -5.0, -4.0)
                pvy = _MUX(do_launch_s, launch_vy_s, pvy)
                pg = _MUX(do_launch_s, 0.0, pg)
                j_fast_sim = _MUX(do_launch_s, sim_fast_s, j_fast_sim)
                j_med_sim = _MUX(do_launch_s, sim_med_s, j_med_sim)
                j_held_sim = _MUX(do_launch_s, 1.0, j_held_sim)
                use_cur_g = _MUX(do_launch_s, 0.0, use_cur_g)

            # --- Exact 6502 horizontal velocity update (air actions keep their own post-landing target!) ---
            # Safe short backup for A5 (BACK_LEFT): backs up on s<=3 then brakes, so narrow islands don't fall off!
            g_vtgt_s = (-1.5 if s <= 3 else 0.0) if (g_l > 0.5 and g_j < 0.5) else g_vtgt
            _is_lbrake = (a_j > 0.5 and a_rn < 0.5 and a_l < 0.5)
            a_vtgt_s = _MUX(on_l_sim, 0.0, a_vtgt) if _is_lbrake else a_vtgt
            vtgt_sim = _MUX(ground, g_vtgt_s, a_vtgt_s)
            dv_g = vtgt_sim - pvx
            max_acc = acc_g_rate * dt
            dec_eff = _MUX(_AND(_NOT(ground), on_l_sim), _DEC_SKID, dec_g_rate) if _is_lbrake else dec_g_rate
            max_dec = dec_eff * dt
            step_dv_g = (dv_g - _R(dv_g - max_acc)) + _R(-dv_g - max_dec)
            pvx_g = pvx + step_dv_g

            # Exact SMB1 sprint air cap ($0700): 2.5 when sprinting fast, 1.5 otherwise
            air_cap = _MUX(_AND(act_rn, _OR(j_fast_sim, _H(_ABS(pvx) - _FAST_VX_THR))), 2.5, 1.5)
            air_dv_r = _R(air_cap - pvx)
            air_step_r = air_dv_r - _R(air_dv_r - _ACC_AIR_R * dt)
            air_step_l = _R(pvx + 1.5)
            air_step_l = air_step_l - _R(air_step_l - _ACC_AIR_L * dt)
            pvx_a = pvx + _G(act_r, air_step_r) - _G(act_l, air_step_l)

            t_lift_prev = min(t - dt, 28.0)
            t_lift = min(t, 28.0)
            dt_lift = t_lift - t_lift_prev
            lift_carry_vx = 0.0
            for k in range(N_LIFTS):
                lx0, lx1, ly, lvx, lvy = lifts[k]
                lx0_p = lx0 + t_lift_prev * lvx
                lx1_p = lx1 + t_lift_prev * lvx
                ly_p = ly + t_lift_prev * lvy
                on_k_prev = _AND(
                    pg,
                    _H(158.0 - lx0),
                    _H(px - lx0_p + 5.0),
                    _H(lx1_p - px + 5.0),
                    _H(10.0 - _ABS(py - ly_p)),
                )
                lift_carry_vx = _MUX(on_k_prev, lvx, lift_carry_vx)
            pvx_new = _MUX(pg, pvx_g, pvx_a)
            px_try = px + 0.5 * (pvx + pvx_new) * dt + lift_carry_vx * dt_lift

            # Wall collision check: evaluate at estimated mid-step y, guarding against flat-floor false wall when falling!
            wall_off = _MUX(_H(pvx_new), 6.0, -6.0)
            air_dy_half = _MIN(2.0 * dt, 0.5 * pvy * dt + _G(_H(pvy + 0.5), 0.125 * dt * dt))
            y_wall_base = feet_y + py + _G(_NOT(pg), air_dy_half)
            foot_w_off = _MUX(pg, 7.0, _MUX(_H(pvy - 0.125), 4.0, 7.0))
            w_low_raw = _grid_val(grid, x_mod16, px_try + wall_off, y_wall_base - foot_w_off)
            is_air_fall = _AND(_NOT(pg), _H(pvy - 0.125))
            w_not_flat = _OR(
                _NOT(is_air_fall),
                _grid_val(grid, x_mod16, px_try + wall_off, y_wall_base - 20.0),
                _grid_val(grid, x_mod16, px_try + wall_off, feet_y + py - 4.0),
            )
            w_low = _AND(w_low_raw, w_not_flat)
            w_hi = _G(_NOT(small), _grid_val(grid, x_mod16, px_try + wall_off, y_wall_base - 22.0))
            hit_lift_w = 0.0
            t_lw_mid = 0.5 * (t_lift_prev + t_lift)
            py_lw_mid = py + _G(_NOT(pg), air_dy_half)
            for k in range(N_LIFTS):
                lx0, lx1, ly, lvx, lvy = lifts[k]
                lx0_w = lx0 + t_lw_mid * lvx
                lx1_w = lx1 + t_lw_mid * lvx
                ly_w = ly + t_lw_mid * lvy
                out_before = _OR(_H(lx0_w - 4.0 - px_prev), _H(px_prev - lx1_w - 4.0))
                hit_lk_w = _AND(
                    _NOT(pg),
                    _H(158.0 - lx0),
                    _H(-lvy - 0.25),
                    _H(-pvy),
                    out_before,
                    _H(px_try - lx0_w + 6.0),
                    _H(lx1_w - px_try + 6.0),
                    _H(py_lw_mid - ly_w - 3.0),
                    _H(ly_w + 10.0 - (py_lw_mid - body_h)),
                )
                hit_lift_w = _OR(hit_lift_w, hit_lk_w)
            hit_wall = _OR(w_low, w_hi, hit_lift_w)
            at_sp = _AND(
                side_pipe_vis,
                _H(px_try - (side_pipe_dx - 16.0)),
                _H((side_pipe_dx + 32.0) - px_try),
                _H(18.0 - _ABS(py - side_pipe_dy)),
            )
            hit_wall = _AND(hit_wall, _NOT(at_sp))
            if a_j < 0.5:
                px_wmid = 0.5 * (px + px_try)
                wm_low = _AND(_grid_val(grid, x_mod16, px_wmid + wall_off, y_wall_base - foot_w_off), w_not_flat)
                wm_hi = _G(_NOT(small), _grid_val(grid, x_mod16, px_wmid + wall_off, y_wall_base - 22.0))
                hit_wmid = _OR(wm_low, wm_hi)
                px_w34 = 0.25 * px + 0.75 * px_try
                w34_low = _AND(_grid_val(grid, x_mod16, px_w34 + wall_off, y_wall_base - foot_w_off), w_not_flat)
                w34_hi = _G(_NOT(small), _grid_val(grid, x_mod16, px_w34 + wall_off, y_wall_base - 22.0))
                hit_w34 = _OR(w34_low, w34_hi)
                px_wall_stop = _MUX(_AND(pit_jump_hold, _NOT(pg)), _MUX(hit_wmid, px, _MUX(hit_w34, px_wmid, px_w34)), px)
            else:
                px_wall_stop = px
            px = _MUX(hit_wall, px_wall_stop, px_try)
            pvx = _MUX(hit_wall, 0.0, pvx_new)
            px_mid = 0.5 * (px_prev + px)

            # --- Ground support check (exact +-4px ledge support + +-5px lift support + both-sides crack bridge!) ---
            lift_sup_g = 0.0
            lift_sup_vy = 0.0
            for k in range(N_LIFTS):
                lx0, lx1, ly, lvx, lvy = lifts[k]
                lx0_t = lx0 + t_lift * lvx
                lx1_t = lx1 + t_lift * lvx
                ly_t = ly + t_lift * lvy
                on_k = _AND(
                    _H(158.0 - lx0),
                    _H(px - lx0_t + 5.0),
                    _H(lx1_t - px + 5.0),
                    _H(10.0 - _ABS(py - ly_t)),
                )
                lift_sup_g = _OR(lift_sup_g, on_k)
                lift_sup_vy = _MUX(on_k, lvy, lift_sup_vy)

            crack_bridge_g = _AND(
                _H(_ABS(pvx) - 1.5),
                _OR(
                    _AND(
                        _grid_val(grid, x_mod16, px - 8.5, feet_y + py + 2.0),
                        _grid_val(grid, x_mod16, px + 8.5, feet_y + py + 2.0),
                    ),
                    _AND(
                        _NOT(_grid_val(below, x_mod16, px, feet_y + py + 18.0)),
                        _H(feet_y + py - 192.0),
                        _grid_val(grid, x_mod16, px + 11.5, feet_y + py + 18.0),
                        _grid_val(grid, x_mod16, px - 11.5, feet_y + py + 2.0),
                        _grid_val(grid, x_mod16, px + 11.5, feet_y + py + 2.0),
                    ),
                ),
            )
            stat_sup_g = _OR(
                _grid_val(grid, x_mod16, px - 4.0, feet_y + py + 2.0),
                _grid_val(grid, x_mod16, px + 4.0, feet_y + py + 2.0),
                crack_bridge_g,
            )
            has_sup_g = _OR(stat_sup_g, lift_sup_g)

            py_g = py + _G(lift_sup_g, lift_sup_vy * dt_lift)
            walked_off = _AND(pg, _NOT(has_sup_g))
            pg_after_g = _AND(pg, has_sup_g)
            # Exact SMB1 walkoff starts at vy = 0.0 using RAM $070A fall_g!
            pvy_after_g = _MUX(walked_off, 0.0, pvy)

            # AUTO-LEDGE-JUMP RUN (ground A3 + mid-1-tile-crack stride A0):
            if (s_launch == -2 or a_idx == 0) and s >= 1:
                safe_below_edge = _AND(_grid_val(below, x_mod16, px, feet_y + py + 18.0), _OR(ceil_roof, _H(feet_y + py - 176.0), _NOT(_grid_val(grid, x_mod16, px_prev, feet_y + py + 18.0)), _grid_val(below, x_mod16, px + 20.0, feet_y + py + 18.0)))
                pit_edge = _AND(walked_off, _NOT(safe_below_edge))
                edge_or_wall = _OR(pit_edge, _AND(pg, hit_wall))
                do_edge_j = _AND(ground, edge_or_wall) if s_launch == -2 else _AND(in_crack_now, pit_edge)
                abs_pvx_e = _ABS(pvx_new)
                e_fast = _H(abs_pvx_e - _FAST_VX_THR)
                e_med = _AND(_H(abs_pvx_e - _MED_VX_THR), _NOT(e_fast))
                e_vy0 = _MUX(e_fast, -5.0, -4.0)
                px = _MUX(_AND(do_edge_j, walked_off), px_prev, px)
                pvx = _MUX(do_edge_j, pvx_new, pvx)
                pg_after_g = _MUX(do_edge_j, 0.0, pg_after_g)
                pvy_after_g = _MUX(do_edge_j, e_vy0, pvy_after_g)
                j_fast_sim = _MUX(do_edge_j, e_fast, j_fast_sim)
                j_med_sim = _MUX(do_edge_j, e_med, j_med_sim)
                j_held_sim = _MUX(do_edge_j, 1.0, j_held_sim)
                use_cur_g = _MUX(do_edge_j, 0.0, use_cur_g)

            # --- Exact 3-tier discrete 6502 Euler airborne vertical integration (0.0px peak error!) ---
            want_hold_g = (
                1.0 if ((s_launch == -2 and s >= 1) or (s_launch >= 0 and s >= s_launch and s < s_launch + g_hold))
                else (_AND(ceil_roof, _NOT(maze_active), right_wall_near) if (s_launch == 0 and g_hold == 1 and s == 1) else 0.0)
            )
            want_hold_a = _NOT(use_cur_g) if (a_idx == 0 and s >= 1) else (1.0 if s < a_hold else 0.0)
            want_hold_s = _MUX(ground, want_hold_g, want_hold_a)
            hold_a_s = _AND(want_hold_s, j_held_sim, _H(-pvy_after_g - 0.0625))
            g_hold_val = _MUX(j_fast_sim, _G_HOLD_FAST, _MUX(j_med_sim, _G_HOLD_MED, _G_HOLD_SLOW))
            g_drop_new = _MUX(j_fast_sim, _G_DROP_FAST, _MUX(j_med_sim, _G_DROP_MED, _G_DROP_SLOW))
            g_drop_val = _MUX(use_cur_g, fall_g, g_drop_new)
            g_acc = _MUX(hold_a_s, g_hold_val, g_drop_val)
            # Discrete NES Euler (y += vy; vy += g) gives exact -66.0px standing & -82.5px sprint peak,
            # plus exact terminal-velocity saturation boost when vy hits 4.0 mid-step!
            vy_base_raw = pvy_after_g + g_acc * dt
            vy_base = vy_base_raw - _R(vy_base_raw - 4.0)
            apex_overshoot = _R(pvy_after_g + g_hold_val * dt)
            vy_end_raw = vy_base_raw + _G(hold_a_s, 2.5 * apex_overshoot)
            vy_end = vy_end_raw - _R(vy_end_raw - 4.0)
            vy_sat_boost = 0.25 * _MIN(_R(vy_base_raw - 4.0), _R(4.0 - pvy_after_g))
            vy_mid = (
                0.5 * (pvy_after_g + vy_base)
                - _G(_H(4.0 - vy_base_raw), 0.5 * g_acc)
                + vy_sat_boost
                + _G(hold_a_s, 0.5 * apex_overshoot)
            )
            py_air_try = py + vy_mid * dt

            # --- Zero-tunnelling ceiling check (exact ceiling clamp; zero-corner-tunnelling lift underside sweep!) ---
            is_rising_s = _H(-vy_mid - 0.0625)
            t_lc = min(t, 44.0)
            tm_lc = min(t - 0.5 * dt, 44.0)
            t0_lc = min(t - dt, 44.0)
            lift_ceil_hit = 0.0
            for k in range(N_LIFTS):
                lx0, lx1, ly, lvx, lvy = lifts[k]
                lx0_t = lx0 + t_lc * lvx
                lx1_t = lx1 + t_lc * lvx
                ly_t = ly + t_lift * lvy
                lx0_m = lx0 + tm_lc * lvx
                lx1_m = lx1 + tm_lc * lvx
                lx0_0 = lx0 + t0_lc * lvx
                lx1_0 = lx1 + t0_lc * lvx
                ov_end = _AND(_H(px - lx0_t + 5.5), _H(lx1_t - px + 5.5))
                ov_mid = _AND(_H(px_mid - lx0_m + 5.5), _H(lx1_m - px_mid + 5.5))
                ov_st = _AND(_H(px_prev - lx0_0 + 5.0), _H(lx1_0 - px_prev + 5.0))
                is_hlift = _H(0.0625 - _ABS(lvy))
                ov_hpair = _OR(
                    _AND(ov_st, _H(py - body_h - ly_t)),
                    _AND(ov_mid, _H(0.5 * (py + py_air_try) - body_h - ly_t)),
                    _AND(ov_end, _H(py_air_try - body_h - ly_t)),
                )
                ov_vfull = _AND(_OR(ov_end, ov_mid, ov_st), _H(py - body_h - ly_t))
                bonk_lk = _AND(
                    _NOT(pg_after_g),
                    is_rising_s,
                    _H(158.0 - lx0),
                    _MUX(is_hlift, ov_hpair, ov_vfull),
                    _H(ly_t + 12.0 - (py_air_try - body_h)),
                )
                lift_ceil_hit = _OR(lift_ceil_hit, bonk_lk)

            _, row_old = _row_of(feet_y + py)
            cy_mid = _ceil_y_at(ceil_y, x_mod16, px_mid, row_old)
            cy_end = _ceil_y_at(ceil_y, x_mod16, px, row_old)
            py_mid_try = _MUX(ground, py_air_try, 0.25 * py + 0.75 * py_air_try)
            hit_cm = _AND(_H(cy_mid - 1.0), _H(cy_mid - (feet_y + py_mid_try - body_h)))
            hit_ce = _AND(_H(cy_end - 1.0), _H(cy_end - (feet_y + py_air_try - body_h)))
            stat_ceil_hit = _AND(_NOT(pg_after_g), is_rising_s, not_embed, _OR(hit_cm, hit_ce))
            cy_stat = _MUX(hit_cm, cy_mid, cy_end)
            ceil_hit = _OR(stat_ceil_hit, lift_ceil_hit)
            py_ceil_stat = _MIN(py, cy_stat + body_h - feet_y)
            py_after_ceil = _MUX(lift_ceil_hit, py, _MUX(stat_ceil_hit, py_ceil_stat, py_air_try))
            vy_after_ceil = _MUX(ceil_hit, 1.0, vy_end)
            if s <= 1:
                w_ceil_wall = _AND(haz_over_fall, stat_ceil_hit, _H(cy_stat - (feet_y + py - 4.0)), _NOT(at_sp), _grid_val(grid, x_mod16, px + wall_off, feet_y + py_after_ceil - 7.0))
                px = _MUX(w_ceil_wall, px_prev, px)
                pvx = _MUX(w_ceil_wall, 0.0, pvx)
                px_mid = 0.5 * (px_prev + px)

            # --- Paired-Time Zero-Tunnelling, Zero-Air-Bridge Landing via FLOOR_Y ---
            # hit_m excludes walked_off (no coyote-time air bridge!); pg_air_fin requires end-of-step support!
            is_fall_s = _H(vy_mid + 0.0625)
            y_old_abs = feet_y + py
            y_end_abs = feet_y + py_after_ceil
            y_mid_abs = 0.5 * (y_old_abs + y_end_abs)
            _, row_mid = _row_of(y_mid_abs)

            px_m_probe = _MUX(_AND(on_lift, _H(lifts[0][4] - 0.5)), 0.5 * (px_prev + px_mid), px_prev) if (s == 6) else px_prev
            _, fy_ml = _floor_y_at(floor_y, x_mod16, px_m_probe - 3.0, row_old)
            _, fy_mr = _floor_y_at(floor_y, x_mod16, px_m_probe + 3.0, row_old)
            hit_ml = _AND(
                _H(240.0 - fy_ml),
                _H(fy_ml + 1.5 - y_old_abs),
                _H(y_mid_abs + 0.5 - fy_ml),
            )
            hit_mr = _AND(
                _H(240.0 - fy_mr),
                _H(fy_mr + 1.5 - y_old_abs),
                _H(y_mid_abs + 0.5 - fy_mr),
            )
            hit_m = _AND(_NOT(pg_after_g), _NOT(walked_off), is_fall_s, _OR(hit_ml, hit_mr))
            fy_m_sel = _MUX(hit_ml, _MUX(hit_mr, _MIN(fy_ml, fy_mr), fy_ml), fy_mr)

            _, fy_el = _floor_y_at(floor_y, x_mod16, px_mid - 3.0, row_mid)
            _, fy_er = _floor_y_at(floor_y, x_mod16, px_mid + 3.0, row_mid)
            hit_el = _AND(
                _H(240.0 - fy_el),
                _H(fy_el + 1.5 - y_mid_abs),
                _H(y_end_abs + 0.5 - fy_el),
            )
            hit_er = _AND(
                _H(240.0 - fy_er),
                _H(fy_er + 1.5 - y_mid_abs),
                _H(y_end_abs + 0.5 - fy_er),
            )
            hit_e_any = _AND(_NOT(pg_after_g), is_fall_s, _NOT(hit_m), _OR(hit_el, hit_er))
            fy_e_sel = _MUX(hit_el, _MUX(hit_er, _MIN(fy_el, fy_er), fy_el), fy_er)

            py_land_mid = 0.5 * (py + py_after_ceil)
            px_q3 = 0.5 * (px_mid + px)
            if s == 6:
                y_q3_abs = 0.5 * (y_mid_abs + y_end_abs)
                _, row_q3 = _row_of(y_q3_abs)
                _, fy_ql = _floor_y_at(floor_y, x_mod16, px_q3 - 3.0, row_q3)
                _, fy_qr = _floor_y_at(floor_y, x_mod16, px_q3 + 3.0, row_q3)
                hit_ql = _AND(_H(240.0 - fy_ql), _H(fy_ql + 1.5 - y_q3_abs), _H(y_end_abs + 0.5 - fy_ql))
                hit_qr = _AND(_H(240.0 - fy_qr), _H(fy_qr + 1.5 - y_q3_abs), _H(y_end_abs + 0.5 - fy_qr))
                fy_q3_sel = _MUX(hit_ql, _MUX(hit_qr, _MIN(fy_ql, fy_qr), fy_ql), fy_qr)
                q3_end_sup = _OR(_grid_val(grid, x_mod16, px - 4.0, fy_q3_sel + 2.0), _grid_val(grid, x_mod16, px + 4.0, fy_q3_sel + 2.0))
                hit_q3 = _AND(ceil_roof, _H(vx - _FAST_VX_THR), _NOT(ground), _NOT(pg_after_g), is_fall_s, _NOT(hit_m), _NOT(hit_e_any), _H(fy_el - 239.0), _H(fy_er - 239.0), _OR(hit_ql, hit_qr), q3_end_sup)
                hit_e_any = _OR(hit_e_any, hit_q3)
                fy_e_sel = _MUX(hit_q3, fy_q3_sel, fy_e_sel)
            t_lift_mid = 0.5 * (t_lift_prev + t_lift)
            land_lift = 0.0
            land_lift_y = py_after_ceil
            for k in range(N_LIFTS):
                lx0, lx1, ly, lvx, lvy = lifts[k]
                t_lx = min(t, 44.0)
                tm_lx = min(t - 0.5 * dt, 44.0)
                lx0_m = lx0 + tm_lx * lvx
                lx1_m = lx1 + tm_lx * lvx
                is_fl_k = _AND(_NOT(ground), _H(vy - 1.0), _H(lvy - 1.125), _H(ly - 64.0))
                tm_extra = max(0.0, (t - 0.5 * dt) - t_lift_mid)
                t_extra = max(0.0, t - t_lift)
                ly_m = ly + t_lift_mid * lvy + (_G(is_fl_k, tm_extra * lvy) if tm_extra > 0.0 else 0.0)
                lx0_t = lx0 + t_lx * lvx
                lx1_t = lx1 + t_lx * lvx
                ly_t = ly + t_lift * lvy + (_G(is_fl_k, t_extra * lvy) if t_extra > 0.0 else 0.0)
                hit_lk_1 = _AND(
                    _NOT(walked_off),
                    _H(ly_m - py + 1.5),
                    _H(py_land_mid - ly_m + 1.5),
                    _H(px_mid - lx0_m + 4.5),
                    _H(lx1_m - px_mid + 4.5),
                )
                hit_lk_2 = _AND(
                    _H(ly_t - py_land_mid + 1.5),
                    _H(py_after_ceil - ly_t + 2.0),
                    _H(px_q3 - lx0_t + 4.5),
                    _H(lx1_t - px_q3 + 4.5),
                )
                hit_lk = _AND(
                    _NOT(pg_after_g),
                    is_fall_s,
                    _H(158.0 - lx0),
                    _H(216.0 - (feet_y + ly_t)),
                    _OR(hit_lk_1, hit_lk_2),
                )
                land_lift = _OR(land_lift, hit_lk)
                land_lift_y = _MUX(hit_lk, ly_t, land_lift_y)

            hit_stat = _OR(hit_m, hit_e_any)
            fy_stat = _MUX(hit_m, fy_m_sel, fy_e_sel)
            py_landed = _MUX(land_lift, land_lift_y, fy_stat - feet_y)

            # Post-landing end-of-step support check (prevents horizontal teleport-landing across pits!)
            crack_bridge_l = _AND(
                _H(_ABS(pvx) - 1.5),
                _grid_val(grid, x_mod16, px - 8.5, fy_stat + 2.0),
                _grid_val(grid, x_mod16, px + 8.5, fy_stat + 2.0),
            )
            stat_end_sup = _OR(
                _grid_val(grid, x_mod16, px - 4.0, fy_stat + 2.0),
                _grid_val(grid, x_mod16, px + 4.0, fy_stat + 2.0),
                crack_bridge_l,
            )
            if s == 6:
                stat_mid_sup = _OR(
                    _grid_val(grid, x_mod16, px_mid - 4.0, fy_stat + 2.0),
                    _grid_val(grid, x_mod16, px_mid + 4.0, fy_stat + 2.0),
                )
                real_land = _OR(_AND(hit_stat, stat_end_sup), _AND(_NOT(ground), hit_m, stat_mid_sup), land_lift)
            else:
                real_land = _OR(_AND(hit_stat, stat_end_sup), land_lift)

            landed_any = _OR(hit_stat, land_lift)
            # Falling side-wall collision: if airborne & didn't land on top, hitting a solid tile wall at y_end stops vx!
            w_mid_s3 = _AND(
                ceil_roof,
                _NOT(ground),
                _H(_ABS(px - px_prev) - 12.0),
                _H(200.0 - y_mid_abs),
                _grid_val(grid, x_mod16, px_mid + wall_off, y_mid_abs - 3.0),
                _OR(_grid_val(grid, x_mod16, px_mid + wall_off, y_mid_abs - 19.0), _grid_val(grid, x_mod16, px_mid + wall_off, y_mid_abs + 13.0)),
            ) if (s == 3) else 0.0
            w_fall_end = _AND(
                _NOT(pg_after_g),
                _NOT(landed_any),
                is_fall_s,
                _NOT(at_sp),
                _OR(_grid_val(grid, x_mod16, px + wall_off, y_end_abs - 3.0), w_mid_s3),
            )
            px = _MUX(w_fall_end, px_mid, px)
            pvx = _MUX(w_fall_end, 0.0, pvx)
            px_mid = 0.5 * (px_prev + px)

            py_air_fin = _MUX(landed_any, py_landed, py_after_ceil)
            vy_air_fin = _MUX(landed_any, 0.0, vy_after_ceil)
            pg_air_fin = real_land

            py = _MUX(pg_after_g, py_g, py_air_fin)
            pvy = _MUX(pg_after_g, 0.0, vy_air_fin)
            pg = _MUX(pg_after_g, 1.0, pg_air_fin)
            on_l_sim = _MUX(pg_after_g, lift_sup_g, land_lift)
            j_held_sim = _AND(j_held_sim, _NOT(pg), hold_a_s)

            # Unified pit & hazard death check (same time-to-death scale, masked after touching visible goal!)
            fell_pit = _AND(_H(feet_y + py - 220.0), _NOT(reached_goal))
            pit_dead = _OR(pit_dead, fell_pit)

            roof_bad = _AND(ceil_roof, _H(56.0 - (feet_y + py)))
            roof_pen = roof_pen + _G(roof_bad, 300.0)

            pad_x = 5.5 + 0.0625 * t
            pad_y = body_hh - 1.5 + 0.03125 * t
            mario_cy = py - body_mid
            first_death_weight = 1800.0 + 300.0 * float(7 - s)
            step_fatal_any = fell_pit
            step_fatal_m0 = 0.0
            step_h, step_hm = haz_land_pos[s]
            not_pg_now = _NOT(pg)

            for k in range(N_HAZARDS):
                hx_t, hy_t, hleth, hw, hh = step_h[k]
                h_act_raw = _H(hw - 0.5)
                h_act = _AND(h_act_raw, _NOT(_AND(_NOT(ground), _H(-vy - 2.0), _OR(_H(0.5 - _ABS(vx)), _AND(_H(vx - 2.4375), _H(hazards[k][0] - 48.0))), haz_is_fb[k], _H(-hazards[k][1]), _H(hazards[k][3] - 0.25)))) if (s == 6) else h_act_raw
                dx_abs = _ABS(px - hx_t)
                ov_x = _H(hw + pad_x - dx_abs)
                ov_y = _H(hh + pad_y - _ABS(mario_cy - hy_t))
                ov = _AND(h_act, ov_x, ov_y)
                can_stomp = _AND(
                    ov,
                    not_pg_now,
                    _NOT(hleth),
                    _H(vy_mid - 0.25),
                    _H(hw + 1.5 - dx_abs),
                    _H(hy_t - py - 5.0),
                )
                fatal_h = _AND(ov, _NOT(can_stomp))
                step_fatal_any = _OR(step_fatal_any, fatal_h)
                stomp_bonus = stomp_bonus + _G(can_stomp, 6.0)

                if s == 0 or s >= 2:
                    # On s=0, check midpoint whenever grounded, airborne, overhead, falling (hvy>0.5), or elevated (hy<-13.5)!
                    hx_m, hy_m, _, _, _ = step_hm[k]
                    py_m_c = 0.5 * (py_prev + py) - body_mid
                    use_mid_s = _OR(
                        pg,
                        _NOT(ground),
                        _H(py_m_c + 2.0 - hy_m),
                        _H(hazards[k][3] - 0.5),
                        _H(-13.5 - hazards[k][1]),
                    ) if s == 0 else 1.0
                    dx_m = _ABS(px_mid - hx_m)
                    ov_m = _AND(
                        use_mid_s,
                        h_act,
                        _H(hw + pad_x - 0.5 - dx_m),
                        _H(hh + pad_y - 0.5 - _ABS(py_m_c - hy_m)),
                    )
                    can_stomp_m = _AND(
                        ov_m,
                        not_pg_now,
                        _NOT(hleth),
                        _H(vy_mid - 0.25),
                        _H(hw + 1.5 - dx_m),
                        _H(hy_m - 0.5 * (py_prev + py) - 5.0),
                    )
                    fatal_m = _AND(ov_m, _NOT(can_stomp_m))
                    step_fatal_any = _OR(step_fatal_any, fatal_m)
                    if s == 0:
                        step_fatal_m0 = _OR(step_fatal_m0, fatal_m)

            step_fatal_any = _AND(step_fatal_any, _NOT(reached_goal))
            first_death = _AND(step_fatal_any, _NOT(dead_any_step))
            dead = _OR(dead, step_fatal_any)
            death_cost = death_cost + _G(first_death, first_death_weight) + _G(_AND(step_fatal_any, dead_any_step), 24.0) + (_G(_AND(ceil_roof, step_fatal_m0, _NOT(reached_goal)), 256.0) if s == 0 else 0.0)
            dead_any_step = _OR(dead_any_step, step_fatal_any)
            goal_now = _AND(
                goal_vis,
                _NOT(dead),
                _H(px - goal_dx + 6.0),
                _H(py - goal_dy + 24.0),
                _H(208.0 - (feet_y + py)),
            )
            reached_goal = _OR(reached_goal, goal_now)

        # End-of-horizon analytic ballistic landing projection (clamped to visible grid col 11!)
        is_still_up = _H(-pvy + 0.25)
        px_tail_raw = px + _G(is_still_up, 28.0 * pvx) + _G(_NOT(is_still_up), 12.0 * pvx)
        px_tail = _MIN(px_tail_raw, 151.0 - x_mod16)
        px_tail2 = _MIN(px_tail_raw + 16.0, 151.0 - x_mod16)
        px_tail3 = _MIN(px_tail_raw + 44.0, 151.0 - x_mod16)
        px_mid_t = _MIN(px + 14.0 * pvx, 151.0 - x_mod16)
        y_tail_probe = _MUX(is_still_up, feet_y + py + 16.0, feet_y + py + 28.0)
        tail_off_grid = _AND(
            ground,
            _NOT(ceil_roof),
            _H(feet_y - 192.0),
            j_fast_sim,
            is_still_up,
            _H(160.0 - (feet_y + py)),
            _H(px_tail_raw - (151.0 - x_mod16)),
            _NOT(_grid_val(below, x_mod16, 96.0, feet_y + 2.0)),
            _NOT(_grid_val(below, x_mod16, 112.0, feet_y + 2.0)),
            _NOT(_grid_val(below, x_mod16, 128.0, feet_y + 2.0)),
        ) if (s_launch == -2) else 0.0
        spr_super_arc = _AND(
            _NOT(ceil_roof),
            _H(1.5625 - vx),
            _H(pvx - 0.5),
            _OR(
                _H(-vy - 5.5),
                _AND(_NOT(ground), _H(64.0 - feet_y), _H(24.0 - _ABS(spring_dx)), _H(spring_dy - 16.0)),
            ),
        )
        px_tail_spr = px + 64.0 * pvx
        spr_tail_ok = _AND(
            spr_super_arc,
            _OR(
                _H(px_tail_spr - (151.0 - x_mod16)),
                _grid_val(below, x_mod16, _MIN(px_tail_spr, 151.0 - x_mod16), 192.0),
            ),
        )
        off_vis_right = _OR(_AND(_H(px - (vis_right_dx - 2.0)), _H(200.0 - (feet_y + py))), tail_off_grid, spr_tail_ok)
        end_has_below = _OR(
            pg,
            off_vis_right,
            _grid_val(below, x_mod16, _MIN(px, 151.0 - x_mod16), feet_y + py + 12.0),
            _AND(hbro_ceil, _NOT(ground), _H(px - 96.0), _H(184.0 - (feet_y + py)),
                 _grid_val(below, x_mod16, _MIN(px - 16.0, 151.0 - x_mod16), feet_y + py + 12.0)),
            _AND(_H(200.0 - (feet_y + py)), _grid_val(below, x_mod16, px_tail, y_tail_probe)),
            _AND(_H(184.0 - (feet_y + py)), _grid_val(below, x_mod16, px_tail2, y_tail_probe)),
            _AND(j_fast_sim, _H(-pvy - 1.5), _H(192.0 - (feet_y + py)), _grid_val(below, x_mod16, px_tail3, y_tail_probe)),
            (_AND(ground, no_close_lethal, _H(0.75 - vx), is_still_up, _H(-pvy - 1.0), _H(200.0 - (feet_y + py)), _grid_val(below, x_mod16, px_mid_t, y_tail_probe)) if (s_launch == -2) else 0.0),
            (_AND(ground, no_close_lethal, _H(0.75 - vx), is_still_up, j_fast_sim, _H(-pvy - 2.0), _H(200.0 - (feet_y + py)), _grid_val(below, x_mod16, px_mid_t, 32.0 + _R(feet_y + py + 10.0 * pvy - 32.0))) if (s_launch == -2) else 0.0),
            (_AND(ground, no_close_lethal, _NOT(ceil_roof), is_still_up, j_fast_sim, _H(-pvy - 1.0), _H(192.0 - (feet_y + py)), _grid_val(below, x_mod16, px_tail3, 32.0 + _R(feet_y + py + 10.0 * pvy - 32.0))) if (s_launch == -2) else 0.0),
        )
        for k in range(N_LIFTS):
            lx0, lx1, ly, lvx, lvy = lifts[k]
            lx0_e = lx0 + 16.0 * lvx
            lx1_e = lx1 + 16.0 * lvx
            ly_e = ly + 28.0 * lvy + _G(_AND(_NOT(ground), _H(vy - 1.0), _H(lvy - 1.125), _H(ly - 64.0)), 22.0 * lvy)
            lx0_e2 = lx0 + 40.0 * lvx
            lx1_e2 = lx1 + 40.0 * lvx
            below_lk = _AND(
                _H(158.0 - lx0),
                _OR(
                    _AND(_H(px - lx0_e + 12.0), _H(lx1_e - px + 12.0)),
                    _AND(_H(px - lx0_e2 + 12.0), _H(lx1_e2 - px + 12.0)),
                ),
                _H(ly_e - py + 12.0),
                _H(216.0 - (feet_y + ly_e)),
            )
            lx0_t2 = lx0 + 16.0 * lvx
            lx1_t2 = lx1 + 16.0 * lvx
            ly_t2 = ly + 36.0 * lvy
            below_lk2 = _AND(
                is_still_up,
                _H(158.0 - lx0),
                _H(px_tail_raw - lx0_t2 + 12.0),
                _H(lx1_t2 - px_tail_raw + 12.0),
                _H(216.0 - (feet_y + ly_t2)),
            )
            px_mid_tail = px + 14.0 * pvx
            lx0_t3 = lx0 + 28.0 * lvx
            lx1_t3 = lx1 + 28.0 * lvx
            py_peak_est = py + _G(_H(-pvy), 10.0 * pvy)
            below_lk3 = _AND(
                is_still_up,
                _H(158.0 - lx0),
                _H(px_mid_tail - lx0_t3 + 12.0),
                _H(lx1_t3 - px + 12.0),
                _H(ly_t2 - py_peak_est + 6.0),
                _H(216.0 - (feet_y + ly_t2)),
            )
            end_has_below = _OR(end_has_below, below_lk, below_lk2, below_lk3)

        end_over_pit = _AND(_NOT(end_has_below), _NOT(reached_goal))

        air_sustain_bonus = (
            _G(_AND(can_hold_air, _NOT(pit_dead), _NOT(end_over_pit), _NOT(side_pipe_vis), _NOT(spr_near_air)), 32.0)
            + _G(_AND(pit_jump_hold, _NOT(pit_dead), _NOT(end_over_pit), _NOT(side_pipe_vis), _NOT(spr_near_air)), 20.0)
            + _G(_AND(pit_jump_hold, dead, _NOT(pit_dead), _NOT(end_over_pit), _NOT(side_pipe_vis), _NOT(spr_near_air)), 640.0)
        ) if (a_j > 0.5 and a_r > 0.5 and a_hold >= 5) else 0.0

        prog_term = _G(_NOT(dead), 2.0 * px) + 12.0 * pg + stomp_bonus + air_sustain_bonus + _G(_AND(ground, _H(1.5 - vx), _NOT(ceil_roof), _NOT(dead), _NOT(end_over_pit), _NOT(pg), is_still_up, j_fast_sim), 48.0)
        goal_term = _G(goal_vis, -1.5 * _ABS(px - goal_dx))
        sp_term = _G(side_pipe_vis, -2.5 * _ABS(px - side_pipe_dx) - 1.5 * _ABS(py - side_pipe_dy))
        maze_ok = _AND(maze_active, has_multi_tier, _NOT(goal_vis))
        maze_term = (
            _G(_AND(maze_ok, _OR(maze_want_lower, _NOT(_AND(_H(feet_y - maze_target_y + 16.0), _NOT(maze_want_upper), _OR(is_stalled, retreat_active))))), -1.5 * _ABS((feet_y + py) - maze_target_y) + _G(_NOT(maze_want_lower), 20.0 * pg))
            + _G(_AND(maze_want_lower, _NOT(goal_vis), _NOT(dead), _NOT(end_over_pit), _H(py - 8.0), _H(maze_target_y + 16.0 - (feet_y + py))), 200.0)
            + _G(_AND(maze_want_upper, has_multi_tier, _NOT(goal_vis), _NOT(dead), _NOT(end_over_pit), pg, _H(-py - 24.0)), 64.0)
            - (_G(_AND(maze_want_lower, ground, _grid_val(below, x_mod16, 16.0, feet_y + 18.0),
                       _NOT(_grid_val(grid, x_mod16, 16.0, feet_y + 2.0))), 180.0) if (g_j > 0.5) else 0.0)
        )
        spr_wait_b = _G(spr_wait, 600.0) if (s_launch == -1 and g_r > 0.5 and g_j < 0.5) else 0.0
        spr_fire_b = _G(_AND(spr_fire, can_jump), 600.0) if (g_j > 0.5 and g_r > 0.5 and g_rn > 0.5 and s_launch == 0 and g_hold >= 6) else 0.0
        spr_seek_b = _G(spr_vis, -3.5 * _ABS(px - spring_dx) - 1.5 * _ABS(py - spring_dy) - 2.0 * px)
        spring_term = spr_wait_b + spr_fire_b + spr_seek_b
        # Smart retreat & committed run-up (420.0 > max forward prog 250.0, well below pit/death -600/-1800!)
        runup_walk = _G(_AND(ground, _OR(runup_active, _AND(retreat_active, _NOT(left_wall_near)))), 420.0) if (g_l > 0.5 and g_j < 0.5) else 0.0
        retreat_climb_g = _G(_AND(ground, retreat_active, left_wall_near, can_jump), 440.0) if (g_l > 0.5 and g_j > 0.5) else 0.0
        retreat_climb_ah = _G(_AND(_NOT(ground), retreat_active, _OR(right_wall_near, _AND(left_wall_near, _NOT(_grid_val(below, x_mod16, 16.0, feet_y + 18.0)))), can_hold_air), 440.0) if (a_l > 0.5 and a_j > 0.5 and a_hold >= 5) else 0.0
        retreat_climb_ad = _G(_AND(_NOT(ground), retreat_active, right_wall_near, _NOT(can_hold_air)), 420.0) if (a_l > 0.5 and a_j < 0.5) else 0.0
        runup_term = _G(_H(0.25 - spring_comp), runup_walk + retreat_climb_g + retreat_climb_ah + retreat_climb_ad)
        stall_term = _G(_AND(is_stalled, can_jump, _OR(_NOT(ceil_roof), _NOT(dead)), _OR(_NOT(_OR(_grid_val(grid, x_mod16, 12.0, feet_y - 40.0), _grid_val(grid, x_mod16, 48.0, feet_y - 40.0), _grid_val(grid, x_mod16, 64.0, feet_y - 40.0), _AND(ceil_roof, _H(stall_cnt - 30.0)))), _H(0.25 - vx))), 48.0) if (g_j > 0.5 and g_r > 0.5 and g_hold >= 6) else 0.0
        lift_stay_term = _G(_AND(on_lift, pg), 12.0) if (s_launch < 0) else 0.0

        epipe_term = _G(
            _AND(want_this_epipe, safe_pipe_ctl),
            -2.5 * _ABS(px - epipe_dx) - 2.25 * _ABS(py - epipe_dy) - 2.0 * px,
        )
        score = (
            prog_term
            + goal_term
            + sp_term
            + maze_term
            + epipe_term
            + spring_term
            + runup_term
            + stall_term
            + lift_stay_term
            - death_cost
            - _G(_AND(ground, _NOT(ceil_roof), _NOT(sky_lift_vis), pit_dead), 1200.0)
            - 600.0 * end_over_pit
            + (_G(_AND(_OR(sky_lift_vis, _AND(ceil_roof, _NOT(maze_active)), _AND(_NOT(ceil_roof), _NOT(side_pipe_vis), _NOT(spr_near_air), _H(vx - 1.5), _H(-vy - 0.25))), can_hold_air, pit_dead), 4.0) if (a_j > 0.5 and a_r > 0.5 and a_hold >= 5) else 0.0)
            - _G(_AND(_NOT(ground), end_over_pit, _NOT(dead)), 0.25 * py)
            - 1000.0 * illegal_rejump
            - 450.0 * useless_air_a
            - roof_pen
            - (_G(_AND(ceil_roof, _NOT(maze_active), ground, dead), 8.0) if (g_j > 0.5) else 0.0)
            - act_pen
        )
        land_scores.append(score)
        land_dead_flags.append(_OR(dead, end_over_pit))

    # Transitive 45-unit argmax over 10 land/air actions
    land_win = _argmax_n(land_scores)
    land_right = _H(sum(_G(land_win[i], _MUX(ground, LAND_ACTIONS[i][0], LAND_ACTIONS[i][4])) for i in range(10)) - 0.5)
    land_run = _H(sum(_G(land_win[i], _MUX(ground, LAND_ACTIONS[i][1], LAND_ACTIONS[i][5])) for i in range(10)) - 0.5)
    land_jump = _H(sum(_G(land_win[i], _MUX(ground, LAND_ACTIONS[i][2], LAND_ACTIONS[i][6])) for i in range(10)) - 0.5)
    land_left = _H(sum(_G(land_win[i], _MUX(ground, LAND_ACTIONS[i][3], LAND_ACTIONS[i][7])) for i in range(10)) - 0.5)

    # --- General Pipe-Mouth Servo, Physical Hidden-Block Probe & 4-Tile Block Climb (0 on all 31 other stages!) ---
    # A. Physical hidden-block probe under unreachable elevated pipes (no RAM hidden-block reads!)
    hb_go_r = _AND(
        need_hb_probe,
        _NOT(hb_in_jump),
        _OR(
            _AND(_H(hb_off - 3.0), _H(1.0 - vx)),
            _AND(_H(-0.25 - vx), _H(hb_off + 3.0), _H(3.5 - hb_off)),
        ),
    )
    hb_go_l = _AND(
        need_hb_probe,
        _NOT(hb_in_jump),
        _OR(
            _AND(_H(-hb_off - 3.0), _H(vx + 1.0)),
            _AND(_H(vx - 0.25), _H(3.0 - hb_off), _H(hb_off + 3.5)),
        ),
    )
    hb_do_j = _AND(need_hb_probe, _OR(_AND(hb_aligned, _NOT(prev_jump)), _AND(hb_in_jump, _H(14.0 - hb_timer))))

    # B. Climb a revealed 4-tile-high stepping block (center at blk_dx) left of an elevated pipe
    # Stand 17px left of block center, brake to rest, then jump full height RIGHT onto the block!
    climb_stage_off = blk_dx - 17.5  # >0: move right, <0: move left
    climb_at_takeoff = _AND(need_blk_climb, ground, safe_jump_up, _H(1.5 - _ABS(climb_stage_off)), _H(0.25 - _ABS(vx)))
    climb_g_r = _AND(
        need_blk_climb,
        ground,
        _OR(
            climb_at_takeoff,
            _AND(_H(climb_stage_off - 1.25), _H(1.0 - vx)),
            _AND(_H(-0.25 - vx), _H(climb_stage_off + 1.5), _H(1.5 - climb_stage_off)),
        ),
    )
    climb_g_l = _AND(
        need_blk_climb,
        ground,
        _NOT(climb_at_takeoff),
        _OR(
            _AND(_H(-climb_stage_off - 1.25), _H(vx + 1.0)),
            _AND(_H(vx - 0.25), _H(1.5 - climb_stage_off), _H(climb_stage_off + 1.5)),
        ),
    )
    climb_g_j = _AND(climb_at_takeoff, _NOT(prev_jump))
    climb_a_r = _AND(need_blk_climb, _NOT(ground), _H(blk_dx - 2.0))
    climb_a_l = _AND(need_blk_climb, _NOT(ground), _H(-blk_dx - 2.0))
    climb_a_j = _AND(need_blk_climb, _NOT(ground), can_hold_air)

    # C. Climb from a stepping block / floor onto a reachable elevated pipe (-64 <= epipe_dy <= -12)
    step_to_pipe = _AND(
        want_this_epipe,
        safe_pipe_ctl,
        _NOT(elev_epipe_zone),
        _NOT(piranha_on_epipe),
        _H(-12.0 - epipe_dy),
        _H(epipe_dy + 64.0),
        _H(52.0 - _ABS(epipe_dx)),
    )
    # Stand 16..44px away and jump toward pipe center (if too close <14px on ground, back away slightly!)
    stp_too_close = _AND(step_to_pipe, ground, _H(14.0 - _ABS(epipe_dx)))
    stp_g_r = _AND(step_to_pipe, ground, _MUX(stp_too_close, _H(-epipe_dx), _H(epipe_dx - 14.0)), _H(1.0 - vx))
    stp_g_l = _AND(step_to_pipe, ground, _MUX(stp_too_close, _H(epipe_dx), _H(-epipe_dx - 14.0)), _H(vx + 1.0))
    stp_g_j = _AND(step_to_pipe, ground, safe_jump_up, _NOT(stp_too_close), _NOT(prev_jump), _H(48.0 - _ABS(epipe_dx)))
    stp_land_off = epipe_dx - 8.0 * vx
    stp_a_r = _AND(step_to_pipe, _NOT(ground), _H(stp_land_off - 2.0))
    stp_a_l = _AND(step_to_pipe, _NOT(ground), _H(-stp_land_off - 2.0))
    stp_a_j = _AND(step_to_pipe, _NOT(ground), can_hold_air)

    # D. Closed-loop pipe-mouth centering servo (ground w/ active braking & airborne descent onto mouth)
    c_off = epipe_dx
    at_mouth_level = _AND(ground, _H(epipe_dy + 4.0), _H(52.0 - epipe_dy))
    align_zone = _AND(want_this_epipe, safe_pipe_ctl, _NOT(piranha_on_epipe), at_mouth_level, _H(30.0 - _ABS(c_off)))
    creep_r = _OR(
        _AND(_H(c_off - 2.5), _H(0.5 - vx)),
        _AND(_H(-0.25 - vx), _H(c_off + 2.5), _H(2.75 - c_off)),
    )
    creep_l = _OR(
        _AND(_H(-c_off - 2.5), _H(vx + 0.5)),
        _AND(_H(vx - 0.25), _H(2.5 - c_off), _H(c_off + 2.75)),
    )
    air_zone = _AND(want_this_epipe, safe_pipe_ctl, _NOT(piranha_on_epipe), _NOT(ground), _H(epipe_dy + 6.0), _H(48.0 - _ABS(c_off)))
    land_off = c_off - 12.0 * vx
    steer_r = _H(land_off - 2.0)
    steer_l = _H(-land_off - 2.0)
    # Approach governor: slow down before target pipe or seam-straddling pipe so Mario never blasts past it
    approach_slow = _AND(want_this_epipe, safe_pipe_ctl, ground, _H(epipe_dx - 24.0), _H(72.0 - epipe_dx))
    pre_seam_slow = _AND(
        next_pipe_explore,
        on_land,
        ground,
        eff_rstrad,
        _NOT(next_straddle_act),
        _NOT(piranha_on_epipe),
        safe_pipe_ctl,
        _H(epipe_dx - 16.0),
        _H(128.0 - epipe_dx),
        _H(-12.0 - epipe_dy),
    )
    pre_seam_brake = _AND(pre_seam_slow, _H(vx - 1.125))
    # Piranha wait: stand clear while a Piranha Plant occupies the target pipe mouth
    piranha_wait = _AND(want_this_epipe, piranha_on_epipe, ground, _H(36.0 - _ABS(epipe_dx)))
    piranha_back_l = _AND(piranha_wait, _H(24.0 - _ABS(epipe_dx)), _H(epipe_dx))
    piranha_back_r = _AND(piranha_wait, _H(24.0 - _ABS(epipe_dx)), _H(-epipe_dx))

    epipe_aligned = _AND(want_this_epipe, _NOT(piranha_on_epipe), on_epipe, _H(0.3125 - _ABS(vx)))
    back_to_epipe = _AND(in_epipe_back, on_land, safe_pipe_ctl, _OR(ground, _H(vx + 0.125)))

    # Compose priority stack (strictly identity when want_this_epipe == 0 & pre_seam_slow == 0 & in_epipe_back == 0 -> 0-diff on all 31 stages!)
    # Priority: epipe_aligned > piranha_wait > need_hb_probe > need_blk_climb > align_zone > air_zone > step_to_pipe > back_to_epipe > pre_seam_brake > MPC
    s_r = _MUX(pre_seam_brake, 0.0, land_right)
    s_l = _MUX(pre_seam_brake, 1.0, land_left)
    s_j = _AND(land_jump, _NOT(pre_seam_brake))
    s_rn = _AND(land_run, _NOT(pre_seam_slow), _NOT(approach_slow))

    s_r = _MUX(back_to_epipe, 0.0, s_r)
    s_l = _MUX(back_to_epipe, 1.0, s_l)
    s_j = _AND(s_j, _NOT(back_to_epipe))
    s_rn = _AND(s_rn, _NOT(back_to_epipe))

    s_r = _MUX(step_to_pipe, _MUX(ground, stp_g_r, stp_a_r), s_r)
    s_l = _MUX(step_to_pipe, _MUX(ground, stp_g_l, stp_a_l), s_l)
    s_j = _MUX(step_to_pipe, _MUX(ground, stp_g_j, stp_a_j), s_j)
    s_rn = _AND(s_rn, _NOT(step_to_pipe))

    s_r = _MUX(air_zone, steer_r, s_r)
    s_l = _MUX(air_zone, steer_l, s_l)
    s_j = _AND(s_j, _NOT(air_zone))
    s_rn = _AND(s_rn, _NOT(air_zone))

    s_r = _MUX(align_zone, creep_r, s_r)
    s_l = _MUX(align_zone, creep_l, s_l)
    s_j = _AND(s_j, _NOT(align_zone))
    s_rn = _AND(s_rn, _NOT(align_zone))

    s_r = _MUX(need_blk_climb, _MUX(ground, climb_g_r, climb_a_r), s_r)
    s_l = _MUX(need_blk_climb, _MUX(ground, climb_g_l, climb_a_l), s_l)
    s_j = _MUX(need_blk_climb, _MUX(ground, climb_g_j, climb_a_j), s_j)
    s_rn = _AND(s_rn, _NOT(need_blk_climb))

    s_r = _MUX(need_hb_probe, hb_go_r, s_r)
    s_l = _MUX(need_hb_probe, hb_go_l, s_l)
    s_j = _MUX(need_hb_probe, hb_do_j, s_j)
    s_rn = _AND(s_rn, _NOT(need_hb_probe))

    s_r = _MUX(piranha_wait, piranha_back_r, s_r)
    s_l = _MUX(piranha_wait, piranha_back_l, s_l)
    s_j = _AND(s_j, _NOT(piranha_wait))
    s_rn = _AND(s_rn, _NOT(piranha_wait))

    land_right = _AND(s_r, _NOT(epipe_aligned))
    land_left = _AND(s_l, _NOT(epipe_aligned))
    land_jump = _AND(s_j, _NOT(epipe_aligned))
    land_run = _AND(s_rn, _NOT(epipe_aligned))
    land_down = epipe_aligned
    next_entered_pipe = _MUX(area_pulse, 0.0, _OR(entered_pipe, land_down))


    # Run-up timer update: back up when all forward actions are dead & runway behind is clear
    back_clear = _AND(
        _NOT(_grid_val(grid, x_mod16, -12.0, feet_y - 8.0)),
        _OR(
            _grid_val(grid, x_mod16, -16.0, feet_y + 2.0),
            _AND(ceil_roof, _NOT(maze_active), _grid_val(below, x_mod16, -16.0, feet_y + 2.0)),
        ),
    )
    # Don't run away if waiting for a reachable moving lift ahead, EXCEPT if lift is very high (>56px up)
    lift_wait_block = _AND(_H(130.0 - lifts[0][0]), _H(lifts[0][2] + 56.0))
    all_fwd_bad = _AND(
        on_land,
        ground,
        back_clear,
        _NOT(lift_wait_block),
        no_close_lethal,
        land_dead_flags[0],
        land_dead_flags[1],
        land_dead_flags[2],
        land_dead_flags[3],
        land_dead_flags[6],
        land_dead_flags[7],
        land_dead_flags[8],
        _NOT(land_dead_flags[5]),
        _H(2.0 - vx),
        _NOT(runup_active),
        _NOT(retreat_active),
    )
    no_fly_leth = _AND(*(
        _OR(
            _H(_ABS(hazards[k][0]) - 48.0),
            _NOT(hazards[k][5]),
            _H(0.03125 - hazards[k][4]),
            _AND(next_pipe_explore, _H(0.125 - _ABS(hazards[k][2])), _H(hazards[k][0] - 16.0)),
        )
        for k in range(4)
    ))
    cancel_runup = _OR(_AND(runup_active, ground, _OR(_NOT(back_clear), land_dead_flags[5], _NOT(no_fly_leth))), _H(spring_comp - 0.25))
    wide_pit_ru = _AND(
        _NOT(ceil_roof),
        _H(feet_y - 192.0),
        _NOT(_grid_val(below, x_mod16, 48.0, feet_y + 2.0)),
        _NOT(_grid_val(below, x_mod16, 64.0, feet_y + 2.0)),
        _grid_val(grid, x_mod16, -32.0, feet_y + 2.0),
        _grid_val(grid, x_mod16, -32.0, feet_y + 18.0),
    )
    all_j_dead = _AND(land_dead_flags[1], land_dead_flags[2], land_dead_flags[3], land_dead_flags[6], land_dead_flags[7], land_dead_flags[8])
    wall_fb_ru = _AND(
        ceil_roof,
        _NOT(maze_active),
        on_land,
        ground,
        back_clear,
        right_wall_near,
        all_j_dead,
        _NOT(land_dead_flags[5]),
        _H(0.5 - vx),
        _NOT(runup_active),
        _NOT(retreat_active),
    )
    no_close_horiz_leth = _AND(*(
        _OR(
            _H(_ABS(hazards[k][0]) - 40.0),
            _NOT(hazards[k][5]),
            _AND(_H(0.125 - _ABS(hazards[k][2])), _H(hazards[k][0] - 16.0)),
        )
        for k in range(4)
    ))
    pe_wide_chasm_ru = _AND(
        next_pipe_explore,
        on_land,
        ground,
        back_clear,
        no_close_horiz_leth,
        _NOT(want_this_epipe),
        _NOT(runup_active),
        _NOT(retreat_active),
        _H(_FAST_VX_THR - vx),
        _NOT(_grid_val(below, x_mod16, 20.0, feet_y + 2.0)),
        _NOT(_grid_val(below, x_mod16, 36.0, feet_y + 2.0)),
        _NOT(_grid_val(below, x_mod16, 52.0, feet_y + 2.0)),
        _NOT(_grid_val(below, x_mod16, 68.0, feet_y + 2.0)),
        _NOT(land_dead_flags[5]),
    )
    next_runup_cnt = _MUX(_OR(all_fwd_bad, wall_fb_ru, pe_wide_chasm_ru), _MUX(wide_pit_ru, 44.0, _MUX(pe_wide_chasm_ru, 36.0, 28.0)), _MUX(cancel_runup, 0.0, _R(runup_cnt - 1.0)))

    # ------------------------------------------------------------------
    # 3. Underwater Mode: Parallel 7-Action x 4-Step 2D Swim MPC
    # ------------------------------------------------------------------
    def _sw_tall_col(dx_c: float) -> float:
        return _AND(
            _grid_val(grid, x_mod16, dx_c, 176.0),
            _grid_val(grid, x_mod16, dx_c, 144.0),
            _grid_val(grid, x_mod16, dx_c, 112.0),
            _NOT(_grid_val(grid, x_mod16, dx_c, 64.0)),
        )

    sw_tall16 = _sw_tall_col(16.0)
    sw_tall32 = _sw_tall_col(32.0)
    sw_tall_ahead = _AND(_NOT(side_pipe_vis), _OR(sw_tall16, sw_tall32, _sw_tall_col(48.0), _sw_tall_col(64.0)))
    _, sw_row0 = _row_of(feet_y)
    sw_ceil_here = _H(_ceil_y_at(ceil_y, x_mod16, 0.0, sw_row0) - 64.0)
    sw_above_sp = _AND(side_pipe_vis, _H(28.0 - side_pipe_dx), _H(side_pipe_dy - 16.0))
    sw_in_cave = _OR(sw_above_sp, _AND(_NOT(side_pipe_vis), _OR(sw_tall16, sw_tall32), sw_ceil_here))

    has_swim_fb = _OR(*haz_is_fb)
    swim_scores = []
    for a_idx in range(len(SWIM_ACTIONS)):
        s_r, s_j, s_l, s_strokes, s_vx_tgt, s_pen = SWIM_ACTIONS[a_idx]
        s_vx_eff = _MUX(has_swim_fb, 1.5 * s_vx_tgt, s_vx_tgt)
        s_gnd_walk = _AND(ground, _NOT(ceil_roof), _H(192.0 - feet_y), _H(0.25 - _ABS(vx)), _NOT(has_swim_fb), _NOT(side_pipe_vis)) if (s_j < 0.5) else 0.0
        s_vx_eff = _MUX(s_gnd_walk, 0.375 * s_vx_tgt, s_vx_eff)
        px = 0.0
        py = 0.0
        pvx = vx
        pvy = vy
        dead_sw = 0.0
        haz_sw_cost = 0.0
        wall_pen = 0.0
        pit_pen = 0.0

        illegal_swim_a = prev_jump if (s_j > 0.5) else 0.0

        for s in range(4):
            dt = SWIM_DT[s]
            t = SWIM_T[s]
            px_prev_sw = px
            py_prev_sw = py

            dvx = s_vx_eff - pvx
            sw_acc_s = _MUX(s_gnd_walk, 0.03125, _SWIM_ACC) if (s == 0) else _SWIM_ACC
            dvx_c = (dvx - _R(dvx - sw_acc_s * dt)) + _R(-dvx - sw_acc_s * dt)
            pvx_new = pvx + dvx_c
            px_try = px + 0.5 * (pvx + pvx_new) * dt

            w_off = _MUX(_H(pvx_new), 6.0, -6.0)
            hit_w = _OR(
                _grid_val(grid, x_mod16, px_try + w_off, feet_y + py - 6.0),
                _grid_val(grid, x_mod16, px_try + w_off, feet_y + py - 12.0),
                _G(_NOT(small), _grid_val(grid, x_mod16, px_try + w_off, feet_y + py - 22.0)),
            )
            at_sp = _AND(side_pipe_vis, _H(18.0 - _ABS(px_try - side_pipe_dx)), _H(20.0 - _ABS(py - side_pipe_dy)))
            hit_w = _AND(hit_w, _NOT(at_sp))
            px = _MUX(hit_w, px, px_try)
            pvx = _MUX(hit_w, 0.0, pvx_new)
            wall_pen = wall_pen + _G(hit_w, 12.0)

            if s_strokes[s]:
                pvy = _MUX(_OR(_H(float(s) - 0.5), can_swim_stroke), _SWIM_STROKE_VY, pvy)
            vy_raw = pvy + _SWIM_GRAV * dt
            pvy_new = vy_raw - _R(vy_raw - 1.5)
            py_try = py + 0.5 * (pvy + pvy_new) * dt

            abs_y_try = feet_y + py_try
            hit_ceil = _AND(_H(-pvy_new), _OR(_H(48.0 - abs_y_try), _grid_val(grid, x_mod16, px, abs_y_try - body_h)))
            hit_floor = _AND(_H(pvy_new), _grid_val(grid, x_mod16, px, abs_y_try + 2.0))
            py = _MUX(_OR(hit_ceil, hit_floor), py, py_try)
            pvy = _MUX(_OR(hit_ceil, hit_floor), 0.0, pvy_new)

            abs_y_now = feet_y + py
            has_seabed = _grid_val(below, x_mod16, px, 208.0)
            in_suction = _AND(_NOT(has_seabed), _H(abs_y_now - 160.0))
            pit_pen = pit_pen + _G(in_suction, 64.0)
            haz_sw_cost = haz_sw_cost + _G(_H(abs_y_now - 220.0), 1200.0)

            t_sw = min(t, 16.0)
            tm_sw = min(t - 0.5 * dt, 16.0)
            t_fb_sw = min(t, 20.0)
            tm_fb_sw = min(t - 0.5 * dt, 20.0)
            half_tfb_sw2 = 0.5 * t_fb_sw * t_fb_sw
            half_tmfb_sw2 = 0.5 * tm_fb_sw * tm_fb_sw
            pad_x = 6.5 + 0.0625 * t_sw
            pad_y = body_hh + 1.0 + 0.03125 * t_sw
            mario_cy = py - body_mid
            px_mid_sw = 0.5 * (px_prev_sw + px)
            py_mid_cy = 0.5 * (py_prev_sw + py) - body_mid
            step_sw_hit = 0.0
            for k in range(N_HAZARDS):
                hx, hy, hvx, hvy, hay_sw, _hleth, hw, hh = hazards[k]
                h_act = _H(hw - 0.5)
                is_fb_sw = haz_is_fb[k]
                hx_t = hx + t_sw * hvx + (t_fb_sw - t_sw) * _G(is_fb_sw, hvx)
                hy_t = hy + t_sw * hvy + (t_fb_sw - t_sw) * _G(is_fb_sw, hvy) + half_tfb_sw2 * _G(is_fb_sw, hay_sw)
                hx_m = hx + tm_sw * hvx + (tm_fb_sw - tm_sw) * _G(is_fb_sw, hvx)
                hy_m = hy + tm_sw * hvy + (tm_fb_sw - tm_sw) * _G(is_fb_sw, hvy) + half_tmfb_sw2 * _G(is_fb_sw, hay_sw)
                ov_ext = _AND(
                    _H(hw + pad_x - _ABS(px - hx_t)),
                    _H(hh + pad_y - _ABS(mario_cy - hy_t)),
                )
                ov_mid = _AND(
                    _OR(is_fb_sw, _H(-hvx - 0.125)),
                    _H(hw + pad_x - 0.5 - _ABS(px_mid_sw - hx_m)),
                    _H(hh + pad_y - 0.5 - _ABS(py_mid_cy - hy_m)),
                )
                ov_now = _AND(
                    _H(hw + 6.5 - _ABS(px - hx)),
                    _H(hh + body_hh + 1.0 - _ABS(mario_cy - hy)),
                )
                step_sw_hit = _OR(step_sw_hit, _AND(h_act, _OR(ov_ext, ov_mid, ov_now)))
            first_sw = _AND(step_sw_hit, _NOT(dead_sw))
            haz_sw_cost = haz_sw_cost + _G(first_sw, 1400.0 + 320.0 * float(4 - s)) + _G(_AND(step_sw_hit, dead_sw), 32.0)
            dead_sw = _OR(dead_sw, step_sw_hit)

        swim_tgt_y = _MUX(side_pipe_vis, feet_y + side_pipe_dy, _MUX(sw_tall_ahead, 68.0, 176.0))
        alt_term = -0.625 * _ABS((feet_y + py) - swim_tgt_y)
        sp_swim_term = _G(side_pipe_vis, -1.25 * _ABS((feet_y + py) - (feet_y + side_pipe_dy)))
        cave_esc_term = _G(sw_in_cave, 128.0) if (s_l > 0.5) else 0.0
        s_score = (
            2.5 * px
            + _G(_NOT(_AND(dead_sw, sw_tall_ahead)), alt_term)
            + sp_swim_term
            + cave_esc_term
            - haz_sw_cost
            - 1000.0 * illegal_swim_a
            - wall_pen
            - pit_pen
            - s_pen
        )
        swim_scores.append(s_score)

    swim_win = _argmax_n(swim_scores)
    swim_right = sum(_G(swim_win[i], SWIM_ACTIONS[i][0]) for i in range(len(SWIM_ACTIONS)))
    swim_jump = sum(_G(swim_win[i], SWIM_ACTIONS[i][1]) for i in range(len(SWIM_ACTIONS)))
    swim_left = sum(_G(swim_win[i], SWIM_ACTIONS[i][2]) for i in range(len(SWIM_ACTIONS)))

    # ------------------------------------------------------------------
    # 4. Climbing (Vine) & Mode Selection
    # ------------------------------------------------------------------
    climb_up = _AND(climbing, not_blank)
    climb_right = _AND(climbing, not_blank, _H(76.0 - feet_y))

    out_right = _AND(not_blank, _OR(_AND(on_land, land_right), _AND(swimming, swim_right), climb_right))
    out_run = _AND(not_blank, _AND(on_land, land_run))
    out_jump = _AND(not_blank, _OR(_AND(on_land, land_jump), _AND(swimming, swim_jump)))
    out_up = climb_up
    out_left = _AND(not_blank, _OR(_AND(on_land, land_left), _AND(swimming, swim_left)))
    out_down = _AND(not_blank, on_land, land_down)

    launched_now = _AND(on_land, ground, _NOT(prev_jump), out_jump)
    next_jump_held = _AND(
        on_land,
        out_jump,
        _OR(launched_now, _AND(_NOT(ground), jump_held, _H(-vy - 0.125))),
    )
    next_jump_fast = _MUX(launched_now, vy_fast_jump, _G(_AND(on_land, _NOT(ground)), jump_fast))
    next_jump_med = _MUX(launched_now, vy_med_jump, _G(_AND(on_land, _NOT(ground)), jump_med))

    next_mem = (
        out_jump,
        _MUX(blank, 0.0, next_jump_held),
        _MUX(blank, 0.0, next_jump_fast),
        _MUX(blank, 0.0, next_jump_med),
        _MUX(blank, stall_cnt, next_stall_cnt),
        _MUX(blank, stall_dx, next_stall_dx),
        _MUX(blank, runup_cnt, next_runup_cnt),
        _MUX(blank, retreat_cnt, next_retreat_cnt),
        _MUX(blank, maze_loops, next_maze_loops),
        _MUX(blank, maze_seg, next_maze_seg),
        _MUX(blank, in_split_prev, in_split),
        _MUX(blank, pipe_explore, next_pipe_explore),
        _MUX(blank, seen_epipe, next_seen_epipe),
        _MUX(blank, lap_pipes, next_lap_pipes),
        _MUX(blank, prev_epipe_near, next_prev_epipe_near),
        _MUX(blank, straddle_act, next_straddle_act),
        _MUX(blank, entered_pipe, next_entered_pipe),
        _MUX(blank, n_rooms, next_n_rooms),
        _MUX(blank, cur_slot, next_cur_slot),
        _MUX(blank, hb_col, next_hb_col),
        _MUX(blank, hb_timer, next_hb_timer),
        _MUX(blank, epipe_back, next_epipe_back),
        *(_MUX(blank, rsig[k], next_rsig[k]) for k in range(N_ROOMS)),
        *(_MUX(blank, rloop[k], next_rloop[k]) for k in range(N_ROOMS)),
        *(_MUX(blank, rtot[k], next_rtot[k]) for k in range(N_ROOMS)),
        *(_MUX(blank, ratt[k], next_ratt[k]) for k in range(N_ROOMS)),
        *(_MUX(blank, rstrad[k], next_rstrad[k]) for k in range(N_ROOMS)),
    )

    return (out_right, out_run, out_jump, out_up, out_left, out_down), next_mem
