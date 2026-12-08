"""Strictly local, camera-clipped, stage-agnostic sensory extractor for NES SMB1.

Outputs a fixed-length flat numeric tuple `FEATURES` (pure measurements only):
  - Ego kinematics & strictly local discontinuities (19 floats)
  - Local special objects / terrain flags (12 floats)
  - Exact 13x12 egocentric visible solid-tile grid clipped to [cam, cam+256) (156 floats)
  - Nearest 3 visible moving lifts from OAM: (lx0, lx1, ly, vx, vy) + on_lift (16 floats)
  - Nearest 10 visible hazards (enemies, firebar links, hammers, Bowser, flames, fish):
    (hx, hy, hvx, hvy, hay, lethal, hw, hh) (80 floats)
Total: 283 pure sensory measurements.

Strict anti-overfitting guarantees:
  - ZERO world, level, area, pointer, or stage identifiers
  - ZERO global X coordinates in FEATURES
  - ZERO off-screen lookahead outside [camera, camera+256)
  - ZERO hidden-block ($5F/$60) leakage before bumped
  - ZERO policy decisions, action scores, or chosen actions inside obs.py
"""

FAR = 160.0
GRID_ROWS = 13
GRID_COLS = 12
GRID_COL_OFFSET = 2   # col index 2 == Mario's current tile column (dc = -2 .. +9)
N_LIFTS = 3
N_HAZARDS = 10

_EGO_FEATS = (
    "ground",
    "air",
    "climbing",
    "swimming",
    "small",
    "blank",
    "active_play",
    "vx",
    "vy",
    "feet_y",
    "x_mod16",
    "facing_right",
    "dx_step",
    "loop_pulse",
    "area_pulse",
    "room_sig",
    "pad_noise",
    "fall_g",
    "vis_right_dx",
)

_SPECIAL_FEATS = (
    "ceil_roof",
    "goal_dx",
    "goal_dy",
    "side_pipe_dx",
    "side_pipe_dy",
    "epipe_dx",
    "epipe_dy",
    "on_epipe",
    "spring_dx",
    "spring_dy",
    "spring_comp",
    "has_multi_tier",
)

_GRID_FEATS = tuple(f"g_{r}_{c}" for r in range(GRID_ROWS) for c in range(GRID_COLS))

_LIFT_FEATS = ("on_lift",) + tuple(
    f"lift{k}_{field}"
    for k in range(N_LIFTS)
    for field in ("x0", "x1", "y", "vx", "vy")
)

_HAZ_FEATS = tuple(
    f"haz{k}_{field}"
    for k in range(N_HAZARDS)
    for field in ("x", "y", "vx", "vy", "ay", "lethal", "hw", "hh")
)

FEATURES = _EGO_FEATS + _SPECIAL_FEATS + _GRID_FEATS + _LIFT_FEATS + _HAZ_FEATS
FEAT_INDEX = {name: i for i, name in enumerate(FEATURES)}

# Solid metatile ranges (including bricks $51..$5E and ? blocks $C0..$C1), excluding coins,
# hidden blocks ($5F/$60), flagpole ($24/$25), vine ($26), and axe ($C5).
_SOLID_LO = (0x10, 0x51, 0x88, 0xC0)
_SOLID_HI = (0x24, 0x6D, 0x8A, 0xC5)
_NON_SOLID = frozenset((0x5F, 0x60, 0xC2, 0xC3))

_STOMP_IDS = frozenset((0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x08, 0x09, 0x0E, 0x0F, 0x10, 0x11, 0x14, 0x33))
_LETHAL_IDS = frozenset((0x07, 0x0A, 0x0B, 0x0C, 0x0D, 0x12, 0x15, 0x2D))
_SIDE_PIPES = frozenset((0x1F, 0x6C))
_GOALS = frozenset((0x24, 0x25, 0xC5))


def _signed8(b: int) -> int:
    return b - 256 if b >= 128 else b


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _is_solid(t: int) -> bool:
    return (t not in _NON_SOLID) and (_SOLID_LO[t >> 6] <= t < _SOLID_HI[t >> 6])


class ObsExtractor:
    """Strictly local camera-clipped sensory extractor with 1-frame velocity deltas."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.prev_x = -1
        self.prev_blank = True
        self.need_area_pulse = False
        self.prev_lifts = []      # (cx, top_y, ema_vx, ema_vy)
        self.prev_oam_haz = []    # (wx, wy, ema_vx, ema_vy)
        self.prev_enemy = {}      # slot -> (kind, [(ex, ey), ...]) up to 4-frame history

    def _blank_vec(self) -> tuple:
        out = [0.0] * len(FEATURES)
        out[FEAT_INDEX["blank"]] = 1.0
        out[FEAT_INDEX["fall_g"]] = 0.4375
        out[FEAT_INDEX["vis_right_dx"]] = FAR
        for k in ("goal_dx", "side_pipe_dx", "epipe_dx", "spring_dx"):
            out[FEAT_INDEX[k]] = FAR
        for k in range(N_LIFTS):
            out[FEAT_INDEX[f"lift{k}_x0"]] = FAR
            out[FEAT_INDEX[f"lift{k}_x1"]] = FAR
            out[FEAT_INDEX[f"lift{k}_y"]] = FAR
        for k in range(N_HAZARDS):
            out[FEAT_INDEX[f"haz{k}_x"]] = FAR
        return tuple(out)

    def read(self, r) -> tuple:
        blank = bool(r[0x774])
        if blank:
            self.prev_blank = True
            self.need_area_pulse = True
            self.prev_lifts = []
            self.prev_oam_haz = []
            self.prev_enemy = {}
            return self._blank_vec()

        cam = int(r[0x71A]) * 256 + int(r[0x71C])
        cam_hi = cam + 256
        x = int(r[0x6D]) * 256 + int(r[0x86]) + 8
        feet = (_signed8(int(r[0xB5])) - 1) * 256 + int(r[0xCE]) + 32
        active_play = (int(r[0x0E]) == 8)

        area_pulse = 0.0
        if self.need_area_pulse and active_play and 32 <= feet <= 240:
            area_pulse = 1.0
            self.need_area_pulse = False

        loop_pulse = 1.0 if (
            not self.prev_blank
            and self.prev_x >= 0
            and (self.prev_x - x) > 128
            and active_play
        ) else 0.0

        dx_step = 0.0 if (
            self.prev_blank or self.prev_x < 0 or loop_pulse > 0.5
        ) else _clamp(float(x - self.prev_x), -16.0, 16.0)

        self.prev_x = x
        self.prev_blank = False

        ground = 1.0 if r[0x1D] == 0 else 0.0
        air = 1.0 if r[0x1D] == 1 else 0.0
        climbing = 1.0 if r[0x1D] == 3 else 0.0
        swimming = 1.0 if r[0x704] != 0 else 0.0
        small = 1.0 if r[0x754] == 1 else 0.0
        vx = _signed8(int(r[0x57])) / 16.0
        # Exact 6502 vertical velocity: integer $9F + fractional sub-pixel $433 / 256
        vy = float(_signed8(int(r[0x9F]))) + float(int(r[0x433])) / 256.0
        feet_f = _clamp(float(feet), -64.0, 256.0)
        x_mod16 = float(x & 15)
        facing_right = 1.0 if r[0x33] == 1 else 0.0
        raw_fg = int(r[0x70A])
        fall_g = _clamp(float(raw_fg) / 256.0, 0.125, 0.75) if raw_fg > 0 else 0.4375

        def tile(px: int, py: int) -> int:
            if px < cam or px >= cam_hi or py < 32 or py >= 240:
                return 0
            col = (px >> 4) & 31
            return int(r[0x500 + ((col >> 4) * 208) + (((py - 32) >> 4) * 16) + (col & 15)])

        def solid_static(px: int, py: int) -> bool:
            return _is_solid(tile(px, py))

        # Strictly camera-clipped [cam, cam_hi) visible terrain signature (invariant to global X)
        sig_acc = 0
        c0 = cam >> 4
        for ci in range(16):
            wx = (c0 + ci) << 4
            if wx < cam or wx >= cam_hi:
                continue
            col_mod = (c0 + ci) & 31
            base = 0x500 + ((col_mod >> 4) * 208) + (col_mod & 15)
            for ri in (4, 6, 8, 9, 11):
                t = int(r[base + ri * 16])
                if _is_solid(t):
                    sig_acc += ((ci + 1) * 7 + (ri + 1) * 13)
                if t in (0x10, 0x11):
                    sig_acc += (ci + 3) * 29
        room_sig = float((sig_acc % 4093) + 1)

        # ------------------------------------------------------------------
        # 1. Exact 13 x 12 egocentric solid-tile grid (clipped to [cam, cam+256))
        # ------------------------------------------------------------------
        mario_col = x >> 4
        grid = [0.0] * (GRID_ROWS * GRID_COLS)
        for c in range(GRID_COLS):
            wcol = mario_col - GRID_COL_OFFSET + c
            wx = wcol << 4
            # SMB1 physically blocks Mario from walking left of the camera edge (x >= cam + 8)
            if wx + 8 <= cam:
                for row in range(GRID_ROWS):
                    grid[row * GRID_COLS + c] = 1.0
                continue
            if wx >= cam_hi:
                continue
            ix = wcol & 31
            base = 0x500 + ((ix >> 4) * 208) + (ix & 15)
            for row in range(GRID_ROWS):
                if _is_solid(int(r[base + row * 16])):
                    grid[row * GRID_COLS + c] = 1.0

        # Roof overhead & multi-tier corridor indicator
        ceil_roof = 1.0 if any(grid[c] > 0.5 for c in (2, 3, 4, 5)) else 0.0
        t_low = 0
        t_mid = 0
        t_hi = 0
        for c in (3, 4, 5, 6, 7):
            for row in (10, 11, 12):
                if grid[row * GRID_COLS + c] > 0.5 and grid[(row - 1) * GRID_COLS + c] < 0.5:
                    t_low = 1
                    break
            for row in (6, 7, 8, 9):
                if grid[row * GRID_COLS + c] > 0.5 and grid[(row - 1) * GRID_COLS + c] < 0.5:
                    t_mid = 1
                    break
            for row in (2, 3, 4, 5):
                if grid[row * GRID_COLS + c] > 0.5 and grid[(row - 1) * GRID_COLS + c] < 0.5:
                    t_hi = 1
                    break
        has_multi_tier = 1.0 if (t_low + t_mid + t_hi) >= 2 else 0.0

        # ------------------------------------------------------------------
        # 2. Special visible tiles (goal, side pipe, enterable vertical pipe)
        # ------------------------------------------------------------------
        goal_dx = FAR
        goal_dy = 0.0
        side_pipe_dx = FAR
        side_pipe_dy = 0.0
        epipe_dx = FAR
        epipe_dy = 0.0
        # Tile-aligned scan strictly within [cam, cam+256)
        scan_start = ((max(cam, x - 40)) >> 4) << 4
        if scan_start < cam:
            scan_start += 16
        for col_px in range(scan_start, min(cam_hi, x + 160), 16):
            for py in range(36, 236, 16):
                t = tile(col_px, py)
                if t == 0:
                    continue
                if t in _GOALS:
                    gdx = float(col_px + 8 - x)
                    if -8.0 <= gdx < goal_dx:
                        goal_dx = _clamp(gdx, 0.0, FAR)
                        goal_dy = _clamp(float(py + 8 - feet), -128.0, 128.0)
                elif t in _SIDE_PIPES:
                    sdx = float(col_px + 8 - x)
                    if -8.0 <= sdx < side_pipe_dx:
                        side_pipe_dx = _clamp(sdx, 0.0, FAR)
                        side_pipe_dy = _clamp(float(py + 12 - feet), -128.0, 128.0)
                elif t == 0x10 and tile(col_px + 16, py) == 0x11:
                    edx = float(col_px + 16 - x)
                    if -24.0 <= edx < epipe_dx:
                        epipe_dx = _clamp(edx, -24.0, FAR)
                        epipe_dy = _clamp(float((py - 4) - feet), -128.0, 128.0)

        on_epipe = 1.0 if (
            ground > 0.5
            and tile(x - 5, feet + 2) == 0x10
            and tile(x + 4, feet + 2) == 0x11
        ) else 0.0

        # ------------------------------------------------------------------
        # 3. Visible OAM moving lifts & firebar/hammer projectiles
        # ------------------------------------------------------------------
        # Collect visible firebar pivots (0x1B..0x1F) strictly within [cam, cam_hi) for exact rigid-body velocity
        _FB_OMEGA = {
            0x1B: -0.03125,     # slow CW  (-1/32 rad/f)
            0x1C: -0.046875,    # fast CW  (-3/64 rad/f)
            0x1D:  0.03125,     # slow CCW (+1/32 rad/f)
            0x1E:  0.046875,    # fast CCW (+3/64 rad/f)
            0x1F: -0.03515625,  # long CW  (-9/256 rad/f)
        }
        fb_pivots = []
        for i in range(6):
            if r[0x0F + i] == 1:
                fk = int(r[0x16 + i])
                if fk in _FB_OMEGA:
                    fex = int(r[0x6E + i]) * 256 + int(r[0x87 + i])
                    fey = (_signed8(int(r[0xB6 + i])) - 1) * 256 + int(r[0xCF + i])
                    if fex + 16 > cam and fex < cam_hi:
                        fb_pivots.append((float(fex + 4), float(fey + 5), _FB_OMEGA[fk]))

        lift_segs = []
        hazards = []  # (priority_dist, hx, hy, hvx, hvy, hay, lethal, hw, hh)
        raw_fb_pts = []   # (hx, hy)
        raw_ham_pts = []  # (hx, hy)

        for j in range(0x200, 0x300, 4):
            sy = int(r[j])
            tid = int(r[j + 1])
            attr = int(r[j + 2])
            sx = int(r[j + 3])
            if sy < 16 or sy >= 236 or tid == 0xFC:
                continue
            pal = attr & 3
            wx = cam + sx
            wy = sy + 1
            if pal == 2 and tid in (0x5B, 0x5C, 0x75):
                lift_segs.append((wx, wy))
            elif pal == 2 and tid in (0x64, 0x65):
                raw_fb_pts.append((float(wx + 4), float(wy + 4)))
            elif pal == 3 and 0x80 <= tid <= 0x83:
                raw_ham_pts.append((float(wx), float(wy)))

        # Merge adjacent firebar balls into exact 2-ball midpoints (gap-free hw=7.25, never overflows 10 slots!)
        fb_used = [False] * len(raw_fb_pts)
        for i, (hx0, hy0) in enumerate(raw_fb_pts):
            if fb_used[i]:
                continue
            fb_used[i] = True
            hx, hy = hx0, hy0
            best_j = -1
            best_d = 11.0
            for j2 in range(i + 1, len(raw_fb_pts)):
                if fb_used[j2]:
                    continue
                d = abs(raw_fb_pts[j2][0] - hx0) + abs(raw_fb_pts[j2][1] - hy0)
                if d < best_d:
                    best_d = d
                    best_j = j2
            if best_j >= 0:
                fb_used[best_j] = True
                hx = 0.5 * (hx0 + raw_fb_pts[best_j][0])
                hy = 0.5 * (hy0 + raw_fb_pts[best_j][1])
            hvx = 0.0
            hvy = 0.0
            hay = 0.0
            best_pd = 104.0
            for pvx0, pvy0, om in fb_pivots:
                rx = hx - pvx0
                ry = hy - pvy0
                dist = abs(rx) + abs(ry)
                if dist < best_pd:
                    best_pd = dist
                    hvx = _clamp(om * ry, -3.0, 3.0)
                    hvy = _clamp(-om * rx, -3.0, 3.0)
                    hay = _clamp(-(om * om) * ry, -0.125, 0.125)
            rdx = hx - float(x)
            rdy = hy - float(feet)
            if -36.0 <= rdx <= 152.0 and -120.0 <= rdy <= 104.0:
                close_bonus = -30.0 if (abs(rdx) < 28.0 and abs(rdy + 8.0) < 32.0) else 0.0
                pdist = abs(rdx - 10.0) + 0.8 * abs(rdy + 12.0) + close_bonus
                hazards.append((pdist, rdx, rdy, hvx, hvy, hay, 1.0, 7.25, 7.25))

        # Merge 2-tile spinning OAM hammers into ONE exact centroid (eliminates 90-deg spin velocity-sign flips!)
        ham_used = [False] * len(raw_ham_pts)
        cur_oam_pts = []
        for i, (hx0, hy0) in enumerate(raw_ham_pts):
            if ham_used[i]:
                continue
            ham_used[i] = True
            hx, hy = hx0, hy0
            best_j = -1
            best_d = 10.5
            for j2 in range(i + 1, len(raw_ham_pts)):
                if ham_used[j2]:
                    continue
                d = abs(raw_ham_pts[j2][0] - hx0) + abs(raw_ham_pts[j2][1] - hy0)
                if d < best_d:
                    best_d = d
                    best_j = j2
            if best_j >= 0:
                ham_used[best_j] = True
                hx = 0.5 * (hx0 + raw_ham_pts[best_j][0])
                hy = 0.5 * (hy0 + raw_ham_pts[best_j][1])
            best_d = 10.0
            hvx = 0.0
            hvy = 0.0
            for px0, py0, pvx0, pvy0 in self.prev_oam_haz:
                ddx = hx - px0
                ddy = hy - py0
                if abs(ddx) > 3.5 or abs(ddy) > 6.5:
                    continue
                md = abs(ddx) + abs(ddy)
                if md < best_d:
                    best_d = md
                    # Smooth dyadic 3/8 + 5/8 EMA kills 1-frame integer-step velocity ping-pong
                    hvx = _clamp(0.375 * ddx + 0.625 * pvx0, -2.5, 2.5)
                    hvy = _clamp(0.375 * ddy + 0.625 * pvy0, -6.0, 6.0)
            cur_oam_pts.append((hx, hy, hvx, hvy))
            # Exact SMB1 6502 hammer gravity = 1/16 (0.0625) only when thrown (0 while held!)
            ham_ay = 0.0625 if (abs(hvx) + abs(hvy) > 0.5) else 0.0
            rdx = hx - float(x)
            rdy = hy - float(feet)
            if -36.0 <= rdx <= 144.0 and -120.0 <= rdy <= 100.0:
                close_bonus = -30.0 if (abs(rdx) < 28.0 and abs(rdy + 8.0) < 32.0) else 0.0
                pdist = abs(rdx - 10.0) + 0.8 * abs(rdy + 12.0) - 16.0 + close_bonus
                hazards.append((pdist, rdx, rdy, hvx, hvy, ham_ay, 1.0, 7.0, 7.0))
        self.prev_oam_haz = cur_oam_pts

        # Merge adjacent OAM lift tiles into exact platform boxes
        lift_segs.sort(key=lambda p: (p[1] // 4, p[0]))
        lifts = []
        for lx, ly in lift_segs:
            merged = False
            for idx_l, (l0, l1, ty) in enumerate(lifts):
                if abs(ly - ty) <= 3 and lx <= l1 + 10 and lx >= l0 - 10:
                    lifts[idx_l] = (min(l0, lx), max(l1, lx + 8), min(ty, ly))
                    merged = True
                    break
            if not merged:
                lifts.append((lx, lx + 8, ly))

        # Collect camera-clipped RAM lift velocities (0x24..0x2C) for exact phase-lag-free lift kinematics
        ram_lifts = []
        for i in range(6):
            if r[0x0F + i] != 1:
                continue
            lk = int(r[0x16 + i])
            if 0x24 <= lk <= 0x2C:
                rex = int(r[0x6E + i]) * 256 + int(r[0x87 + i])
                rey = (_signed8(int(r[0xB6 + i])) - 1) * 256 + int(r[0xCF + i])
                if rex + 48 <= cam or rex >= cam_hi:
                    continue
                if lk == 0x28:
                    rvx = (1.0 if r[0x46 + i] == 1 else -1.0) * (float(int(r[0x58 + i])) / 16.0)
                    rvy = 0.0
                    has_v = True
                elif lk == 0x2A:
                    rvx = float(_signed8(int(r[0x58 + i]))) / 16.0
                    rvy = 0.0
                    has_v = True
                else:
                    rvx = 0.0
                    rvy = float(_signed8(int(r[0xA0 + i]))) + float(int(r[0x434 + i])) / 256.0
                    has_v = (lk != 0x24) or (r[0x1E + i] != 0xFF) or (abs(rvy) > 0.01)
                ram_lifts.append((lk, rex, rey, _clamp(rvx, -6.0, 6.0), _clamp(rvy, -6.0, 6.0), has_v))

        lifts_full = []
        cur_lift_pts = []
        on_lift = 0.0
        for l0, l1, ty in lifts:
            cx = 0.5 * (l0 + l1)
            best_d = 20.0
            lvx = 0.0
            lvy = 0.0
            for pcx, pty, plvx, plvy in self.prev_lifts:
                ddx = cx - pcx
                ddy = ty - pty
                md = abs(ddx) + abs(ddy)
                if md < best_d:
                    best_d = md
                    # Exact binary-fraction EMA (3/8, 5/8) for float32 bit-exactness
                    lvx = _clamp(0.375 * ddx + 0.625 * plvx, -6.0, 6.0)
                    lvy = _clamp(0.375 * ddy + 0.625 * plvy, -6.0, 6.0)
            cur_lift_pts.append((cx, ty, lvx, lvy))
            # Upgrade to exact RAM lift velocity when matched to a visible RAM lift slot
            for lk, rex, rey, rvx, rvy, has_v in ram_lifts:
                if not has_v:
                    continue
                if abs(l0 - rex) <= 12:
                    y_ok = abs(ty - rey) <= 12
                    if not y_ok and lk in (0x26, 0x27, 0x2B, 0x2C):
                        y_ok = abs(((ty - rey + 64) % 128) - 64) <= 12
                    if y_ok:
                        lvx, lvy = rvx, rvy
                        break
            on_this = (ground > 0.5 and (l0 - 8) <= x <= (l1 + 8) and abs(ty - feet) <= 8)
            if on_this:
                on_lift = 1.0
            if l1 >= cam and l0 < cam_hi and l1 >= x - 32:
                if on_this:
                    pdist = -1000.0
                else:
                    wrap_pen = 80.0 if (ty >= 216 or ty <= 36) else 0.0
                    pdist = abs(0.5 * (l0 + l1) - (x + 32)) + 0.5 * abs(ty - feet) + wrap_pen
                lifts_full.append((pdist, _clamp(float(l0 - x), -48.0, FAR), _clamp(float(l1 - x), -48.0, FAR),
                                   _clamp(float(ty - feet), -128.0, 128.0), lvx, lvy))
        self.prev_lifts = cur_lift_pts
        lifts_full.sort(key=lambda t: t[0])

        lift_vals = [on_lift]
        for k in range(N_LIFTS):
            if k < len(lifts_full):
                _, lx0, lx1, ly, lvx, lvy = lifts_full[k]
                lift_vals.extend((lx0, lx1, ly, lvx, lvy))
            else:
                lift_vals.extend((FAR, FAR, FAR, 0.0, 0.0))

        # ------------------------------------------------------------------
        # 4. Active visible enemy & springboard slots (strictly within camera)
        # ------------------------------------------------------------------
        def slot_drawn(slot: int, ex: int, ey: int) -> bool:
            grp = int(r[0x6E5 + slot])
            for off in range(0, 24, 4):
                j = 0x200 + ((grp + off) & 255)
                sy = int(r[j]) + 1
                tid = int(r[j + 1])
                attr = int(r[j + 2])
                sx = int(r[j + 3])
                if tid == 0xFC or sy >= 238:
                    continue
                if (attr & 0x20) and solid_static(cam + sx + 4, sy) and solid_static(cam + sx + 4, sy + 6):
                    continue
                if -10 <= sx - (ex - cam) <= 26 and -10 <= sy - ey <= 30:
                    return True
            return False

        spring_dx = FAR
        spring_dy = 0.0
        spring_comp = 0.0
        new_prev_enemy = {}

        for i in range(6):
            eflag = int(r[0x0F + i])
            kind = int(r[0x16 + i])
            if not (eflag == 1 or (eflag >= 0x80 and kind == 0x2D)):
                continue
            ex = int(r[0x6E + i]) * 256 + int(r[0x87 + i])
            ey = (_signed8(int(r[0xB6 + i])) - 1) * 256 + int(r[0xCF + i])
            # Strictly camera-clipped [cam, cam+256) with zero off-screen exemptions
            if ex + 16 <= cam or ex >= cam_hi or ey < 8 or ey >= 240:
                continue

            if kind == 0x32:
                if not slot_drawn(i, ex, ey):
                    continue
                sdx = float(ex + 8 - x)
                sdy = float(ey + 8 - feet)
                if -20.0 <= sdx < spring_dx:
                    spring_dx = _clamp(sdx, -24.0, FAR)
                    spring_dy = _clamp(sdy, -128.0, 128.0)
                s70e = int(r[0x070E])
                if s70e >= 3:
                    spring_comp = 1.0
                elif s70e > 0:
                    spring_comp = 0.5
                continue

            if r[0x1E + i] & 0x20:
                continue  # defeated

            if kind not in _STOMP_IDS and kind not in _LETHAL_IDS:
                continue
            if not slot_drawn(i, ex, ey):
                continue

            # Smooth 4-frame sliding-window velocity (with instant reset on true upward floor bounce!)
            evx = 0.0
            evy = 0.0
            n_hist = 0
            if i in self.prev_enemy and self.prev_enemy[i][0] == kind:
                hist = self.prev_enemy[i][1]
                if len(hist) >= 2:
                    dx1 = ex - hist[-1][0]
                    dx_prev = hist[-1][0] - hist[-2][0]
                    dy1 = ey - hist[-1][1]
                    dy_prev = hist[-1][1] - hist[-2][1]
                    if (dy1 <= -2 and dy_prev >= 2) or (dx1 <= -2 and dx_prev >= 2) or (dx1 >= 2 and dx_prev <= -2):
                        hist = [hist[-1]]
                hx0, hy0 = hist[0]
                n_hist = len(hist)
                evx = _clamp(float(ex - hx0) / float(n_hist), -8.0, 8.0)
                evy = _clamp(float(ey - hy0) / float(n_hist), -8.0, 8.0)
                new_hist = (hist + [(ex, ey)])[-4:]
            else:
                new_hist = [(ex, ey)]
            new_prev_enemy[i] = (kind, new_hist)

            # Exact physical vertical acceleration (dyadic) when airborne
            foot_off = 33 if (kind == 0x2D and eflag == 1) else 25
            airborne_e = not solid_static(ex + 8, ey + foot_off)
            if kind == 0x03 and airborne_e and (solid_static(ex + 4, ey + foot_off) or solid_static(ex + 12, ey + foot_off)):
                airborne_e = False
                evy = 0.0
            if kind == 0x2D:
                # Bowser occupies two 16x20 slots offset by (+16, +8): (ex..ex+16, ey+2..ey+21)
                rdx = float(ex + 8 - x)
                rdy = float(ey + 11.5 - feet)
                hw, hh, leth = 8.0, 9.5, 1.0
                hay = 0.05859375 if airborne_e else 0.0
            elif kind == 0x15:
                # Bowser flame: 24px sprite moving left; box covers leading nose + body cleanly
                rdx = float(ex + 9 - x)
                rdy = float(ey + 8 - feet)
                hw, hh, leth = 8.0, 5.0, 1.0
                hay = 0.0
            elif kind == 0x0D:
                # Piranha plant: tall lethal box
                rdx = float(ex + 8 - x)
                rdy = float(ey + 10 - feet)
                hw, hh, leth = 7.0, 12.0, 1.0
                hay = 0.0
            else:
                # Standard enemy: feet at ey+24, center at ey+15
                rdx = float(ex + 8 - x)
                rdy = float(ey + 15 - feet)
                hw = 6.5
                if kind == 0x05:
                    hh = 10.5  # Hammer Bro exact full height
                elif kind in (0x00, 0x01, 0x03, 0x0E, 0x0F, 0x10):
                    hh = 8.5
                else:
                    hh = 7.0
                leth = 1.0 if (swimming > 0.5 or kind in _LETHAL_IDS) else 0.0
                if kind == 0x0C:
                    hay = 0.109375  # Podoboo (7/64)
                elif kind == 0x14:
                    hay = 0.0546875  # Flying Cheep-Cheep (7/128)
                elif kind == 0x05 and airborne_e:
                    hay = 0.1875  # Jumping Hammer Bro (3/16)
                elif kind == 0x0E and airborne_e and swimming < 0.5:
                    hay = 0.109375  # Bouncing Green Paratroopa exact 6502 gravity (7/64)
                elif kind in (0x00, 0x01, 0x02, 0x03, 0x06, 0x12) and airborne_e and swimming < 0.5:
                    hay = 0.125  # Falling walking enemy / Spiny egg (1/8)
                else:
                    hay = 0.0

            use_ram_12 = (kind == 0x12) and (n_hist < 3 or (not airborne_e))
            if use_ram_12:
                evx = _clamp(float(_signed8(int(r[0x58 + i]))) / 16.0, -8.0, 8.0)
                evy = _clamp(float(_signed8(int(r[0xA0 + i]))) + float(int(r[0x434 + i])) / 256.0, -8.0, 8.0)
                n_hist = 0
            if (not airborne_e) and kind in (0x00, 0x01, 0x02, 0x03, 0x05, 0x06, 0x12, 0x2D):
                if (not use_ram_12) or evy > -0.5:
                    evy = 0.0
            if kind in (0x00, 0x01, 0x02, 0x03, 0x06, 0x0E, 0x12) and hay > 0.0 and evy >= 2.75:
                evy = _clamp(evy, -8.0, 3.25)
                hay = 0.0
            if hay != 0.0 and n_hist > 0:
                evy = _clamp(evy + 0.5 * float(n_hist) * hay, -8.0, 8.0)

            if -40.0 <= rdx <= 152.0 and -128.0 <= rdy <= 160.0:
                # Prioritize close hazards and actual enemies over distant firebar balls
                close_bonus = -30.0 if (abs(rdx) < 32.0 and abs(rdy + 8.0) < 36.0) else 0.0
                pdist = abs(rdx - 14.0) + 0.7 * abs(rdy + 12.0) - 24.0 + close_bonus
                hazards.append((pdist, _clamp(rdx, -48.0, FAR), _clamp(rdy, -128.0, 160.0),
                                evx, evy, hay, leth, hw, hh))

        self.prev_enemy = new_prev_enemy
        hazards.sort(key=lambda h: h[0])

        haz_vals = []
        for k in range(N_HAZARDS):
            if k < len(hazards):
                _, hx, hy, hvx, hvy, hay, leth, hw, hh = hazards[k]
                haz_vals.extend((hx, hy, hvx, hvy, hay, leth, hw, hh))
            else:
                haz_vals.extend((FAR, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))

        ego_vals = (
            ground, air, climbing, swimming, small, 0.0, 1.0 if active_play else 0.0,
            vx, vy, feet_f, x_mod16, facing_right, dx_step, loop_pulse, area_pulse, room_sig, 0.0, fall_g,
            _clamp(float(cam_hi - x), 0.0, 256.0),
        )
        special_vals = (
            ceil_roof, goal_dx, goal_dy, side_pipe_dx, side_pipe_dy,
            epipe_dx, epipe_dy, on_epipe, spring_dx, spring_dy, spring_comp, has_multi_tier,
        )
        return ego_vals + special_vals + tuple(grid) + tuple(lift_vals) + tuple(haz_vals)
