"""Stage 0 & Stage 1 Interpretable Perceptual Vision Geometry for MNIST (`nogd.circuit`).

Implements strictly traceable Hybrid WSP perceptual geometry with exact dyadic constants:
  - Stage 0: Noise-robust Center-of-Mass (COM) in-circuit alignment (`28x28 -> 24x24`,
    integer shifts `dy, dx in {-4..+4}` via exact zero-division moment thresholds + gated `G`).
  - Stage 1:
      1. Canonical `12x12` centered intensity grid (`144` features).
      2. Sharpened 8-orientation gradient wedges (`E, W, S, N, SE, NW, SW, NE`) with
         piecewise-linear concave stroke-thickness compression (`x - 0.5*R(x-0.5) - 0.25*R(x-1.5)`),
         pooled on `8x8` avg (`512`), `6x6` avg (`288`), and `6x6` exact `MAX` (`288`).
      3. Exact 12-step cellular-automaton border flood-fill topological hole detectors
         at two ink thresholds (`hi=320`, `lo=96`) detecting top/bottom/two-hole loops (`35`).
      4. 4-way ray-cast open cavity maps (`open_left`, `open_right`, `open_up`, `open_down`)
         pooled on `3x3` (`36`).

Provides both:
  - `extract_l1_scalar(obs)`: pure traceable `nogd.solve` Python (eager float OR symbolic trace).
  - `extract_l1_batch_np(X_784)`: bit-for-bit identical vectorized NumPy mirror for fast solving.
"""
from __future__ import annotations

try:
    import numpy as _np
except ImportError:
    _np = None

from nogd.solve import ABS, AND, G, H, I, MAX, NOT, R

SHIFT_RADIUS = 4
SHIFTS = tuple(range(-SHIFT_RADIUS, SHIFT_RADIUS + 1))
FLOOD_STEPS = 12
ORI_NAMES = ("E", "W", "S", "N", "SE", "NW", "SW", "NE")


def _compress_scalar(x):
    """Exact dyadic 3-segment concave stroke-thickness compression (piecewise-linear sqrt-like)."""
    return x - 0.5 * R(x - 0.5) - 0.25 * R(x - 1.5)


def _compress_np(x):
    return x - 0.5 * _np.maximum(0.0, x - 0.5) - 0.25 * _np.maximum(0.0, x - 1.5)


def _max4_scalar(a, b, c, d):
    return MAX(MAX(a, b), MAX(c, d))


def _max16_scalar(vals):
    """Exact max over 16 values in depth-4 binary tree of `MAX` units."""
    cur = list(vals)
    while len(cur) > 1:
        nxt = []
        for i in range(0, len(cur), 2):
            if i + 1 < len(cur):
                nxt.append(MAX(cur[i], cur[i + 1]))
            else:
                nxt.append(cur[i])
        cur = nxt
    return cur[0]


def _com_shift_onehot_scalar(sums28):
    """Exact zero-division Center-of-Mass integer shift `k in {-4..+4}` via moment thresholds.

    Tests `COM > 13.5 + k - 0.5` by multiplying both sides by positive ink mass `M`:
      `sum_{i=0..27} (2*i - 27 - (2*k - 1)) * sums[i] > 0`.
    """
    ge = {}
    for k in range(-SHIFT_RADIUS + 1, SHIFT_RADIUS + 1):
        shift_bias = float(2 * k - 1)
        acc = 0.0
        for i in range(28):
            w = float(2 * i - 27) - shift_bias
            if w != 0.0:
                acc = acc + w * sums28[i]
        ge[k] = H(acc)

    onehot = []
    for k in SHIFTS:
        if k == -SHIFT_RADIUS:
            onehot.append(NOT(ge[-SHIFT_RADIUS + 1]))
        elif k == SHIFT_RADIUS:
            onehot.append(ge[SHIFT_RADIUS])
        else:
            onehot.append(AND(ge[k], NOT(ge[k + 1])))
    return tuple(onehot)


def _flood_holes_scalar(ink_grid):
    """Exact 12-step cellular-automaton border flood-fill on a 12x12 binary ink grid."""
    empty = [[NOT(ink_grid[r][c]) for c in range(12)] for r in range(12)]
    out = [
        [empty[r][c] if (r == 0 or r == 11 or c == 0 or c == 11) else 0.0 for c in range(12)]
        for r in range(12)
    ]
    for _ in range(FLOOD_STEPS):
        nxt = [[0.0] * 12 for _ in range(12)]
        for r in range(12):
            for c in range(12):
                if r == 0 or r == 11 or c == 0 or c == 11:
                    nxt[r][c] = empty[r][c]
                else:
                    s = out[r][c] + out[r - 1][c] + out[r + 1][c] + out[r][c - 1] + out[r][c + 1]
                    nxt[r][c] = H(s - 0.5 - 6.0 * ink_grid[r][c])
        out = nxt
    hole = [[AND(empty[r][c], NOT(out[r][c])) for c in range(12)] for r in range(12)]
    return hole


def build_l1_names():
    """Return structured named feature groups produced by Stage 1."""
    img12_names = tuple(f"int12_{r}_{c}" for r in range(12) for c in range(12))
    hog8_names = tuple(f"hog8_{o}_{r}_{c}" for o in ORI_NAMES for r in range(8) for c in range(8))
    hog6_avg_names = tuple(f"hog6avg_{o}_{r}_{c}" for o in ORI_NAMES for r in range(6) for c in range(6))
    hog6_max_names = tuple(f"hog6max_{o}_{r}_{c}" for o in ORI_NAMES for r in range(6) for c in range(6))
    topo_names = (
        ("topo_has_any_hole", "topo_has_top_hole", "topo_has_bot_hole", "topo_has_two_holes")
        + tuple(f"topo_hi_hmap_{r}_{c}" for r in range(4) for c in range(4))
        + tuple(f"topo_lo_hmap_{r}_{c}" for r in range(4) for c in range(4))
    )
    cav_names = tuple(
        f"cav3_{cav}_{r}_{c}"
        for cav in ("open_left", "open_right", "open_up", "open_down")
        for r in range(3)
        for c in range(3)
    )
    return {
        "img12": img12_names,
        "hog8": hog8_names,
        "hog6_avg": hog6_avg_names,
        "hog6_max": hog6_max_names,
        "topo": topo_names,
        "cavs": cav_names,
    }


L1_NAMES = build_l1_names()


def extract_l1_scalar(obs):
    """Execute Stage 0 COM centering + Stage 1 perceptual geometry on one observation.

    Returns a dict containing `img24`, `img12`, `hog8_flat`, `hog6_grid` (8x6x6),
    `hog6_avg_flat`, `hog6_max_flat`, `topo_flat`, `cavs_flat`, and `has_any_hole_hi`.
    """
    px = [[obs[r * 28 + c] for c in range(28)] for r in range(28)]

    # Stage 0: Noise-robust COM centering (clip noise floor 48 ONLY for moment computation)
    row_sums = []
    for r in range(28):
        s = R(px[r][0] - 48.0)
        for c in range(1, 28):
            s = s + R(px[r][c] - 48.0)
        row_sums.append(I(s))
    col_sums = []
    for c in range(28):
        s = R(px[0][c] - 48.0)
        for r in range(1, 28):
            s = s + R(px[r][c] - 48.0)
        col_sums.append(I(s))

    dy_oh = _com_shift_onehot_scalar(row_sums)
    dx_oh = _com_shift_onehot_scalar(col_sums)

    # Separable gated shift: 28x28 -> 24x28 -> 24x24
    srow = [[0.0] * 28 for _ in range(24)]
    for r in range(24):
        for c in range(28):
            acc = 0.0
            for idx, dy in enumerate(SHIFTS):
                sr = r + 2 + dy
                if 0 <= sr < 28:
                    acc = acc + G(dy_oh[idx], px[sr][c])
            srow[r][c] = I(acc)

    img24 = [[0.0] * 24 for _ in range(24)]
    for r in range(24):
        for c in range(24):
            acc = 0.0
            for idx, dx in enumerate(SHIFTS):
                sc = c + 2 + dx
                if 0 <= sc < 28:
                    acc = acc + G(dx_oh[idx], srow[r][sc])
            img24[r][c] = I(acc)

    return extract_l1_from_img24_scalar(img24)


def extract_l1_from_img24_scalar(img24):
    """Compute Stage 1 geometry directly from a centered 24x24 image grid."""
    img12_raw = [[0.0] * 12 for _ in range(12)]
    img12 = [[0.0] * 12 for _ in range(12)]
    for r in range(12):
        r2 = 2 * r
        for c in range(12):
            c2 = 2 * c
            s = I(img24[r2][c2] + img24[r2][c2 + 1] + img24[r2 + 1][c2] + img24[r2 + 1][c2 + 1])
            img12_raw[r][c] = s
            img12[r][c] = s / 1024.0

    # Sharpened 8-orientation Sobel wedges on 24x24
    wedges = [[[0.0] * 24 for _ in range(24)] for _ in range(8)]
    for r in range(1, 23):
        for c in range(1, 23):
            gx = I(
                img24[r - 1][c + 1] + 2.0 * img24[r][c + 1] + img24[r + 1][c + 1]
                - img24[r - 1][c - 1] - 2.0 * img24[r][c - 1] - img24[r + 1][c - 1]
            )
            gy = I(
                img24[r + 1][c - 1] + 2.0 * img24[r + 1][c] + img24[r + 1][c + 1]
                - img24[r - 1][c - 1] - 2.0 * img24[r - 1][c] - img24[r - 1][c + 1]
            )
            ax = ABS(gx)
            ay = ABS(gy)
            adm = ABS(gx - gy)
            adp = ABS(gx + gy)
            wedges[0][r][c] = R(gx - 0.5 * ay)
            wedges[1][r][c] = R(-gx - 0.5 * ay)
            wedges[2][r][c] = R(gy - 0.5 * ax)
            wedges[3][r][c] = R(-gy - 0.5 * ax)
            wedges[4][r][c] = R(gx + gy - adm) * 0.5
            wedges[5][r][c] = R(-gx - gy - adm) * 0.5
            wedges[6][r][c] = R(-gx + gy - adp) * 0.5
            wedges[7][r][c] = R(gx - gy - adp) * 0.5

    # Pool: 8x8 avg (3x3 cells), 6x6 avg (4x4 cells), 6x6 exact MAX (4x4 cells), all concave-compressed
    hog8_flat = []
    for o in range(8):
        wo = wedges[o]
        for br in range(8):
            r0 = br * 3
            for bc in range(8):
                c0 = bc * 3
                s = 0.0
                for dr in range(3):
                    for dc in range(3):
                        s = s + wo[r0 + dr][c0 + dc]
                hog8_flat.append(I(_compress_scalar(s / 2048.0)))

    hog6_grid = [[[0.0] * 6 for _ in range(6)] for _ in range(8)]
    hog6_avg_flat = []
    hog6_max_flat = []
    for o in range(8):
        wo = wedges[o]
        for br in range(6):
            r0 = br * 4
            for bc in range(6):
                c0 = bc * 4
                s = 0.0
                cell = []
                for dr in range(4):
                    for dc in range(4):
                        v = wo[r0 + dr][c0 + dc]
                        s = s + v
                        cell.append(v)
                va = I(_compress_scalar(s / 4096.0))
                vm = I(_compress_scalar(_max16_scalar(cell) / 512.0))
                hog6_grid[o][br][bc] = va
                hog6_avg_flat.append(va)
                hog6_max_flat.append(vm)

    # Cellular-automaton topological holes (hi=320, lo=96)
    ink_hi = [[H(img12_raw[r][c] - 320.0) for c in range(12)] for r in range(12)]
    ink_lo = [[H(img12_raw[r][c] - 96.0) for c in range(12)] for r in range(12)]
    h_hi = _flood_holes_scalar(ink_hi)
    h_lo = _flood_holes_scalar(ink_lo)

    tot_hi = 0.0
    top_hi = 0.0
    bot_hi = 0.0
    for r in range(12):
        for c in range(12):
            v = h_hi[r][c]
            tot_hi = tot_hi + v
            if r < 6:
                top_hi = top_hi + v
            else:
                bot_hi = bot_hi + v
    # True center waist check separating top & bottom loops ('8' vs '0'):
    # center cells (r in 5..6, c in 4..7) have ink AND no hole in center (5..6, 5..6)
    center_ink = 0.0
    for r in (5, 6):
        for c in range(4, 8):
            center_ink = center_ink + ink_hi[r][c]
    center_hole = h_hi[5][5] + h_hi[5][6] + h_hi[6][5] + h_hi[6][6]

    has_any_hi = H(tot_hi - 0.5)
    has_top_hi = H(top_hi - 0.5)
    has_bot_hi = H(bot_hi - 0.5)
    has_two_hi = AND(has_top_hi, has_bot_hi, H(center_ink - 0.5), NOT(H(center_hole - 0.5)))

    topo_flat = [has_any_hi, has_top_hi, has_bot_hi, has_two_hi]
    for hgrid in (h_hi, h_lo):
        for br in range(4):
            r0 = br * 3
            for bc in range(4):
                c0 = bc * 3
                s = 0.0
                for dr in range(3):
                    for dc in range(3):
                        s = s + hgrid[r0 + dr][c0 + dc]
                topo_flat.append(s / 8.0)

    # 4-way ray-cast open cavities on 12x12 pooled to 3x3
    empty = [[NOT(ink_hi[r][c]) for c in range(12)] for r in range(12)]
    hl = [[0.0] * 12 for _ in range(12)]
    hr = [[0.0] * 12 for _ in range(12)]
    hu = [[0.0] * 12 for _ in range(12)]
    hd = [[0.0] * 12 for _ in range(12)]
    for r in range(12):
        acc = 0.0
        for c in range(12):
            hl[r][c] = H(acc - 0.5)
            acc = acc + ink_hi[r][c]
        acc = 0.0
        for c in range(11, -1, -1):
            hr[r][c] = H(acc - 0.5)
            acc = acc + ink_hi[r][c]
    for c in range(12):
        acc = 0.0
        for r in range(12):
            hu[r][c] = H(acc - 0.5)
            acc = acc + ink_hi[r][c]
        acc = 0.0
        for r in range(11, -1, -1):
            hd[r][c] = H(acc - 0.5)
            acc = acc + ink_hi[r][c]

    open_l = [[AND(empty[r][c], hu[r][c], hd[r][c], hr[r][c], NOT(hl[r][c])) for c in range(12)] for r in range(12)]
    open_r = [[AND(empty[r][c], hu[r][c], hd[r][c], hl[r][c], NOT(hr[r][c])) for c in range(12)] for r in range(12)]
    open_u = [[AND(empty[r][c], hl[r][c], hr[r][c], hd[r][c], NOT(hu[r][c])) for c in range(12)] for r in range(12)]
    open_d = [[AND(empty[r][c], hl[r][c], hr[r][c], hu[r][c], NOT(hd[r][c])) for c in range(12)] for r in range(12)]

    cavs_flat = []
    for cmap in (open_l, open_r, open_u, open_d):
        for br in range(3):
            r0 = br * 4
            for bc in range(3):
                c0 = bc * 4
                s = 0.0
                for dr in range(4):
                    for dc in range(4):
                        s = s + cmap[r0 + dr][c0 + dc]
                cavs_flat.append(s / 16.0)

    img12_flat = [img12[r][c] for r in range(12) for c in range(12)]
    return {
        "img24": img24,
        "img12_flat": img12_flat,
        "hog8_flat": hog8_flat,
        "hog6_grid": hog6_grid,
        "hog6_avg_flat": hog6_avg_flat,
        "hog6_max_flat": hog6_max_flat,
        "topo_flat": topo_flat,
        "cavs_flat": cavs_flat,
        "has_any_hole_hi": has_any_hi,
        "has_two_holes_hi": has_two_hi,
    }


# ---------------------------------------------------------------------------
# Bit-for-bit identical vectorized NumPy mirror (for fast 50k solving/iteration)
# ---------------------------------------------------------------------------
def extract_img24_com_np(X_784):
    """Vectorized COM alignment `28x28 -> 24x24` bit-identical to Stage 0 scalar code."""
    np = _np
    n = len(X_784)
    px = np.asarray(X_784, dtype=np.float64).reshape(n, 28, 28)
    bb = np.maximum(0.0, px - 48.0)
    rs = bb.sum(axis=2)
    cs = bb.sum(axis=1)
    idx28 = np.arange(28, dtype=np.float64)

    def _oh(sums):
        ge = {
            k: ((sums @ (2.0 * idx28 - 27.0 - float(2 * k - 1))) > 0.0).astype(np.float64)
            for k in range(-SHIFT_RADIUS + 1, SHIFT_RADIUS + 1)
        }
        oh = [1.0 - ge[-SHIFT_RADIUS + 1]]
        for k in range(-SHIFT_RADIUS + 1, SHIFT_RADIUS):
            oh.append(ge[k] * (1.0 - ge[k + 1]))
        oh.append(ge[SHIFT_RADIUS])
        return np.stack(oh, axis=1)

    dy_oh = _oh(rs)
    dx_oh = _oh(cs)

    srow = np.zeros((n, 24, 28), dtype=np.float64)
    for idx, dy in enumerate(SHIFTS):
        w = dy_oh[:, idx][:, None]
        for r in range(24):
            sr = r + 2 + dy
            if 0 <= sr < 28:
                srow[:, r, :] += w * px[:, sr, :]
    img24 = np.zeros((n, 24, 24), dtype=np.float64)
    for idx, dx in enumerate(SHIFTS):
        w = dx_oh[:, idx][:, None]
        for c in range(24):
            sc = c + 2 + dx
            if 0 <= sc < 28:
                img24[:, :, c] += w * srow[:, :, sc]
    return img24


def shift_img24_np(img24, dy, dx):
    """Shift a batch of centered 24x24 images by integer `(dy, dx)` for fit-only augmentation."""
    np = _np
    out = np.zeros_like(img24)
    r0s, r0d = max(0, -dy), max(0, dy)
    c0s, c0d = max(0, -dx), max(0, dx)
    h, w = 24 - abs(dy), 24 - abs(dx)
    out[:, r0d : r0d + h, c0d : c0d + w] = img24[:, r0s : r0s + h, c0s : c0s + w]
    return out


def _flood_holes_np(ink):
    np = _np
    empty = 1.0 - ink
    out = np.zeros_like(empty)
    out[:, 0, :] = empty[:, 0, :]
    out[:, 11, :] = empty[:, 11, :]
    out[:, :, 0] = empty[:, :, 0]
    out[:, :, 11] = empty[:, :, 11]
    for _ in range(FLOOD_STEPS):
        nxt = out.copy()
        s = (
            out[:, 1:11, 1:11]
            + out[:, 0:10, 1:11]
            + out[:, 2:12, 1:11]
            + out[:, 1:11, 0:10]
            + out[:, 1:11, 2:12]
        )
        nxt[:, 1:11, 1:11] = ((s - 0.5 - 6.0 * ink[:, 1:11, 1:11]) > 0.0).astype(np.float64)
        out = nxt
    return empty * (1.0 - out)


def extract_l1_from_img24_np(img24):
    """Vectorized Stage 1 geometry bit-identical to `extract_l1_from_img24_scalar`."""
    np = _np
    n = len(img24)
    img12_raw = img24.reshape(n, 12, 2, 12, 2).sum(axis=(2, 4))
    img12_flat = (img12_raw / 1024.0).reshape(n, 144)

    gx = np.zeros((n, 24, 24), dtype=np.float64)
    gy = np.zeros((n, 24, 24), dtype=np.float64)
    gx[:, 1:23, 1:23] = (
        img24[:, 0:22, 2:24] + 2.0 * img24[:, 1:23, 2:24] + img24[:, 2:24, 2:24]
        - img24[:, 0:22, 0:22] - 2.0 * img24[:, 1:23, 0:22] - img24[:, 2:24, 0:22]
    )
    gy[:, 1:23, 1:23] = (
        img24[:, 2:24, 0:22] + 2.0 * img24[:, 2:24, 1:23] + img24[:, 2:24, 2:24]
        - img24[:, 0:22, 0:22] - 2.0 * img24[:, 0:22, 1:23] - img24[:, 0:22, 2:24]
    )
    ax, ay = np.abs(gx), np.abs(gy)
    adm, adp = np.abs(gx - gy), np.abs(gx + gy)
    w = np.stack([
        np.maximum(0.0, gx - 0.5 * ay),
        np.maximum(0.0, -gx - 0.5 * ay),
        np.maximum(0.0, gy - 0.5 * ax),
        np.maximum(0.0, -gy - 0.5 * ax),
        np.maximum(0.0, gx + gy - adm) * 0.5,
        np.maximum(0.0, -gx - gy - adm) * 0.5,
        np.maximum(0.0, -gx + gy - adp) * 0.5,
        np.maximum(0.0, gx - gy - adp) * 0.5,
    ], axis=1)

    hog8_flat = _compress_np(w.reshape(n, 8, 8, 3, 8, 3).sum(axis=(3, 5)) / 2048.0).reshape(n, 512)
    hog6_grid = _compress_np(w.reshape(n, 8, 6, 4, 6, 4).sum(axis=(3, 5)) / 4096.0)
    hog6_avg_flat = hog6_grid.reshape(n, 288)
    hog6_max_flat = _compress_np(w.reshape(n, 8, 6, 4, 6, 4).max(axis=(3, 5)) / 512.0).reshape(n, 288)

    ink_hi = (img12_raw > 320.0).astype(np.float64)
    ink_lo = (img12_raw > 96.0).astype(np.float64)
    h_hi = _flood_holes_np(ink_hi)
    h_lo = _flood_holes_np(ink_lo)

    has_any_hi = (h_hi.sum(axis=(1, 2)) > 0.5).astype(np.float64)
    has_top_hi = (h_hi[:, :6, :].sum(axis=(1, 2)) > 0.5).astype(np.float64)
    has_bot_hi = (h_hi[:, 6:, :].sum(axis=(1, 2)) > 0.5).astype(np.float64)
    center_ink = ink_hi[:, 5:7, 4:8].sum(axis=(1, 2))
    center_hole = h_hi[:, 5:7, 5:7].sum(axis=(1, 2))
    has_two_hi = (
        has_top_hi
        * has_bot_hi
        * (center_ink > 0.5).astype(np.float64)
        * (1.0 - (center_hole > 0.5).astype(np.float64))
    )

    topo_flat = np.hstack([
        np.stack([has_any_hi, has_top_hi, has_bot_hi, has_two_hi], axis=1),
        (h_hi.reshape(n, 4, 3, 4, 3).sum(axis=(2, 4)) / 8.0).reshape(n, 16),
        (h_lo.reshape(n, 4, 3, 4, 3).sum(axis=(2, 4)) / 8.0).reshape(n, 16),
    ])

    empty = 1.0 - ink_hi
    hl = np.zeros_like(ink_hi)
    hl[:, :, 1:] = (np.cumsum(ink_hi[:, :, :-1], axis=2) > 0.5).astype(np.float64)
    hr = np.zeros_like(ink_hi)
    hr[:, :, :-1] = (np.cumsum(ink_hi[:, :, :0:-1], axis=2)[:, :, ::-1] > 0.5).astype(np.float64)
    hu = np.zeros_like(ink_hi)
    hu[:, 1:, :] = (np.cumsum(ink_hi[:, :-1, :], axis=1) > 0.5).astype(np.float64)
    hd = np.zeros_like(ink_hi)
    hd[:, :-1, :] = (np.cumsum(ink_hi[:, :0:-1, :], axis=1)[:, ::-1, :] > 0.5).astype(np.float64)

    open_l = empty * hu * hd * hr * (1.0 - hl)
    open_r = empty * hu * hd * hl * (1.0 - hr)
    open_u = empty * hl * hr * hd * (1.0 - hu)
    open_d = empty * hl * hr * hu * (1.0 - hd)
    cavs_flat = np.hstack([
        (cmap.reshape(n, 3, 4, 3, 4).sum(axis=(2, 4)) / 16.0).reshape(n, 9)
        for cmap in (open_l, open_r, open_u, open_d)
    ])

    return {
        "img24": img24,
        "img12_flat": img12_flat,
        "hog8_flat": hog8_flat,
        "hog6_grid": hog6_grid,
        "hog6_avg_flat": hog6_avg_flat,
        "hog6_max_flat": hog6_max_flat,
        "topo_flat": topo_flat,
        "cavs_flat": cavs_flat,
        "has_any_hole_hi": has_any_hi,
        "has_two_holes_hi": has_two_hi,
    }


def extract_l1_batch_np(X_784):
    return extract_l1_from_img24_np(extract_img24_com_np(X_784))
