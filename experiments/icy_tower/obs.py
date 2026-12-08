"""Strictly local, camera-clipped, seed-agnostic sensory extractor for Icy Tower.

Outputs a fixed-length flat numeric tuple `FEATURES` (40 pure measurements only):
  - Local ego kinematics & visible HUD state (12 floats, incl. unused `pad_noise`)
  - Up to 7 visible platforms strictly inside `[cam_y, cam_y + 480]` ordered by ascending y:
    `(valid, x0, x1, dy)` where `dy = plat.y - player_y` (28 floats)

Strict viewport-only observation guarantees:
  - ZERO seed IDs, RNG state, global Y, global floor index, or score
  - ZERO off-screen platforms above `cam_y + 480` or below `cam_y`
  - ZERO policy decisions, heuristics, or action scores inside `obs.py`
  - Accepts ONLY `VisibleSnapshot` (no access to `IcyTowerEnv` internals)
"""
from __future__ import annotations

try:
    from .env import VisibleSnapshot
except ImportError:
    from env import VisibleSnapshot

N_PLATS = 7

_EGO_FEATS = (
    "px",
    "screen_y",
    "vx",
    "vy",
    "grounded",
    "air_bounced",
    "scroll_vy",
    "combo_active",
    "combo_timer",
    "cur_plat_x0",
    "cur_plat_x1",
    "pad_noise",
)

_PLAT_FEATS = tuple(
    f"p{k}_{field}"
    for k in range(N_PLATS)
    for field in ("valid", "x0", "x1", "dy")
)

FEATURES = _EGO_FEATS + _PLAT_FEATS
FEAT_INDEX = {name: i for i, name in enumerate(FEATURES)}


def extract(snap: VisibleSnapshot) -> tuple:
    """Convert a strictly screen-clipped `VisibleSnapshot` into the 40-float feature tuple."""
    ego = (
        float(snap.px),
        float(snap.screen_y),
        float(snap.vx),
        float(snap.vy),
        1.0 if snap.grounded else 0.0,
        1.0 if snap.air_bounced else 0.0,
        float(snap.scroll_vy),
        1.0 if snap.combo_active else 0.0,
        float(snap.combo_timer),
        float(snap.cur_plat_x0),
        float(snap.cur_plat_x1),
        0.0,  # pad_noise: unused by policy, verified by nogd.audit.check_locality
    )
    plats = []
    vis = snap.visible_platforms
    for k in range(N_PLATS):
        if k < len(vis):
            x0, x1, dy = vis[k]
            plats.extend((1.0, float(x0), float(x1), float(dy)))
        else:
            plats.extend((0.0, 0.0, 0.0, 0.0))
    return ego + tuple(plats)
