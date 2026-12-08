# Phase 1 Design Note: Standalone 60 FPS Icy Tower Sandbox

> **Scope note:** This document describes the Phase 1 standalone 60 FPS exact-dyadic sandbox (`env.py`, `obs.py`, `policy.py`, `compile.py`, `eval.py`, seeds `1000..1019` and `5000..5029`). For the real `icytower15.exe` 50 Hz experiment (Floor 1,008 live, seeds `2000..2019` and `6000..6029`), see [`README.md`](README.md) and [`real/`](real/).

## 1. Objective and methodology

Build a neural network that plays Icy Tower in `nogd.circuit` from all-zero `.safetensors` weights without gradient descent, reinforcement learning, or Python decision code at inference.

Pipeline:
1. **Plan:** Define exact dyadic 60 FPS physics, screen-clipped observations, disjoint dev/test seed splits, and a forward-kinematics jump + wall-bounce MPC.
2. **Engine and sensor (`env.py`, `obs.py`, `render.py`):** Deterministic 60 FPS sandbox with viewport-clipped observations and optional MP4/GIF rendering.
3. **Circuit policy (`policy.py`):** Pure `nogd.circuit` primitives (`_H`, `_R`, `_G`, `_NOT`, `_AND`, `_OR`, `_MUX`, `_LOOKUP`, pairwise argmax) and zero-initialized scalar memory registers.
4. **Compilation and audit (`compile.py`, `eval.py`):** Symbolic tracing under `PurityError` enforcement (`0` non-F32 constants, `0` non-binary `_G` gates), CSR compilation (`compact=True, sparse=True`), `nogd.audit` at `tol=0.0`, and evaluation of `net` vs `zero` on disjoint dev and sealed test seeds.

## 2. Physics and mechanics (`env.py`)

All physics constants are exact dyadic float32 fractions so trajectories are deterministic and free of float32 rounding drift.

### 2.1 Tower geometry and platform narrowing
- **Shaft dimensions:** Playable horizontal corridor `x` in `[0, 480]` px (rendered in a `640 x 480` frame with 80 px brick walls).
- **Vertical viewport:** `VIEW_H = 480.0` px; visible region is `[cam_y, cam_y + 480.0]`.
- **Floor spacing:** `FLOOR_H = 80.0` px between consecutive floors (`floor k` at `y = 80 * k`). At most 7 platforms lie inside `[cam_y, cam_y + 480.0]` at any tick.
- **Player geometry:** Center `px` in `[12.0, 468.0]` (`WALL_L = 12.0`, `WALL_R = 468.0`), foot half-width `FOOT_HW = 10.0` px.
- **Milestone floors:** Floor 0 and every 100th floor span the full shaft `[0, 480]`.
- **Platform widths:** `136-224 px` (floors 1-99), `112-184 px` (100-199), `96-152 px` (200-299), `80-128 px` (300-399), `72-112 px` (400+).
- **Reachability:** Seeded RNG places platforms across `[0, 480 - w]` with bounded horizontal edge-to-edge gap (`<= 280 px`), guaranteeing every seed is solvable.

### 2.2 Controls and kinematics (60 FPS)
- **Actions:** `(left, right, jump)` with `dir = right - left` in `{-1, 0, +1}`.
- **Horizontal motion (`VX_MAX = 10.0` px/frame):**
  - Grounded acceleration: `ACC_GROUND = 0.375` (`3/8`)
  - Grounded braking/reversing: `BRAKE_GROUND = 0.625` (`5/8`)
  - Grounded coast friction: `FRIC_GROUND = 0.25` (`1/4`)
  - Airborne steering: `ACC_AIR = 0.25` (`1/4`), zero passive air drag
- **Momentum-boosted jumps (`GRAV = 0.5` px/frame^2):**
  - On grounded jump: `vy = 10.5 + 0.75 * |vx|`
  - Standing jump (`|vx| = 0`): `vy0 = 10.5`, apex `115.5 px` (clears 1 floor)
  - Moderate run (`|vx| = 3.0`): `vy0 = 12.75`, apex `168.75 px` (clears 2 floors)
  - Fast run (`|vx| = 6.5`): `vy0 = 15.375`, apex `244.0 px` (clears 3 floors)
  - Max speed (`|vx| = 10.0`): `vy0 = 18.0`, apex `333.0 px` (clears 4 floors)
- **Wall bounces:**
  - Super wall-bounce (`air_bounced == 0`, `|vx| >= 4.0`, `vy > -2.0`): reverses `vx` to `-sign(vx) * min(10.0, |vx| + 1.0)`, boosts `vy` to `min(19.5, vy + 0.5 * |vx|)` (4-5 floor rebounds), and sets `air_bounced = 1` until landing.
  - Standard wall-bounce: reverses `vx` with `0.5` damping and no vertical boost.
- **One-way platforms:** Pass-through while rising (`vy > 0`); solid landing when falling (`vy <= 0`) and crossing `prev_y >= plat.y >= next_y` with `px` in `[plat.x0 - 10, plat.x1 + 10]`.

### 2.3 Combos and camera scroll
- Landing `delta >= 2` floors higher starts or extends a combo (`combo_floors += delta`, `combo_jumps += 1`, `combo_timer = 180` frames). Ending a combo awards `combo_floors^2` bonus points when `combo_jumps >= 2` or `combo_floors >= 4`. Total score = `10 * max_floor + sum(combo_bonuses)`.
- Camera scroll starts at floor 5 (`py >= 400`) and steps up every 1,800 frames (30 s): `0.75 -> 1.25 -> 1.75 -> 2.375 -> 3.0 -> 3.75` px/frame.
- Upward camera follow: `cam_y = max(cam_y + scroll_vy, py - 200.0)`. Game over when `py < cam_y - 24.0`.

## 3. Viewport-only observations (`obs.py`)

`FEATURES` exposes 40 strictly local, viewport-clipped floats:
- **Ego and HUD (12):** `px`, `screen_y`, `vx`, `vy`, `grounded`, `air_bounced`, `scroll_vy`, `combo_active`, `combo_timer`, `cur_plat_x0`, `cur_plat_x1`, and unreferenced `pad_noise` (locality audit slot).
- **Visible platforms (`7 x 4 = 28`):** Platforms with `cam_y <= plat.y <= cam_y + 480.0`, ordered by ascending `y`, each exposing `(p{k}_valid, p{k}_x0, p{k}_x1, p{k}_dy)`.
- **No leakage:** No seed ID, global `y`, floor number, score, or offscreen platforms.

## 4. Disjoint splits

- **Dev seeds (20):** `1000..1019`
- **Sealed test seeds (30):** `5000..5029`

## 5. Controller logic (`policy.py`)

`policy.py` implements a 16-action parallel forward-kinematics MPC compiled into `nogd.circuit` units:
1. **Macro-action bank (`N_ACTIONS = 16`):** Immediate jumps with varied air steering, delayed edge-launch sprints, and runway-setup reversals when grounded; 16 midair steering and wall-bounce landing curves when airborne.
2. **Closed-form rollout (`S = 16` steps, 50+ frames):** Simulates ground acceleration/braking, platform-edge takeoffs, momentum-boosted jumps, gravity, wall reflections and super bounces, one-way platform landings, and camera scroll clearance.
3. **Scoring and argmax:** Balances survival margin above the bottom scroll line, multi-floor combo altitude, landing stability, and carry-over momentum, selecting the winning action with transitive pairwise argmax (`_argmax_n`) and light hysteresis memory (`prev_act_dir`, `prev_jump`).
4. **Compilation:** Compiles with `compact=True, sparse=True` into `experiments/icy_tower/local/nogd-icy-tower/{zero,patch,net}` and passes `nogd.audit` at `tol=0.0`.
