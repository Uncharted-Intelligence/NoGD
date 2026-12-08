# Research Note: 32/32 Super Mario Bros. (NES) in Compiled Weight Space

## 1. Objective and observation-boundary rules

The goal of this experiment was to build a neural network that beats all 32 official stages (`1-1` through `8-4`) of *Super Mario Bros.* (NES) without gradient descent, reinforcement learning, or level memorization, compiled from all-zero tensors into executable `.safetensors` weights (`nogd.circuit`).

To prevent memorization or state leakage, the harness enforces five viewport-only observation invariants audited both statically and dynamically:

1. **No stage or global-coordinate leakage:** [`mario/obs.py`](mario/obs.py) never reads world (`$075F`), level (`$075C`), area (`$0760`), area pointer (`$0750`), stage-progress (`$074E`), or global X coordinates.
2. **Camera-clipped `[cam, cam + 256)` viewport:** Only visible tiles, visible OAM moving lifts, and visible hazards inside the active 256 px NES screen enter the 283-float observation vector.
3. **Hidden blocks masked:** Unbumped invisible blocks (`0x5F`, `0x60`) are explicitly masked non-solid (`_NON_SOLID`) in `obs.py`; Mario can only find them physically by jumping underneath them.
4. **Compiled weights only at inference:** Evaluation executes `nogd.circuit.CompiledNetwork(".../net")` on raw `.safetensors` weights. Swapping in the all-zero baseline (`.../zero`) scores `0/32`.
5. **Generalization suites:** The same frozen checkpoint is tested zero-shot on delayed openings (`d` in `{17, 18, 37, 61}`, shifting all enemy, firebar, and Bowser phases) and 60 unseen procedurally generated native NES levels (`55` physically solvable) across all 6 SMB1 archetypes (`overworld`, `underground`, `athletic`, `castle`, `underwater`, `maze74`).

## 2. Controller design (`mario/obs.py` and `mario/policy.py`)

[`mario/policy.py`](mario/policy.py) implements a closed-form 6502 physics Model Predictive Controller (MPC) and an in-context maze explorer using only compilable `nogd.circuit` primitives (`H`, `R`, `G`, `AND`, `OR`, `NOT`, `MUX`, `LOOKUP`, transitive pairwise argmax) and 52 zero-initialized scalar memory registers.

### 2.1 Local sensory representation (`mario/obs.py`, 283 floats)
- **Ego kinematics and local discontinuities (19):** grounded/air/climbing/swimming/small/active flags, `vx`, `vy`, `feet_y`, `x_mod16`, 1-frame `dx_step`, `loop_pulse` (castle maze wrap detector), `area_pulse` (room/pipe transition detector), `room_sig` (local hash of visible geometry), `pad_noise` (unreferenced locality probe), `fall_g`, `vis_right_dx`.
- **Local terrain and object beacons (12):** overhead roof presence, local `(dx, dy)` to visible flagpole/axe, side pipes, vertical enterable pipes, springboards (and compression), and multi-tier corridor flag.
- **Egocentric solid-tile grid (156):** `13 x 12` binary grid (`dc = -2 .. +9` tile columns around Mario, clipped to `[cam, cam + 256)`).
- **Nearest 3 visible moving lifts (16):** `(x0, x1, y, vx, vy)` plus `on_lift`.
- **Nearest 10 visible hazards (80):** `(x, y, vx, vy, ay, lethal, hw, hh)` covering Goombas, Koopas, Paratroopas, Piranha Plants, Buzzy Beetles, Spiny/Lakitu, Bullet Bills, Hammer Bros and hammers, firebar links, Podoboos, Bloopers, Cheep-Cheeps, Bowser, and Bowser flames.

### 2.2 Action-independent spatial maps
Once per tick, `policy.py` derives four `13 x 12` spatial maps (`SURF`, `BELOW`, `FLOOR_Y`, `CEIL_Y`) from the tile grid so simulated rollouts check tile-top landings and ceiling bonks without tunneling.

### 2.3 Land and air 10-action 6502 physics MPC
Each land/air frame evaluates 10 canonical macro-actions in parallel over a 7-step non-uniform physics horizon (`t = 4, 8, 13, 19, 27, 37, 50` frames) matching SMB1's 6502 jump velocity tiers, jump-hold gravity, acceleration, and lift underside collisions:
- `A0`: Full run / air drop
- `A1`: Delayed jump (`Run 4f -> Jump`)
- `A2`: Delayed jump (`Run 8f -> Jump`)
- `A3`: Auto-edge jump (`Run -> Jump at cliff edge or wall`)
- `A4-A5`: Stop / back-left (tactical spacing before firebars, Hammer Bros, Bowser, and moving lifts)
- `A6-A9`: Immediate high / medium / short / back jumps

Delayed-jump rollouts (`A1`, `A2`, `A3`) let the controller time takeoffs before wide gaps, tall pipes, overhangs, moving lifts, and enemy arcs from forward kinematics without stage-specific rules.

### 2.4 Underwater 7-action 2D swim MPC
When `swimming == 1`, a 7-action x 4-step (`4, 10, 19, 32` frames) swim MPC evaluates horizontal drift (`-1, 0, +1 px/f`) paired with swim-stroke pulses, clearing `2-2`, `7-2`, the underwater firebar section of `8-4`, and `10/10` unseen procedural underwater levels.

### 2.5 In-context maze exploration
SMB1 has three looping puzzle castles (`4-4`, `7-4`, `8-4`). Rather than encoding fixed routes, the circuit tracks exploration in zero-initialized scalar memory:
- **Multi-tier corridor mazes (`4-4`, `7-4`, `maze74`):** Detects corridor wrap-backs via `loop_pulse` and steps through candidate upper/middle/lower tier sequences in memory until the loop breaks, clearing both official mazes and `5/5` solvable randomized `maze74` levels.
- **Pipe-room castle maze (`8-4`):** Maintains a 6-slot associative room table (`rsig0..5`, `rtot0..5`, `ratt0..5`) in recurrent memory to track visited rooms and try untried pipes via reverse-ordinal search, paired with a pipe-mouth alignment servo and physical jump-probing under elevated pipes (locating the `8-4` hidden block physically without reading hidden-block RAM).

## 3. Compiling Python into weight space (`mario/compile.py` and `nogd/circuit.py`)

### 3.1 Symbolic tracing and purity enforcement
[`mario/compile.py`](mario/compile.py) executes `policy.step()` once on traced nodes. Only the primitive ops (`_H`, `_R`, `_G`, `_NOT`, `_AND`, `_OR`, `_MUX`, `_LOOKUP`) are replaced during tracing; helper code runs unmodified. Any data-dependent Python `if`, forbidden builtin (`abs`/`min`/`max`/`bool`), or `var * var` product outside `_G` raises `PurityError`. A second proof pass (`pin_mux=True`) verifies `0` non-binary `_G` gates across the graph.

### 3.2 Exactness-aware dyadic lowering
Values provably on a dyadic grid (via interval and dyadic-exponent analysis over the observation domain) fuse into single affine layers; values that can carry non-dyadic float64 bits (such as velocity EMAs) lower op-for-op so compiled execution is bit-identical across Python versions. Every weight, bias, and lookup table entry is F32-exact (`0` non-F32 constants, `0` F32-rounded weights).

### 3.3 Core compiler improvements added to `nogd/circuit.py`
Compiling the 92,813-unit Mario network exposed three scaling limits that were fixed directly in [`nogd/circuit.py`](../../nogd/circuit.py):
1. **CSR sparse storage (`compact=True, sparse=True`):** Liveness slot allocation reduces width from `93,149` to `3,795` slots, and CSR F32 tensors store layer weights as `4.15 MB` of tensor payload (`1,036,384` total parameters; `20.7 MB` directory on disk including safetensors headers/config) while preserving exact `zero + patch -> net` rollback.
2. **`O(1)` bit-identical parabolic hard-max lookup:** Replaces the `O(n)` scan with `clamp(ceil(q - 0.5), 0, n - 1)` for dyadic queries (`|q| < 2^20`, `n <= 65536`), with exact fallback otherwise.
3. **Kernel optimizations:** `O(1)` symbol table (`Graph._index`), inline ReLU/ReGLU/step lowering, and `+/-1.0` coefficient elision bring compiled inference to 23-39 ticks/sec in pure stdlib Python.

## 4. Verified results (compiled weights)

All numbers below were measured on headless FCEUmm running `CompiledNetwork("local/nogd-smb1-v2/net")`:

| Benchmark | Milestone 1 (`v1`) | Final (`v2.2`) | Notes |
| --- | ---: | ---: | --- |
| Zero-ablation (`zero/`, all-zero tensors) | `0/32` | `0/32` | All stages stall/die at `x=40` |
| Official SMB1 (`opening = 0`, 32 stages) | `31/32` | `32/32 (100.0%)` | `16/16` train + `16/16` test (`29/29` non-maze + `4-4`, `7-4`, `8-4`) |
| Delayed opening `d = 17` | `17/32` | `22/32` | `20/29` non-maze + `4-4`, `8-4` |
| Delayed opening `d = 18` | `19/32` | `22/32` | `19/29` non-maze + `4-4`, `7-4`, `8-4` |
| Delayed opening `d = 37` | `15/32` | `19/32` | `17/29` non-maze + `4-4`, `8-4` |
| Delayed opening `d = 61` | `17/32` | `21/32` | `19/29` non-maze + `4-4`, `8-4` |
| Combined delayed (`d` in `{17, 18, 37, 61}`) | `68/128 (53.1%)` | `84/128 (65.6%)` | `15/32` stages clear `5/5` across all delays |
| Zero-shot unseen procgen (`60` total / `55` solvable) | `39/55 (70.9%)` | `48/55 (87.3%)` | `underground 10/10`, `castle 10/10`, `underwater 10/10`, `maze74 5/5`, `athletic 7/10`, `overworld 6/10` |

### `nogd.audit` summary ([`audit-report.json`](audit-report.json))

| Check | Status | Details |
| --- | --- | --- |
| Graph and footprint | PASS | `92,813` units, `5,429` layers, `3,795` compacted slots, `1,036,384` CSR params (`4.15 MB` tensor payload, `20.7 MB` on disk) |
| Numeric and symbolic purity | PASS | `0` non-F32 constants, `0` F32-rounded weights, `0` non-binary `_G` gates |
| `check_zero_ablation` | PASS | `8,624` all-zero tensors, all-zero outputs, `0/32` live clears |
| `check_rollback` | PASS | Exact SHA-256 round-trip `94d71390... -> f9a95cd9... -> 94d71390...` |
| `check_lockstep` (`tol = 0.0`) | PASS | `0 / 52,770` mismatches across 18 live FCEUmm stages (including `4-4`, `7-4`, `8-4`) |
| `check_boundaries` (`tol = 0.0`) | PASS | `600 / 600` exact |
| `check_locality` | PASS | `2,250 / 2,250` `pad_noise` + `650 / 650` unused inputs (`0` violations) |
| `obs_domain` and `mem_domain` | PASS | `0` violations across all 52 memory registers |

## 5. Limitations

- **Delayed openings (`65.6%`):** Because decisions rely on a 50-frame MPC horizon rather than memorized inputs, unfavorable Hammer Bro throw cycles, Bowser flame patterns, or tight spawns at arbitrary start delays still cause failures on roughly 10-13 stages per delay.
- **Unseen `overworld` (`6/10`) and `athletic` (`7/10`) procgen:** Remaining failures occur on dense multi-enemy clusters and narrow treetop/lift alignments that do not appear in the 32 official stages.

## 6. Reproducing locally

See [`README.md`](README.md) for ROM/core setup and reproduction commands.
