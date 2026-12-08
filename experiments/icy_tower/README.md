# Icy Tower v1.5.1 in Compiled Weight Space

This directory contains two Icy Tower experiments built with `nogd.circuit` from all-zero `.safetensors` weights:

1. **Real Icy Tower v1.5.1 (`real/`):** A sparse CSR network (`64,088` units, `2.07 MB` / `1.97 MiB` tensor payload, `2.33 MB` `.safetensors` file, `5.62 MB` / `5.36 MiB` full `net/` directory) compiled from [`real/policy.py`](real/policy.py) and executed live on `icytower15.exe` at 50 Hz via `nogd.circuit.CompiledNetwork` over 40 host-supplied viewport features.
2. **Standalone 60 FPS sandbox (`env.py`, `obs.py`, `policy.py`, `compile.py`, `eval.py`):** A self-contained exact-dyadic simulator and compiled network (`64,776` units, `2.50 MB` / `2.38 MiB` tensor payload, `6.11 MB` / `5.82 MiB` full `net/` directory) that runs offline with zero external dependencies.

*Note: Independent research experiment; not affiliated with or endorsed by Free Lunch Design. Live `icytower15.exe` outcomes below are maintainer-reported; controller compilation, zero/net SHA-256 fingerprints (`3929f66381a8`), and offline simulator runs are reproducible on CPU.*

## Architecture (real Icy Tower v1.5.1)

[`real/policy.py`](real/policy.py) implements a 16-action x 18-step (55-tick) receding-horizon forward-kinematics MPC compiled strictly from `nogd.circuit` primitives (`_H`, `_R`, `_G`, `_MUX`, pairwise `_argmax_n`) with exact dyadic F32 constants and 5 zero-initialized scalar memory registers. Key behaviors emerge from forward kinematics of the actual `icytower15.exe` physics (`x` in `[85, 555]`, `max_vx = 12.2`, `g = 0.8`, `accel = 0.3`, `brake = 0.7`, `coast = 0.9`, `wall_bounce = -0.9`, `vy0 = -max(12.2, 2*|vx|)`, 80 px floor spacing, 50 Hz):

- Wall-bounce follow-through and bounce-then-coast air steering
- Speed-preserving snap-bend takeoffs and upper-screen spin launches
- Wall-reflecting two-jump lookahead within visible `y <= 472` bounds

At live execution time, [`real/driver.py`](real/driver.py) drives `icytower15.exe` inside Linux Docker (`Xvfb + openbox + box64 + WoW64 Wine`) using a `cycle_count == 0` tick seqlock (`99.78%` tick capture across 72,262 live ticks) and calls only `nogd.circuit.CompiledNetwork(".../net")` (`driver.py` never imports `policy.py`).

## Live `icytower15.exe` results (maintainer-reported, compiled weights)

*Measurement notes:* Reported scores are driver-computed (`max_combo_score + 10 * max_floor` in `real/driver.py`). Reported `Hz` is the reciprocal of each episode's median `net.step(obs)` latency (`1000 / median_ms`, ~3.94–5.53 ms per step) on the 50 Hz game clock. Peak floor (`1,008`, Batch B Game 2) and peak score/combo (`51,425` / `131`, Batch A Game 4) occurred in different episodes.

| Condition | Games | Floor (min / med / mean / max) | Driver score (med / mean / max) | Best combo (med / max) | Step latency (`1000 / p50 ms`) |
| --- | ---: | --- | --- | ---: | ---: |
| Zero-ablation (`zero/`) | 1 | `0 / 0 / 0 / 0` (0 px moved) | `0 / 0 / 0` | `0 / 0` | `1,299 Hz` (`0.77 ms`) |
| Compiled v3 (early baseline) | 5 | `225 / 262 / 269.8 / 342` | `3,918 / 3,922 / 4,787` | `15 / 17` | `334-415 Hz` |
| Compiled v10 | 5 | `241 / 378 / 435.4 / 614` | `15,152 / 15,436 / 24,460` | `67 / 93` | `141-180 Hz` |
| Compiled v12 (`net/`) | 8 | `359 / 639.0 / 674.9 / 1,008` | `31,097 / 31,923 / 51,425` | `83.5 / 131` | `181-254 Hz` (`245.3` med) |

Per-game breakdown for live v12 (7/8 games reach max `scroll_vy = 5.0`; peak run climbs through all 11 tower biomes from Stone through Crystal at Floor 1,000+):

- Batch A Game 1: Floor `747`, Score `34,341`, Best Combo `101`, Wall Bounces `93` (`183.0 Hz`)
- Batch A Game 2: Floor `586`, Score `22,351`, Best Combo `53`, Wall Bounces `92` (`244.0 Hz`)
- Batch A Game 3: Floor `607`, Score `25,704`, Best Combo `76`, Wall Bounces `76` (`246.7 Hz`)
- Batch A Game 4 (peak score and combo): Floor `836`, Score `51,425`, Best Combo `131`, Wall Bounces `124` (`246.9 Hz`)
- Batch B Game 1: Floor `585`, Score `27,853`, Best Combo `91`, Wall Bounces `78` (`180.9 Hz`)
- Batch B Game 2 (peak floor): Floor `1,008`, Score `44,717`, Best Combo `73`, Wall Bounces `129` (`244.0 Hz`)
- Batch B Game 3: Floor `671`, Score `34,612`, Best Combo `95`, Wall Bounces `95` (`248.7 Hz`)
- Batch B Game 4: Floor `359`, Score `14,384`, Best Combo `60`, Wall Bounces `59` (`253.7 Hz`)

## Offline exact v1.5.1 simulator (`real/real_env_sim.py`)

| Split | Seeds | Ticks | Floor (min / med / mean / max) | Best combo (min / med / max) | Score (med / max) | Mean wall bounces |
| --- | ---: | ---: | --- | --- | --- | ---: |
| Dev (`2000..2019`) | 20 | 10,000 | `560 / 721.0+ / 679.0+ / 776+` (9 alive) | `51 / 73.5 / 146` | `30,189 / 46,162+` | `127.0` |
| Sealed test (`6000..6029`) | 30 | 15,000 | `372 / 648.0 / 686.9 / 1,174+` (3/30 > 1,000) | `41 / 71.5 / 179` | `29,388 / 53,019` | `128.5` |

## Audit summary (`real/audit-report.json`)

- **Footprint:** `64,088` units (`25,104` ReGLU, `14,903` Step, `9,073` ReLU, `15,008` Linear), `550` layers, `1,931` compacted slots, `517,413` CSR parameters (`194,429` nonzero weights across `250` unique exact dyadic values + `322,984` CSR index params), `1.97 MiB` (`2,069,652` bytes) tensor payload (`5.36 MiB` directory on disk).
- **Purity:** `0` F32-rounded weights, `0` non-F32 constants, `0` non-binary `_G` gates (`pin_mux=True` proof pass), `hazard_sites: {}`.
- **Audits (`ok: true`):**
  - `zero_ablation`: `3,225` all-zero tensors, all-zero outputs, plus Floor `0` / Score `0` live on `icytower15.exe`.
  - `rollback`: exact SHA-256 restoration from `net/` back to `zero/` via `patch/`.
  - `lockstep` (offline sim, `tol=0.0`): `0 / 27,000` mismatches across 6 seeds.
  - `real_game_lockstep` (live `icytower15.exe` trajectories, `tol=0.0`): `0 / 72,262` mismatches across all 8 live games.
  - `boundaries` (`tol=0.0`): `600 / 600` exact.
  - `locality` (`pad_noise` channel `obs[39]`): `900 / 900` zero violations.

## Standalone Phase 1 sandbox

See [`PLAN.md`](PLAN.md) for the Phase 1 standalone 60 FPS sandbox specification (`env.py`, `obs.py`, `policy.py`, `compile.py`, `eval.py`, `render.py`). Its saved audit ([`audit-report.json`](audit-report.json)) passes all checks (`64,776` units, `2.38 MiB` / `2,495,996` bytes CSR tensor payload, `0 / 26,983` lockstep mismatches, dev median Floor `491.5`, max `638`).

## Reproducing

### Offline (pure Python stdlib, no Docker or game binary needed)

```sh
# 1. Run unit and observation-boundary AST tests
python3 -m unittest experiments/icy_tower/test_icy_tower.py -v

# 2. Compile the real v1.5.1 network from all zeros and run the offline audit
python3 -m experiments.icy_tower.real.compile_real --force --jobs 6

# 3. Evaluate the compiled checkpoint on the offline v1.5.1 dev/test splits
python3 -m experiments.icy_tower.real.eval_sim \
  --checkpoint experiments/icy_tower/local/nogd-icy-tower-real/net \
  --split test --max-ticks 15000 --workers 10

# (Omit --checkpoint to run the bit-identical Python reference faster)
python3 -m experiments.icy_tower.real.eval_sim --split dev --max-ticks 10000 --workers 10

# 4. Run the Phase 1 standalone sandbox without Pillow/ffmpeg
python3 experiments/icy_tower/eval.py --python --split dev
```

### Live `icytower15.exe` inside Docker (optional)

Free Lunch Design's `icytower15.exe` binary and WoW64 Wine build are not bundled in this repository. To run live against the Windows game binary on an ARM64 Linux host:

1. Place `icytower15.exe` (extracted Icy Tower v1.5.1 directory) at `experiments/icy_tower/local/real_game/it15/` and your WoW64 Wine build at `experiments/icy_tower/local/real_game/wine-wow64/`.
2. Build the container image:
   ```sh
   docker build -t icytower-box64:latest -f experiments/icy_tower/real/Dockerfile .
   ```
3. Run the compiled weights live and save observation trajectories + raw MP4s:
   ```sh
   docker run --rm --cap-add=SYS_PTRACE -v "$PWD:/workspace" -w /workspace icytower-box64:latest \
     bash /workspace/experiments/icy_tower/real/run_live.sh \
     --weights /workspace/experiments/icy_tower/local/nogd-icy-tower-real/net \
     --games 4 --max-seconds 420 \
     --record-dir /workspace/experiments/icy_tower/local/real_runs \
     --save-obs-traj /workspace/experiments/icy_tower/local/live_obs_traj.json
   ```
4. Re-audit lockstep directly against your recorded live trajectories:
   ```sh
   python3 -m experiments.icy_tower.real.compile_real --force --jobs 6 \
     --real-traj experiments/icy_tower/local/live_obs_traj.json
   ```
