# Super Mario Bros. (NES) in Compiled Weight Space

This directory contains the standalone *Super Mario Bros.* (NES) experiment built with NoGD (`nogd.circuit`): a neural network compiled from all-zero weights that beats all 32 official stages (`1-1` through `8-4`) without gradient descent, reinforcement learning, or level memorization.

## Headline results (compiled `.safetensors` weights)

Controller compilation, zero/net SHA-256 fingerprints (`94d7139048b7` / `f9a95cd97a14`), and synthetic boundary checks are reproducible directly on CPU with no ROM. Live emulator gameplay figures below are maintainer-reported using `experiments/mario/verify.py` on an operator-supplied NTSC ROM and FCEUmm libretro core, running `nogd.circuit.CompiledNetwork` over 283 host-supplied viewport-clipped observation features:

- **Checkpoint footprint:** `4.15 MB` (`4,145,536` bytes) tensor payload, `4.84 MB` (`4,839,296` bytes) `model.safetensors`, `16.89 MB` `config.json`, `21.73 MB` (`20.73 MiB`) full `net/` directory (`628,091` nonzero weight parameters + `405,902` CSR index parameters).
- **32 / 32 (100%)** official *Super Mario Bros.* stages cleared (`0 / 32` on the all-zero `zero/` baseline).
- **84 / 128 (65.6%)** clears across delayed openings (`17`, `18`, `37`, `61` idle frames before control starts).
- **48 / 55 (87.3%)** zero-shot clears on declared-solvable generated NES levels (**48 / 60 = 80.0%** across all 60 generated proposals: `10/10` underground, `10/10` castle, `10/10` underwater, `5/5` solvable randomized `7-4` mazes out of 10 maze proposals, `7/10` athletic, `6/10` overworld). `verify.py --procgen --json` retains all per-seed outcome rows.
- **0 / 52,770** bit-exact lockstep mismatches against the Python reference across 18 recorded live NES stages (`audit-report.json`, `ok: true`).

*Note: Independent research experiment; not affiliated with or endorsed by Nintendo Co., Ltd.*

## Files

| Path | Description |
| --- | --- |
| [`RESEARCH_NOTE.md`](RESEARCH_NOTE.md) | Viewport-only observation rules, 6502 physics MPC, in-context maze memory, CSR compiler, and audit details. |
| [`mario/obs.py`](mario/obs.py) | Screen-only local sensor (283 floats clipped to the visible 256 px NES viewport; no level IDs, no global X, hidden blocks masked out). |
| [`mario/policy.py`](mario/policy.py) | Pure-circuit controller (`H/R/I/G/LOOKUP` plus 52 zero-initialized scalar memory registers). |
| [`mario/compile.py`](mario/compile.py) | Symbolic tracer, dyadic lowerer, CSR sparse compiler (`zero` + `patch` -> `net`), and `nogd.audit` runner. |
| [`sandbox/`](sandbox/) | Headless libretro FCEUmm NES harness, stage manifests, scoring, and procedural level generator. |
| [`sandbox/test_sandbox.py`](sandbox/test_sandbox.py) | Static viewport-boundary checks (run with no ROM) plus live NES sandbox tests. |
| [`verify.py`](verify.py) | CLI to compile, audit, run zero-ablation, evaluate all 32 stages, test delayed starts and generated levels (with per-seed rows), or record a 32-level MP4. |
| [`audit-report.json`](audit-report.json) | Saved `ok: true` audit report for the compiled checkpoint (`92,813` units, `628,091` nonzero weights, `4.15 MB` CSR tensor payload). |

## Setup

Copyrighted NES ROMs and compiled emulator cores are not included in this repository. Supply your own NTSC *Super Mario Bros.* ROM (`smb1.nes`, payload SHA-1 `facee9c577a5262dbe33ac4930bb0b58c8c037f7`) and FCEUmm libretro core (`fceumm_libretro.dylib` on macOS or `.so` on Linux) either by:

1. Placing them at `experiments/mario/local/smb1.nes` and `experiments/mario/local/fceumm/fceumm_libretro.{dylib,so}`, or
2. Setting `MARIO_ROM=/path/to/smb1.nes` and `MARIO_CORE=/path/to/fceumm_libretro.dylib`.

## Commands

Run from the repository root:

```sh
# 1. Run core NoGD unit tests (no ROM or extra packages required)
python3 -m unittest discover -s tests -v

# 2. Run Mario observation-boundary and sandbox tests
python3 -m unittest discover -s experiments/mario/sandbox -p "test_*.py" -v

# 3. Compile weights from all zeros (works without a ROM when passing --no-audit)
python3 -m experiments.mario.mario.compile --force --no-audit

# 4. Compile and audit live on World 1-1 (requires ROM + FCEUmm core)
python3 experiments/mario/verify.py --compile --audit --stage 1-1

# 5. Verify all 32 official levels plus 0/32 zero-ablation
python3 experiments/mario/verify.py --zero-ablation

# 6. Run the full evaluation suite (zero-ablation + 32 official + delayed starts + 60 unseen procedural levels)
python3 experiments/mario/verify.py --zero-ablation --delayed --procgen

# 7. Record an MP4 of the compiled weights clearing all 32 stages (requires ffmpeg)
python3 experiments/mario/verify.py --record-video experiments/mario/local/mario_nogd_32_of_32.mp4
```
