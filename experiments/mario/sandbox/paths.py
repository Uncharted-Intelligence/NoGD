"""Path resolution for the SMB1 NES sandbox (ROM & libretro FCEUmm core).

Never commit copyrighted ROM images or compiled libretro binaries. Point to your
local files via `MARIO_ROM` / `MARIO_CORE` environment variables, or place them in
`experiments/mario/local/`.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
EXPERIMENT_ROOT = HERE.parent
REPO_ROOT = next(
    (p for p in EXPERIMENT_ROOT.parents if (p / "pyproject.toml").is_file() or (p / "nogd").is_dir()),
    EXPERIMENT_ROOT.parent,
)
LOCAL = EXPERIMENT_ROOT / "local"
NES = "smb1-nes"
CORE_REV = "fb919fb6fa881aaa6279b765d480220579e5c606"
CORE_NAME = "fceumm_libretro." + ("dylib" if sys.platform == "darwin" else "so")


def _find_first(env_var: str, candidates: list[Path], label: str) -> Path:
    if os.environ.get(env_var):
        p = Path(os.environ[env_var]).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"{env_var} points to missing file: {p}")
        return p
    for c in candidates:
        if c.is_file():
            return c.resolve()
    searched = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        f"Missing {label}. Set {env_var} or place it at one of: {searched}"
    )


def config() -> dict[str, Path]:
    override_file = LOCAL / "config.json"
    overrides = json.loads(override_file.read_text()) if override_file.is_file() else {}

    rom_candidates = []
    if NES in overrides:
        rom_candidates.append((EXPERIMENT_ROOT / overrides[NES]).resolve())
    rom_candidates.extend([
        LOCAL / "smb1.nes",
        REPO_ROOT / "experiments" / "mario" / "local" / "smb1.nes",
    ])

    core_candidates = []
    if "core" in overrides:
        core_candidates.append((EXPERIMENT_ROOT / overrides["core"]).resolve())
    core_candidates.extend([
        LOCAL / "fceumm" / CORE_NAME,
        REPO_ROOT / "experiments" / "mario" / "local" / "fceumm" / CORE_NAME,
    ])

    return {
        NES: _find_first("MARIO_ROM", rom_candidates, "SMB1 NES ROM (smb1.nes)"),
        "core": _find_first("MARIO_CORE", core_candidates, f"FCEUmm libretro core ({CORE_NAME})"),
    }
