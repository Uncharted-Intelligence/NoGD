"""Development start certificates. Each core lives in an isolated process."""

import json
from concurrent.futures import ProcessPoolExecutor
import sys
from pathlib import Path

if __package__:
    from .images import stage_info, validate
    from .paths import config, HERE, NES
    from .stages import enter
    from .emulator import Console
else:
    _EXP_DIR = str(Path(__file__).resolve().parents[1])
    if _EXP_DIR not in sys.path:
        sys.path.insert(0, _EXP_DIR)
    from sandbox.images import stage_info, validate
    from sandbox.paths import config, HERE, NES
    from sandbox.stages import enter
    from sandbox.emulator import Console


def boot(label, video=None):
    paths = config()
    game = label.split("/")[0]
    if game != NES:
        raise ValueError(f"unsupported game (SMB1 NES only): {label}")
    raw = validate(NES, paths[NES].read_bytes())
    console = Console(paths["core"], raw, "nes", video=video)
    stage = stage_info(label, raw)
    certificate = enter(console, stage)
    return console, stage, certificate


def check(label):
    console, _, certificate = boot(label)
    console.close()
    return dict(stage=label, certificate=certificate)


if __name__ == "__main__":
    labels = (HERE / "splits/train.txt").read_text().splitlines()
    with ProcessPoolExecutor(8) as pool:
        rows = list(pool.map(check, labels))
    out_path = HERE / "evidence/dev-starts.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rows, indent=1) + "\n")
