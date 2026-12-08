"""Self-contained Mario SMB1 sandbox & observation-boundary verification tests.

Run from `experiments/mario/` or repo root:
    python3 -m unittest discover -s experiments/mario/sandbox -p "test_*.py" -v
"""
from __future__ import annotations

from pathlib import Path
import re
import sys
import unittest

EXPERIMENT_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = next(
    (p for p in EXPERIMENT_ROOT.parents if (p / "pyproject.toml").is_file() or (p / "nogd").is_dir()),
    EXPERIMENT_ROOT.parent,
)
for p in (str(EXPERIMENT_ROOT), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from mario.obs import FEATURES, ObsExtractor, _NON_SOLID, _is_solid
from mario.policy import BUTTONS, MEM_INIT, MEM_NAMES, decode_mask, step as policy_step
from sandbox.paths import config as sandbox_config


def _has_local_rom_and_core() -> bool:
    try:
        cfg = sandbox_config()
        return cfg["smb1-nes"].is_file() and cfg["core"].is_file()
    except FileNotFoundError:
        return False


class TestCleanRoomAndSplits(unittest.TestCase):
    """Static anti-overfitting & benchmark hygiene checks (always run, no ROM needed)."""

    def test_splits_cover_all_32_smb1_stages_disjointly(self):
        splits = EXPERIMENT_ROOT / "sandbox" / "splits"
        train = (splits / "train.txt").read_text().splitlines()
        test = (splits / "test.txt").read_text().splitlines()
        self.assertEqual(len(train), 16)
        self.assertEqual(len(test), 16)
        self.assertEqual(len(set(train) & set(test)), 0)
        expected = {f"smb1-nes/{w}-{l}" for w in range(1, 9) for l in range(1, 5)}
        self.assertEqual(set(train) | set(test), expected)

    def test_obs_clean_room_invariants(self):
        obs_src = (EXPERIMENT_ROOT / "mario" / "obs.py").read_text()
        # No world/level/area/pointer/stage-ID RAM reads inside the sensory extractor.
        for addr in ("0x75f", "0x760", "0x75c", "0x750", "0x74e"):
            self.assertNotIn(addr, obs_src.lower(), f"Forbidden RAM address {addr} in obs.py")
        # Hidden blocks (0x5F, 0x60) must be explicitly non-solid before bumped.
        self.assertIn(0x5F, _NON_SOLID)
        self.assertIn(0x60, _NON_SOLID)
        self.assertFalse(_is_solid(0x5F))
        self.assertFalse(_is_solid(0x60))
        self.assertEqual(len(FEATURES), 283)

    def test_policy_clean_room_invariants(self):
        pol_src = (EXPERIMENT_ROOT / "mario" / "policy.py").read_text()
        self.assertIsNone(re.search(r"smb1-nes/\d-\d", pol_src))
        self.assertEqual(len(MEM_INIT), len(MEM_NAMES))
        self.assertTrue(all(v == 0.0 for v in MEM_INIT))
        # Dry-run step on zeroed inputs produces valid binary button tuple and next state.
        buttons, nxt = policy_step((0.0,) * len(FEATURES), MEM_INIT)
        self.assertEqual(len(buttons), len(BUTTONS))
        self.assertEqual(len(nxt), len(MEM_INIT))
        self.assertIsInstance(decode_mask(buttons), int)


@unittest.skipUnless(_has_local_rom_and_core(), "Requires local smb1.nes ROM and FCEUmm core")
class TestLiveSandbox(unittest.TestCase):
    """Live headless NES emulator sandbox checks."""

    def test_boot_start_certificates_and_sensory_read(self):
        from sandbox.starts import boot

        for label in ("smb1-nes/1-1", "smb1-nes/1-4", "smb1-nes/4-4", "smb1-nes/8-4"):
            console, stage, cert = boot(label)
            try:
                self.assertTrue(cert["small_mario"])
                self.assertEqual(cert["game"], "smb1-nes")
                ext = ObsExtractor()
                obs = ext.read(bytes(console.ram))
                self.assertEqual(len(obs), len(FEATURES))
                self.assertTrue(all(isinstance(x, (int, float)) for x in obs))
            finally:
                console.close()

    def test_noop_agent_cannot_clear_1_1(self):
        from sandbox.scoring import native_outcome
        from sandbox.starts import boot

        console, stage, _ = boot("smb1-nes/1-1")
        outcome = None
        try:
            for _ in range(1500):
                before = bytes(console.ram)
                console.tick(0)
                outcome = native_outcome(before, console.ram, stage)
                if outcome is not None:
                    break
        finally:
            console.close()
        self.assertNotIn(outcome, ("flag_clear", "axe_clear"))

    def test_procgen_boots_and_generates_level(self):
        import ctypes as c
        import random
        from sandbox.procgen import (
            capture_stage_pre_init_direct,
            generate_castle_full,
            write_prg_safe,
        )

        pre, st, con = capture_stage_pre_init_direct("smb1-nes/1-4")
        try:
            sz = len(pre)
            buf = (c.c_ubyte * sz)()
            c.memmove(buf, pre, sz)
            self.assertTrue(con.lib.retro_unserialize(buf, sz))
            prg_pages = (c.c_void_p * 32).in_dll(con.lib, "Page")
            tb, eb = generate_castle_full(random.Random(94000), num_pages=8)
            write_prg_safe(prg_pages, st.terrain, tb)
            write_prg_safe(prg_pages, st.enemies, eb)
            for _ in range(300):
                con.tick(0)
            self.assertEqual(con.ram[0x770], 1)  # active play mode
        finally:
            con.close()


if __name__ == "__main__":
    unittest.main()
