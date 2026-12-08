"""Unit tests for Icy Tower physics, viewport-only observations, and anti-leakage invariants."""
from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

_EXP_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _EXP_DIR.parents[1]
for _p in (str(_EXP_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from env import (
    DEV_SEEDS,
    FLOOR_H,
    IcyTowerEnv,
    SHAFT_W,
    TEST_SEEDS,
    VIEW_H,
    WALL_L,
    WALL_R,
)
from obs import FEATURES, N_PLATS, extract


class TestIcyTowerEngineAndObs(unittest.TestCase):
    def test_disjoint_dev_and_test_splits(self):
        self.assertEqual(len(DEV_SEEDS), 20)
        self.assertEqual(len(TEST_SEEDS), 30)
        self.assertTrue(set(DEV_SEEDS).isdisjoint(set(TEST_SEEDS)))

    def test_deterministic_generation_and_narrowing(self):
        e1 = IcyTowerEnv(seed=1001)
        e2 = IcyTowerEnv(seed=1001)
        e1._ensure_floor(450)
        e2._ensure_floor(450)
        self.assertEqual(e1._platforms[:450], e2._platforms[:450])

        # Full-width milestone floors at 0, 100, 200, 300, 400
        for f in (0, 100, 200, 300, 400):
            p = e1.get_platform(f)
            self.assertEqual((p.x0, p.x1), (0.0, SHAFT_W))

        # Average width narrows at higher floors
        w_low = sum(e1.get_platform(f).x1 - e1.get_platform(f).x0 for f in range(1, 99)) / 98.0
        w_hi = sum(e1.get_platform(f).x1 - e1.get_platform(f).x0 for f in range(301, 399)) / 98.0
        self.assertGreater(w_low, w_hi + 40.0)

    def test_momentum_super_jump_higher_than_standing_jump(self):
        # Standing jump: should clear 1 floor (80px) but NOT 2 floors (160px)
        e_stand = IcyTowerEnv(seed=1000)
        e_stand.step((0, 0, 1))
        peak_stand = e_stand.py
        for _ in range(30):
            e_stand.step((0, 0, 0))
            peak_stand = max(peak_stand, e_stand.py)
        self.assertGreater(peak_stand, 105.0)
        self.assertLess(peak_stand, 140.0)

        # Running jump: accelerate right on floor 0, then jump -> clears 3-4 floors!
        e_run = IcyTowerEnv(seed=1000)
        e_run.px = 40.0
        for _ in range(28):
            e_run.step((0, 1, 0))
        self.assertGreaterEqual(e_run.vx, 9.5)
        e_run.step((0, 1, 1))
        peak_run = e_run.py
        for _ in range(50):
            e_run.step((0, 0, 0))
            peak_run = max(peak_run, e_run.py)
        self.assertGreater(peak_run, 320.0)

    def test_wall_bounce_reverses_vx_and_kicks_higher(self):
        env = IcyTowerEnv(seed=1000)
        env.px = 340.0
        for _ in range(18):
            env.step((0, 1, 0))
        vx_before = env.vx
        self.assertGreater(vx_before, 5.0)
        # Jump toward right wall so we hit WALL_R while rising fast
        env.step((0, 1, 1))
        bounced = False
        for _ in range(25):
            prev_vx = env.vx
            prev_vy = env.vy
            env.step((0, 1, 0))
            if env.air_bounced and not bounced:
                bounced = True
                self.assertLess(env.vx, 0.0)          # reversed direction
                self.assertGreater(env.vy, prev_vy)   # vertical wall kick!
                self.assertEqual(env.wall_bounces, 1)
                break
        self.assertTrue(bounced)

    def test_obs_strictly_viewport_clipped_and_dyadic(self):
        env = IcyTowerEnv(seed=1002)
        snap = env.visible_snapshot()
        obs = extract(snap)
        self.assertEqual(len(obs), len(FEATURES))
        self.assertEqual(len(obs), 12 + 4 * N_PLATS)

        # Mutate offscreen future platform (floor 10, y=800 > cam_y+480) -> obs MUST NOT change!
        env._ensure_floor(15)
        env._platforms[10] = type(env._platforms[10])(10, 0.0, 80.0, 800.0)
        obs2 = extract(env.visible_snapshot())
        self.assertEqual(obs, obs2)

        # Every value stays on 1/32 dyadic grid during random play
        for t in range(300):
            act = (1 if (t // 20) % 2 == 0 else 0, 1 if (t // 20) % 2 == 1 else 0, 1 if t % 17 == 0 else 0)
            snap = env.step(act)
            v = extract(snap)
            for val in v:
                scaled = val * 32.0
                self.assertEqual(scaled, math.floor(scaled), f"Non-dyadic value {val} at tick {t}")

    def test_zero_action_never_climbs(self):
        env = IcyTowerEnv(seed=1000, max_ticks=600)
        while not env.done:
            env.step((0, 0, 0))
        self.assertEqual(env.max_floor, 0)
        self.assertEqual(env.score, 0)

    def test_clean_room_obs_and_policy_invariants(self):
        import ast
        from policy import BUTTONS, MEM_INIT, MEM_NAMES, step as policy_step

        def code_identifiers(path: Path) -> set[str]:
            tree = ast.parse(path.read_text())
            ids = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Name):
                    ids.add(node.id)
                elif isinstance(node, ast.Attribute):
                    ids.add(node.attr)
                elif isinstance(node, ast.ImportFrom):
                    for alias in node.names:
                        ids.add(alias.name)
            return ids

        obs_ids = code_identifiers(_EXP_DIR / "obs.py")
        for forbidden in ("_platforms", "max_floor", "cur_floor", "cam_y", "seed", "_rng", "IcyTowerEnv"):
            self.assertNotIn(forbidden, obs_ids, f"Forbidden env internal {forbidden!r} in obs.py")

        pol_ids = code_identifiers(_EXP_DIR / "policy.py")
        for forbidden in ("DEV_SEEDS", "TEST_SEEDS", "IcyTowerEnv", "random"):
            self.assertNotIn(forbidden, pol_ids, f"Forbidden reference {forbidden!r} in policy.py")

        self.assertEqual(len(MEM_INIT), len(MEM_NAMES))
        self.assertTrue(all(v == 0.0 for v in MEM_INIT))
        btns, nxt = policy_step((0.0,) * len(FEATURES), MEM_INIT)
        self.assertEqual(len(btns), len(BUTTONS))
        self.assertEqual(len(nxt), len(MEM_INIT))
        self.assertTrue(all(b in (0.0, 1.0) for b in btns))


class TestRealIcyTowerPackage(unittest.TestCase):
    def test_real_sim_physics_and_wall_bounce(self):
        from experiments.icy_tower.real.real_env_sim import (
            DEV_SEEDS as R_DEV,
            TEST_SEEDS as R_TEST,
            RealIcyTowerSim,
        )

        self.assertTrue(set(R_DEV).isdisjoint(set(R_TEST)))
        sim = RealIcyTowerSim(seed=2000)
        st = sim.reset(2000)
        self.assertEqual(st.px, 200.0)
        self.assertEqual(st.py, 431.0)
        self.assertTrue(st.grounded)

        # Accelerate right to right wall (555.0) and verify -0.9x wall bounce
        bounced = False
        for _ in range(80):
            st = sim.step(0, 1, 0)
            if st.bounce == -20:
                bounced = True
                self.assertAlmostEqual(st.px, 555.0, places=3)
                self.assertLess(st.vx, -10.0)
                break
        self.assertTrue(bounced)

        # Verify super-jump vy = -2 * |vx| on high-speed takeoff
        sim2 = RealIcyTowerSim(seed=2000)
        sim2.x = 120.0
        for _ in range(42):
            sim2.step(0, 1, 0)
        self.assertAlmostEqual(sim2.vx, 12.2, places=3)
        sim2.step(0, 1, 1)
        # Real _handle_player_input adds +0.3 before _jump_player clamps vx in _update_player:
        # vx_pre = 12.5 -> vy0 = -25.0 -> +0.8 gravity = -24.2, spinning (rotate == 1)
        self.assertAlmostEqual(sim2.vy, -24.2, places=3)
        self.assertEqual(sim2.rotate, 1)

    def test_real_obs_strict_viewport_clip_and_dyadic(self):
        from experiments.icy_tower.real.obs import (
            FEATURES as R_FEAT,
            OBS_DIM,
            ViewportState,
            VisiblePlatform,
            build_obs,
        )

        base_state = ViewportState(
            px=210.33,
            py=351.1,
            vx=5.12,
            vy=-11.77,
            grounded=False,
            can_jump=False,
            scroll_vy=1.0,
            combo_active=True,
            combo_timer=0.73,
            visible_platforms=(
                VisiblePlatform(254.0, 385.0, 352.0),
                VisiblePlatform(78.0, 225.0, 272.0),
            ),
        )
        # Adding offscreen platforms above y=0 or below y=480 MUST NOT change obs
        with_offscreen = ViewportState(
            px=base_state.px,
            py=base_state.py,
            vx=base_state.vx,
            vy=base_state.vy,
            grounded=base_state.grounded,
            can_jump=base_state.can_jump,
            scroll_vy=base_state.scroll_vy,
            combo_active=base_state.combo_active,
            combo_timer=base_state.combo_timer,
            visible_platforms=base_state.visible_platforms
            + (
                VisiblePlatform(100.0, 200.0, -16.0),
                VisiblePlatform(100.0, 200.0, 496.0),
            ),
            floor=999,
            score=123456,
        )
        o1 = build_obs(base_state)
        o2 = build_obs(with_offscreen)
        self.assertEqual(len(o1), OBS_DIM)
        self.assertEqual(len(R_FEAT), OBS_DIM)
        self.assertEqual(o1, o2)
        for v in o1[:-1]:
            self.assertEqual(v * 16.0, math.floor(v * 16.0), f"Non-1/16 dyadic value {v}")

    def test_real_clean_room_ast_invariants(self):
        import ast

        real_dir = _EXP_DIR / "real"

        def imported_modules(path: Path) -> set[str]:
            tree = ast.parse(path.read_text())
            mods = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for a in node.names:
                        mods.add(a.name)
                elif isinstance(node, ast.ImportFrom):
                    if node.module:
                        mods.add(node.module)
                    for a in node.names:
                        mods.add(a.name)
            return mods

        # driver.py MUST NOT import policy (100% CompiledNetwork inference!)
        drv_imports = imported_modules(real_dir / "driver.py")
        self.assertNotIn("policy", drv_imports)
        self.assertFalse(any(m.endswith(".policy") for m in drv_imports))

        # real/policy.py MUST NOT import simulator, seeds, or random
        pol_imports = imported_modules(real_dir / "policy.py")
        for forbidden in ("real_env_sim", "DEV_SEEDS", "TEST_SEEDS", "random"):
            self.assertNotIn(forbidden, pol_imports)

    def test_compiled_real_weights_match_and_zero_ablation(self):
        from nogd.circuit import CompiledNetwork
        from experiments.icy_tower.real.obs import build_obs
        from experiments.icy_tower.real.policy import MEM_INIT, step as r_step
        from experiments.icy_tower.real.real_env_sim import RealIcyTowerSim

        net_dir = _EXP_DIR / "local" / "nogd-icy-tower-real" / "net"
        zero_dir = _EXP_DIR / "local" / "nogd-icy-tower-real" / "zero"
        if not net_dir.exists():
            self.skipTest("Compiled real checkpoint not built")

        znet = CompiledNetwork(zero_dir)
        net = CompiledNetwork(net_dir)
        sim = RealIcyTowerSim(seed=2000)
        st = sim.reset(2000)
        mem = list(MEM_INIT)
        for _ in range(40):
            o = build_obs(st)
            self.assertEqual(tuple(znet.step(o)), (0.0, 0.0, 0.0))
            got = tuple(net.step(o))
            exp, mem = r_step(o, mem)
            self.assertEqual(got, tuple(exp))
            st = sim.step(int(got[0] > 0.5), int(got[1] > 0.5), int(got[2] > 0.5))


if __name__ == "__main__":
    unittest.main()
