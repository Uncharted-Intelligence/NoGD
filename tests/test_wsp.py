"""Comprehensive tests for Weight-Space Programming (WSP) harness upgrades:
- ReGLU (`G`), bilinear (`MUL`), 2D parabolic lookup (`add_lookup`)
- Liveness register compaction (`compact=True`) & efficiency accounting
- Looped fixed-point execution (`halt`, `run_until_halt`, `check_halting`, `looped_demo`)
- Structured matrix patch ops (`add_direction`, `subtract_direction`, `project_out`, `rank1_update`)
- AlphaEdit null-space projection (`nogd.nullspace`)
- Weight-only analysis (`nogd.analyze` & `nogd analyze ...`)
- Metered hash-chained evaluation budgets (`nogd.budget` & `nogd research budget ...`)
"""
import io
import json
import math
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
from contextlib import redirect_stderr, redirect_stdout

from nogd import analyze, budget, checkpoint, cli, es, nullspace, prune
from nogd.audit import (
    check_efficiency,
    check_halting,
    check_locality,
    check_lockstep,
    check_rollback,
    check_zero_ablation,
    looped_demo,
)
from nogd.circuit import (
    EPS,
    G,
    H,
    I,
    MUL,
    NOT,
    OR,
    R,
    CompiledNetwork,
    Graph,
    compile_checkpoint,
)


def _write_safetensors_model(root, tensors, *, vocab=None):
    """Helper to write a minimal F32 safetensors checkpoint for matrix/analysis tests."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    header = {}
    payload = bytearray()
    for name, (shape, flat) in tensors.items():
        data = struct.pack("<" + "f" * len(flat), *[float(x) for x in flat])
        start = len(payload)
        payload.extend(data)
        header[name] = {
            "dtype": "F32",
            "shape": list(shape),
            "data_offsets": [start, len(payload)],
        }
    raw_header = json.dumps(header, separators=(",", ":")).encode()
    raw_header += b" " * (-len(raw_header) % 8)
    (root / "model.safetensors").write_bytes(
        struct.pack("<Q", len(raw_header)) + raw_header + bytes(payload)
    )
    checkpoint.write_json(root / "config.json", {"model_type": "test_wsp"})
    if vocab is not None:
        checkpoint.write_json(root / "tokenizer.json", {"model": {"vocab": vocab}})
    return root


class TestCircuitWSPPrimitives(unittest.TestCase):
    def test_reglu_mul_and_compaction_equivalence(self):
        # Compute f(a, b, gate) = max(0, gate) * (a + 2b) + (a * b) across 4 layers
        # with intermediate temporaries so compaction reclaims dead slots.
        g = Graph(inputs=("a", "b", "gate"))
        g.add(t1=I(a=1.0, b=2.0), t2=I(gate=1.0))
        g.add(gated=G("t2", "t1"), prod=MUL("a", "b"))
        g.add(mid=I(gated=1.0, prod=1.0))
        g.add(out=I(mid=1.0))

        with TemporaryDirectory() as tmp:
            c_full = compile_checkpoint(g, outputs=("out",), dest=Path(tmp) / "full", compact=False)
            c_comp = compile_checkpoint(g, outputs=("out",), dest=Path(tmp) / "comp", compact=True)
            self.assertTrue(c_full["rollback_verified"])
            self.assertTrue(c_comp["rollback_verified"])
            self.assertTrue(check_zero_ablation(c_comp["zero"])["ok"])
            self.assertLess(c_comp["slot_count"], c_comp["uncompacted_width"])

            net_full = CompiledNetwork(c_full["net"])
            net_comp = CompiledNetwork(c_comp["net"])

            for obs in [(2.0, 3.0, 1.5), (2.0, 3.0, -4.0), (-1.0, 5.0, 0.5), (0.0, 0.0, 2.0)]:
                a, b, gt = obs
                expected = max(0.0, gt) * (a + 2.0 * b) + (a * b)
                out_f, _ = net_full.evaluate(obs)
                out_c, _ = net_comp.evaluate(obs)
                self.assertAlmostEqual(out_f[0], expected, places=5)
                self.assertAlmostEqual(out_c[0], expected, places=5)

    def test_parabolic_lookup_static_and_dynamic(self):
        table = [10.0, 20.0, 35.0, 70.0]
        g = Graph(inputs=("q", "x0", "x1", "x2"))
        g.add_lookup("static_val", query="q", table=table)
        g.add_lookup("dyn_val", query="q", table=["x0", "x1", "x2"])
        g.add(total=I(static_val=1.0, dyn_val=1.0))

        with TemporaryDirectory() as tmp:
            for compact in (False, True):
                dest = Path(tmp) / ("c_" + str(compact))
                comp = compile_checkpoint(g, outputs=("static_val", "dyn_val", "total"), dest=dest, compact=compact)
                self.assertTrue(comp["rollback_verified"])
                self.assertTrue(check_zero_ablation(comp["zero"])["ok"])
                net = CompiledNetwork(comp["net"])
                # q=0 -> (10, x0), q=1 -> (20, x1), q=2 -> (35, x2), q=3 -> (70, x2 clamped to last key)
                self.assertEqual(net.evaluate((0.0, 1.0, 2.0, 3.0))[0], (10.0, 1.0, 11.0))
                self.assertEqual(net.evaluate((1.0, 1.0, 2.0, 3.0))[0], (20.0, 2.0, 22.0))
                self.assertEqual(net.evaluate((2.0, 1.0, 2.0, 3.0))[0], (35.0, 3.0, 38.0))
                self.assertEqual(net.evaluate((3.0, 1.0, 2.0, 3.0))[0], (70.0, 3.0, 73.0))
                # Nearest integer query (1.2 -> index 1)
                self.assertEqual(net.evaluate((1.2, 1.0, 2.0, 3.0))[0], (20.0, 2.0, 22.0))

    def test_looped_demo_halting_and_cli(self):
        with TemporaryDirectory() as tmp:
            dest = Path(tmp) / "loop-cli"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main(["circuit-loop-demo", "--output", str(dest)])
            self.assertEqual(rc, 0)
            report = json.loads(buf.getvalue())
            self.assertTrue(report["ok"])
            self.assertTrue(report["compiled"]["compacted"])
            self.assertEqual(report["halting"]["converged"], 6)
            self.assertEqual(report["halting"]["unstable"], 0)

            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = cli.main([
                    "circuit-verify",
                    str(dest / "net"),
                    "--zero", str(dest / "zero"),
                    "--patch", str(dest / "patch"),
                ])
            self.assertEqual(rc2, 0)
            ver = json.loads(buf2.getvalue())
            self.assertTrue(ver["ok"])
            self.assertIn("efficiency", ver)
            self.assertEqual(ver["efficiency"]["nonzero_parameters"], report["compiled"]["nonzero_parameters"])

    def test_check_halting_catches_non_halting_and_unstable(self):
        # Unstable-after-halt: halts on tick 1 when counter >= 1, but keeps incrementing counter!
        g = Graph(inputs=("x",), memory=("c",))
        g.add(next_c=I(c=1.0, one=1.0), done=H(c=1.0, one=-0.5))
        with TemporaryDirectory() as tmp:
            comp = compile_checkpoint(
                g, outputs=("next_c",), dest=Path(tmp) / "unstable",
                feedback=(["next_c"],), halt="done",
            )
            net = CompiledNetwork(comp["net"])
            res = check_halting(net, [(0.0,)], max_steps=10, check_stability=True)
            self.assertFalse(res["ok"])
            self.assertEqual(res["unstable"], 1)

        # Implicit fixed-point halting (no halt unit): saturating counter reaches 3 and stops.
        g2 = Graph(inputs=("x",), memory=("c",))
        g2.add(below=H(c=-1.0, one=2.5))
        g2.add(next_c=I(c=1.0, below=1.0))
        with TemporaryDirectory() as tmp:
            comp2 = compile_checkpoint(
                g2, outputs=("next_c",), dest=Path(tmp) / "fp",
                feedback=(["next_c"],),
            )
            net2 = CompiledNetwork(comp2["net"])
            res2 = check_halting(net2, [(0.0,)], reference_fn=lambda obs: (3.0,), max_steps=10)
            self.assertTrue(res2["ok"], res2)
            self.assertEqual(res2["max_steps_used"], 4)


class TestDirectionalPatchesAndNullSpace(unittest.TestCase):
    def test_structured_matrix_patch_ops_and_rollback(self):
        # 3x4 matrix W
        w = [
            1.0, 2.0, 3.0, 4.0,
            2.0, 0.0, 1.0, -1.0,
            -1.0, 1.0, 2.0, 3.0,
        ]
        with TemporaryDirectory() as tmp:
            base = _write_safetensors_model(Path(tmp) / "base", {"mlp.down_proj": ([3, 4], w)})
            fp = checkpoint.fingerprint(base)["sha256"]

            # 1. subtract_direction on columns [1, 3]
            patch1 = Path(tmp) / "p1"
            checkpoint.build_patch(base, patch1, {
                "source_sha256": fp,
                "hypothesis": "Subtract direction [1, 0, -1] from columns 1 and 3.",
                "operations": [{
                    "tensor": "mlp.down_proj",
                    "kind": "subtract_direction",
                    "columns": [1, 3],
                    "vector": [1.0, 0.0, -1.0],
                    "alpha": 0.5,
                }],
            })
            edited1 = Path(tmp) / "e1"
            checkpoint.export_patch(base, patch1, edited1)
            vals1 = checkpoint.unpack(checkpoint.tensor_bytes(edited1, "mlp.down_proj"), "F32")
            # Column 0 untouched, Column 1 row 0: 2.0 - 0.5 = 1.5, row 2: 1.0 - (-0.5) = 1.5
            self.assertAlmostEqual(vals1[0], 1.0)
            self.assertAlmostEqual(vals1[1], 1.5)
            self.assertAlmostEqual(vals1[2 * 4 + 1], 1.5)
            self.assertAlmostEqual(vals1[3], 3.5)
            # Exact rollback
            restored1 = Path(tmp) / "r1"
            checkpoint.export_patch(edited1, patch1, restored1, reverse=True)
            self.assertEqual(checkpoint.fingerprint(restored1)["sha256"], fp)

            # 2. project_out direction [1, 1, 0] from all columns
            patch2 = Path(tmp) / "p2"
            checkpoint.build_patch(base, patch2, {
                "source_sha256": fp,
                "hypothesis": "Orthogonalize all columns against [1, 1, 0].",
                "operations": [{
                    "tensor": "mlp.down_proj",
                    "kind": "project_out",
                    "vector": [1.0, 1.0, 0.0],
                }],
            })
            edited2 = Path(tmp) / "e2"
            checkpoint.export_patch(base, patch2, edited2)
            vals2 = checkpoint.unpack(checkpoint.tensor_bytes(edited2, "mlp.down_proj"), "F32")
            for c in range(4):
                dot = vals2[0 * 4 + c] * 1.0 + vals2[1 * 4 + c] * 1.0
                self.assertAlmostEqual(dot, 0.0, places=5)

            # 3. rank1_update
            patch3 = Path(tmp) / "p3"
            checkpoint.build_patch(base, patch3, {
                "source_sha256": fp,
                "hypothesis": "Rank-1 outer product update.",
                "operations": [{
                    "tensor": "mlp.down_proj",
                    "kind": "rank1_update",
                    "u": [1.0, 0.0, 2.0],
                    "v": [0.0, 1.0, 0.0, -1.0],
                    "alpha": 3.0,
                }],
            })
            edited3 = Path(tmp) / "e3"
            checkpoint.export_patch(base, patch3, edited3)
            vals3 = checkpoint.unpack(checkpoint.tensor_bytes(edited3, "mlp.down_proj"), "F32")
            # (r=0, c=1): 2.0 + 3*1*1 = 5.0; (r=2, c=3): 3.0 + 3*2*(-1) = -3.0
            self.assertAlmostEqual(vals3[0 * 4 + 1], 5.0)
            self.assertAlmostEqual(vals3[2 * 4 + 3], -3.0)

    def test_alphaedit_nullspace_projection_zero_preservation_drift(self):
        # Preserved activations span e_0 and e_1 in R^4; null space is span{e_2, e_3}.
        activations = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 2.0, 0.0, 0.0],
            [1.5, -1.0, 0.0, 0.0],
        ]
        w = [0.0] * 12  # 3x4
        delta_w = [
            [2.0, 3.0, 4.0, 5.0],
            [-1.0, 1.0, 2.0, -2.0],
            [0.5, -0.5, 1.0, 1.0],
        ]
        with TemporaryDirectory() as tmp:
            base = _write_safetensors_model(Path(tmp) / "base", {"proj.weight": ([3, 4], w)})
            res = nullspace.build_nullspace_patch(
                base,
                Path(tmp) / "ns_patch",
                "proj.weight",
                delta_w,
                activations,
                hypothesis="AlphaEdit null-space update preserving span{e0, e1}.",
            )
            self.assertEqual(res["projection"]["preserved_rank"], 2)
            self.assertEqual(res["projection"]["null_rank"], 2)
            self.assertGreater(res["drift_before"]["frobenius"], 1.0)
            self.assertLess(res["drift_after"]["frobenius"], 1e-6)

            edited = Path(tmp) / "edited"
            checkpoint.export_patch(base, Path(tmp) / "ns_patch", edited)
            vals = checkpoint.unpack(checkpoint.tensor_bytes(edited, "proj.weight"), "F32")
            # Columns 0 and 1 must stay ~0 (preserved subspace); columns 2 and 3 carry the edit!
            for r in range(3):
                self.assertAlmostEqual(vals[r * 4 + 0], 0.0, places=5)
                self.assertAlmostEqual(vals[r * 4 + 1], 0.0, places=5)
                self.assertAlmostEqual(vals[r * 4 + 2], delta_w[r][2], places=5)
                self.assertAlmostEqual(vals[r * 4 + 3], delta_w[r][3], places=5)

            # Verify rollback
            restored = Path(tmp) / "restored"
            checkpoint.export_patch(edited, Path(tmp) / "ns_patch", restored, reverse=True)
            self.assertEqual(checkpoint.fingerprint(restored), checkpoint.fingerprint(base))


class TestWeightAnalysisAndBudget(unittest.TestCase):
    def test_analyze_cli_norms_svd_unembed_diff(self):
        # 3x3 weight with known rank-2 structure + 1 dead column (col 2 = 0)
        w_base = [
            3.0, 0.0, 0.0,
            0.0, 2.0, 0.0,
            0.0, 0.0, 0.0,
        ]
        # 4x3 lm_head for 4-token vocabulary
        lm_head = [
            1.0, 0.0, 0.0,   # token 0: "alpha"
            -1.0, 0.0, 0.0,  # token 1: "beta"
            0.0, 1.0, 0.0,   # token 2: "gamma"
            0.0, 0.0, 1.0,   # token 3: "delta"
        ]
        vocab = {"alpha": 0, "beta": 1, "gamma": 2, "delta": 3}
        with TemporaryDirectory() as tmp:
            base = _write_safetensors_model(
                Path(tmp) / "base",
                {"w": ([3, 3], w_base), "lm_head.weight": ([4, 3], lm_head)},
                vocab=vocab,
            )

            # norms
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main(["analyze", "norms", str(base), "w", "--axis", "cols", "--top-k", "2"])
            self.assertEqual(rc, 0)
            n_res = json.loads(buf.getvalue())
            self.assertEqual(n_res["dead_count"], 1)
            self.assertEqual(n_res["top_k"][0]["index"], 0)
            self.assertAlmostEqual(n_res["top_k"][0]["l2_norm"], 3.0, places=5)

            # svd
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main(["analyze", "svd", str(base), "w", "--top-k", "3"])
            self.assertEqual(rc, 0)
            s_res = json.loads(buf.getvalue())
            self.assertAlmostEqual(s_res["top_k"][0]["value"], 3.0, places=5)
            self.assertAlmostEqual(s_res["top_k"][1]["value"], 2.0, places=5)
            self.assertAlmostEqual(s_res["top_k"][2]["value"], 0.0, places=5)

            # unembed column 0 ([3, 0, 0]) -> promotes "alpha" (+3), suppresses "beta" (-3)
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main(["analyze", "unembed", str(base), "w", "--index", "0", "--top-k", "2"])
            self.assertEqual(rc, 0)
            u_res = json.loads(buf.getvalue())
            self.assertEqual(u_res["top_promoted"][0]["token"], "alpha")
            self.assertEqual(u_res["top_suppressed"][0]["token"], "beta")

            # diff against edited checkpoint
            w_cand = list(w_base)
            w_cand[0 * 3 + 1] = 1.5
            cand = _write_safetensors_model(
                Path(tmp) / "cand",
                {"w": ([3, 3], w_cand), "lm_head.weight": ([4, 3], lm_head)},
                vocab=vocab,
            )
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main(["analyze", "diff", str(base), str(cand)])
            self.assertEqual(rc, 0)
            d_res = json.loads(buf.getvalue())
            self.assertFalse(d_res["identical"])
            self.assertEqual(d_res["changed_tensors"], 1)
            self.assertEqual(d_res["tensors"][0]["top_changed_columns"][0]["column"], 1)

    def test_metered_budget_cli_enforcement_and_tamper_detection(self):
        with TemporaryDirectory() as tmp:
            model = _write_safetensors_model(
                Path(tmp) / "model",
                {"w": ([2, 2], [1.0, 0.0, 0.0, 1.0])},
            )
            ws = Path(tmp) / "ws"
            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(cli.main(["inspect", str(model), "--workspace", str(ws)]), 0)

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main(["research", "budget", "init", str(ws), "--max-evals", "3", "--max-sealed-evals", "1"])
            self.assertEqual(rc, 0)
            st = json.loads(buf.getvalue())
            self.assertEqual(st["dev_remaining"], 3)
            self.assertEqual(st["sealed_remaining"], 1)
            self.assertEqual(st["model_sha256"], checkpoint.fingerprint(model)["sha256"])

            # Consume 2 dev evals + 1 sealed eval -> OK
            for args in [
                ["research", "budget", "consume", str(ws), "--split", "dev", "--count", "2", "--label", "iter1"],
                ["research", "budget", "consume", str(ws), "--split", "sealed", "--count", "1", "--label", "final"],
            ]:
                buf = io.StringIO()
                with redirect_stdout(buf):
                    self.assertEqual(cli.main(args), 0)

            # Exceeding sealed budget -> exit code 1 (EXIT_CHECK_FAILED)
            err = io.StringIO()
            with redirect_stderr(err):
                rc_sealed = cli.main(["research", "budget", "consume", str(ws), "--split", "sealed", "--count", "1"])
            self.assertEqual(rc_sealed, 1)

            # Exceeding dev budget (2 + 2 > 3) -> exit code 1
            err = io.StringIO()
            with redirect_stderr(err):
                rc_dev = cli.main(["research", "budget", "consume", str(ws), "--split", "dev", "--count", "2"])
            self.assertEqual(rc_dev, 1)

            # Verify clean chain -> exit code 0
            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(cli.main(["research", "budget", "verify", str(ws)]), 0)
            self.assertTrue(json.loads(buf.getvalue())["ok"])

            # Tamper with dev_used -> verify catches it with exit code 2
            ledger_path = ws / "budget.json"
            data = json.loads(ledger_path.read_text())
            data["dev_used"] = 0
            ledger_path.write_text(json.dumps(data))
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc_tamper = cli.main(["research", "budget", "verify", str(ws)])
            self.assertEqual(rc_tamper, 2)
            self.assertFalse(json.loads(buf.getvalue())["ok"])


class TestPruneAndSubspaceES(unittest.TestCase):
    def test_prune_channels_atlas_and_compact_cli(self):
        # 2x4 matrix where cols 0 and 2 have high norm, cols 1 and 3 are tiny
        w = [
            5.0, 0.01, 4.0, 0.02,
            0.0, 0.01, 3.0, 0.01,
        ]
        # Second tensor for atlas pruning
        w_red = [1.0, 2.0, 3.0, 4.0]
        with TemporaryDirectory() as tmp:
            base = _write_safetensors_model(
                Path(tmp) / "base",
                {"layer0.mlp.down_proj": ([2, 4], w), "layer1.mlp.down_proj": ([2, 2], w_red)},
            )

            # 1. CLI prune channels (keep 50% -> cols 0 and 2 kept, cols 1 and 3 zeroed)
            p_dir = Path(tmp) / "prune_patch"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main([
                    "prune", "channels", str(base), "layer0.mlp.down_proj",
                    "--keep-fraction", "0.5", "--output", str(p_dir),
                ])
            self.assertEqual(rc, 0)
            res = json.loads(buf.getvalue())
            self.assertEqual(res["mask"]["kept_indices"], [0, 2])
            self.assertEqual(res["mask"]["pruned_indices"], [1, 3])
            self.assertGreater(res["mask"]["retained_energy_fraction"], 0.999)

            edited = Path(tmp) / "edited"
            checkpoint.export_patch(base, p_dir, edited)
            vals = checkpoint.unpack(checkpoint.tensor_bytes(edited, "layer0.mlp.down_proj"), "F32")
            self.assertAlmostEqual(vals[0], 5.0)
            self.assertAlmostEqual(vals[1], 0.0)
            self.assertAlmostEqual(vals[2], 4.0)
            self.assertAlmostEqual(vals[3], 0.0)
            # Exact rollback
            restored = Path(tmp) / "restored"
            checkpoint.export_patch(edited, p_dir, restored, reverse=True)
            self.assertEqual(checkpoint.fingerprint(restored), checkpoint.fingerprint(base))

            # 2. CLI prune atlas
            atlas_path = Path(tmp) / "atlas.json"
            checkpoint.write_json(atlas_path, {
                "components": [
                    {"name": "layer0.mlp", "zero": 0.45, "mean": 0.40},
                    {"name": "layer1.mlp", "zero": 0.002, "mean": 0.001},
                ]
            })
            ap_dir = Path(tmp) / "atlas_patch"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main([
                    "prune", "atlas", str(base),
                    "--atlas", str(atlas_path),
                    "--max-loss-rise", "0.01",
                    "--output", str(ap_dir),
                ])
            self.assertEqual(rc, 0)
            ares = json.loads(buf.getvalue())
            self.assertEqual(len(ares["summary"]["zeroed_tensors"]), 1)
            self.assertEqual(ares["summary"]["zeroed_tensors"][0]["tensor"], "layer1.mlp.down_proj")

            # 3. CLI prune compact (physical structural slicing -> smaller checkpoint)
            spec_path = Path(tmp) / "compact_spec.json"
            checkpoint.write_json(spec_path, {
                "layer0.mlp.down_proj": {"axis": "cols", "keep_indices": [0, 2]},
            })
            comp_dir = Path(tmp) / "compacted"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main(["prune", "compact", str(base), "--spec", str(spec_path), "--output", str(comp_dir)])
            self.assertEqual(rc, 0)
            cres = json.loads(buf.getvalue())
            self.assertLess(cres["size_ratio"], 0.7)
            self.assertEqual(checkpoint.inventory(comp_dir)["layer0.mlp.down_proj"]["shape"], [2, 2])

    def test_es_demo_cli_and_circuit_es_with_budget(self):
        with TemporaryDirectory() as tmp:
            # 1. CLI es-demo (Null-Space Subspace ES with zero preservation drift + rollback)
            demo_dir = Path(tmp) / "es-demo"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main(["es-demo", "--output", str(demo_dir)])
            self.assertEqual(rc, 0)
            dres = json.loads(buf.getvalue())
            self.assertTrue(dres["ok"], dres)
            self.assertTrue(dres["rollback_verified"])
            self.assertLess(dres["preservation_drift"]["frobenius"], 1e-5)
            self.assertGreater(dres["reward_gain"], 5.0)

            # 2. Circuit ES (nonzero_only=True preserves sparsity + metered budget)
            g = Graph(inputs=("x", "unused"))
            g.add(y=I(x=0.5, one=-0.5))  # target is y = 2.0 * x + 1.0
            comp = compile_checkpoint(g, outputs=("y",), dest=Path(tmp) / "circ")
            ws = Path(tmp) / "ws"
            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(cli.main(["inspect", comp["net"], "--workspace", str(ws)]), 0)
            budget.init_budget(ws, max_evals=200, max_sealed_evals=1)

            def circ_reward(net):
                err = 0.0
                for x in (-2.0, 0.0, 1.0, 3.0):
                    y = net.evaluate((x, 99.0))[0][0]
                    err += (y - (2.0 * x + 1.0)) ** 2
                return -err

            eres = es.evolve_circuit(
                comp["net"],
                Path(tmp) / "circ_es_patch",
                circ_reward,
                generations=20,
                population=10,
                sigma=0.2,
                lr=0.3,
                seed=7,
                nonzero_only=True,
                workspace=ws,
            )
            self.assertEqual(eres["report"]["active_parameters"], 2)  # only x and one (unused stays 0!)
            self.assertGreater(eres["report"]["final_reward"], eres["report"]["initial_reward"] + 10.0)
            self.assertEqual(budget.status(ws)["dev_used"], 200)
            self.assertTrue(budget.verify_budget(ws)["ok"])

            # Apply ES patch and verify locality on `unused` is STILL 0 violations!
            edited_circ = Path(tmp) / "circ_edited"
            checkpoint.export_patch(comp["net"], Path(tmp) / "circ_es_patch", edited_circ)
            net_ed = CompiledNetwork(edited_circ)
            loc = check_locality(net_ed, observations=[(1.0, 0.0), (-2.0, 0.0)], perturb_indices=[1])
            self.assertTrue(loc["ok"])
            # Exact rollback
            restored_circ = Path(tmp) / "circ_restored"
            checkpoint.export_patch(edited_circ, Path(tmp) / "circ_es_patch", restored_circ, reverse=True)
            self.assertEqual(checkpoint.fingerprint(restored_circ), checkpoint.fingerprint(comp["net"]))


if __name__ == "__main__":
    unittest.main()
