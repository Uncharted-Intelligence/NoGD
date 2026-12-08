"""Unit tests for nogd.circuit, nogd.audit, CLI circuit commands, and skill files."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from nogd import checkpoint, circuit_viz, cli, es
from nogd.audit import (
    check_boundaries,
    check_efficiency,
    check_locality,
    check_lockstep,
    check_rollback,
    check_zero_ablation,
    circuit_demo,
)
from nogd.circuit import (
    AND,
    EPS,
    G,
    NOT,
    OR,
    CompiledNetwork,
    Graph,
    H,
    I,
    R,
    _parabolic_index,
    _parabolic_index_slow,
    compile_checkpoint,
)
from nogd.skill import check_files, install


class TestCircuitAndAudit(unittest.TestCase):
    def test_graph_validation(self):
        with self.assertRaises(ValueError):
            Graph(inputs=("x", "x"))
        with self.assertRaises(ValueError):
            Graph(inputs=("one",))
        g = Graph(inputs=("x",))
        with self.assertRaises(ValueError):
            g.add(a=H(missing=1.0))
        g.add(a=H(x=1.0))
        with self.assertRaises(ValueError):
            g.add(a=H(x=-1.0))

    def test_compile_recurrent_mux_and_audits(self):
        # Latch a value when `load > 0.5`, otherwise decrement by 1 (clamped at 0).
        g = Graph(inputs=("load", "val", "unused"), memory=("stored",))
        g.add(
            do_load=H(load=1.0, one=-0.5),
            keep=H(load=-1.0, one=0.5),
            dec=R(stored=1.0, one=-1.0),
            pass_val=I(val=1.0),
        )
        g.add(positive=H(stored=1.0))
        with TemporaryDirectory() as tmp:
            dest = Path(tmp) / "latch"
            compiled = compile_checkpoint(
                g,
                outputs=("positive",),
                dest=dest,
                feedback=([["do_load", "pass_val"], ["keep", "dec"]],),
                hypothesis="Latch val on load, else decrement clamped at zero.",
            )
            self.assertTrue(compiled["rollback_verified"])
            self.assertTrue(check_zero_ablation(compiled["zero"])["ok"])
            self.assertTrue(
                check_rollback(compiled["zero"], compiled["net"], compiled["patch"])["ok"]
            )

            net = CompiledNetwork(compiled["net"])

            def ref(obs, state):
                load, val, _ = obs
                stored = state[0]
                out = (1.0 if stored > 0.0 else 0.0,)
                nxt = (float(val) if load > 0.5 else max(0.0, stored - 1.0),)
                return out, nxt

            trajs = [
                [(0.0, 0.0, 0.0), (1.0, 3.0, 9.0), (0.0, 0.0, -5.0), (0.0, 0.0, 4.0), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)],
            ]
            lock = check_lockstep(net, ref, trajs)
            self.assertTrue(lock["ok"], lock)
            self.assertEqual(lock["ticks"], 6)

            bounds = check_boundaries(
                net,
                ref,
                [((0.4, 5.0, 0.0), (1.0,)), ((0.6, 5.0, 0.0), (0.0,))],
            )
            self.assertTrue(bounds["ok"], bounds)

            loc = check_locality(
                net,
                observations=[(0.0, 2.0, 0.0), (1.0, 4.0, 0.0)],
                perturb_indices=[2],
                state=(2.0,),
            )
            self.assertTrue(loc["ok"], loc)

            # Negative check: perturbing a *used* input must report a violation.
            bad_loc = check_locality(
                net,
                observations=[(1.0, 4.0, 0.0)],
                perturb_indices=[1],
                values=(99.0,),
                state=(0.0,),
            )
            self.assertFalse(bad_loc["ok"])
            self.assertGreater(bad_loc["violations"], 0)

    def test_circuit_demo_and_cli(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "demo"
            report = circuit_demo(out)
            self.assertTrue(report["ok"], report)
            self.assertTrue((out / "audit-report.json").is_file())

            cli_out = Path(tmp) / "cli-demo"
            code = cli.main(["circuit-demo", "--output", str(cli_out)])
            self.assertEqual(code, 0)
            verify_code = cli.main(
                [
                    "circuit-verify",
                    str(cli_out / "net"),
                    "--zero",
                    str(cli_out / "zero"),
                    "--patch",
                    str(cli_out / "patch"),
                ]
            )
            self.assertEqual(verify_code, 0)

    def test_sparse_csr_and_lookup_equivalence(self):
        # Verify CSR sparse compilation (`sparse=True`) + compaction + static/dynamic
        # parabolic lookup + gated ReGLU match dense compilation bit-for-bit.
        g = Graph(inputs=("q", "a", "b", "c", "gate"), memory=("acc",))
        g.add_lookup("static_tbl", "q", (10.0, 20.0, 30.0, 40.0))
        g.add_lookup("dyn_tbl", "q", ("a", "b", "c"))
        g.add(
            gated=G({"gate": 1.0, "one": -0.5}, {"static_tbl": 1.0, "dyn_tbl": 1.0}),
            next_acc=R(acc=1.0, dyn_tbl=0.5),
            keep=H(one=1.0),
        )
        g.add(out=I(gated=1.0, acc=1.0))

        with TemporaryDirectory() as tmp:
            dense_info = compile_checkpoint(
                g,
                outputs=("out",),
                dest=Path(tmp) / "dense",
                feedback=([["keep", "next_acc"]],),
                compact=True,
                sparse=False,
            )
            sparse_info = compile_checkpoint(
                g,
                outputs=("out",),
                dest=Path(tmp) / "sparse",
                feedback=([["keep", "next_acc"]],),
                compact=True,
                sparse=True,
            )
            self.assertTrue(sparse_info["sparse"])
            self.assertTrue(sparse_info["compacted"])
            self.assertTrue(sparse_info["rollback_verified"])
            self.assertTrue(check_zero_ablation(sparse_info["zero"])["ok"])
            self.assertTrue(
                check_rollback(
                    sparse_info["zero"], sparse_info["net"], sparse_info["patch"]
                )["ok"]
            )

            net_dense = CompiledNetwork(dense_info["net"])
            net_sparse = CompiledNetwork(sparse_info["net"])
            seq = [
                (0.0, 1.0, 2.0, 3.0, 1.0),
                (1.0, 4.0, 5.0, 6.0, 0.0),
                (2.0, -1.0, 2.5, 7.0, 1.0),
                (3.0, 0.5, 1.5, 2.5, 1.0),
                (0.5, 9.0, 8.0, 7.0, 1.0),   # exact tie -> smaller index wins
                (-2.0, 3.0, 2.0, 1.0, 1.0),  # clamped below 0
                (99.0, 3.0, 2.0, 1.0, 1.0),  # clamped above n-1
            ]
            for obs in seq:
                self.assertEqual(net_sparse.step(obs), net_dense.step(obs))

            # check_efficiency must exclude CSR index tensors from nonzero/unique weight counts.
            eff = check_efficiency(sparse_info["net"])
            self.assertTrue(eff["sparse"])
            self.assertEqual(eff["nonzero_parameters"], sparse_info["nonzero_parameters"])
            self.assertEqual(eff["unique_nonzero_weights"], sparse_info["unique_nonzero_weights"])
            self.assertEqual(eff["index_parameters"], sparse_info["index_parameters"])

            # circuit_viz and es.evolve_circuit must work cleanly on CSR sparse checkpoints.
            viz = circuit_viz.render_html(sparse_info["net"], Path(tmp) / "sparse_viz.html")
            self.assertEqual(viz["schema"], "nogd.circuit.v1")
            self.assertIn("sparse CSR", (Path(tmp) / "sparse_viz.html").read_text())

            def reward_fn(net):
                net.reset()
                return -abs(net.step((1.0, 4.0, 5.0, 6.0, 1.0))[0] - 25.0)

            es_patch = Path(tmp) / "sparse_es_patch"
            es_res = es.evolve_circuit(
                sparse_info["net"], es_patch, reward_fn, generations=2, population=2, seed=0
            )
            self.assertEqual(es_res["report"]["active_parameters"], sparse_info["nonzero_parameters"])
            es_edited = Path(tmp) / "sparse_es_edited"
            checkpoint.export_patch(sparse_info["net"], es_patch, es_edited)
            self.assertTrue(check_rollback(sparse_info["net"], es_edited, es_patch)["ok"])
            CompiledNetwork(es_edited).step((1.0, 4.0, 5.0, 6.0, 1.0))

    def test_parabolic_index_fast_matches_slow(self):
        queries = [
            -10.0, -0.5, -0.25, 0.0, 0.25, 0.5, 0.5009765625,
            1.0, 1.5, 2.499, 2.5, 2.501, 15.5, 100.0, 1e9, -1e9,
            float("inf"), float("-inf"), float("nan"),
        ]
        for n in (1, 2, 5, 16, 156):
            for q in queries:
                self.assertEqual(
                    _parabolic_index(q, n),
                    _parabolic_index_slow(q, n),
                    f"mismatch at q={q!r}, n={n}",
                )

    def test_skill_files_and_install(self):
        root = Path(__file__).resolve().parent.parent
        self.assertEqual(check_files(root / "skill"), [])
        with TemporaryDirectory() as tmp:
            dest = Path(tmp) / "installed-skill"
            checkout_arg = root if (root / "nogd_cli.py").is_file() else None
            result = install(dest, checkout=checkout_arg)
            self.assertTrue(result["check"]["ok"], result)
            for ref in ("plan-design.md", "lowering.md", "hybrid-perceptrons.md", "debugging.md", "wsp-tracks.md"):
                self.assertTrue((dest / "references" / ref).is_file())


if __name__ == "__main__":
    unittest.main()
