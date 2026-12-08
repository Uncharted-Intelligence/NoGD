"""Unit tests for nogd.solve: Hybrid Python + Inline Solved Perceptrons -> nogd.circuit.v1."""
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest

from nogd.assoc import CompiledAssociativeMemory
from nogd.audit import check_rollback, check_zero_ablation
from nogd.circuit import CompiledNetwork
from nogd.solve import (
    ABS,
    AND,
    ARGMAX,
    BRANCH,
    CLAMP,
    HAS_NUMPY,
    LOOKUP,
    MAX,
    MIN,
    MUL,
    MUX,
    NOT,
    OR,
    G,
    H,
    I,
    PurityError,
    R,
    SolverBank,
    audit_hybrid,
    compile_hybrid,
    dyadic_quantize,
    f32_exact,
    fit_hybrid,
    make_reference_fn,
    prototype_head,
    solve_l2_svm_perceptron,
    solve_perceptron,
    solve_prototypes,
    solve_ridge_weights,
    solved_perceptron,
    solver_context,
)


class TestSolvePrimitives(unittest.TestCase):
    def test_ridge_exact_recovery_and_quantization(self):
        rng = random.Random(42)
        X = []
        Y = []
        for _ in range(80):
            x0 = rng.randint(-8, 8) / 4.0
            x1 = rng.randint(-8, 8) / 4.0
            x2 = rng.randint(-8, 8) / 4.0
            X.append([x0, x1, x2])
            Y.append([2.0 * x0 - 1.5 * x1 + 0.25 * x2 + 0.75, -0.5 * x0 + 3.0 * x2 - 1.0])

        w_std, b_std, was_1d = solve_ridge_weights(
            X, Y, ridge=1e-8, quantize_bits=12, use_numpy=False
        )
        self.assertFalse(was_1d)
        self.assertAlmostEqual(w_std[0][0], 2.0, places=3)
        self.assertAlmostEqual(w_std[0][1], -1.5, places=3)
        self.assertAlmostEqual(w_std[0][2], 0.25, places=3)
        self.assertAlmostEqual(b_std[0], 0.75, places=3)
        self.assertAlmostEqual(w_std[1][0], -0.5, places=3)
        self.assertAlmostEqual(w_std[1][1], 0.0, places=3)
        self.assertAlmostEqual(w_std[1][2], 3.0, places=3)
        self.assertAlmostEqual(b_std[1], -1.0, places=3)

        # Every dyadic quantized weight must be losslessly F32-exact
        for row in w_std:
            for val in row:
                self.assertTrue(f32_exact(val))
        for val in b_std:
            self.assertTrue(f32_exact(val))

        if HAS_NUMPY:
            w_np, b_np, was_1d_np = solve_ridge_weights(
                X, Y, ridge=1e-8, quantize_bits=12, use_numpy=True
            )
            self.assertEqual(was_1d_np, was_1d)
            self.assertEqual(w_np, w_std)
            self.assertEqual(b_np, b_std)

    def test_l2_svm_active_set_stdlib_and_numpy_parity(self):
        # Dataset with far easy positive cluster (x=+20) that distorts plain MSE Ridge
        # around the true boundary x=0, while active-set L2-SVM locks onto support vectors.
        X = [[-2.0], [-1.0], [-0.5], [-0.25], [0.25], [0.5], [1.0], [2.0]] + [[20.0]] * 30
        Y = [-1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0] + [1.0] * 30
        svm_std = solve_l2_svm_perceptron(
            "margin_sep", X, Y, feature_names=("x",), ridge=0.1, max_iters=6, min_support=2,
            quantize_bits=10, use_numpy=False,
        )
        ev = svm_std.evaluate(X, Y, task="binary", use_numpy=False)
        self.assertEqual(ev["accuracy"], 1.0)
        self.assertEqual(svm_std.diagnostics["solver"], "l2_svm_active_set")
        if HAS_NUMPY:
            svm_np = solve_l2_svm_perceptron(
                "margin_sep", X, Y, feature_names=("x",), ridge=0.1, max_iters=6, min_support=2,
                quantize_bits=10, use_numpy=True,
            )
            self.assertEqual(svm_np.weights, svm_std.weights)
            self.assertEqual(svm_np.bias, svm_std.bias)

    def test_perceptron_diagnostics_and_feature_attribution(self):
        # 3-class synthetic geometric task with named features, plus one decoy noisy feature
        rng = random.Random(7)
        feat_names = ("top_loop", "bot_loop", "horiz_bar", "decoy_noise")
        X, Y_oh, labels = [], [], []
        for _ in range(90):
            cls = rng.randrange(3)
            tl = 1.0 if cls == 0 else 0.0
            bl = 1.0 if cls == 1 else 0.0
            hb = 1.0 if cls == 2 else 0.0
            noise = rng.uniform(-0.15, 0.15)
            X.append([tl + rng.uniform(-0.1, 0.1), bl + rng.uniform(-0.1, 0.1), hb + rng.uniform(-0.1, 0.1), noise])
            Y_oh.append([1.0 if c == cls else -1.0 for c in range(3)])
            labels.append(cls)

        perc = solve_perceptron(
            "digit_head",
            X,
            Y_oh,
            feature_names=feat_names,
            output_names=("cls0", "cls1", "cls2"),
            ridge=1e-2,
            quantize_bits=12,
            use_numpy=False,
        )
        ev = perc.evaluate(X, labels, task="multiclass", use_numpy=False)
        self.assertEqual(ev["accuracy"], 1.0)
        self.assertEqual(ev["errors"], 0)

        # Attribution contributions must sum exactly to pre_activation - bias
        sample = [1.0, 0.0, 0.0, 0.1]
        attr = perc.attribute(sample, output_index=0, top_k=4)
        self.assertEqual(attr["top_positive"][0]["feature"], "top_loop")
        total_contrib = sum(it["contribution"] for it in attr["top_abs"])
        self.assertAlmostEqual(attr["bias"] + total_contrib, attr["pre_activation"], places=10)

        # Construct an adversarial misclassified sample (true class 0, but bot_loop spiked to 2.0)
        bad_sample = [0.2, 2.0, 0.0, 0.0]
        exp = perc.explain_misclassification(bad_sample, true_class=0)
        self.assertEqual(exp["pred_class"], 1)
        self.assertEqual(exp["pushed_wrong"][0]["feature"], "bot_loop")

        diag = perc.diagnose_errors([sample, bad_sample], [0, 0], use_numpy=False)
        self.assertEqual(diag["errors"], 1)
        self.assertEqual(diag["top_confusions"][0]["true"], 0)
        self.assertEqual(diag["top_confusions"][0]["pred"], 1)
        self.assertEqual(diag["top_misleading_features"][0]["feature"], "bot_loop")

        # Serialization round-trip
        restored = perc.from_dict(perc.to_dict())
        self.assertEqual(restored(sample), perc(sample))

    def test_prototype_head_and_assoc_export(self):
        rng = random.Random(11)
        X, labels = [], []
        centers_true = [(-4.0, -4.0), (-4.0, 4.0), (4.0, -4.0), (4.0, 4.0)]
        for idx, (cx, cy) in enumerate(centers_true):
            cid = idx // 2  # 2 sub-styles per class (class 0 on left, class 1 on right)
            for _ in range(20):
                X.append([cx + rng.uniform(-0.5, 0.5), cy + rng.uniform(-0.5, 0.5)])
                labels.append(cid)

        head = solve_prototypes(
            "styles",
            X,
            labels,
            per_class=2,
            feature_names=("x", "y"),
            metric="neg_l2_shifted",
            activation="relu",
            quantize_bits=10,
            seed=0,
            use_numpy=False,
        )
        ev = head.evaluate(X, labels, use_numpy=False)
        self.assertEqual(ev["nearest_prototype_accuracy"], 1.0)
        self.assertEqual(ev["prototypes"], 4)

        # Export to nogd.assoc.v1 and verify compiled associative memory queries & rollback
        mem = head.to_associative_memory(num_classes=2)
        with TemporaryDirectory() as tmp:
            comp = mem.compile(Path(tmp) / "assoc")
            self.assertTrue(comp["rollback_verified"])
            self.assertTrue(check_zero_ablation(comp["zero"])["ok"])
            self.assertTrue(check_rollback(comp["zero"], comp["net"], comp["patch"])["ok"])
            c_mem = CompiledAssociativeMemory(comp["net"])
            self.assertEqual(c_mem.query([-4.0, 4.0]), (1.0, 0.0))
            self.assertEqual(c_mem.query([4.0, -4.0]), (0.0, 1.0))

    def test_hybrid_bottom_up_fit_compile_and_full_audit_tol_zero(self):
        # 4-class hybrid task with:
        #   - Symbolic Python geometry (ABS, MUL, H quadrant indicator, MUX branching, ARGMAX)
        #   - Sibling Stage-1 inline solved_perceptrons (subset specialist + branch experts)
        #   - Inline closed-form prototype_head
        #   - Stage-2 inline combiner solved bottom-up in round 2
        #   - Unreferenced `pad_noise` input verified by check_locality
        #   - Exact dyadic quantization certifying tol=0.0 lockstep and 0 inexact units!
        rng = random.Random(123)
        input_names = ("x", "y", "pad_noise")
        input_specs = {
            "x": (-8.0, 8.0, 2),
            "y": (-8.0, 8.0, 2),
            "pad_noise": (-1e9, 1e9, None),
        }

        def hybrid_classifier(obs):
            x, y, _pad_noise = obs
            # Real Python perceptual geometry
            ax = ABS(x)
            ay = ABS(y)
            quad_xy = MUL(x, y)  # nonlinear cross-term separating XOR-like diagonals
            is_right = H(x)      # binary regime switch

            feats = {
                "x": x,
                "y": y,
                "ax": ax,
                "ay": ay,
                "quad_xy": quad_xy,
                "diag_sum": x + y,
                "diag_diff": x - y,
            }

            # Stage-1 sibling inline solved perceptrons & prototype head
            right_expert = solved_perceptron("right_expert", feats, out_dim=4)
            left_expert = solved_perceptron("left_expert", feats, out_dim=4)
            pair_0_vs_3 = solved_perceptron("pair_0_vs_3", feats, out_dim=1)
            proto_sims = prototype_head("quad_protos", {"x": x, "y": y}, num_prototypes=4)

            # Explicit conditional branching via MUX/BRANCH
            routed = BRANCH(is_right, right_expert, left_expert)

            # Stage-2 combiner over routed expert + rectified specialist + prototype similarities
            stage2_feats = {
                **{f"routed_{c}": routed[c] for c in range(4)},
                "p03_pos": R(pair_0_vs_3),
                "p03_neg": R(-pair_0_vs_3),
                **{f"proto_{k}": proto_sims[k] for k in range(4)},
                "is_right": is_right,
            }
            logits = solved_perceptron("final_combiner", stage2_feats, out_dim=4)
            return ARGMAX(logits)

        # Generate balanced 4 quadrants: 0=(+,+), 1=(-,+), 2=(-,-), 3=(+,-) on quarter-integer grid
        X_train, y_train = [], []
        for cls in range(4):
            sx = 1.0 if cls in (0, 3) else -1.0
            sy = 1.0 if cls in (0, 1) else -1.0
            for _ in range(40):
                x = sx * rng.randint(1, 24) / 4.0
                y = sy * rng.randint(1, 24) / 4.0
                X_train.append((x, y, rng.uniform(-50.0, 50.0)))
                y_train.append(cls)

        bank = SolverBank()
        bank.register_perceptron(
            "right_expert",
            target_fn=lambda c: [1.0 if k == c else -1.0 for k in range(4)],
            subset_fn=lambda c, obs: obs[0] > 0.0,
            ridge=1e-2,
            quantize_bits=10,
        )
        bank.register_perceptron(
            "left_expert",
            target_fn=lambda c: [1.0 if k == c else -1.0 for k in range(4)],
            subset_fn=lambda c, obs: obs[0] <= 0.0,
            ridge=1e-2,
            quantize_bits=10,
        )
        bank.register_perceptron(
            "pair_0_vs_3",
            target_fn=lambda c: 1.0 if c == 0 else -1.0,
            subset_fn=lambda c, _obs: c in (0, 3),
            ridge=1e-2,
            quantize_bits=10,
        )
        bank.register_prototypes(
            "quad_protos",
            label_fn=lambda c: c,
            per_class=1,
            metric="neg_l2_shifted",
            activation="relu",
            quantize_bits=8,
        )
        bank.register_perceptron(
            "final_combiner",
            target_fn=lambda c: [1.0 if k == c else -1.0 for k in range(4)],
            ridge=1e-1,
            quantize_bits=10,
        )

        fit_report = fit_hybrid(hybrid_classifier, X_train, y_train, bank, use_numpy=False)
        # Round 0 should solve all 4 sibling Stage-1 sites together; Round 1 solves final_combiner!
        self.assertEqual(len(fit_report["rounds"]), 2)
        self.assertEqual(set(fit_report["rounds"][0]["solved"]), {"right_expert", "left_expert", "pair_0_vs_3", "quad_protos"})
        self.assertEqual(fit_report["rounds"][1]["solved"], ["final_combiner"])

        with TemporaryDirectory() as tmp:
            dest = Path(tmp) / "hybrid_quad"
            res = compile_hybrid(
                hybrid_classifier,
                input_names=input_names,
                bank=bank,
                dest=dest,
                input_specs=input_specs,
                output_names=("pred_0", "pred_1", "pred_2", "pred_3"),
                compact=True,
                sparse=True,
            )
            self.assertEqual(res["graph"]["nonf32_constants"], 0)
            self.assertEqual(res["graph"]["inexact_units"], 0)
            self.assertEqual(res["graph"]["unused_inputs"], ["pad_noise"])
            self.assertEqual(res["compiled"]["f32_rounded_weights"], 0)
            self.assertTrue(res["compiled"]["rollback_verified"])

            # Save/load bank round-trip
            bank_path = Path(tmp) / "bank.json"
            bank.save(bank_path)
            bank2 = SolverBank.load(bank_path)
            self.assertEqual(set(bank2.models.keys()), set(bank.models.keys()))

            # Full nogd.audit with strict tol=0.0
            test_obs = [
                (3.0, 2.5, 0.0),
                (-2.0, 4.0, 17.0),
                (-3.5, -1.5, -99.0),
                (2.25, -4.0, 5.0),
                (1.5, 1.5, 0.0),
                (-1.5, -1.5, 0.0),
            ]
            boundaries = [
                (0.0, 1.0, 0.0),
                (0.0, -1.0, 0.0),
                (1.0, 0.0, 0.0),
                (-1.0, 0.0, 0.0),
                (0.0, 0.0, 0.0),
            ]
            audit = audit_hybrid(
                res,
                hybrid_classifier,
                bank,
                lockstep_observations=X_train[:40] + test_obs,
                boundary_cases=boundaries,
                locality_observations=test_obs,
                locality_indices=[2],
                tol=0.0,
            )
            self.assertTrue(audit["ok"], audit)
            self.assertEqual(audit["lockstep"]["mismatches"], 0)
            self.assertEqual(audit["boundaries"]["mismatches"], 0)
            self.assertEqual(audit["locality"]["violations"], 0)

            # Verify compiled network achieves 100% on unseen test quadrants directly from weights
            net = CompiledNetwork(res["compiled"]["net"])
            expected_cls = [0, 1, 2, 3, 0, 2]
            for obs, y_true in zip(test_obs, expected_cls):
                out, _ = net.evaluate(obs)
                self.assertEqual(sum(out), 1.0)
                self.assertEqual(out.index(1.0), y_true)

    def test_purity_error_catches_untraceable_python(self):
        bank = SolverBank()
        with TemporaryDirectory() as tmp:
            def bad_if(obs):
                if obs[0] > 0.0:
                    return (1.0,)
                return (0.0,)

            with self.assertRaises(PurityError):
                compile_hybrid(bad_if, ("x",), bank, Path(tmp) / "bad1")

            def bad_mul(obs):
                return (obs[0] * obs[1],)

            with self.assertRaises(PurityError):
                compile_hybrid(bad_mul, ("x", "y"), bank, Path(tmp) / "bad2")

            def bad_div(obs):
                return (obs[0] / 3.0,)

            with self.assertRaises(PurityError):
                compile_hybrid(bad_div, ("x",), bank, Path(tmp) / "bad3")

    def test_lookup_min_max_clamp_and_recurrent_hybrid(self):
        bank = SolverBank()
        bank.solve_perceptron(
            "gain",
            [[0.0], [2.0], [4.0]],
            [0.0, 1.0, 2.0],
            feature_names=("x",),
            ridge=1e-8,
            quantize_bits=8,
            use_numpy=False,
        )

        def prog(obs, mem):
            x, idx = obs
            acc, = mem
            scaled = solved_perceptron("gain", {"x": x})
            bonus = LOOKUP(idx, (0.0, 1.0, 2.0, 4.0))
            val = CLAMP(MAX(scaled, bonus), 0.0, 4.0)
            nxt = MIN(acc + val, 10.0)
            return (nxt,), (nxt,)

        with TemporaryDirectory() as tmp:
            res = compile_hybrid(
                prog,
                input_names=("x", "idx"),
                memory_names=("acc",),
                bank=bank,
                dest=Path(tmp) / "rec",
                input_specs={"x": (0.0, 8.0, 2), "idx": (0.0, 3.0, 0)},
                memory_specs={"acc": (0.0, 10.0, 8)},
            )
            net = CompiledNetwork(res["compiled"]["net"])
            ref = make_reference_fn(prog, bank, has_memory=True)
            audit = audit_hybrid(
                res,
                prog,
                bank,
                lockstep_observations=[(2.0, 0.0), (1.0, 2.0), (6.0, 3.0), (4.0, 1.0)],
                tol=0.0,
                has_memory=True,
            )
            self.assertTrue(audit["ok"], audit)
            # Spot check recurrent accumulation
            net.reset()
            self.assertEqual(net.step((2.0, 0.0)), ref((2.0, 0.0), (0.0,))[0])

    def test_solve_demo_and_cli(self):
        import io
        from contextlib import redirect_stdout
        from nogd import cli
        from nogd.solve import solve_demo

        with TemporaryDirectory() as tmp:
            dest = Path(tmp) / "solve-demo"
            report = solve_demo(dest)
            self.assertTrue(report["ok"], report)
            self.assertEqual(report["compiled_test_accuracy"], 1.0)
            self.assertTrue((dest / "solve-demo-report.json").exists())

            cli_dest = Path(tmp) / "solve-demo-cli"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main(["solve-demo", "--output", str(cli_dest)])
            self.assertEqual(rc, 0)
            self.assertTrue((cli_dest / "solve-demo-report.json").exists())


if __name__ == "__main__":
    unittest.main()
