"""Tests for public Python API exports, new CLI commands, error contracts, and bug fixes."""
import io
import json
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
import unittest

import nogd
from nogd import checkpoint, cli, errors


def _make_2d_model(root, shape=(4, 4), name="model.layers.0.mlp.down_proj.weight", dtype="F32", model_type="qwen3", vals=None):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    rows, cols = shape
    if vals is None:
        vals = [((r * 5 + c * 3) % 9 - 4) / 4.0 for r in range(rows) for c in range(cols)]
    raw = bytearray()
    for v in vals:
        raw.extend(checkpoint.pack(v, dtype))
    header = {name: {"dtype": dtype, "shape": [rows, cols], "data_offsets": [0, len(raw)]}}
    rh = json.dumps(header, separators=(",", ":")).encode()
    rh += b" " * (-len(rh) % 8)
    (root / "model.safetensors").write_bytes(struct.pack("<Q", len(rh)) + rh + bytes(raw))
    checkpoint.write_json(root / "config.json", {"model_type": model_type})
    return root


def _make_i8_model(root, shape=(4, 4), name="layer.weight"):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    rows, cols = shape
    raw_w = bytes(((r * 13 + c * 7) % 100 - 50) & 0xFF for r in range(rows) for c in range(cols))
    scales = [0.05] * rows
    raw_s = struct.pack("<" + "f" * rows, *scales)
    header = {
        name: {"dtype": "I8", "shape": [rows, cols], "data_offsets": [0, len(raw_w)]},
        name + "_scale": {"dtype": "F32", "shape": [rows], "data_offsets": [len(raw_w), len(raw_w) + len(raw_s)]},
    }
    rh = json.dumps(header, separators=(",", ":")).encode()
    rh += b" " * (-len(rh) % 8)
    (root / "model.safetensors").write_bytes(struct.pack("<Q", len(rh)) + rh + raw_w + raw_s)
    checkpoint.write_json(root / "config.json", {"model_type": "quant_test"})
    return root


def _run_cli(argv):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        rc = cli.main(argv)
    return rc, out.getvalue(), err.getvalue()


class TestPublicPythonAPI(unittest.TestCase):
    def test_top_level_exports_and_no_submodule_shadowing(self):
        self.assertEqual(set(nogd._EXPORTS) & set(nogd._SUBMODULES), set())
        self.assertTrue(isinstance(nogd.__version__, str) and nogd.__version__)
        for symbol in (
            "Graph",
            "CompiledNetwork",
            "compile_checkpoint",
            "SolverBank",
            "fit_hybrid",
            "compile_hybrid",
            "audit_hybrid",
            "AssociativeMemory",
            "CompiledAssociativeMemory",
            "patch_row",
            "verify_circuit",
            "apply_patch",
            "revert_patch",
            "build_patch",
            "fingerprint",
            "edit_facts",
            "gabliterate_weights",
            "build_nullspace_patch",
            "spectral_edit",
            "randomized_svd",
            "prune_nm",
            "fold_norm",
            "quant_edit",
            "evolve_tensor",
            "run_pipeline",
            "NoGDError",
            "DependencyMissing",
        ):
            self.assertTrue(hasattr(nogd, symbol), f"missing top-level export: {symbol}")
            self.assertIn(symbol, dir(nogd))

    def test_apply_and_revert_patch_helpers(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            nogd.demo.make_fixture(root / "base")
            fp = nogd.fingerprint(root / "base")
            nogd.build_patch(
                root / "base",
                root / "patch",
                {
                    "source_sha256": fp["sha256"],
                    "hypothesis": "Flip index 1.",
                    "operations": [{
                        "tensor": "model.layers.0.mlp.down_proj.weight",
                        "kind": "set",
                        "indices": [1],
                        "value": -1.0,
                    }],
                },
            )
            nogd.apply_patch(root / "base", root / "patch", root / "edited")
            nogd.revert_patch(root / "edited", root / "patch", root / "restored")
            self.assertEqual(nogd.fingerprint(root / "restored"), fp)

    def test_python39_syntax_all_nogd_modules(self):
        """Compile every .py file under nogd/ to ensure clean syntax and no Py3.10+ zip(strict=)."""
        nogd_dir = Path(nogd.__file__).resolve().parent
        for py_file in sorted(nogd_dir.rglob("*.py")):
            src = py_file.read_text(encoding="utf-8")
            compile(src, str(py_file), "exec")
            self.assertNotIn("strict=True", src, f"Python 3.10+ zip(strict=True) found in {py_file}")


class TestQuickstartDemosAndDoctor(unittest.TestCase):
    def test_quickstart_and_demo_and_research_demo(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1. nogd demo (writes viewer.html -> index.html)
            rc, out, _ = _run_cli(["demo", "--output", str(root / "demo")])
            self.assertEqual(rc, 0)
            self.assertTrue((root / "demo" / "index.html").is_file())

            # 2. nogd research-demo
            rc, out, _ = _run_cli(["research-demo", "--output", str(root / "rdemo")])
            self.assertEqual(rc, 0)

            # 3. QUICKSTART.md flow: toy create -> inspect -> tensor -> graph -> patch -> apply -> toy eval -> revert
            rc, _, _ = _run_cli(["toy", "create", "--output", str(root / "base")])
            self.assertEqual(rc, 0)
            rc, _, _ = _run_cli(["inspect", str(root / "base"), "--workspace", str(root / "ws")])
            self.assertEqual(rc, 0)
            rc, out, _ = _run_cli(["tensor", str(root / "base"), "model.layers.0.mlp.down_proj.weight", "--count", "2"])
            self.assertEqual(rc, 0)
            self.assertEqual(len(json.loads(out)["values"]), 2)
            rc, _, _ = _run_cli(["graph", str(root / "ws"), "--output", str(root / "graph.html")])
            self.assertEqual(rc, 0)
            self.assertTrue((root / "graph.html").is_file())
            # Overwriting existing graph.html must be rejected
            rc, _, err = _run_cli(["graph", str(root / "ws"), "--output", str(root / "graph.html")])
            self.assertEqual(rc, errors.EXIT_INVALID)
            self.assertIn("E_OUTPUT_EXISTS", err)

            # toy eval without model gives clean error (exit 2), not uncaught TypeError
            rc, _, err = _run_cli(["toy", "eval", "--output", str(root / "bad_eval.json")])
            self.assertEqual(rc, errors.EXIT_INVALID)
            self.assertIn('"ok": false', err)

            # 4. nogd doctor --model and --workspace (formerly crashed with KeyError: 'runtime')
            rc, out, _ = _run_cli(["doctor", "--model", str(root / "base")])
            self.assertEqual(rc, 0)
            doc = json.loads(out)
            self.assertTrue(doc["classification"]["model_capabilities"])
            rc, out_human, _ = _run_cli(["doctor", "--model", str(root / "base"), "--format", "human"])
            self.assertEqual(rc, 0)
            self.assertIn("model_capabilities:", out_human)

    def test_schema_and_skill_check_and_itemstats(self):
        rc, out, _ = _run_cli(["schema", "list"])
        self.assertEqual(rc, 0)
        schemas = json.loads(out)["schemas"]
        self.assertIn("hybrid", schemas)
        rc, out, _ = _run_cli(["schema", "show", "hybrid"])
        self.assertEqual(rc, 0)
        rc, out, _ = _run_cli(["schema", "docs"])
        self.assertEqual(rc, 0)
        self.assertNotIn("test_interfaces.py", json.loads(out)["markdown"])

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Test itemstats rate, auc_difference, and agreement
            rows = [
                {"text": "alpha question one", "val": 1, "a": 0.9, "b": 0.6, "gold": 1},
                {"text": "beta question two", "val": 0, "a": 0.2, "b": 0.5, "gold": 0},
                {"text": "gamma question three", "val": 1, "a": 0.85, "b": 0.55, "gold": 1},
                {"text": "delta question four", "val": 0, "a": 0.1, "b": 0.4, "gold": 0},
            ]
            jpath = root / "scores.jsonl"
            jpath.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            rc, out, _ = _run_cli(["itemstats", "--input", str(jpath), "--text", "text", "--score", "a", "--compare-score", "b", "--label", "gold"])
            self.assertEqual(rc, 0)
            self.assertIn("difference", json.loads(out))
            rc, out, _ = _run_cli(["itemstats", "--input", str(jpath), "--agree-a", "a", "--agree-b", "b"])
            self.assertEqual(rc, 0)
            self.assertIn("median", json.loads(out))

        from nogd import skill_check
        skill_dir = Path(__file__).resolve().parents[1] / "skill"
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = skill_check.main([str(skill_dir)])
        self.assertEqual(rc, 0)
        self.assertTrue(json.loads(buf.getvalue())["ok"])


class TestNewCLICommandsAndGlue(unittest.TestCase):
    def test_circuit_info_run_verify_tampered_and_solve_inspect(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            rc, _, _ = _run_cli(["circuit-loop-demo", "--output", str(root / "looped")])
            self.assertEqual(rc, 0)

            # circuit-info
            rc, out, _ = _run_cli(["circuit-info", str(root / "looped" / "net")])
            self.assertEqual(rc, 0)
            info = json.loads(out)
            self.assertEqual(info["halt"], "done")

            # circuit-run with --max-steps
            rc, out, _ = _run_cli([
                "circuit-run", str(root / "looped" / "net"),
                "--input", '{"n": 3, "noise": 0}', "--max-steps", "8",
            ])
            self.assertEqual(rc, 0)
            run_res = json.loads(out)
            self.assertTrue(run_res["halted"])
            self.assertEqual(run_res["outputs"]["next_acc"], 15.0)

            # Tampered patch must return exit 1 (check failed) with ok=False, NOT exit 2
            patch_json = root / "looped" / "patch" / "patch.json"
            data = json.loads(patch_json.read_text(encoding="utf-8"))
            data["hypothesis"] = "tampered"
            patch_json.write_text(json.dumps(data), encoding="utf-8")
            rc, out, _ = _run_cli([
                "circuit-verify", str(root / "looped" / "net"),
                "--zero", str(root / "looped" / "zero"),
                "--patch", str(root / "looped" / "patch"),
            ])
            self.assertEqual(rc, errors.EXIT_CHECK_FAILED)
            self.assertFalse(json.loads(out)["rollback"]["ok"])

            # solve-demo + solve-inspect
            rc, _, _ = _run_cli(["solve-demo", "--output", str(root / "solve")])
            self.assertEqual(rc, 0)
            rc, out, _ = _run_cli(["solve-inspect", str(root / "solve" / "net")])
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(out)["kind"], "hybrid_checkpoint")

    def test_assoc_cli_compile_query_patch_and_viz(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec = {
                "metric": "cosine",
                "threshold": 0.5,
                "rows": [
                    {"label": "a", "key": [1.0, 0.0], "value": [10.0, 0.0]},
                    {"label": "b", "key": [0.0, 1.0], "value": [0.0, 20.0]},
                ],
            }
            spec_path = root / "assoc.json"
            spec_path.write_text(json.dumps(spec), encoding="utf-8")
            rc, out, _ = _run_cli(["assoc", "compile", "--spec", str(spec_path), "--output", str(root / "mem")])
            self.assertEqual(rc, 0)

            rc, out, _ = _run_cli(["assoc", "query", str(root / "mem" / "net"), "--key", "[1.0, 0.0]", "--trace"])
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(out)["output"], [10.0, 0.0])

            rc, _, _ = _run_cli(["circuit-viz", str(root / "mem" / "net"), "--output", str(root / "assoc.html")])
            self.assertEqual(rc, 0)
            self.assertTrue((root / "assoc.html").is_file())

            rc, _, _ = _run_cli(["assoc", "patch", str(root / "mem" / "net"), "--row", "0", "--delete", "--output", str(root / "del0")])
            self.assertEqual(rc, 0)
            rc, _, _ = _run_cli(["apply", str(root / "mem" / "net"), "--patch", str(root / "del0"), "--output", str(root / "mem2")])
            self.assertEqual(rc, 0)
            rc, out, _ = _run_cli(["assoc", "query", str(root / "mem2"), "--key", "[1.0, 0.0]"])
            self.assertEqual(rc, 0)
            self.assertFalse(json.loads(out)["matched"])

    def test_nullspace_cli_blocks_extract_glue_and_prune_atlas(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = _make_2d_model(root / "m", shape=(4, 4))
            tensor = "model.layers.0.mlp.down_proj.weight"

            # Panel JSON -> blocks extract {direction, activations, wanda-norms} -> WSP commands directly
            panel = {
                "pos1": {"h": [[1.0, 0.0, 0.0, 0.0]]},
                "neg1": {"h": [[0.0, 1.0, 0.0, 0.0]]},
                "cal1": {"h": [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]},
            }
            panel_path = root / "panel.json"
            panel_path.write_text(json.dumps(panel), encoding="utf-8")

            rc, _, _ = _run_cli([
                "blocks", "extract", "wanda-norms", str(panel_path),
                "--entries", "cal1", "--array", "h", "--output", str(root / "wanda.json"),
            ])
            self.assertEqual(rc, 0)
            # Directly pass wanda.json (nogd.extracted-wanda-norms.v1) into nogd prune nm!
            rc, out, _ = _run_cli([
                "prune", "nm", str(model), tensor,
                "--n", "2", "--m", "4", "--input-norms", str(root / "wanda.json"),
                "--output", str(root / "nm_patch"),
            ])
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(out)["report"]["pattern"], "2:4")

            rc, _, _ = _run_cli([
                "blocks", "extract", "activations", str(panel_path),
                "--entries", "cal1", "--array", "h", "--output", str(root / "k0.json"),
            ])
            self.assertEqual(rc, 0)

            delta_path = root / "delta.json"
            delta_path.write_text(json.dumps([[0.5] * 4 for _ in range(4)]), encoding="utf-8")
            rc, out, _ = _run_cli([
                "nullspace", "project", str(model), tensor,
                "--delta", str(delta_path), "--activations", str(root / "k0.json"),
                "--output", str(root / "ns_patch"),
            ])
            self.assertEqual(rc, 0)
            self.assertLess(json.loads(out)["drift_after"]["frobenius"], 1e-6)

            # Test graft steer --activations (null-space guarded CLI!)
            pos_m = _make_2d_model(root / "pos", shape=(4, 4))
            neg_m = _make_2d_model(root / "neg", shape=(4, 4))
            rc, out, _ = _run_cli([
                "graft", "steer", str(model), "--pos", str(pos_m), "--neg", str(neg_m),
                "--tensors", tensor, "--activations", str(root / "k0.json"),
                "--output", str(root / "steer_patch"),
            ])
            self.assertEqual(rc, 0)
            self.assertTrue(json.loads(out)["report"]["tensors"][0]["nullspace_guarded"])

            # Test prune atlas matching real `nogd atlas` component names (`mlp0`)!
            atlas_path = root / "atlas.json"
            atlas_path.write_text(json.dumps({"components": [{"name": "mlp0", "zero": 0.001}]}), encoding="utf-8")
            rc, out, _ = _run_cli([
                "prune", "atlas", str(model), "--atlas", str(atlas_path),
                "--max-loss-rise", "0.01", "--output", str(root / "atlas_prune"),
            ])
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(out)["summary"]["zeroed_tensors"][0]["tensor"], tensor)

    def test_randomized_svd_cli_i8_quant_rank1_and_bundle_verify(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = _make_2d_model(root / "m", shape=(6, 6))
            tensor = "model.layers.0.mlp.down_proj.weight"

            rc, out, _ = _run_cli(["analyze", "svd", str(model), tensor, "--top-k", "3", "--randomized"])
            self.assertEqual(rc, 0)
            self.assertEqual(len(json.loads(out)["top_k"]), 3)

            rc, out, _ = _run_cli(["spectral", "truncate", str(model), tensor, "--rank", "3", "--randomized", "--output", str(root / "sp")])
            self.assertEqual(rc, 0)

            # I8 quantized model + --scale-tensor + rank1_update + apply/revert
            qmodel = _make_i8_model(root / "q", shape=(4, 4))
            qspec = root / "qspec.json"
            qspec.write_text(json.dumps({"op": "rank1_update", "u": [1, 0, 0, 0], "v": [0, 1, 0, 0], "alpha": 0.5}), encoding="utf-8")
            rc, out, _ = _run_cli([
                "quant", "edit", str(qmodel), "layer.weight",
                "--scale-tensor", "layer.weight_scale", "--spec", str(qspec),
                "--output", str(root / "qpatch"),
            ])
            self.assertEqual(rc, 0)
            rc, _, _ = _run_cli(["apply", str(qmodel), "--patch", str(root / "qpatch"), "--output", str(root / "qedit")])
            self.assertEqual(rc, 0)
            rc, _, _ = _run_cli(["revert", str(root / "qedit"), "--patch", str(root / "qpatch"), "--output", str(root / "qrest")])
            self.assertEqual(rc, 0)
            self.assertEqual(checkpoint.fingerprint(root / "qrest"), checkpoint.fingerprint(qmodel))

            # Research bundle-export -> bundle-verify -> bundle-import (with budget.json preserved)
            rc, _, _ = _run_cli(["inspect", str(model), "--workspace", str(root / "ws")])
            self.assertEqual(rc, 0)
            rc, _, _ = _run_cli(["research", "init", str(root / "ws"), "--title", "T", "--objective", "O"])
            self.assertEqual(rc, 0)
            rc, _, _ = _run_cli(["research", "budget", "init", str(root / "ws"), "--max-evals", "5"])
            self.assertEqual(rc, 0)
            rc, _, _ = _run_cli(["research", "bundle-export", str(root / "ws"), "--output", str(root / "bundle")])
            self.assertEqual(rc, 0)
            rc, out, _ = _run_cli(["research", "bundle-verify", str(root / "bundle")])
            self.assertEqual(rc, 0)
            self.assertTrue(json.loads(out)["ok"])
            rc, _, _ = _run_cli(["research", "bundle-import", str(root / "bundle"), "--workspace", str(root / "ws2")])
            self.assertEqual(rc, 0)
            self.assertTrue((root / "ws2" / "budget.json").is_file())

    def test_overflow_and_invalid_budget_error_codes(self):
        with self.assertRaises(ValueError):
            checkpoint.pack(1e39, "F32")
        with self.assertRaises(ValueError):
            checkpoint.pack(70000.0, "F16")
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = _make_2d_model(root / "m", shape=(4, 4))
            rc, _, _ = _run_cli(["inspect", str(model), "--workspace", str(root / "ws")])
            self.assertEqual(rc, 0)
            # Invalid negative max_evals -> exit 2 (INVALID), not exit 1
            rc, _, _ = _run_cli(["research", "budget", "init", str(root / "ws"), "--max-evals", "-1"])
            self.assertEqual(rc, errors.EXIT_INVALID)
            # Exceeded budget -> exit 1 (CHECK_FAILED)
            rc, _, _ = _run_cli(["research", "budget", "init", str(root / "ws"), "--max-evals", "1"])
            self.assertEqual(rc, 0)
            rc, _, _ = _run_cli(["research", "budget", "consume", str(root / "ws"), "--count", "2"])
            self.assertEqual(rc, errors.EXIT_CHECK_FAILED)


class TestOfflineExperimentsAndBenchmark(unittest.TestCase):
    def test_mnist_sealed_guard_and_features_offline(self):
        repo_root = Path(__file__).resolve().parents[1]
        if not (repo_root / "experiments" / "mnist_nogd" / "data.py").is_file():
            self.skipTest("checkout-only experiments/ directory absent in unpacked sdist")
        if str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))
        from experiments.mnist_nogd import data as mnist_data
        from experiments.mnist_nogd import features as mnist_features
        with self.assertRaises(RuntimeError):
            mnist_data.load_split("test")
        # Run pure-stdlib scalar feature extractor on a blank 28x28 image
        feats = mnist_features.extract_l1_scalar([0.0] * 784)
        for key in ("img24", "img12_flat", "hog8_flat", "topo_flat", "cavs_flat"):
            self.assertIn(key, feats)
        self.assertEqual(len(feats["img12_flat"]), 144)

    def test_benchmark_runs_cleanly(self):
        import importlib.util
        bench_path = Path(__file__).resolve().parents[1] / "benchmarks" / "wsp_benchmark.py"
        if not bench_path.is_file():
            self.skipTest("checkout-only benchmarks/ directory absent in unpacked sdist")
        spec = importlib.util.spec_from_file_location("wsp_benchmark", bench_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        report = mod.run_benchmark()
        self.assertTrue(report["ok"])
        self.assertEqual(set(report["tracks"].keys()), {"READ", "FIX", "WRITE", "SOLVE", "META", "COMPRESS"})


class TestReadinessAuditRegressions(unittest.TestCase):
    def test_version_and_schemas_and_skill_metadata(self):
        # REL-10: pyproject.toml version matches nogd.__version__
        pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
        if pyproject.is_file():
            import re
            m = re.search(r'^version\s*=\s*"([^"]+)"', pyproject.read_text(encoding="utf-8"), re.M)
            self.assertIsNotNone(m)
            self.assertEqual(m.group(1), nogd.__version__)
        # NG-09: all four patch schemas accepted by apply are registered in schema list
        rc, out, _ = _run_cli(["schema", "list"])
        self.assertEqual(rc, 0)
        schemas_map = json.loads(out)["schemas"]
        for key, schema_id in [
            ("patch", "nogd.patch.v1"),
            ("quant-patch", "nogd.quant-patch.v1"),
            ("mlp-width-patch", "nogd.mlp-width.patch.v1"),
            ("qwen3-architecture-patch", "nogd.qwen3-architecture.patch.v1"),
            ("compact", "nogd.compact.v1"),
            ("sanitized-bundle", "nogd.sanitized-bundle.v1"),
        ]:
            self.assertEqual(schemas_map.get(key), schema_id)
        # REL-13: installed skill check reports version, license, and maintainer
        with TemporaryDirectory() as tmp:
            dest = Path(tmp) / "skill"
            rc, out, _ = _run_cli(["skill", "install", "--destination", str(dest)])
            self.assertEqual(rc, 0)
            chk = json.loads(out)["check"]
            self.assertTrue(chk["ok"], chk)
            self.assertEqual(chk["skill_version"], nogd.__version__)
            self.assertEqual(chk["license"], "Apache-2.0")
            self.assertEqual(chk["maintainer"], "Uncharted Intelligence")

    def test_equivalence_bias_folding_prev_bias_and_negative_scale_guard(self):
        with TemporaryDirectory() as tmp:
            t = Path(tmp)
            def write_f64(folder, tensors):
                folder.mkdir(parents=True)
                (folder / "config.json").write_text('{"model_type":"synthetic"}\n', encoding="utf-8")
                hdr, payload = {}, bytearray()
                for k, (shape, vals) in tensors.items():
                    start = len(payload)
                    for v in vals:
                        payload.extend(struct.pack("<d", float(v)))
                    hdr[k] = {"dtype": "F64", "shape": shape, "data_offsets": [start, len(payload)]}
                hb = json.dumps(hdr).encode()
                (folder / "model.safetensors").write_bytes(struct.pack("<Q", len(hb)) + hb + payload)

            # Nonzero norm.bias without linear bias must fail unless allow_bias_drift=True
            m1 = t / "m1"
            write_f64(m1, {"norm.weight": ([2], [2.0, 3.0]), "norm.bias": ([2], [1.0, -1.0]), "next.weight": ([1, 2], [3.0, 5.0])})
            with self.assertRaises(ValueError):
                nogd.fold_norm(m1, t / "p1", "norm.weight", ["next.weight"])

            # Nonzero norm.bias WITH linear bias folds beta into linear bias exactly
            m2 = t / "m2"
            write_f64(m2, {"norm.weight": ([2], [2.0, 3.0]), "norm.bias": ([2], [1.0, -1.0]), "next.weight": ([1, 2], [3.0, 5.0]), "next.bias": ([1], [0.5])})
            nogd.fold_norm(m2, t / "p2", "norm.weight", ["next.weight"])
            nogd.apply_patch(m2, t / "p2", t / "m2_ed")
            self.assertEqual(checkpoint.unpack(checkpoint.tensor_bytes(t / "m2_ed", "norm.bias"), "F64"), [0.0, 0.0])
            self.assertAlmostEqual(checkpoint.unpack(checkpoint.tensor_bytes(t / "m2_ed", "next.bias"), "F64")[0], -1.5, places=12)

            # SmoothQuant divides sibling prev.bias and rejects negative scales by default
            m3 = t / "m3"
            write_f64(m3, {"first.weight": ([2, 2], [1.0, 0.0, 0.0, 1.0]), "first.bias": ([2], [1.0, -1.0]), "next.weight": ([1, 2], [3.0, 5.0])})
            nogd.smooth_scale(m3, t / "p3", "first.weight", ["next.weight"], [2.0, 1.0])
            nogd.apply_patch(m3, t / "p3", t / "m3_ed")
            self.assertEqual(checkpoint.unpack(checkpoint.tensor_bytes(t / "m3_ed", "first.bias"), "F64"), [0.5, -1.0])
            with self.assertRaises(ValueError):
                nogd.smooth_scale(m3, t / "p3_neg", "first.weight", ["next.weight"], [-2.0, 1.0])

    def test_quant_preserves_untouched_bytes_and_fp8_ieee_ties_to_even(self):
        from nogd import quant_wsp
        self.assertEqual(quant_wsp.encode_fp8_e4m3fn(-0.0), 0x80)
        self.assertEqual(quant_wsp.encode_fp8_e4m3fn(0.0), 0x00)
        for b in range(126):
            mid = 0.5 * (quant_wsp.decode_fp8_e4m3fn(b) + quant_wsp.decode_fp8_e4m3fn(b + 1))
            expected = b if (b & 1) == 0 else (b + 1)
            self.assertEqual(quant_wsp.encode_fp8_e4m3fn(mid), expected)
            self.assertEqual(quant_wsp.encode_fp8_e4m3fn(-mid), 0x80 | expected)
        with TemporaryDirectory() as tmp:
            t = Path(tmp)
            for name, dtype, raw_bytes in [("i8", "I8", bytes([5, 128, 7])), ("fp8", "F8_E4M3FN", bytes([0x38, 0x80, 0x40]))]:
                base = t / name
                base.mkdir()
                (base / "config.json").write_text('{"model_type":"synthetic"}\n', encoding="utf-8")
                hdr = json.dumps({"w": {"dtype": dtype, "shape": [1, 3], "data_offsets": [0, 3]}}).encode()
                (base / "model.safetensors").write_bytes(struct.pack("<Q", len(hdr)) + hdr + raw_bytes)
                nogd.quant_edit(base, t / (name + "_p"), "w", {"op": "add_direction", "vector": [1.0], "columns": [0]})
                nogd.apply_patch(base, t / (name + "_p"), t / (name + "_ed"))
                after = checkpoint.tensor_bytes(t / (name + "_ed"), "w")
                self.assertEqual(list(after)[1:], list(raw_bytes)[1:])
                nogd.revert_patch(t / (name + "_ed"), t / (name + "_p"), t / (name + "_rest"))
                self.assertEqual(checkpoint.fingerprint(t / (name + "_rest")), checkpoint.fingerprint(base))

    def test_rome_post_storage_fp16_residual_and_infeasible_protected_key(self):
        with TemporaryDirectory() as tmp:
            t = Path(tmp)
            # FP16 target 1.0002 -> post-storage readback reports actual quantization residual
            m16 = t / "m16"
            m16.mkdir()
            (m16 / "config.json").write_text('{"model_type":"synthetic"}\n', encoding="utf-8")
            raw = struct.pack("<e", 0.0)
            hdr = json.dumps({"w": {"dtype": "F16", "shape": [1, 1], "data_offsets": [0, 2]}}).encode()
            (m16 / "model.safetensors").write_bytes(struct.pack("<Q", len(hdr)) + hdr + raw)
            r = nogd.edit_facts(m16, t / "r16", "w", [[1.0]], [[1.0002]], ridge=0.0)
            self.assertGreater(r["report"]["stored_recall_error_after"], 1e-4)
            self.assertGreater(r["report"]["quantization_residual"], 1e-4)
            # Key inside protected span -> ok=False, feasible=False, CLI exits 1
            m32 = _make_2d_model(t / "m32", shape=(1, 1), name="w", vals=[0.0])
            spec_p = t / "rome_inf.json"
            spec_p.write_text(json.dumps({"tensor": "w", "keys": [[1.0]], "target_values": [[1.0]], "activations": [[1.0]]}), encoding="utf-8")
            rc, out, _ = _run_cli(["rome", str(m32), "--spec", str(spec_p), "--output", str(t / "r_inf")])
            self.assertEqual(rc, 1)
            res = json.loads(out)
            self.assertFalse(res["ok"])
            self.assertFalse(res["report"]["feasible"])

    def test_nested_sidecars_stacked_undo_and_coherent_compaction(self):
        with TemporaryDirectory() as tmp:
            t = Path(tmp)
            base = _make_2d_model(t / "base", shape=(2, 4), name="w", vals=[1., 2., 3., 4., 5., 6., 7., 8.])
            (base / "additional_chat_templates").mkdir()
            (base / "additional_chat_templates" / "alt.jinja").write_text("{{ msg }}\n", encoding="utf-8")
            fp0 = checkpoint.fingerprint(base)
            self.assertIn("additional_chat_templates/alt.jinja", fp0["files"])
            # Stacked apply A -> B -> revert B -> revert A
            checkpoint.build_patch(base, t / "pA", {"source_sha256": fp0["sha256"], "hypothesis": "A", "operations": [{"tensor": "w", "kind": "set", "indices": [0], "value": 9.0}]})
            nogd.apply_patch(base, t / "pA", t / "A")
            self.assertTrue((t / "A" / "additional_chat_templates" / "alt.jinja").is_file())
            fpA = checkpoint.fingerprint(t / "A")
            checkpoint.build_patch(t / "A", t / "pB", {"source_sha256": fpA["sha256"], "hypothesis": "B", "operations": [{"tensor": "w", "kind": "set", "indices": [1], "value": -9.0}]})
            nogd.apply_patch(t / "A", t / "pB", t / "B")
            nogd.revert_patch(t / "B", t / "pB", t / "A_rest")
            self.assertEqual(checkpoint.fingerprint(t / "A_rest"), fpA)
            nogd.revert_patch(t / "A_rest", t / "pA", t / "base_rest")
            self.assertEqual(checkpoint.fingerprint(t / "base_rest"), fp0)

            # Coherent Qwen3 MLP compaction updates config.json; inconsistent compaction fails cleanly
            q = t / "qwen_tiny"
            q.mkdir()
            (q / "config.json").write_text(json.dumps({"model_type": "qwen3", "hidden_size": 2, "intermediate_size": 4}), encoding="utf-8")
            qhdr, qpay = {}, bytearray()
            for nm, shp in [
                ("model.layers.0.mlp.gate_proj.weight", [4, 2]),
                ("model.layers.0.mlp.up_proj.weight", [4, 2]),
                ("model.layers.0.mlp.down_proj.weight", [2, 4]),
            ]:
                st = len(qpay)
                qpay.extend(struct.pack("<8f", *[1.0] * 8))
                qhdr[nm] = {"dtype": "F32", "shape": shp, "data_offsets": [st, len(qpay)]}
            qhb = json.dumps(qhdr).encode()
            (q / "model.safetensors").write_bytes(struct.pack("<Q", len(qhb)) + qhb + qpay)
            with self.assertRaises(ValueError):
                nogd.compact_checkpoint(q, {"model.layers.0.mlp.gate_proj.weight": {"axis": "rows", "keep_indices": [0, 1]}}, t / "q_bad")
            self.assertFalse((t / "q_bad").exists())
            rep = nogd.compact_checkpoint(q, {
                "model.layers.0.mlp.gate_proj.weight": {"axis": "rows", "keep_indices": [0, 1]},
                "model.layers.0.mlp.up_proj.weight": {"axis": "rows", "keep_indices": [0, 1]},
                "model.layers.0.mlp.down_proj.weight": {"axis": "cols", "keep_indices": [0, 1]},
            }, t / "q_good")
            self.assertEqual(json.loads((t / "q_good" / "config.json").read_text(encoding="utf-8"))["intermediate_size"], 2)
            self.assertEqual(rep["config_updates"], {"intermediate_size": 2})

    def test_empty_audits_fail_l2_svm_optimum_and_sanitized_bundle(self):
        from nogd.circuit import CompiledNetwork, Graph, I, compile_checkpoint
        with TemporaryDirectory() as tmp:
            t = Path(tmp)
            g = Graph(inputs=("x",))
            g.add(y=I(x=1.0))
            c = compile_checkpoint(g, outputs=("y",), dest=t / "circ")
            net = CompiledNetwork(c["net"])
            self.assertFalse(nogd.check_lockstep(net, lambda o, s: (o[0],), [])["ok"])
            self.assertFalse(nogd.check_boundaries(net, lambda o, s: (o[0],), [])["ok"])
            self.assertFalse(nogd.check_locality(net, [], [0])["ok"])

            # Active-set L2-SVM exact optimum on 4 symmetric samples
            p = nogd.solve_l2_svm_perceptron("sym", [[-10.0], [-1.0], [1.0], [10.0]], [-1.0, -1.0, 1.0, 1.0], ridge=1.0, f32_weights=False)
            self.assertTrue(p.diagnostics["all_converged"])
            self.assertAlmostEqual(p.weights[0][0], 2.0 / 3.0, places=6)
            self.assertAlmostEqual(p.diagnostics["objective"], 1.0 / 3.0, places=6)

            # Sanitized bundle export strips local absolute paths
            rc, _, _ = _run_cli(["research-demo", "--output", str(t / "rd")])
            self.assertEqual(rc, 0)
            rc, out, _ = _run_cli(["research", "bundle-export", str(t / "rd" / "workspace"), "--output", str(t / "san"), "--sanitize"])
            self.assertEqual(rc, 0)
            san_text = (t / "san" / "sanitized-bundle.json").read_text(encoding="utf-8")
            self.assertNotIn(str(t), san_text)
            self.assertTrue(json.loads(san_text)["sanitized"])


if __name__ == "__main__":
    unittest.main()
