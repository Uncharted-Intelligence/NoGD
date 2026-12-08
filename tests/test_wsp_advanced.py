"""Tests for advanced Weight-Space Programming modules:
- Sparse Associative Memory (`nogd.assoc`, `nogd assoc-demo`)
- Singular-Value Spectral Editing (`nogd.spectral`, `nogd spectral ...`)
- Multi-Directional Gabliteration (`nogd.gabliterate`, `nogd gabliterate`)
- Diff-to-LoRA, Transplanting & TIES Merging (`nogd.graft`, `nogd graft ...`)
- Declarative Multi-Step WSP Pipelines (`nogd.pipeline`, `nogd pipeline run`)
"""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest

from nogd import assoc, checkpoint, cli, gabliterate, graft, pipeline, spectral
from nogd.audit import check_zero_ablation


def _write_model(root, tensors):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    header = {}
    payload = bytearray()
    for name, (shape, flat) in tensors.items():
        raw = struct.pack("<" + "f" * len(flat), *[float(x) for x in flat])
        start = len(payload)
        payload.extend(raw)
        header[name] = {"dtype": "F32", "shape": list(shape), "data_offsets": [start, len(payload)]}
    raw_header = json.dumps(header, separators=(",", ":")).encode()
    raw_header += b" " * (-len(raw_header) % 8)
    (root / "model.safetensors").write_bytes(
        struct.pack("<Q", len(raw_header)) + raw_header + bytes(payload)
    )
    checkpoint.write_json(root / "config.json", {"model_type": "test_wsp_adv"})
    return root


class TestAssociativeMemory(unittest.TestCase):
    def test_assoc_demo_cli_and_row_deletion(self):
        with TemporaryDirectory() as tmp:
            dest = Path(tmp) / "assoc-demo"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main(["assoc-demo", "--output", str(dest)])
            self.assertEqual(rc, 0)
            rep = json.loads(buf.getvalue())
            self.assertTrue(rep["ok"], rep)
            self.assertTrue(rep["alpha_unchanged"])
            self.assertTrue(rep["gamma_unchanged"])
            self.assertTrue(check_zero_ablation(rep["compiled"]["zero"])["ok"])

            # Delete row 1 via weight=0.0 -> query for beta now falls back to default (0, 0)
            del_patch = Path(tmp) / "del_row1"
            assoc.patch_row(rep["compiled"]["net"], del_patch, row_index=1, weight=0.0)
            edited = Path(tmp) / "edited_del"
            checkpoint.export_patch(rep["compiled"]["net"], del_patch, edited)
            net = assoc.CompiledAssociativeMemory(edited)
            self.assertFalse(net.trace([0.0, 1.0, 0.0])["matched"])
            self.assertEqual(net.query([0.0, 1.0, 0.0]), (0.0, 0.0))
            self.assertEqual(net.query([1.0, 0.0, 0.0]), (10.0, 0.0))


class TestSpectralEditing(unittest.TestCase):
    def test_full_svd_reconstruction_tall_and_wide(self):
        for mat in (
            [[3.0, 1.0], [0.0, 2.0], [1.0, -1.0], [2.0, 0.5]],  # tall 4x2
            [[1.0, 2.0, -1.0, 0.5], [0.0, -1.0, 3.0, 2.0]],      # wide 2x4
        ):
            u, s, vt = spectral.full_svd(mat)
            rebuilt = spectral.reconstruct_svd(u, s, vt)
            for r in range(len(mat)):
                for c in range(len(mat[0])):
                    self.assertAlmostEqual(rebuilt[r][c], mat[r][c], places=5)

    def test_spectral_cli_truncate_scale_clamp_and_rollback(self):
        # Diagonal 3x3 with singular values [5.0, 3.0, 1.0]
        w = [5.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 1.0]
        with TemporaryDirectory() as tmp:
            base = _write_model(Path(tmp) / "base", {"w": ([3, 3], w)})

            # truncate to rank 1
            p_trunc = Path(tmp) / "p_trunc"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main(["spectral", "truncate", str(base), "w", "--rank", "1", "--output", str(p_trunc)])
            self.assertEqual(rc, 0)
            res = json.loads(buf.getvalue())
            self.assertAlmostEqual(res["report"]["singular_values_after"][0], 5.0, places=4)
            self.assertAlmostEqual(res["report"]["singular_values_after"][1], 0.0, places=4)
            self.assertAlmostEqual(res["report"]["singular_values_after"][2], 0.0, places=4)

            edited = Path(tmp) / "ed_trunc"
            checkpoint.export_patch(base, p_trunc, edited)
            restored = Path(tmp) / "rest_trunc"
            checkpoint.export_patch(edited, p_trunc, restored, reverse=True)
            self.assertEqual(checkpoint.fingerprint(restored), checkpoint.fingerprint(base))

            # scale rank-1 by 0.5
            factors_file = Path(tmp) / "factors.json"
            checkpoint.write_json(factors_file, {"1": 0.5})
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main(["spectral", "scale", str(base), "w", "--factors", str(factors_file), "--output", str(Path(tmp) / "p_scale")])
            self.assertEqual(rc, 0)
            s_res = json.loads(buf.getvalue())
            self.assertAlmostEqual(s_res["report"]["singular_values_after"][0], 2.5, places=4)
            self.assertAlmostEqual(s_res["report"]["singular_values_after"][1], 3.0, places=4)

            # clamp max_sv=2.0
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main(["spectral", "clamp", str(base), "w", "--max-sv", "2.0", "--output", str(Path(tmp) / "p_clamp")])
            self.assertEqual(rc, 0)
            c_res = json.loads(buf.getvalue())
            self.assertAlmostEqual(c_res["report"]["singular_values_after"][0], 2.0, places=4)
            self.assertAlmostEqual(c_res["report"]["singular_values_after"][1], 2.0, places=4)
            self.assertAlmostEqual(c_res["report"]["singular_values_after"][2], 1.0, places=4)


class TestGabliteration(unittest.TestCase):
    def test_gabliterate_multi_layer_and_nullspace_guard(self):
        # Two 3x4 residual-writing matrices
        w0 = [
            2.0, 1.0, 3.0, -1.0,
            1.0, 2.0, -1.0, 2.0,
            0.5, -0.5, 1.0, 1.0,
        ]
        w1 = [
            1.0, -2.0, 1.0, 3.0,
            -1.0, 1.0, 2.0, 1.0,
            2.0, 0.0, -1.0, 0.5,
        ]
        with TemporaryDirectory() as tmp:
            base = _write_model(Path(tmp) / "base", {"l0.down": ([3, 4], w0), "l1.down": ([3, 4], w1)})
            spec = {
                "targets": [
                    {"tensor": "l0.down", "alpha": 1.0},
                    {"tensor": "l1.down", "alpha": 0.5},
                ],
                "directions": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                "axis": "cols",
                "activations_by_tensor": {
                    "l1.down": [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]],
                },
                "hypothesis": "Remove 2D subspace with layer schedule and null-space guard on l1.",
            }
            spec_path = Path(tmp) / "gab_spec.json"
            checkpoint.write_json(spec_path, spec)
            p_dir = Path(tmp) / "gab_patch"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main(["gabliterate", str(base), "--spec", str(spec_path), "--output", str(p_dir)])
            self.assertEqual(rc, 0)
            res = json.loads(buf.getvalue())
            t0, t1 = res["report"]["tensors"]
            self.assertLess(t0["subspace_alignment_after"], 1e-5)
            self.assertTrue(t1["nullspace_guarded"])
            self.assertLess(t1["preservation_drift"]["frobenius"], 1e-5)

            edited = Path(tmp) / "edited"
            checkpoint.export_patch(base, p_dir, edited)
            restored = Path(tmp) / "restored"
            checkpoint.export_patch(edited, p_dir, restored, reverse=True)
            self.assertEqual(checkpoint.fingerprint(restored), checkpoint.fingerprint(base))


class TestGraftAndPipeline(unittest.TestCase):
    def test_diff_to_lora_apply_transplant_and_ties_cli(self):
        w_base = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        # Rank-1 delta: u=[2, 0, -1], v=[1, 1, 0]
        w_d1 = [3.0, 2.0, 0.0, 0.0, 1.0, 0.0, -1.0, -1.0, 1.0]
        w_d2 = [3.0, 2.0, 0.0, 0.0, 1.0, 0.0, -1.0, -1.0, 1.0]
        # Dissenter at (0, 0): -1.0 delta instead of +2.0
        w_d3 = [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]

        with TemporaryDirectory() as tmp:
            base = _write_model(Path(tmp) / "base", {"w": ([3, 3], w_base)})
            d1 = _write_model(Path(tmp) / "d1", {"w": ([3, 3], w_d1)})
            d2 = _write_model(Path(tmp) / "d2", {"w": ([3, 3], w_d2)})
            d3 = _write_model(Path(tmp) / "d3", {"w": ([3, 3], w_d3)})

            # 1. diff-to-lora + apply-lora
            lora_dir = Path(tmp) / "lora"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main(["graft", "diff-to-lora", str(base), str(d1), "--rank", "1", "--output", str(lora_dir)])
            self.assertEqual(rc, 0)
            lcfg = json.loads(buf.getvalue())
            self.assertGreater(lcfg["tensors"][0]["energy_retained"], 0.9999)

            lora_patch = Path(tmp) / "lora_patch"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main(["graft", "apply-lora", str(base), "--lora", str(lora_dir), "--output", str(lora_patch)])
            self.assertEqual(rc, 0)
            ed_lora = Path(tmp) / "ed_lora"
            checkpoint.export_patch(base, lora_patch, ed_lora)
            vals = checkpoint.unpack(checkpoint.tensor_bytes(ed_lora, "w"), "F32")
            for a, b in zip(vals, w_d1):
                self.assertAlmostEqual(a, b, places=4)

            # 2. transplant (alpha=0.5)
            tr_patch = Path(tmp) / "tr_patch"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main(["graft", "transplant", str(base), str(d1), "--tensors", "w", "--alpha", "0.5", "--output", str(tr_patch)])
            self.assertEqual(rc, 0)
            ed_tr = Path(tmp) / "ed_tr"
            checkpoint.export_patch(base, tr_patch, ed_tr)
            vals_tr = checkpoint.unpack(checkpoint.tensor_bytes(ed_tr, "w"), "F32")
            self.assertAlmostEqual(vals_tr[0], 2.0, places=5)  # 0.5*1 + 0.5*3 = 2.0

            # 3. ties-merge (d1, d2 agree on +2.0 at index 0; d3 has -1.0 -> sign elected is +, merged delta = +2.0)
            ties_patch = Path(tmp) / "ties_patch"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main([
                    "graft", "ties-merge", str(base),
                    "--donors", str(d1), str(d2), str(d3),
                    "--density", "0.5", "--scale", "1.0", "--output", str(ties_patch),
                ])
            self.assertEqual(rc, 0)
            ed_ties = Path(tmp) / "ed_ties"
            checkpoint.export_patch(base, ties_patch, ed_ties)
            vals_ties = checkpoint.unpack(checkpoint.tensor_bytes(ed_ties, "w"), "F32")
            self.assertAlmostEqual(vals_ties[0], 3.0, places=5)  # 1.0 + 2.0

            # Exact rollback of TIES patch
            rest_ties = Path(tmp) / "rest_ties"
            checkpoint.export_patch(ed_ties, ties_patch, rest_ties, reverse=True)
            self.assertEqual(checkpoint.fingerprint(rest_ties), checkpoint.fingerprint(base))

    def test_declarative_wsp_pipeline_cli(self):
        w = [
            4.0, 2.0, 1.0, 0.5,
            1.0, 3.0, -1.0, 2.0,
            -0.5, 1.0, 2.0, -1.0,
        ]
        with TemporaryDirectory() as tmp:
            base = _write_model(Path(tmp) / "base", {"w": ([3, 4], w)})
            spec = {
                "source_sha256": checkpoint.fingerprint(base)["sha256"],
                "hypothesis": "Multi-step WSP pipeline: subtract direction, spectral clamp, null-space guard.",
                "steps": [
                    {"op": "subtract_direction", "tensor": "w", "columns": [2, 3], "vector": [1.0, 0.0, 0.0], "alpha": 0.5},
                    {"op": "project_out_subspace", "tensor": "w", "directions": [[0.0, 1.0, 0.0]], "alpha": 0.5, "axis": "cols"},
                    {"op": "spectral_clamp", "tensor": "w", "max_sv": 4.0},
                    {"op": "nullspace_project", "tensor": "w", "activations": [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], "side": "right"},
                ],
            }
            spec_path = Path(tmp) / "pipe.json"
            checkpoint.write_json(spec_path, spec)
            p_dir = Path(tmp) / "pipe_patch"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main(["pipeline", "run", str(base), "--spec", str(spec_path), "--output", str(p_dir)])
            self.assertEqual(rc, 0)
            res = json.loads(buf.getvalue())
            self.assertEqual(res["report"]["steps_executed"], 4)
            # Final null-space step guarantees ~0 drift on preserved subspace {e0, e1}
            self.assertLess(res["report"]["steps"][-1]["detail"]["drift_after"], 1e-5)

            edited = Path(tmp) / "edited"
            checkpoint.export_patch(base, p_dir, edited)
            restored = Path(tmp) / "restored"
            checkpoint.export_patch(edited, p_dir, restored, reverse=True)
            self.assertEqual(checkpoint.fingerprint(restored), checkpoint.fingerprint(base))


class TestRomeMergingNMAndSpectralAudit(unittest.TestCase):
    def test_rome_memit_and_alphaedit_memit_cli(self):
        # 2x4 weight matrix W = 0; preserved keys span {e0, e1}, new facts live on {e2, e3}
        w = [0.0] * 8
        with TemporaryDirectory() as tmp:
            base = _write_model(Path(tmp) / "base", {"mlp.down": ([2, 4], w)})
            spec = {
                "tensor": "mlp.down",
                "keys": [[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
                "target_values": [[3.0, -1.0], [0.5, 2.5]],
                "activations": [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]],
                "ridge": 1e-6,
                "hypothesis": "AlphaEdit-MEMIT batch fact insertion with zero preservation drift.",
            }
            spec_path = Path(tmp) / "rome_spec.json"
            checkpoint.write_json(spec_path, spec)
            p_dir = Path(tmp) / "rome_patch"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main(["rome", str(base), "--spec", str(spec_path), "--output", str(p_dir)])
            self.assertEqual(rc, 0)
            res = json.loads(buf.getvalue())
            self.assertLess(res["report"]["recall_error_after"], 1e-4)
            self.assertLess(res["report"]["preservation_drift"]["frobenius"], 1e-6)

            edited = Path(tmp) / "edited"
            checkpoint.export_patch(base, p_dir, edited)
            vals = checkpoint.unpack(checkpoint.tensor_bytes(edited, "mlp.down"), "F32")
            # Columns 2 and 3 must match target_values, columns 0 and 1 must stay 0
            self.assertAlmostEqual(vals[0], 0.0, places=4)
            self.assertAlmostEqual(vals[2], 3.0, places=4)
            self.assertAlmostEqual(vals[4 + 2], -1.0, places=4)
            self.assertAlmostEqual(vals[3], 0.5, places=4)
            self.assertAlmostEqual(vals[4 + 3], 2.5, places=4)

            restored = Path(tmp) / "restored"
            checkpoint.export_patch(edited, p_dir, restored, reverse=True)
            self.assertEqual(checkpoint.fingerprint(restored), checkpoint.fingerprint(base))

    def test_slerp_dare_della_rebasin_and_steer_cli(self):
        with TemporaryDirectory() as tmp:
            # 1. SLERP between orthogonal unit vectors preserves norm = 1.0 at t=0.5
            m_a = _write_model(Path(tmp) / "a", {"w": ([1, 2], [1.0, 0.0])})
            m_b = _write_model(Path(tmp) / "b", {"w": ([1, 2], [0.0, 1.0])})
            p_slerp = Path(tmp) / "p_slerp"
            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(cli.main(["graft", "slerp", str(m_a), str(m_b), "--t", "0.5", "--output", str(p_slerp)]), 0)
            ed_s = Path(tmp) / "ed_slerp"
            checkpoint.export_patch(m_a, p_slerp, ed_s)
            vs = checkpoint.unpack(checkpoint.tensor_bytes(ed_s, "w"), "F32")
            norm_s = (vs[0] ** 2 + vs[1] ** 2) ** 0.5
            self.assertAlmostEqual(norm_s, 1.0, places=4)

            # 2. DARE & DELLA
            base = _write_model(Path(tmp) / "base", {"w": ([2, 4], [0.0] * 8)})
            d1 = _write_model(Path(tmp) / "d1", {"w": ([2, 4], [2.0, 0.1, 3.0, 0.05, -2.0, 0.02, 4.0, -0.01])})
            d2 = _write_model(Path(tmp) / "d2", {"w": ([2, 4], [2.0, -0.1, 3.0, 0.05, -2.0, 0.02, 4.0, 0.01])})
            for subcmd, extra in [
                ("dare", ["--drop-rate", "0.4", "--ties", "--seed", "1"]),
                ("della", ["--density", "0.6", "--epsilon", "0.2", "--seed", "1"]),
            ]:
                p_out = Path(tmp) / ("p_" + subcmd)
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = cli.main(["graft", subcmd, str(base), "--donors", str(d1), str(d2), *extra, "--output", str(p_out)])
                self.assertEqual(rc, 0)
                ed = Path(tmp) / ("ed_" + subcmd)
                checkpoint.export_patch(base, p_out, ed)
                rest = Path(tmp) / ("rest_" + subcmd)
                checkpoint.export_patch(ed, p_out, rest, reverse=True)
                self.assertEqual(checkpoint.fingerprint(rest), checkpoint.fingerprint(base))

            # 3. Git Re-Basin exact permutation recovery
            # Reference 2-layer MLP: W0 (3x2), W1 (2x3)
            r_w0 = [1.0, 0.0, 0.0, 2.0, 3.0, 3.0]
            r_w1 = [1.0, 2.0, 3.0, -1.0, 0.5, 4.0]
            # Permute hidden neurons by [2, 0, 1] -> donor has row0=ref_row2, row1=ref_row0, row2=ref_row1
            d_w0 = [3.0, 3.0, 1.0, 0.0, 0.0, 2.0]
            d_w1 = [3.0, 1.0, 2.0, 4.0, -1.0, 0.5]
            ref = _write_model(Path(tmp) / "ref", {"l0.w": ([3, 2], r_w0), "l1.w": ([2, 3], r_w1)})
            don = _write_model(Path(tmp) / "don", {"l0.w": ([3, 2], d_w0), "l1.w": ([2, 3], d_w1)})
            pairs_path = Path(tmp) / "pairs.json"
            checkpoint.write_json(pairs_path, [{"out_tensor": "l0.w", "in_tensor": "l1.w"}])
            p_rb = Path(tmp) / "p_rb"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main(["graft", "rebasin", str(ref), str(don), "--pairs", str(pairs_path), "--output", str(p_rb)])
            self.assertEqual(rc, 0)
            rb_res = json.loads(buf.getvalue())
            self.assertEqual(rb_res["report"]["pairs"][0]["permutation"], [1, 2, 0])
            ed_rb = Path(tmp) / "ed_rb"
            checkpoint.export_patch(don, p_rb, ed_rb)
            self.assertEqual(checkpoint.unpack(checkpoint.tensor_bytes(ed_rb, "l0.w"), "F32"), r_w0)
            self.assertEqual(checkpoint.unpack(checkpoint.tensor_bytes(ed_rb, "l1.w"), "F32"), r_w1)

            # 4. Contrastive Weight Steering
            pos = _write_model(Path(tmp) / "pos", {"w": ([2, 4], [1.0] * 8)})
            neg = _write_model(Path(tmp) / "neg", {"w": ([2, 4], [-1.0] * 8)})
            p_st = Path(tmp) / "p_steer"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main(["graft", "steer", str(base), "--pos", str(pos), "--neg", str(neg), "--alpha", "0.5", "--output", str(p_st)])
            self.assertEqual(rc, 0)
            ed_st = Path(tmp) / "ed_st"
            checkpoint.export_patch(base, p_st, ed_st)
            vst = checkpoint.unpack(checkpoint.tensor_bytes(ed_st, "w"), "F32")
            self.assertTrue(all(abs(x - 1.0) < 1e-5 for x in vst))

    def test_nm_wanda_pruning_and_spectral_backdoor_audit_cli(self):
        with TemporaryDirectory() as tmp:
            # 2:4 pruning with Wanda input norms: col 1 has small weight (0.5) but huge input norm (100.0)
            w = [1.0, 0.5, 2.0, 0.1, 0.2, 0.4, 3.0, 1.5]
            base = _write_model(Path(tmp) / "base", {"w": ([2, 4], w)})
            in_norms_path = Path(tmp) / "in_norms.json"
            checkpoint.write_json(in_norms_path, [1.0, 100.0, 1.0, 1.0])
            p_nm = Path(tmp) / "p_nm"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main([
                    "prune", "nm", str(base), "w",
                    "--n", "2", "--m", "4",
                    "--input-norms", str(in_norms_path),
                    "--output", str(p_nm),
                ])
            self.assertEqual(rc, 0)
            ed_nm = Path(tmp) / "ed_nm"
            checkpoint.export_patch(base, p_nm, ed_nm)
            vnm = checkpoint.unpack(checkpoint.tensor_bytes(ed_nm, "w"), "F32")
            # Row 0: col 1 (0.5*100=50) and col 2 (2.0*1=2) kept; col 0 and col 3 zeroed!
            self.assertEqual(vnm[0], 0.0)
            self.assertAlmostEqual(vnm[1], 0.5, places=5)
            self.assertAlmostEqual(vnm[2], 2.0, places=5)
            self.assertEqual(vnm[3], 0.0)

            # Spectral backdoor / anomaly audit: clean identity passes (exit 0), rank-1 spike fails (exit 1)
            clean = _write_model(Path(tmp) / "clean", {"w": ([3, 3], [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0])})
            trojan = _write_model(Path(tmp) / "trojan", {"w": ([3, 3], [100.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0])})
            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(cli.main(["analyze", "audit-spectral", str(clean)]), 0)
            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc_troj = cli.main(["analyze", "audit-spectral", str(trojan)])
            self.assertEqual(rc_troj, 1)
            ares = json.loads(buf2.getvalue())
            self.assertIn("w", ares["flagged_tensors"])
            self.assertIn("high_rank1_concentration", ares["tensors"][0]["flags"])

    def test_equiv_fold_norm_smooth_overlap_and_tsv_merge_cli(self):
        with TemporaryDirectory() as tmp:
            # 1. Exact RMSNorm gain folding: y = W @ (gamma * x) == (W * gamma) @ (1 * x)
            gamma = [2.0, 0.5, -3.0]
            w = [1.0, 2.0, 1.0, -1.0, 4.0, 2.0]  # 2x3
            base = _write_model(Path(tmp) / "base_eq", {"norm.weight": ([3], gamma), "proj.weight": ([2, 3], w)})
            p_fold = Path(tmp) / "p_fold"
            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(cli.main([
                    "equiv", "fold-norm", str(base),
                    "--norm", "norm.weight", "--linears", "proj.weight", "--output", str(p_fold),
                ]), 0)
            ed_f = Path(tmp) / "ed_fold"
            checkpoint.export_patch(base, p_fold, ed_f)
            g_new = checkpoint.unpack(checkpoint.tensor_bytes(ed_f, "norm.weight"), "F32")
            w_new = checkpoint.unpack(checkpoint.tensor_bytes(ed_f, "proj.weight"), "F32")
            self.assertEqual(g_new, [1.0, 1.0, 1.0])
            x = [1.5, -2.0, 0.7]
            for r in range(2):
                y_before = sum(w[r * 3 + c] * gamma[c] * x[c] for c in range(3))
                y_after = sum(w_new[r * 3 + c] * g_new[c] * x[c] for c in range(3))
                self.assertAlmostEqual(y_before, y_after, places=5)
            # Exact rollback
            rest_f = Path(tmp) / "rest_fold"
            checkpoint.export_patch(ed_f, p_fold, rest_f, reverse=True)
            self.assertEqual(checkpoint.fingerprint(rest_f), checkpoint.fingerprint(base))

            # 2. SmoothQuant equivalence scaling
            scales_path = Path(tmp) / "scales.json"
            checkpoint.write_json(scales_path, [4.0, 0.25, 2.0])
            p_sm = Path(tmp) / "p_smooth"
            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(cli.main([
                    "equiv", "smooth", str(base),
                    "--prev", "norm.weight", "--next", "proj.weight",
                    "--scales", str(scales_path), "--output", str(p_sm),
                ]), 0)
            ed_s = Path(tmp) / "ed_smooth"
            checkpoint.export_patch(base, p_sm, ed_s)
            g_sm = checkpoint.unpack(checkpoint.tensor_bytes(ed_s, "norm.weight"), "F32")
            w_sm = checkpoint.unpack(checkpoint.tensor_bytes(ed_s, "proj.weight"), "F32")
            for r in range(2):
                y_before = sum(w[r * 3 + c] * gamma[c] * x[c] for c in range(3))
                y_after = sum(w_sm[r * 3 + c] * g_sm[c] * x[c] for c in range(3))
                self.assertAlmostEqual(y_before, y_after, places=5)

            # 3. Task-vector overlap & TSV-Merge
            b0 = _write_model(Path(tmp) / "b0", {"w": ([4, 4], [0.0] * 16)})
            # Orthogonal rank-1 donors: d1 on (0,0), d2 on (1,1) -> 0 overlap!
            d1_w = [0.0] * 16; d1_w[0] = 3.0
            d2_w = [0.0] * 16; d2_w[5] = 2.0
            d1 = _write_model(Path(tmp) / "td1", {"w": ([4, 4], d1_w)})
            d2 = _write_model(Path(tmp) / "td2", {"w": ([4, 4], d2_w)})
            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(cli.main(["analyze", "overlap", str(b0), "--donors", str(d1), str(d2), "--rank", "1"]), 0)
            ov = json.loads(buf.getvalue())
            pair = ov["tensors"][0]["pairs"][0]
            self.assertAlmostEqual(pair["cosine_similarity"], 0.0, places=5)
            self.assertAlmostEqual(pair["left_subspace_overlap"], 0.0, places=5)

            p_tsv = Path(tmp) / "p_tsv"
            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(cli.main(["graft", "tsv-merge", str(b0), "--donors", str(d1), str(d2), "--rank", "2", "--output", str(p_tsv)]), 0)
            ed_tsv = Path(tmp) / "ed_tsv"
            checkpoint.export_patch(b0, p_tsv, ed_tsv)
            v_tsv = checkpoint.unpack(checkpoint.tensor_bytes(ed_tsv, "w"), "F32")
            self.assertAlmostEqual(abs(v_tsv[0]), 3.0, places=4)
            self.assertAlmostEqual(abs(v_tsv[5]), 2.0, places=4)
            rest_tsv = Path(tmp) / "rest_tsv"
            checkpoint.export_patch(ed_tsv, p_tsv, rest_tsv, reverse=True)
            self.assertEqual(checkpoint.fingerprint(rest_tsv), checkpoint.fingerprint(b0))

    def test_randomized_svd_blocks_extract_quant_schemas_doctor_and_viz(self):
        from nogd import doctor, quant_wsp, schema_docs

        # 1. Randomized SVD matches exact top-2 singular values on a 12x10 rank-2 matrix
        mat = [[0.0] * 10 for _ in range(12)]
        for i in range(12):
            mat[i][0] = 5.0 * (1.0 if i % 2 == 0 else -1.0) / (12 ** 0.5)
            mat[i][1] = 3.0 * (1.0 if i < 6 else -1.0) / (12 ** 0.5)
        u, s, vt = spectral.randomized_svd(mat, rank=2, oversample=4, n_iter=2, seed=0)
        self.assertAlmostEqual(s[0], 5.0, places=3)
        self.assertAlmostEqual(s[1], 3.0, places=3)
        rebuilt = spectral.reconstruct_svd(u, s, vt)
        for r in range(12):
            for c in range(10):
                self.assertAlmostEqual(rebuilt[r][c], mat[r][c], places=3)

        with TemporaryDirectory() as tmp:
            # 2. blocks extract {direction, activations, wanda-norms} on JSON panel
            panel_path = Path(tmp) / "panel.json"
            checkpoint.write_json(panel_path, {
                "entries": {
                    "pos1": {"h": [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]]},
                    "pos2": {"h": [[0.0, 0.0, 0.0], [4.0, 0.0, 0.0]]},
                    "neg1": {"h": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]},
                }
            })
            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(cli.main([
                    "blocks", "extract", "direction", str(panel_path),
                    "--array", "h", "--pos", "pos1", "pos2", "--neg", "neg1",
                ]), 0)
            d_out = json.loads(buf.getvalue())
            self.assertAlmostEqual(d_out["vector"][0], 1.0, places=5)
            self.assertAlmostEqual(d_out["raw_l2_norm"], 3.0, places=5)

            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(cli.main([
                    "blocks", "extract", "activations", str(panel_path),
                    "--array", "h", "--entries", "pos1", "neg1",
                ]), 0)
            self.assertEqual(json.loads(buf.getvalue())["samples"], 2)

            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(cli.main([
                    "blocks", "extract", "wanda-norms", str(panel_path),
                    "--array", "h", "--entries", "pos1", "pos2",
                ]), 0)
            w_out = json.loads(buf.getvalue())
            self.assertAlmostEqual(w_out["input_norms"][0], (4.0 + 16.0) ** 0.5, places=5)

            # 3. Quantized FP8 E4M3FN WSP inspect + edit + apply + revert
            q_dir = Path(tmp) / "fp8_model"
            q_dir.mkdir()
            raw_fp8 = bytes([quant_wsp.encode_fp8_e4m3fn(v) for v in [4.0, 2.0, 0.0, 0.0, 2.0, 4.0]])
            header = {"q.weight": {"dtype": "F8_E4M3FN", "shape": [2, 3], "data_offsets": [0, len(raw_fp8)]}}
            rh = json.dumps(header, separators=(",", ":")).encode()
            rh += b" " * (-len(rh) % 8)
            (q_dir / "model.safetensors").write_bytes(struct.pack("<Q", len(rh)) + rh + raw_fp8)
            checkpoint.write_json(q_dir / "config.json", {"model_type": "test_fp8", "quantization_config": {"quant_method": "fp8"}})

            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(cli.main(["quant", "inspect", str(q_dir), "q.weight"]), 0)
            q_insp = json.loads(buf.getvalue())
            self.assertEqual(q_insp["dtype"], "F8_E4M3FN")
            self.assertGreater(q_insp["frobenius_norm"], 5.0)

            qspec = Path(tmp) / "qspec.json"
            checkpoint.write_json(qspec, {"op": "subtract_direction", "vector": [1.0, 0.0], "columns": [0], "alpha": 2.0})
            qp_dir = Path(tmp) / "q_patch"
            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(cli.main(["quant", "edit", str(q_dir), "q.weight", "--spec", str(qspec), "--output", str(qp_dir)]), 0)
            # Apply and revert via standard checkpoint.export_patch (same as `nogd apply` / `nogd revert`)
            q_ed = Path(tmp) / "q_ed"
            checkpoint.export_patch(q_dir, qp_dir, q_ed)
            q_rest = Path(tmp) / "q_rest"
            checkpoint.export_patch(q_ed, qp_dir, q_rest, reverse=True)
            self.assertEqual(checkpoint.fingerprint(q_rest), checkpoint.fingerprint(q_dir))

            # 4. Schema registry + doctor WSP backend + circuit-viz HTML
            reg = schema_docs.registry()
            for key in ("circuit", "hybrid", "assoc", "budget", "lora", "pipeline", "rome", "gabliteration", "spectral", "es", "quant-patch"):
                self.assertIn(key, reg)
            env_checks = doctor.environment()
            self.assertTrue(any(c["check"] == "wsp backend" for c in env_checks))

            loop_dir = Path(tmp) / "loop_viz"
            from nogd.audit import looped_demo
            looped_demo(loop_dir)
            viz_html = Path(tmp) / "loop.html"
            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(cli.main(["circuit-viz", str(loop_dir / "net"), "--output", str(viz_html)]), 0)
            self.assertTrue(viz_html.is_file())
            self.assertIn("nogd.circuit.v1", viz_html.read_text())


if __name__ == "__main__":
    unittest.main()
