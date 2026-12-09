"""CPU unit tests for eval_chr4_seggate.py filtering, parity guard, and gene removal audit."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import _dag_cache_utils as CU  # noqa: E402
import eval_chr4_seggate as ECS  # noqa: E402
import step4_core as S4  # noqa: E402


class TestChr4Seggate(unittest.TestCase):
    def test_gffcompare_summary_only_uses_current_successful_stats(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ref = tmp / "ref.gff3"
            ref.write_text(
                "Chr4\tTest\tmRNA\t101\t190\t.\t+\t.\tID=ref\n"
                "Chr4\tTest\tCDS\t101\t190\t.\t+\t0\tParent=ref\n"
            )
            out_dir = tmp / "out"
            tile = {"start0": 0, "end0": 600, "is_leftmost": True, "is_rightmost": True}
            arm = {"status": "non-empty-valid", "gsf_v2s": "100|CDS1|190|+|A>CDS1"}
            rows = [{"ev_b2": arm}]

            gffcompare = tmp / "gffcompare"
            gffcompare.write_text(
                "#!/bin/sh\n"
                "case \"$GFFCOMPARE_TEST_MODE\" in\n"
                "  success|failure) printf 'Locus level: 10.0 | 20.0 |\\nMissed loci: 1/9\\nNovel loci: 2/8\\n' > \"$4.stats\" ;;\n"
                "  empty_file) touch \"$4.stats\" ;;\n"
                "esac\n"
                "if [ \"$GFFCOMPARE_TEST_MODE\" = failure ]; then exit 1; fi\n"
            )
            gffcompare.chmod(0o755)

            from unittest.mock import patch

            def evaluate(mode, records, binary):
                with patch.dict("os.environ", GFFCOMPARE_TEST_MODE=mode):
                    summary, _ = ECS.filter_and_reconcile_arm(
                        records, [tile], "Chr4", 600, "ev_b2", 0.0, 50,
                        ref, None, binary, out_dir, "tg_test",
                    )
                return summary

            for mode, records, binary, status in (
                ("skipped", rows, None, "skipped_no_gffcompare"),
                ("empty_prediction", [], str(gffcompare), "empty_prediction"),
                ("failure", rows, str(gffcompare), "error"),
                ("no_file", rows, str(gffcompare), "error"),
                ("empty_file", rows, str(gffcompare), "error"),
            ):
                with self.subTest(mode=mode):
                    success = evaluate("success", rows, str(gffcompare))
                    self.assertEqual(success["gffcompare"]["status"], "ok")
                    self.assertEqual(success["loci_counts"], {
                        "missed_loci": 1, "missed_loci_total": 9, "novel_loci": 2, "novel_loci_total": 8,
                    })
                    self.assertIn("Missed loci: 1/9", (out_dir / "cmp.stats").read_text())
                    current = evaluate(mode, records, binary)
                    self.assertEqual(current["loci_counts"], {})
                    self.assertEqual(current["gffcompare"].get("status"), status)

    def test_filter_reconcile_parity_and_audit(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            ref_cds = p / "ref.cds_only.gff3"
            # Reference gene: 2 exons [101, 145] (45 bp) + [156, 200] (45 bp) = 90 bp (+)
            ref_cds.write_text(
                "##gff-version 3\n"
                "Chr4\tTAIR10\tmRNA\t101\t200\t.\t+\t.\tID=ref_m1;Parent=ref_g1\n"
                "Chr4\tTAIR10\tCDS\t101\t145\t.\t+\t0\tParent=ref_m1\n"
                "Chr4\tTAIR10\tCDS\t156\t200\t.\t+\t0\tParent=ref_m1\n"
            )
            # Tile 0 covers [0, 1200) -> includes TP 2-exon gene [100,145)+[155,200) (p=0.92, 90bp) + low-conf FP gene [400,490) (p=0.22, 90bp)
            # Tile 1 covers [600, 1800) -> only low-conf FP gene [900, 990) (p=0.31, 90bp) -> becomes filtered_empty
            tiles = [
                {"chrom": "Chr4", "chrom_len": 1800, "start0": 0, "end0": 1200, "model_len": 1200, "is_leftmost": True, "is_rightmost": False},
                {"chrom": "Chr4", "chrom_len": 1800, "start0": 600, "end0": 1800, "model_len": 1200, "is_leftmost": False, "is_rightmost": True},
            ]
            gsf0 = "100|CDS1|145|+|A;155|CDS2|200|+|A>CDS1|CDS2<gene>400|CDS1|490|-|A>CDS1"
            gsf1 = "300|CDS1|390|+|A>CDS1"
            scored_rows = [
                {
                    "tile_idx": 0,
                    "ev_b2": {
                        "status": "non-empty-valid",
                        "gsf_v2s": gsf0,
                        "gene_feats": [
                            {"gene_idx": 0, "p_cds_same": 0.92, "p_ig": 0.05, "cds_bp": 90},
                            {"gene_idx": 1, "p_cds_same": 0.22, "p_ig": 0.70, "cds_bp": 90},
                        ],
                    },
                },
                {
                    "tile_idx": 1,
                    "ev_b2": {
                        "status": "non-empty-valid",
                        "gsf_v2s": gsf1,
                        "gene_feats": [
                            {"gene_idx": 0, "p_cds_same": 0.31, "p_ig": 0.65, "cds_bp": 90},
                        ],
                    },
                },
            ]
            # 1) Unfiltered (thr=0.0): all 3 genes survive
            summ0, cands0 = ECS.filter_and_reconcile_arm(
                scored_rows, tiles, "Chr4", 1800, "ev_b2", 0.0, 50,
                ref_cds, None, None, p / "out0", "tg_b2",
            )
            self.assertEqual(summ0["n_pred_genes"], 3)
            self.assertAlmostEqual(summ0["scores"]["cds_bp_f1"], 0.5, places=6)
            exp_path = p / "exp_b2.json"
            exp_path.write_text(json.dumps({"n_pred_genes": 3, "scores": summ0["scores"]}))
            ECS.verify_unfiltered_parity("ev_b2", summ0, exp_path)

            # Mismatch parity must fail cleanly
            exp_bad = p / "exp_bad.json"
            exp_bad.write_text(json.dumps({"n_pred_genes": 2, "scores": summ0["scores"]}))
            with self.assertRaises(RuntimeError):
                ECS.verify_unfiltered_parity("ev_b2", summ0, exp_bad)

            # 2) Frozen filter (thr=0.50): removes both non-Ref FPs, raises cds_bp_f1 to 1.0, marks tile 1 filtered_empty
            summ1, cands1 = ECS.filter_and_reconcile_arm(
                scored_rows, tiles, "Chr4", 1800, "ev_b2", 0.50, 50,
                ref_cds, None, None, p / "out1", "tg_b2_seg050",
            )
            self.assertEqual(summ1["n_pred_genes"], 1)
            self.assertAlmostEqual(summ1["scores"]["cds_bp_f1"], 1.0, places=6)
            self.assertEqual(summ1["tile_status"]["filtered_empty"], 1)
            self.assertEqual(summ1["tile_filter_stats"]["dropped_gene_blocks"], 2)
            self.assertEqual(summ1["gff3_integrity"]["dup_g"], 0)
            self.assertEqual(summ1["gff3_integrity"]["bad_phase"], 0)

            au = ECS.audit_filtered_removed_genes(cands0, cands1, ref_cds, "Chr4", 1800)
            self.assertEqual(au["n_identical_cds_sig"], 1)
            self.assertEqual(au["n_removed"], 2)
            self.assertEqual(au["removed_ref_overlap_tp"], 0)
            self.assertEqual(au["removed_nonref_fp"], 2)

    def test_load_tile_arms_both_schemas(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            b2p = p / "b2.jsonl"
            bsp = p / "base.jsonl"
            b2p.write_text(json.dumps({"tile_idx": 1, "status": "empty", "gsf_v2s": ""}) + "\n" + json.dumps({"tile_idx": 0, "status": "non-empty-valid", "gsf_v2s": "x"}) + "\n")
            bsp.write_text(json.dumps({"tile_idx": 0, "status": "empty", "gsf_v2s": "", "evidence_on": {"status": "non-empty-valid", "gsf_v2s": "y"}}) + "\n")
            arms = ECS.load_tile_arms(b2p, bsp)
            self.assertEqual([r["tile_idx"] for r in arms["ev_b2"]], [0, 1])
            self.assertEqual(arms["ev_base"][0]["gsf_v2s"], "y")

    def test_load_denovo_arms_fixed_and_adaptive(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            fixed = S4.plan_tiles({"Chr4": 2400}, tile_len=1200, stride=600)
            dn_base_p = p / "tiles_progress.jsonl"
            dn_b2_p = p / "b2.jsonl"
            dn_d2_p = p / "d2.jsonl"
            dn_base_p.write_text("\n".join(json.dumps({"tile_idx": i, "status": "non-empty-valid", "gsf_v2s": f"g{i}"}) for i in range(len(fixed))) + "\n")
            dn_b2_p.write_text("\n".join(json.dumps({"tile_idx": i, "ws": t["start0"], "status": "non-empty-valid", "gsf_v2s": f"b{i}"}) for i, t in enumerate(fixed)) + "\n")
            d2_ws = [0, 300, 900, 1200]
            dn_d2_p.write_text("\n".join(json.dumps({"tile_idx": i, "ws": w, "status": "non-empty-valid", "gsf_v2s": f"d{i}"}) for i, w in enumerate(d2_ws)) + "\n")
            arms, tmap = ECS.load_denovo_arms("Chr4", 2400, 1200, fixed, dn_base_p, dn_b2_p, dn_d2_p)
            self.assertEqual(sorted(arms), ["dn_b2", "dn_base", "dn_d2"])
            self.assertEqual([t["start0"] for t in tmap["dn_d2"]], d2_ws)
            self.assertTrue(tmap["dn_d2"][0]["is_leftmost"])
            self.assertTrue(tmap["dn_d2"][-1]["is_rightmost"])

            wg_sum = p / "wg.json"
            sc = {"cds_bp_f1": 0.8, "boundary_f1": 0.7, "interval_f1": 0.6, "cds_tx_exact": 0.2, "intron_chain_exact": 0.2}
            wg_sum.write_text(json.dumps({"reconciled_genes": 12, "scores": {"transgenic_v2": sc}}))
            n_g, got_sc = ECS.extract_expected_metrics(wg_sum, "dn_base")
            self.assertEqual(n_g, 12)
            self.assertEqual(got_sc["cds_bp_f1"], 0.8)

    def test_verify_unfiltered_parity_rejects_none_and_nonfinite(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            base_scores = {
                "cds_bp_f1": 0.8,
                "boundary_f1": 0.7,
                "interval_f1": 0.6,
                "cds_tx_exact": 0.5,
                "intron_chain_exact": 0.4,
            }
            for bad_val in (None, float("nan"), float("inf"), float("-inf")):
                exp_p = p / "exp.json"
                bad_exp = dict(base_scores, intron_chain_exact=None if bad_val is None else 0.4)
                exp_p.write_text(json.dumps({"n_pred_genes": 10, "scores": bad_exp}))
                summ = {"n_pred_genes": 10, "scores": dict(base_scores, intron_chain_exact=bad_val)}
                with self.assertRaises(RuntimeError, msg=f"Should reject {bad_val!r}"):
                    ECS.verify_unfiltered_parity("ev_b2", summ, exp_p)

    def test_score_arms_encoder_only_cache_provenance_and_fail_closed(self):
        import argparse
        import types
        from unittest import mock
        import numpy as np

        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            ckpt = p / "ckpt.pt"
            base_ckpt = p / "base.pt"
            e22 = p / "e22.safetensors"
            cfg_p = p / "cfg.json"
            fa_p = p / "chr4.fa"
            ev_p = p / "ev.npz"
            for f in (ckpt, base_ckpt, e22, cfg_p, fa_p):
                f.write_text(f.name)
            np.savez(ev_p, rns=np.array([], dtype=np.int64))

            args = argparse.Namespace(
                ckpt=str(ckpt),
                base_v2_ckpt=str(base_ckpt),
                e22_safetensors=str(e22),
                config=str(cfg_p),
                fasta=str(fa_p),
                genome_ev=str(ev_p),
                chrom="Chr4",
                overwrite_cache=False,
            )
            tiles = [{"chrom": "Chr4", "chrom_len": 120, "start0": 0, "end0": 120, "model_len": 120, "is_leftmost": True, "is_rightmost": True}]
            arms_tiles = {"ev_b2": [{"tile_idx": 0, "status": "empty", "gsf_v2s": ""}]}
            tiles_by_arm = {"ev_b2": tiles}
            out_dir = p / "out"
            out_dir.mkdir()

            # 1) Unverified legacy cache without meta.json must NOT be reused or stamped when missing_ev fails closed.
            (out_dir / "scored_ev_b2.jsonl").write_text(json.dumps({"tile_idx": 0, "ws": 0, "we": 120, "ev_b2": {"status": "empty", "gsf_v2s": "LEGACY"}}) + "\n")
            args_missing_ev = argparse.Namespace(**{**vars(args), "genome_ev": str(p / "missing_ev.npz")})
            with self.assertRaises(FileNotFoundError):
                ECS.score_arms_encoder_only(args_missing_ev, "A" * 120, arms_tiles, tiles_by_arm, False, out_dir)
            self.assertFalse((out_dir / "scored_ev.meta.json").is_file())

            # 2) Build with mocked encoder; verify meta.json is NOT written if encoding fails mid-run, and IS written after full completion.
            setup_calls = []

            class _FakeArr:
                def __init__(self, arr):
                    self.arr = arr

                def __getitem__(self, item):
                    return _FakeArr(self.arr[item])

                def float(self):
                    return self

                def cpu(self):
                    return self

                def numpy(self):
                    return self.arr

            class _FakeEv:
                def has_rn(self, rn):
                    return False

                def resolve_tile_rn(self, *a):
                    return None

                def close(self):
                    pass

            class _FakeTorch:
                @staticmethod
                def softmax(x, dim=-1):
                    return x

                class cuda:
                    @staticmethod
                    def empty_cache():
                        pass

            def _fake_setup(_args):
                setup_calls.append(1)
                return object(), {"b6_dataset": None, "rt": None, "enc_tok": None, "device": "cpu", "rb": None}

            fake_p4 = types.ModuleType("step4_pipeline")
            fake_p4.build_window_batch = lambda *a, **k: ({}, "")
            fake_p4.encode_window_features = lambda *a, **k: {
                "seg_logits": _FakeArr(np.full((1, 120, 11), 0.1, dtype=np.float32)),
                "bnd_logits": _FakeArr(np.full((1, 120, 11), 0.1, dtype=np.float32)),
            }

            with mock.patch.dict(sys.modules, {"torch": _FakeTorch(), "step4_pipeline": fake_p4}):
                with mock.patch.object(ECS.ED, "setup_model_and_ctx", side_effect=_fake_setup), \
                     mock.patch.object(ECS.S4, "EvidenceLookup", return_value=_FakeEv()), \
                     mock.patch.object(ECS.ED, "compute_gene_seg_features", return_value=[]):
                    # Legacy file without meta.json must trigger full rebuild (setup_calls == 1)!
                    res1 = ECS.score_arms_encoder_only(args, "A" * 120, arms_tiles, tiles_by_arm, False, out_dir)
                    self.assertEqual(len(setup_calls), 1)
                    self.assertEqual(res1["ev_b2"][0]["ev_b2"]["gsf_v2s"], "")
                    self.assertTrue((out_dir / "scored_ev.meta.json").is_file())

                    # Re-running with matching provenance reuses cache without invoking model setup!
                    res2 = ECS.score_arms_encoder_only(args, "A" * 120, arms_tiles, tiles_by_arm, False, out_dir)
                    self.assertEqual(len(setup_calls), 1)
                    self.assertEqual(res2["ev_b2"][0]["ev_b2"]["gsf_v2s"], "")

                    # Mutating e22_safetensors invalidates meta.json and rebuilds!
                    e22.write_text("e22-v2")
                    ECS.score_arms_encoder_only(args, "A" * 120, arms_tiles, tiles_by_arm, False, out_dir)
                    self.assertEqual(len(setup_calls), 2)

                    # Mid-build crash must remove stale meta.json and NOT write new meta.json!
                    fa_p.write_text("changed-fasta")
                    with mock.patch.object(fake_p4, "encode_window_features", side_effect=RuntimeError("boom")):
                        with self.assertRaises(RuntimeError):
                            ECS.score_arms_encoder_only(args, "A" * 120, arms_tiles, tiles_by_arm, False, out_dir)
                    self.assertFalse((out_dir / "scored_ev.meta.json").is_file())


if __name__ == "__main__":
    unittest.main()
