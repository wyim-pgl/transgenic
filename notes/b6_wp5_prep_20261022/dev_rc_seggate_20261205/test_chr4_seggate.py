"""CPU unit tests for eval_chr4_seggate.py filtering, parity guard, and gene removal audit."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_chr4_seggate as ECS  # noqa: E402
import step4_core as S4  # noqa: E402


class TestChr4Seggate(unittest.TestCase):
    def test_filter_reconcile_parity_and_audit(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            ref_cds = p / "ref.cds_only.gff3"
            # Reference gene only at [101, 200] (+)
            ref_cds.write_text(
                "##gff-version 3\n"
                "Chr4\tTAIR10\tmRNA\t101\t200\t.\t+\t.\tID=ref_m1;Parent=ref_g1\n"
                "Chr4\tTAIR10\tCDS\t101\t200\t.\t+\t0\tParent=ref_m1\n"
            )
            # Tile 0 covers [0, 1200) -> includes TP gene [100, 200] (p=0.92) + low-conf FP gene [400, 500] (p=0.22)
            # Tile 1 covers [600, 1800) -> only low-conf FP gene [900, 1000] (p=0.31) -> becomes filtered_empty
            tiles = [
                {"chrom": "Chr4", "chrom_len": 1800, "start0": 0, "end0": 1200, "model_len": 1200, "is_leftmost": True, "is_rightmost": False},
                {"chrom": "Chr4", "chrom_len": 1800, "start0": 600, "end0": 1800, "model_len": 1200, "is_leftmost": False, "is_rightmost": True},
            ]
            gsf0 = "100|CDS1|200|+|A>CDS1<gene>400|CDS1|500|-|A>CDS1"
            gsf1 = "300|CDS1|400|+|A>CDS1"
            scored_rows = [
                {
                    "tile_idx": 0,
                    "ev_b2": {
                        "status": "non-empty-valid",
                        "gsf_v2s": gsf0,
                        "gene_feats": [
                            {"gene_idx": 0, "p_cds_same": 0.92, "p_ig": 0.05, "cds_bp": 100},
                            {"gene_idx": 1, "p_cds_same": 0.22, "p_ig": 0.70, "cds_bp": 100},
                        ],
                    },
                },
                {
                    "tile_idx": 1,
                    "ev_b2": {
                        "status": "non-empty-valid",
                        "gsf_v2s": gsf1,
                        "gene_feats": [
                            {"gene_idx": 0, "p_cds_same": 0.31, "p_ig": 0.65, "cds_bp": 100},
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


if __name__ == "__main__":
    unittest.main()
