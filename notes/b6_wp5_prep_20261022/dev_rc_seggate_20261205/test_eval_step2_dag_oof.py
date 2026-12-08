"""CPU unit tests for eval_step2_dag_oof.py (reconciliation parity, test-block subsetting, ORF/fusion audit)."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_chr4_seggate as EC  # noqa: E402
import eval_step2_dag_oof as EO  # noqa: E402
import step2_dag_decoder as SD  # noqa: E402
import test_step2_dag_decoder as TSD  # noqa: E402


class TestEvalStep2DagOof(unittest.TestCase):
    def test_dag_gene_feats_reconcile_and_audit(self):
        seq = ["C"] * 4500
        g1_e1 = "ATG" + "GCC" * 29  # [1200..1290)
        g1_e2 = "GCT" * 29 + "TAA"  # [1350..1440)
        g2_s = "ATG" + "GCC" * 28 + "TGA"  # [3100..3190)
        seq[1200:1290] = list(g1_e1)
        seq[1290:1292] = list("GT")
        seq[1348:1350] = list("AG")
        seq[1350:1440] = list(g1_e2)
        seq[3100:3190] = list(g2_s)
        dna = "".join(seq)

        sl, bl = TSD._paint_synthetic_signals(len(dna), [("+", [(1200, 1290), (1350, 1440)]), ("+", [(3100, 3190)])])
        cfg = SD.DagConfig(gene_open_pen=2.0, min_cds_bp=40)
        gsf, gf = SD.decode_window_dag(dna, sl, bl, cfg)
        self.assertEqual(len(gf), 2)
        for g in gf:
            self.assertIn("p_ig", g)
            self.assertIn("cds_bp", g)
            self.assertGreaterEqual(g["p_cds_same"], 0.9)

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ref_gff = tmp / "ref.cds.gff3"
            ref_gff.write_text(
                "##gff-version 3\n"
                "Chr4\tRef\tgene\t1201\t1440\t.\t+\t.\tID=g1\n"
                "Chr4\tRef\tmRNA\t1201\t1440\t.\t+\t.\tID=g1.t1;Parent=g1\n"
                "Chr4\tRef\tCDS\t1201\t1290\t.\t+\t0\tID=c1;Parent=g1.t1\n"
                "Chr4\tRef\tCDS\t1351\t1440\t.\t+\t0\tID=c2;Parent=g1.t1\n"
                "Chr4\tRef\tgene\t3101\t3190\t.\t+\t.\tID=g2\n"
                "Chr4\tRef\tmRNA\t3101\t3190\t.\t+\t.\tID=g2.t1;Parent=g2\n"
                "Chr4\tRef\tCDS\t3101\t3190\t.\t+\t0\tID=c3;Parent=g2.t1\n"
            )
            tiles = [{"chrom": "Chr4", "chrom_len": 4500, "start0": 0, "end0": 4500, "model_len": 4500, "is_leftmost": True, "is_rightmost": True}]
            rows = [{"tile_idx": 0, "ws": 0, "we": 4500, "dag_de_novo": {"status": "non-empty-valid", "gsf_v2s": gsf, "gene_feats": gf}}]
            summ, _ = EC.filter_and_reconcile_arm(
                scored_rows=rows,
                tiles=tiles,
                chrom="Chr4",
                clen=4500,
                arm_key="dag_de_novo",
                min_p_cds_same=0.50,
                edge_margin=100,
                ref_cds=ref_gff,
                helixer_gff=None,
                gffcompare_bin=None,
                out_dir=tmp / "arm",
                source_label="dag_dn",
            )
            self.assertEqual(summ["n_pred_genes"], 2)
            self.assertAlmostEqual(summ["scores"]["cds_tx_exact"], 1.0, places=6)
            sub_gff = tmp / "sub.gff3"
            n_sub = EO.subset_gff3_by_span(tmp / "arm" / "pred.cds_only.gff3", sub_gff, "Chr4", 1000, 2000)
            self.assertEqual(n_sub, 1)
            au = EO.audit_gff_orf_fusions_and_exact(dna, ref_gff, tmp / "arm" / "pred.cds_only.gff3", "Chr4")
            self.assertEqual(au, {"n_tx": 2, "n_int_stop_tx": 0, "n_fused_tx": 0, "n_fused_ref_genes": 0, "exact_ref_genes": 2, "n_ref_genes": 2})

            # Verify bundle subgroup scoring and eval_dag_on_dev work without an explicit window_len key.
            import json
            import numpy as np
            croot = tmp / "cache"
            for m in ("de_novo", "evidence_on"):
                (croot / m).mkdir(parents=True, exist_ok=True)
                np.savez(croot / m / "rn_42.npz", seg_logits=sl.astype(np.float16), bnd_logits=bl.astype(np.float16))
            b_jsonl = tmp / "bundle.jsonl"
            b_jsonl.write_text(json.dumps({"rn": 42, "locus_id": "loc42", "species": "Osativa", "n_chains": 2, "tracks_nonzero_bp": 500, "sequence": dna, "gff": gsf}) + "\n")
            rep = SD.eval_dag_on_dev(croot, b_jsonl, tmp / "missing_hel.gff3", tmp / "out.json", cfg, benchmark_label="Synthetic")
            self.assertAlmostEqual(rep["modes"]["de_novo"]["tiers"]["all"]["tx_f1"], 1.0, places=6)
            sub = EO.score_bundle_subgroups(croot, b_jsonl, tmp / "missing_hel.gff3", cfg, benchmark_label="Synthetic")
            self.assertIn("ev:with_chains", sub["groups"])
            self.assertIn("sp:Osativa", sub["groups"])
            self.assertAlmostEqual(sub["groups"]["sp:Osativa"]["evidence_on"]["tx_f1"], 1.0, places=6)

            # Verify per-mode config mapping works in both eval_dag_on_dev and score_bundle_subgroups.
            import dataclasses
            ev_strict = dataclasses.replace(cfg, max_p_ig=0.10)
            rep_map = SD.eval_dag_on_dev(
                croot, b_jsonl, tmp / "missing_hel.gff3", tmp / "out_map.json",
                {"de_novo": cfg, "evidence_on": ev_strict}, benchmark_label="SyntheticMap",
            )
            self.assertEqual(rep_map["config"]["evidence_on"]["max_p_ig"], 0.10)
            sub_map = EO.score_bundle_subgroups(
                croot, b_jsonl, tmp / "missing_hel.gff3",
                {"de_novo": cfg, "evidence_on": ev_strict}, benchmark_label="SyntheticMap",
            )
            self.assertAlmostEqual(sub_map["groups"]["sp:Osativa"]["evidence_on"]["tx_f1"], 1.0, places=6)

            # Verify stale-cache provenance meta check detects checkpoint/config changes and overwrite flag.
            meta_p = tmp / "cache" / "meta.json"
            expected = {"ckpt_sha256": "aaa", "config": {"cand_per_mb": 1500}}
            EO._write_cache_meta(meta_p, expected)
            ok, reason = EO._check_cache_meta(meta_p, expected)
            self.assertTrue(ok)
            self.assertEqual(reason, "ok")
            ok_stale, reason_stale = EO._check_cache_meta(meta_p, {"ckpt_sha256": "bbb", "config": {"cand_per_mb": 1500}})
            self.assertFalse(ok_stale)
            self.assertEqual(reason_stale, "stale:ckpt_sha256")
            ok_ow, reason_ow = EO._check_cache_meta(meta_p, expected, overwrite=True)
            self.assertFalse(ok_ow)
            self.assertEqual(reason_ow, "overwrite_requested")


if __name__ == "__main__":
    unittest.main()
