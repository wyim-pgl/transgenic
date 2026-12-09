"""CPU unit tests for eval_step2_dag_oof.py (reconciliation parity, test-block subsetting, ORF/fusion audit)."""
from __future__ import annotations

import sys
import tempfile
import tracemalloc
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import _dag_cache_utils as CU  # noqa: E402
import eval_chr4_seggate as EC  # noqa: E402
import eval_step2_dag_oof as EO  # noqa: E402
import step2_dag_decoder as SD  # noqa: E402
import test_step2_dag_decoder as TSD  # noqa: E402


class TestEvalStep2DagOof(unittest.TestCase):
    def test_test_block_base_f1_clips_all_cds_to_span_union(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ref = tmp / "ref.gff3"
            pred = tmp / "pred.gff3"
            ref_test = tmp / "ref_test.gff3"
            match = (
                "Chr5\tTest\tmRNA\t11\t61\t.\t+\t.\tID=match\n"
                "Chr5\tTest\tCDS\t11\t61\t.\t+\t0\tParent=match\n"
            )
            ref.write_text(match + (
                "Chr5\tTest\tmRNA\t106\t125\t.\t+\t.\tID=ref_cross\n"
                "Chr5\tTest\tCDS\t106\t125\t.\t+\t0\tParent=ref_cross\n"
            ))
            pred.write_text(match + (
                "Chr5\tTest\tmRNA\t90\t135\t.\t+\t.\tID=pred_cross\n"
                "Chr5\tTest\tCDS\t90\t135\t.\t+\t0\tParent=pred_cross\n"
            ))
            spans = [(120, 140), (90, 110), (0, 100)]
            self.assertEqual(EO.subset_gff3_by_spans(ref, ref_test, "Chr5", spans), 1)
            result = EO.audit_external_chrom_gff3(
                "A" * 150, ref, pred, "Chr5", [], spans, ref_test, tmp / "out",
            )["test_block_scores"]

            # The crossing CDS adds 10 true-positive bases and 36 predicted bases.
            self.assertAlmostEqual(result["cds_bp_f1"], 2 * 61 / (61 + 87))
            self.assertEqual(result["cds_tx_exact"], 1.0)
            self.assertEqual(result["boundary_f1"], 1.0)
            self.assertEqual(result["interval_f1"], 1.0)
            self.assertEqual(result["n_pred_tx"], 1)

    def test_whole_genome_base_f1_matches_per_base_sets(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ref, pred, empty = (tmp / name for name in ("ref.gff3", "pred.gff3", "empty.gff3"))
            ref_cds = {("Chr4", "+", 0, 10), ("Chr4", "+", 5, 16), ("Chr4", "-", 3, 7), ("Chr5", "+", 1, 5)}
            pred_cds = {("Chr4", "+", 1, 3), ("Chr4", "+", 3, 12), ("Chr4", "-", 4, 6), ("Chr5", "-", 1, 5)}
            for path, intervals in ((ref, ref_cds), (pred, pred_cds), (empty, set())):
                path.write_text("".join(
                    f"{chrom}\tTest\tCDS\t{start + 1}\t{end}\t.\t{strand}\t0\t.\n"
                    for chrom, strand, start, end in intervals
                ))

            ref_bases = {(chrom, strand, pos) for chrom, strand, start, end in ref_cds for pos in range(start, end)}
            pred_bases = {(chrom, strand, pos) for chrom, strand, start, end in pred_cds for pos in range(start, end)}
            expected = 2 * len(ref_bases & pred_bases) / (len(ref_bases) + len(pred_bases))
            self.assertEqual(EO.S4.score_whole_genome_cds(ref, pred)["cds_bp_f1"], expected)
            self.assertEqual(EO.S4.score_whole_genome_cds(ref, empty)["cds_bp_f1"], 0.0)
            self.assertEqual(EO.S4.score_whole_genome_cds(empty, pred)["cds_bp_f1"], 0.0)
            self.assertIsNone(EO.S4.score_whole_genome_cds(empty, empty)["cds_bp_f1"])

    def test_whole_genome_base_f1_memory_scales_with_intervals(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "long.gff3"
            path.write_text("Chr5\tTest\tCDS\t1\t250000\t.\t+\t0\t.\n")
            tracemalloc.start()
            try:
                result = EO.S4.score_whole_genome_cds(path, path)
                _, peak_bytes = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()

            self.assertEqual(result["cds_bp_f1"], 1.0)
            self.assertLess(peak_bytes, 2_000_000)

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

            # Verify stale-cache provenance meta check fails closed on missing meta, detects stale hashes, and honors overwrite.
            meta_p = tmp / "cache" / "meta.json"
            ok_missing, reason_missing = EO._check_cache_meta(meta_p, {"ckpt_sha256": "aaa"})
            self.assertFalse(ok_missing)
            self.assertEqual(reason_missing, "missing_meta")
            expected = {
                "ckpt_sha256": "aaa",
                "base_v2_sha256": "bbb",
                "e22_safetensors_sha256": "ccc",
                "config_sha256": "ddd",
                "fasta_sha256": "eee",
                "config": {"cand_per_mb": 1500},
            }
            EO._write_cache_meta(meta_p, expected)
            ok, reason = EO._check_cache_meta(meta_p, expected)
            self.assertTrue(ok)
            self.assertEqual(reason, "ok")
            for k in ("ckpt_sha256", "e22_safetensors_sha256", "config_sha256", "fasta_sha256"):
                bad_exp = dict(expected)
                bad_exp[k] = "zzz"
                ok_stale, reason_stale = EO._check_cache_meta(meta_p, bad_exp)
                self.assertFalse(ok_stale)
                self.assertEqual(reason_stale, f"stale:{k}")
            ok_ow, reason_ow = EO._check_cache_meta(meta_p, expected, overwrite=True)
            self.assertFalse(ok_ow)
            self.assertEqual(reason_ow, "overwrite_requested")

    def test_missing_evidence_fails_closed_and_gsf_validation_gate(self):
        import argparse

        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            h_jsonl = p / "holdout.jsonl"
            h_jsonl.write_text('{"rn": 1, "locus_id": "l1", "sequence": "ATGC", "gff": "<empty>"}\n')
            args_hold = argparse.Namespace(
                holdout_ev_npz=str(p / "missing_holdout_ev.npz"),
                holdout_jsonl=str(h_jsonl),
                holdout_cache_dir=str(p / "cache"),
            )
            with self.assertRaises(FileNotFoundError):
                EO.run_holdout_oof(args_hold, None, p / "out_h")

            fa_p = p / "chr4.fa"
            fa_p.write_text(">Chr4\n" + "C" * 300 + "\n")
            ref_p = p / "ref.gff3"
            ref_p.write_text("##gff-version 3\n")
            args_c4 = argparse.Namespace(
                chr4_modes="de_novo,evidence_on",
                genome_ev=str(p / "missing_chr4_ev.npz"),
                fasta=str(fa_p),
                ref_gff3=str(ref_p),
                chrom="Chr4",
                tile_len=300,
                stride=300,
            )
            with self.assertRaises(FileNotFoundError):
                EO.run_chr4_oof(args_c4, None, p / "out_c4")

        gsf_grammar = CU.load_gsf_grammar()
        self.assertEqual(EO.classify_dag_gsf_status("<empty>", 500, gsf_grammar), "empty")
        self.assertEqual(EO.classify_dag_gsf_status("320|CDS2|370|-|C;450|CDS1|520|-|A>CDS1|CDS2", 600, gsf_grammar), "non-empty-valid")
        # Unsorted '-' feature list or non-multiple-of-3 CDS length must be flagged invalid, never non-empty-valid!
        self.assertEqual(EO.classify_dag_gsf_status("450|CDS1|520|-|A;320|CDS2|370|-|C>CDS1|CDS2", 600, gsf_grammar), "invalid")
        self.assertEqual(EO.classify_dag_gsf_status("10|CDS1|41|+|A>CDS1", 600, gsf_grammar), "invalid")

    def test_audit_gff_fusions_handles_wide_enclosing_ref_gene(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            seq = ["C"] * 300
            seq[10:22] = list("ATGGCCGCCTAA")
            seq[30:42] = list("ATGGCCGCCTAA")
            dna = "".join(seq)
            ref_gff = p / "ref.gff3"
            ref_gff.write_text(
                "##gff-version 3\n"
                "Chr4\tRef\tgene\t1\t100\t.\t+\t.\tID=wide_g\n"
                "Chr4\tRef\tmRNA\t1\t100\t.\t+\t.\tID=wide_m;Parent=wide_g\n"
                "Chr4\tRef\tCDS\t1\t100\t.\t+\t0\tParent=wide_m\n"
                "Chr4\tRef\tgene\t11\t22\t.\t+\t.\tID=g_a\n"
                "Chr4\tRef\tmRNA\t11\t22\t.\t+\t.\tID=m_a;Parent=g_a\n"
                "Chr4\tRef\tCDS\t11\t22\t.\t+\t0\tParent=m_a\n"
                "Chr4\tRef\tgene\t31\t42\t.\t+\t.\tID=g_b\n"
                "Chr4\tRef\tmRNA\t31\t42\t.\t+\t.\tID=m_b;Parent=g_b\n"
                "Chr4\tRef\tCDS\t31\t42\t.\t+\t0\tParent=m_b\n"
            )
            pred_gff = p / "pred.gff3"
            pred_gff.write_text(
                "##gff-version 3\n"
                "Chr4\tPred\tgene\t11\t42\t.\t+\t.\tID=pg1\n"
                "Chr4\tPred\tmRNA\t11\t42\t.\t+\t.\tID=pm1;Parent=pg1\n"
                "Chr4\tPred\tCDS\t11\t22\t.\t+\t0\tParent=pm1\n"
                "Chr4\tPred\tCDS\t31\t42\t.\t+\t0\tParent=pm1\n"
            )
            au = EO.audit_gff_orf_fusions_and_exact(dna, ref_gff, pred_gff, "Chr4")
            self.assertEqual(au["n_fused_tx"], 1)
            self.assertEqual(au["n_fused_ref_genes"], 2)

    def test_step4_pipeline_meta_binds_model_and_bundle_hashes(self):
        with CU.temporary_torch_stub_if_missing():
            import step4_pipeline as P4

        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            ckpt = p / "best.pt"
            e22 = p / "model.safetensors"
            cfg_p = p / "b6.json"
            ckpt.write_bytes(b"ckpt-v1")
            e22.write_bytes(b"e22-v1")
            cfg_p.write_text('{"encoder_model": "x"}')
            prov = P4._resolve_model_provenance(ckpt, p, cfg_p, e22, None)
            self.assertEqual(prov["ckpt_sha256"], CU.file_sha256(ckpt))
            self.assertEqual(prov["e22_safetensors_sha256"], CU.file_sha256(e22))
            self.assertEqual(prov["config_sha256"], CU.file_sha256(cfg_p))

            rows = [{"rn": 1, "locus_id": "l1", "sequence": "ATGC"}]
            h1 = P4._rows_sha256(rows)
            h2 = P4._rows_sha256([{"rn": 1, "locus_id": "l1", "sequence": "ATGG"}])
            self.assertNotEqual(h1, h2)
            # Missing meta fails closed in _load_jsonl_resume
            rec_p = p / "recs.jsonl"
            rec_p.write_text('{"rn": 1}\n')
            self.assertEqual(P4._load_jsonl_resume(p / "missing_meta.json", rec_p, {"a": 1}, "rn"), {})

    def test_parse_test_blocks_empty_tiles_and_external_audit(self):
        self.assertEqual(EO.parse_test_blocks("", "Chr4"), [(EO.CHR4_TEST_LO, EO.CHR4_TEST_HI)])
        self.assertEqual(EO.parse_test_blocks("", "Chr2"), [])
        self.assertEqual(
            EO.parse_test_blocks("14450688:15482880,16515072:17547264", "Chr2"),
            [(14450688, 15482880), (16515072, 17547264)],
        )
        with self.assertRaises(ValueError):
            EO.parse_test_blocks("100:50", "Chr2")

        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            dna = ["C"] * 3000
            dna[100:190] = list("ATG" + "GCC" * 28 + "TAA")
            dna[2100:2190] = list("ATG" + "GCT" * 28 + "TGA")
            seq = "".join(dna)
            ref_cds = p / "ref.cds.gff3"
            ref_cds.write_text(
                "##gff-version 3\n"
                "Chr2\tRef\tgene\t101\t190\t.\t+\t.\tID=rg1\n"
                "Chr2\tRef\tmRNA\t101\t190\t.\t+\t.\tID=rm1;Parent=rg1\n"
                "Chr2\tRef\tCDS\t101\t190\t.\t+\t0\tParent=rm1\n"
            )
            pred_cds = p / "pred.cds.gff3"
            pred_cds.write_text(
                "##gff-version 3\n"
                "Chr2\tPred\tgene\t101\t190\t.\t+\t.\tID=pg1\n"
                "Chr2\tPred\tmRNA\t101\t190\t.\t+\t.\tID=pm1;Parent=pg1\n"
                "Chr2\tPred\tCDS\t101\t190\t.\t+\t0\tParent=pm1\n"
                "Chr2\tPred\tgene\t2101\t2190\t.\t+\t.\tID=pg_fp\n"
                "Chr2\tPred\tmRNA\t2101\t2190\t.\t+\t.\tID=pm_fp;Parent=pg_fp\n"
                "Chr2\tPred\tCDS\t2101\t2190\t.\t+\t0\tParent=pm_fp\n"
            )
            tiles = [
                {"start0": 0, "end0": 1000},
                {"start0": 1000, "end0": 2000},
                {"start0": 2000, "end0": 3000},
            ]
            emp = EO.audit_empty_tiles_and_intergenic_fp(ref_cds, pred_cds, "Chr2", 3000, tiles)
            self.assertEqual(emp["n_empty_ref_tiles"], 2)
            self.assertEqual(emp["n_empty_ref_tiles_fp"], 1)
            self.assertEqual(emp["empty_tile_fp_tx"], 1)
            self.assertEqual(emp["empty_tile_fp_bp"], 90)
            self.assertEqual(emp["pred_bp_outside_ref_gene_span"], 90)

            ref_test = p / "ref_test.gff3"
            n_t = EO.subset_gff3_by_spans(ref_cds, ref_test, "Chr2", [(0, 500), (2500, 3000)])
            self.assertEqual(n_t, 1)
            ext = EO.audit_external_chrom_gff3(
                seq, ref_cds, pred_cds, "Chr2", tiles, [(0, 500), (2500, 3000)], ref_test, p / "ext"
            )
            self.assertAlmostEqual(ext["test_block_scores"]["cds_tx_exact"], 1.0, places=6)
            self.assertEqual(ext["empty_and_intergenic_fp"]["n_empty_ref_tiles_fp"], 1)

            import compare_chrom_arms as CC
            md = CC.format_chrom_comparison_md("Chr2", 3000, [(0, 500)], {"pred_a": ext})
            self.assertIn("Whole-Chromosome Comparison on `A. thaliana Chr2`", md)
            self.assertIn("Unseen `0.00-Mb`", md)


if __name__ == "__main__":
    unittest.main()
