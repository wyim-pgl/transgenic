"""Region labels are defined by coordinates in the Step 3 manifest."""
import unittest
import score_ath_exposure as s


class Exposure(unittest.TestCase):
    def test_overlap_adjacent_windows_and_crossing_span(self):
        masks = s.regions(20, [(1, 6), (1, 6), (4, 8), (8, 10)], [(0, 12, 'train'), (12, 16, 'valid'), (16, 20, 'test')])
        self.assertEqual(masks["seen"], [(1, 10)])
        self.assertEqual(masks["unseen"], [(0, 1), (10, 20)])
        self.assertEqual(masks["uncovered_train"], [(0, 1), (10, 12)])
        self.assertTrue(s.contained(((1, 10, "+"),), masks["seen"]))
        self.assertFalse(s.contained(((3, 6, "+"), (11, 15, "+")), masks["seen"]))
        self.assertFalse(s.contained(((0, 1, "+"), (10, 11, "+")), masks["unseen"]))

    def test_test_overlap_or_bad_block_partition_fails_closed(self):
        with self.assertRaises(ValueError):
            s.regions(20, [(1, 11)], [(0, 10, 'train'), (10, 20, 'test')])
        with self.assertRaises(ValueError):
            s.regions(20, [], [(0, 10, 'train'), (11, 20, 'test')])

    def test_duplicates_strand_boundary_and_clipping(self):
        # Two isoforms share an identical CDS chain. Only one is counted per gene.
        ref = {"g1": {((0, 4, "+"),)}, "g2": {((4, 12, "-"),)}}
        pred = {((0, 4, "+"),), ((4, 12, "+"),)}
        m = s.scores(ref, pred, 12, {"part": [(0, 8)], "whole": [(0, 12)]})
        self.assertEqual(m["part"]["tx_f1"], 1)
        self.assertEqual(m["part"]["bp_f1"], 0.5)
        self.assertEqual(m["whole"]["tx_f1"], 0.5)
        self.assertEqual(m["whole"]["gene_exact"], 1)
        self.assertEqual(m["whole"]["gene_hits"], 1)

    def test_gene_recovery_keeps_both_isoforms_under_one_parent(self):
        a, b = ((0, 4, "+"),), ((0, 2, "+"), (3, 5, "+"))
        m = s.scores({"g": {a, b}}, {a,b}, 8, {"whole": [(0,8)]})["whole"]
        self.assertEqual((m["gene_ref"],m["gene_exact"],m["tx_ref"],m["tx_tp"]), (1,1,2,2))
        self.assertEqual(m["ic_f1"],1.0)

    def test_crossing_counts_do_not_inflate_either_side(self):
        rows = []
        for chrom in ("Chr4", "Chr5"):
            for name, tp, n in (("whole",3,6),("seen",2,2),("unseen",0,3)):
                rows.append(dict(chrom=chrom,method="K5",region=name,tx_tp=tp,tx_pred=n,tx_ref=n,
                                 ic_tp=0,ic_pred=0,ic_ref=0,bp_tp=tp,bp_pred=n,bp_ref=n))
        crossing, combined = s.summarize(rows)
        self.assertEqual([r["tx_tp"] for r in crossing], [1,1])
        self.assertEqual([r["tx_pred"] for r in crossing], [1,1])
        totals = {r["region"]:r for r in combined}
        self.assertEqual(totals["whole"]["tx_f1"],0.5)
        self.assertEqual(totals["seen"]["tx_ref"],4)
        self.assertEqual(totals["whole"]["ic_f1"],"NA")

    def test_visibility_uses_only_coding_bases_and_partitions_every_call(self):
        a = ((0, 2, "+"), (6, 9, "+"))
        b = ((0, 2, "-"), (6, 10, "-"))
        c = ((2, 6, "+"),)
        rows = s.visibility({"one": {a,b}, "two": {c}}, {a, c}, 10, [(0,2),(6,9)])
        self.assertEqual(rows["all_acgt"]["tx_ref"], 1)
        self.assertEqual(rows["all_acgt"]["tx_f1"], 1)
        self.assertEqual(rows["all_acgt"]["gene_ref"], 0)
        self.assertEqual(rows["partial_acgt"]["tx_f1"], 0)
        self.assertEqual(rows["partial_acgt"]["gene_exact"], 1)
        self.assertEqual(rows["no_acgt"]["gene_exact"], 1)

    def test_visibility_rejects_inconsistent_coverage(self):
        for runs in [[(0,6),(4,9)], [(-1,2)], [(3,11)]]:
            with self.assertRaises(ValueError):
                s.visibility({}, set(), 10, runs)

    def test_pool_visibility_uses_counts_and_requires_both_chromosomes(self):
        m = dict(stage="step3", group="all_acgt", method="Ep4", visible_bp=4, gene_ref=3,
                 gene_exact=2, tx_ref=4, tx_pred=2, tx_tp=2, chrom="Chr4")
        self.assertEqual(s.pooled_visibility([m]), [])
        out = s.pooled_visibility([m, {**m, "chrom":"Chr5", "tx_ref": 2, "tx_tp": 1}])
        self.assertAlmostEqual(out[0]["tx_f1"], 6/10)
        self.assertAlmostEqual(out[0]["gene_recall"], 2/3)
