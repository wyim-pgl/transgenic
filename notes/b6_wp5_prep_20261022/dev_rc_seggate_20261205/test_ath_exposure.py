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
