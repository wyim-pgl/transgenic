"""The detection diagnostic can add calls in empty spans without changing existing ones."""
import unittest

import numpy as np

import dag_rank as rank
import run_ep4_detection as det


def item(left, right, score, *, strand="+", chosen=False, cds=0.8, ig=0.04):
    features = (score,) + (0.0,) * (len(rank.FEATURES) - 1)
    gene = (1 if chosen else -2, strand, ((left, right),), cds, ig, right - left)
    return rank.Candidate(gene, 1, chosen, features)


MODEL = rank.LinearScores((1.0,) + (0.0,) * (len(rank.FEATURES) - 1), 0.0)


class Detection(unittest.TestCase):
    def test_every_fifth_window_is_reserved_in_original_training_order(self):
        train, reserve = det.partition(list(range(2304)))
        self.assertEqual(reserve, list(range(4, 2304, 5)))
        self.assertEqual(len(train), 1844)
        self.assertTrue(set(train).isdisjoint(reserve))

    def test_greedy_selection_ties_half_open_endpoints_and_other_strand(self):
        left = item(0, 240, 3)
        overlap = item(120, 300, 3, strand="-")
        right = item(240, 360, 1, strand="-")
        blocked = item(300, 420, 0)
        self.assertEqual(det.greedy([overlap, right, blocked, left], MODEL, True), [(3, left), (1, right)])

    def test_optional_filter_includes_both_probability_endpoints(self):
        exact = item(0, 120, 3, cds=0.55, ig=0.25)
        low = item(120, 240, 4, cds=0.5499)
        high = item(240, 360, 5, ig=0.2501)
        self.assertEqual(det.greedy([low, high, exact], MODEL, True), [(3, exact)])
        self.assertEqual(len(det.greedy([low, high, exact], MODEL, False)), 3)

    def test_cutoff_cannot_split_ties_or_introduce_empty_window_errors(self):
        exact, empty = item(0, 120, 2), item(0, 120, 2)
        rows = [([exact], {exact.key}, None), ([empty], set(), None)]
        plan = det.calibrate(rows, MODEL)
        self.assertIsNone(plan["cutoff"])
        self.assertEqual(plan["added"], 0)
        self.assertTrue(plan["strict"])

    def test_calibration_can_prefer_an_unfiltered_exact_match(self):
        old = item(0, 120, 1, chosen=True)
        exact = item(120, 240, 3, cds=0.2)
        wrong = item(240, 360, 2)
        rows = [([old, exact, wrong], {old.key, exact.key}, None)]
        plan = det.calibrate(rows, MODEL)
        self.assertFalse(plan["strict"])
        self.assertEqual((plan["cutoff"], plan["added"], plan["tp"], plan["tx_f1"]), (3, 1, 2, 1.0))
        self.assertEqual(det.Additions(MODEL, plan).pick(rows[0][0]), [old, exact])
        self.assertEqual(det.Additions(MODEL, {**plan, "cutoff": None}).pick(rows[0][0]), [old])

    def test_read_only_baseline_span_blocks_internal_sites_and_reverse_candidates(self):
        multi = rank.Candidate((1, "+", ((50, 70), (250, 270)), 0.8, 0.04, 40), 1, True, ())
        self.assertFalse(det.free_span(100, 220, [multi]))
        self.assertTrue(det.free_span(270, 390, [multi]))

    def test_nonpositive_paths_have_finite_deficit_features_in_genomic_order(self):
        seq = "ATG" + "C" * 114 + "TAA"
        seg, bnd = np.zeros((120, 11)), np.zeros((121, 11))
        for st, dna in (("+", seq), ("-", "TTA" + "G" * 114 + "CAT")):
            pool = det.excluded(dna, seg, bnd, [])
            self.assertEqual([c.key for c in pool], [(st, ((0, 120),))])
            self.assertLess(pool[0].gene[0], 0)
            self.assertTrue(np.isfinite(pool[0].features).all())
            self.assertAlmostEqual(pool[0].features[19], np.log1p(-pool[0].gene[0]))
            self.assertAlmostEqual(pool[0].features[20], -pool[0].gene[0] / 120)
            self.assertEqual(det.excluded(dna, seg, bnd, [item(119, 240, 1, chosen=True)]), [])

    def test_nonempty_reference_and_equal_aggregate_lost_call_rejected(self):
        self.assertFalse(det.promising(self.summary(), self.summary()))
        self.assertTrue(det.promising(self.summary(), self.summary(0.34, 114)))
        for change in (dict(fp=3), dict(long=0.199), dict(ic=0.30), dict(lost=1)):
            self.assertFalse(det.promising(self.summary(), self.summary(0.34, 114, **change)))

    @staticmethod
    def summary(tx=0.331, hits=113, fp=2, long=0.20, ic=0.34, lost=0):
        return {"all": dict(tx_f1=tx, ref_hits=hits, emp_fp=fp, ic_f1=ic, lost_exact=lost),
                "tier_129024": dict(tx_f1=long)}


if __name__ == "__main__":
    unittest.main()
