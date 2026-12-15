"""Train-only policy tests for extra CDS calls."""
import math
import unittest

import numpy as np

import dag_rank as rank
import ep4_precision as p
from test_ep4_detection import MODEL, item


class Precision(unittest.TestCase):
    def test_overlap_counts_union_bases_per_strand(self):
        gold = {("+", ((0, 120),)), ("+", ((60, 240),)), ("-", ((20, 80),))}
        ref = p.reference_bases(gold)
        self.assertEqual(len(ref), 300)
        self.assertEqual(p.covered(ref, ("+", ((0, 100), (200, 250)))), 140)
        self.assertEqual(p.covered(ref, ("-", ((0, 120),))), 60)

    def test_expected_unmatched_bases_and_length_only_control(self):
        c = item(0, 300, 3)
        zero = rank.LinearScores((0.0,) * len(rank.FEATURES), 0.0)
        self.assertEqual(p.CostScore(MODEL, zero, 0).score([c])[0], 3.0)
        self.assertAlmostEqual(p.CostScore(MODEL, None, 1).score([c])[0], 3 - math.log(2))
        self.assertAlmostEqual(p.CostScore(MODEL, zero, 2).score([c])[0], 3 - 2*math.log(1.5))
        self.assertEqual(len(p.CostScore(MODEL, zero, 2).score([])), 0)

    def test_number_of_bases_changes_the_fitted_probability(self):
        x = np.zeros((2, len(rank.FEATURES)))
        fit = p.fit_coverage(x, np.array([10, 90]), np.array([0, 90]))
        self.assertAlmostEqual(fit.intercept, math.log(9), places=3)
        with self.assertRaises(ValueError):
            p.fit_coverage(x, np.array([0, 1]), np.array([0, 1]))
        with self.assertRaises(ValueError):
            p.fit_coverage(x, np.array([3, 3]), np.array([0, 4]))

    def test_cutoff_includes_tied_scores_or_none(self):
        base = p.Counts(10, 8, 5, 1000, 800, 600)
        both = [(3, True, 100, 100, False), (3, False, 100, 0, False)]
        decision = p.cutoff(base, both)
        self.assertIsNone(decision["cutoff"])
        self.assertEqual(p.cutoff(base, both[:1])["cutoff"], 3)

    def test_new_empty_calls_are_forbidden_even_after_a_prior_empty_error(self):
        base = p.Counts(10, 8, 5, 1000, 800, 600)
        plan = p.cutoff(base, [(3, True, 100, 100, False), (3, False, 5, 0, True)])
        self.assertIsNone(plan["cutoff"])

    def test_recover_after_a_temporary_precision_drop(self):
        base = p.Counts(10, 8, 5, 1000, 800, 600)
        plan = p.cutoff(base, [(3, False, 40, 0, False), (2, True, 240, 240, False)])
        self.assertEqual((plan["added"],plan["cutoff"]), (2,2))

    def test_weighted_fit_keeps_inputs_finite(self):
        x = np.zeros((3,len(rank.FEATURES)))
        x[:,0] = [-1,0,1]
        y = np.array([1,5,9])
        fit = p.fit_coverage(x, np.full(3,10), y)
        self.assertGreater(fit.weights[0],0)
        self.assertTrue(np.isfinite(fit.weights).all())
