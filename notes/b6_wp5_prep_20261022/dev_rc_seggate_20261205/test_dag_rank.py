"""CPU regression checks for training and applying a sequence-only ranker."""
import dataclasses
import json
import unittest

import numpy as np

import dag_rank as rank
import step2_dag_decoder as dag


def candidate(start, end, gain, quality, *, strand="+", selected=False, k=1):
    gene = (gain, strand, ((start, end),), 0.9, 0.01, end - start)
    features = (quality,) + (0.0,) * (len(rank.FEATURES) - 1)
    return rank.Candidate(gene, k, selected, features)


class StructureRanking(unittest.TestCase):
    def setUp(self):
        self.left = candidate(0, 150, 4, 1, selected=True)
        self.right = candidate(150, 300, 5, 1, selected=True)
        self.fused = candidate(0, 300, 8, -1)
        self.alternative = candidate(180, 300, 4, 4, k=2)

    def test_global_selection_uses_sum_of_compatible_scores(self):
        pool = [self.fused, self.right, self.left]
        self.assertEqual(rank.best_disjoint(pool, [8, 5, 4]), [self.left, self.right])
        self.assertEqual(rank.best_disjoint(pool, [10, 5, 4]), [self.fused])
        self.assertEqual(rank.best_disjoint(pool, [-1, -1, -1]), [])

    def test_locus_pairs_require_overlap_and_skip_other_reference_isoforms(self):
        minus = candidate(0, 150, 1, 1, strand="-")
        pool = [self.left, self.right, self.fused, self.alternative, minus]
        labels = {self.left.key, self.right.key, self.alternative.key}
        pairs = rank.training_pairs(pool, labels)
        self.assertEqual(set(pairs), {(0, 2), (1, 2), (3, 2)})

    def test_local_model_cannot_displace_an_unrelated_neighbor(self):
        pool = [self.fused, self.right, self.alternative, self.left]
        # The highest model score for the second stop crosses the first call.
        selected = rank.best_at_anchors(pool, [200, 5, 6, 4])
        self.assertEqual({c.key for c in selected}, {self.left.key, self.alternative.key})

    def test_reverse_anchors_and_empty_windows(self):
        first = candidate(0, 120, 5, 1, strand="-", selected=True)
        second = candidate(150, 300, 5, 1, strand="-", selected=True)
        longer = candidate(0, 250, 4, 4, strand="-", k=2)
        self.assertEqual({c.key for c in rank.best_at_anchors([first, second, longer], [3, 3, 9])},
                         {first.key, second.key})
        self.assertEqual(rank.best_at_anchors([], []), [])
        self.assertEqual(rank.best_disjoint([], []), [])

    def test_trained_model_uses_features_at_inference_and_checks_format(self):
        examples = [self.right, self.alternative]
        reference = {self.alternative.key}
        teacher = {self.right.key}
        supervised = rank.fit([(examples, reference, teacher)], teacher_weight=0)
        distilled = rank.fit([(examples, reference, teacher)], teacher_weight=0.25)
        first, second = supervised.score(examples)
        self.assertGreater(second, first)
        self.assertLess(distilled.score(examples)[1], second)
        model = rank.Ranker(supervised, top_k=3, strength=128, selection="anchors")
        encoded = json.loads(json.dumps(model.to_dict(), allow_nan=False))
        restored = rank.Ranker.from_dict(encoded)
        self.assertEqual(restored.pick(examples), [self.alternative])
        self.assertEqual(restored.pick([]), [])
        self.assertEqual(dataclasses.replace(restored, top_k=1).pick(examples), [self.right])
        for key, bad in (("top_k", 0), ("strength", float("nan")), ("selection", "other"),
                         ("features", ["changed"]), ("weights", [1.0]), ("intercept", float("inf"))):
            with self.subTest(key=key), self.assertRaises(ValueError):
                rank.Ranker.from_dict({**encoded, key: bad})

    def test_rejects_empty_training_and_zero_teacher_signal(self):
        with self.assertRaises(ValueError):
            rank.fit([], teacher_weight=0)
        with self.assertRaises(ValueError):
            rank.fit([([self.right, self.alternative], {self.right.key}, None)], teacher_weight=0.25)

    def test_identical_teacher_is_still_a_valid_training_target(self):
        gold = {self.alternative.key}
        examples = [([self.right, self.alternative], gold, gold)]
        fitted = rank.fit(examples, teacher_weight=0.25)
        self.assertGreater(fitted.score([self.alternative])[0], fitted.score([self.right])[0])

    def test_wrong_lengths_and_nonfinite_scores_fail_before_decoding(self):
        cfg = dag.default_dag_config("de_novo")
        seg = np.zeros((180, 11))
        boundary = np.zeros((181, 11))
        with self.assertRaises(ValueError):
            rank.propose("C" * 180, seg, boundary[:-1], cfg, 3)
        seg[100, 5] = np.nan
        with self.assertRaises(ValueError):
            rank.propose("C" * 180, seg, boundary, cfg, 3)
