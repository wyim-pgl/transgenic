"""The B6 protein input uses one accepted, uniquely best placement per query."""
import unittest
from collections import Counter

from plant_mp_accept import unique_primary


def record(query, score=10, ok=True):
    return dict(protein=query, score=score, ok=ok)


class Placements(unittest.TestCase):
    def test_equal_best_and_rejected_and_cap(self):
        rows = [record("a", 5), record("a", 7), record("b", 9), record("b", 9),
                record("c", 8, False), record("c", 4), record("d", 12)] + [record("d", 11)]*20
        stats = Counter()
        self.assertEqual(list(unique_primary(rows, stats)), [record("a", 7)])
        self.assertEqual((stats["accepted"], stats["tied"], stats["rejected"], stats["capped"]), (1, 1, 1, 1))

    def test_no_unnoticed_nonconsecutive_duplicates(self):
        with self.assertRaises(ValueError):
            list(unique_primary([record("a"), record("b"), record("a")], Counter()))
