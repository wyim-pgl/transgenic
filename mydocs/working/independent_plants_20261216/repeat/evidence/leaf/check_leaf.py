"""Check coding intron chains with extra UTR introns and truncated reads."""
import unittest
from leaf_reads import index_read, chain_hits


class Leaf(unittest.TestCase):
    def test_utr_is_allowed_and_partial_or_extra_coding_introns_are_not(self):
        key = "chr", "+", ((10, 14), (20, 36), (40, 44))
        index = {}
        for strand, exons in [
            ("+", ((1, 5), (7, 14), (20, 36), (40, 45), (49, 51))),
            ("+", ((10, 14), (20, 36), (40, 44))),
            ("+", ((11, 14), (20, 36), (40, 44))),
            ("+", ((10, 14), (20, 36), (40, 43))),
            ("+", ((10, 14), (20, 24), (27, 36), (40, 44))),
            ("-", ((10, 14), (20, 36), (40, 44))),
        ]:
            introns = tuple((x[1], y[0]) for x, y in zip(exons, exons[1:]))
            index_read(index, "chr", strand, exons, introns)
        self.assertEqual(chain_hits(index, key), 2)
        self.assertEqual(chain_hits(index, ("chr", "-", key[2])), 1)
        self.assertEqual(chain_hits(index, ("other", "+", key[2])), 0)
        self.assertIsNone(chain_hits(index, ("chr", "+", ((10, 14),))))

    def test_inconsistent_gaps_are_rejected(self):
        with self.assertRaises(ValueError):
            index_read({}, "chr", "+", ((2, 5), (8, 10)), ((4, 8),))
