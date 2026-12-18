"""Synthetic checks for the four-way table, including strand and splice boundaries."""
import unittest

from dna_membership import membership, check_margins


class MembershipTest(unittest.TestCase):
    def test_same_span_is_not_the_same_structure(self):
        a = ("chr", "+", ((0, 3), (6, 9)))
        b = ("chr", "+", ((0, 9),))
        c = ("chr", "-", ((0, 3), (6, 9)))
        d = ("chr", "+", ((12, 15),))
        tools = {"HEL": {a, b, d}, "TG_DN": {a, c}, "ANN": {b}, "TIB": {a}}
        red = {"chr": bytearray([1]*3 + [0]*9 + [1]*3)}
        rows = membership("sp", tools, red, {"gene": {a}}, {}, {})
        by_pattern = {tuple(r[t] for t in tools): r for r in rows}
        self.assertEqual(len(rows), 4)
        self.assertEqual(by_pattern[1, 1, 0, 1]["reference"], "exact")
        self.assertEqual(by_pattern[1, 1, 0, 1]["repeat"], "50_to_lt80")
        self.assertEqual(by_pattern[1, 0, 1, 0]["reference"], "same_strand_cds")
        self.assertEqual(by_pattern[0, 1, 0, 0]["reference"], "opposite_cds")
        self.assertEqual(by_pattern[1, 0, 0, 0]["reference"], "outside")
        original = [dict(row, arm=arm) for row in rows for arm in tools if row[arm]]
        check_margins(rows, original)
        with self.assertRaises(ValueError):
            check_margins(rows, original[:-1])


if __name__ == "__main__":
    unittest.main()
