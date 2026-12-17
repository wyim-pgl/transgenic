"""Independent, synthetic checks for the annotation-free repeat audit."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import plant_repeat as r


class Repeat(unittest.TestCase):
    def test_red_is_zero_based_half_open_and_case_must_match(self):
        with TemporaryDirectory() as d:
            d = Path(d)
            (d / "soft").mkdir()
            (d / "nuclear.fa").write_text(">c\nACGTAC\n>d\nTTTT\n")
            (d / "soft/nuclear.fa").write_text(">c\naCGTac\n>d\nTTTT\n")
            bed = d / "soft/positions.tsv"
            bed.write_text("c\t0\t1\nc\t4\t6\n")
            genome, masks = r.read_mask(d, 3)
            self.assertEqual(genome, {"c": "ACGTAC", "d": "TTTT"})
            self.assertEqual(list(masks["c"]), [1, 0, 0, 0, 1, 1])
            self.assertFalse(any(masks["d"]))
            for case in ("c\t1\t2\nc\t4\t6\n", "c\t4\t6\nc\t5\t6\n",
                         "z\t1\t4\n", "c\t-1\t2\n", "c\t4\t7\n"):
                bed.write_text(case)
                with self.assertRaises(ValueError):
                    r.read_mask(d, 3)
            (d / "soft/nuclear.fa").write_text(">c\naCGTac\n")
            with self.assertRaises(ValueError):
                r.read_mask(d, 3)

    def test_intron_excluded_and_shared_coding_bases_count_once(self):
        masks = {"c": bytearray([0, 0, 1, 1, 1, 1, 1, 0])}
        for strand in "+-":
            key = ("c", strand, ((0, 2), (6, 8)))
            self.assertEqual(r.describe(key, masks), (4, 1, 2, "multi_short"))
            self.assertEqual(r.describe(("c", strand, ((0, 3), (2, 4))), masks),
                             (4, 2, 3, "single_short"))
        self.assertEqual(r.describe(("c", "+", ((0, 1000),)), {"c": bytearray(1000)})[-1],
                         "single_long")

    def test_integer_boundaries(self):
        for n, expected in [(0, 0), (1, 1), (24, 1), (25, 2), (49, 2), (50, 3),
                            (79, 3), (80, 4), (99, 4), (100, 5)]:
            self.assertEqual(r.band(n, 100), expected)
        with self.assertRaises(ValueError):
            r.band(1, 0)

    def test_signed_gap_includes_opposite_strand_and_duplicate_difference(self):
        shared = "c", "+", ((0, 1),)
        a = "c", "-", ((0, 1),)
        b = "c", "+", ((1, 2),)
        x = {shared: 5, a: 5}
        y = {shared: 5, b: 0}
        stats = r.gap("sp", "HEL", x, y, 4, 3, {("c", 0): 0}, np.ones((8, 1), dtype=int))
        row, = (v for v in stats if v["cut"] == "ge50")
        self.assertEqual((row["only_tool"], row["only_tg"], row["shared"]), (1, 1, 1))
        self.assertEqual((row["id_gap"], row["duplicate_gap"], row["repeat_gap"],
                          row["other_gap"]), (1, 1, 1, -1))
        self.assertEqual((row["low"], row["high"]), (1, 1))
        with self.assertRaises(ValueError):
            r.gap("sp", "HEL", x, {shared: 4}, 4, 1, {("c", 0): 0}, np.ones((8, 1)))

    def test_repeat_count_matches_full_width_and_length_strata(self):
        masks = {"c": bytearray([1, 0, 1, 1])}
        keys = [("c", "+", ((0, 2),)), ("c", "-", ((0, 1), (2, 4)))]
        bins, rows = r.composition("sp", "HEL", keys, masks, 3)
        self.assertEqual(bins, {keys[0]: 3, keys[1]: 5})
        totals, = (u for u in rows if u["stratum"] == "all")
        self.assertEqual((totals["unique"], totals["cds_bp"], totals["red_bp"],
                          totals["ge50"], totals["ge80"]), (2, 5, 4, 2, 1))
        self.assertEqual(sum(z["unique"] for z in rows if z["stratum"] != "all"), 2)

    def test_early_gate_does_not_accept_unverified_or_duplicate_run(self):
        rows = [dict(species="s", arm=m, state="verified", sha256="a"*64,
                     receipt="b"*64, transcripts="2") for m in r.DNA]
        self.assertEqual(len(r.selected(rows, ["s"])), 4)
        for changed in (rows[1:], rows+[rows[0]], rows[1:]+[dict(rows[0], state="waiting")]):
            with self.assertRaises(ValueError):
                r.selected(changed, ["s"])
