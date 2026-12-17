"""The frozen quality tools must account for every HOG and submitted protein."""
import unittest

from plant_quality import validate, rate


class Counts(unittest.TestCase):
    def test_count_checks_and_zero(self):
        bus = dict(
            complete_cnt=1602,
            single_cnt=1582,
            duplicated_cnt=20,
            fragmented_cnt=4,
            missing_cnt=8,
            n_total=1614,
        )
        om = dict(
            n_proteins=100,
            consistent_cnt=90,
            inconsistent_cnt=2,
            unknown_cnt=8,
            contamination_cnt=0,
            n_hogs=50,
            hog_single_cnt=33,
            hog_dup_cnt=5,
            hog_missing_cnt=12,
        )
        validate(bus, om, 100)
        self.assertEqual(rate(om["consistent_cnt"], 100), 0.9)
        for b, o, n in (
            (dict(bus, duplicated_cnt=21), om, 100),
            (bus, dict(om, unknown_cnt=7), 100),
            (bus, om, 99),
            (bus, dict(om, n_hogs=51), 100),
        ):
            with self.assertRaises(ValueError):
                validate(b, o, n)
