"""Only preassigned input libraries may supply TransGenic tracks."""
import unittest

from plant_flcdna import select, eligible


class EvidenceRole(unittest.TestCase):
    def test_no_raw_subreads_or_cross_role(self):
        self.assertEqual(select("Zjp", "lr_input", "SRR35247226"), (.98, .80, 20))
        self.assertEqual(select("Vpi", "lr_holdout", "SRR33464596"), (.95, .90, 30))
        for sp, role, run in [("Vpi", "lr_input", "SRR33464596"),
                               ("Zjp", "lr_input", "SRR16979014"),
                               ("Pse", "lr_holdout", "SRR38033593")]:
            with self.assertRaises(ValueError):
                select(sp, role, run)

    def test_gaps_and_threshold(self):
        self.assertIsNone(eligible(95, 5, 90, 100, .95, .90))
        self.assertEqual(eligible(94, 6, 90, 100, .95, .90), "identity")
        self.assertEqual(eligible(100, 0, 89, 100, .95, .90), "aligned_fraction")
