"""The development decision is bound to the frozen model; hits are not transcript matches."""
import copy
import unittest
from test_ep4_detection import item, MODEL
from run_ep4_detection import Additions
import eval_ep4_precision as e


class PrecisionEvaluation(unittest.TestCase):
    def test_unmatched_bases_and_empty_calls(self):
        base = item(0, 120, 1, chosen=True)
        a, b = item(120, 360, 9), item(360, 480, 4)
        model = Additions(MODEL, {"strict": False, "cutoff": 4})
        stats = e.addition_stats([([base, a, b], {("+", ((0, 200),))}, None),
                                  ([base, b], set(), None)], model)
        self.assertEqual(stats["added"], 3)
        self.assertEqual(stats["unmatched_bp"], 400)
        self.assertEqual(stats["zero_overlap"], 2)
        self.assertEqual(stats["extra_in_empty"], 1)
        self.assertEqual(stats["new_empty_errors"], 0)

    def test_holdout_requires_a_passing_development_record_for_the_same_policy(self):
        d = dict(panel="dev", policy_sha256="ok", passed=True)
        e.require_pass(d, "ok")
        for patch in (dict(panel="holdout"), dict(policy_sha256="different"), dict(passed=False)):
            with self.assertRaises(ValueError):
                e.require_pass({**d, **patch}, "ok")

    def test_all_three_precision_conditions_apply(self):
        base = dict(all=dict(ref_hits=113, emp_fp=2, ic_f1=.34, tx_f1=.331),
                    tier_129024=dict(tx_f1=.207))
        new = copy.deepcopy(base)
        new["all"].update(ref_hits=116, tx_f1=.35, bp_p=.823, lost_exact=0)
        old = dict(all=dict(bp_p=.797), additions=dict(zero_overlap=11, unmatched_bp=14307))
        new["additions"] = dict(zero_overlap=7, unmatched_bp=900)
        self.assertTrue(e.passes(base, new, old))
        for section, key, value in [("all", "bp_p", .797), ("additions", "zero_overlap", 11),
                                    ("additions", "unmatched_bp", 14307), ("all", "ref_hits", 113)]:
            failed = copy.deepcopy(new)
            failed[section][key] = value
            self.assertFalse(e.passes(base, failed, old))
