"""Only add identical structure calls shared by the two frozen detectors."""
import unittest
from types import SimpleNamespace

import ep4_consensus as c
from test_ep4_detection import item


class Consensus(unittest.TestCase):
    def test_same_span_different_chain_and_strand_are_not_matches(self):
        previous = item(0,120,1,chosen=True)
        shared = item(300,450,5)
        left = item(500,700,2)
        right = item(500,700,2,strand="-")
        a = SimpleNamespace(pick=lambda pool: [previous, shared, left])
        b = SimpleNamespace(pick=lambda pool: [previous, item(300,450,2), right])
        chosen = c.Consensus(a,b).pick([previous, shared, left, right])
        self.assertEqual([x.key for x in chosen], [previous.key, shared.key])

    def test_precision_and_missed_gene_guards(self):
        a = dict(tx_f1=.40, ref_hits=101, bp_p=.86, bp_f1=.82, emp_fp=3)
        b = dict(tx_f1=.42, ref_hits=102, bp_p=.85, bp_f1=.82, emp_fp=3)
        self.assertTrue(c.passes(a,b))
        for k,v in {"tx_f1":.40,"ref_hits":101,"bp_p":.8349,"bp_f1":.8149,"emp_fp":4}.items():
            self.assertFalse(c.passes(a,{**b,k:v}))

    def test_control_digests_match_required_rule_and_scoring_panels(self):
        record = {"policy_sha256":c.POLICY, "detector_sha256":c.ep.DETECTOR_SHA, "k5_sha256":c.det.FROZEN,
                  "results":{k: {"passed":True, "source_sha256":c.bi.PANELS[k][1]} for k in c.SETS}}
        self.assertTrue(c.confirmed(record))
        for key in ("detector_sha256", "policy_sha256", "k5_sha256"):
            self.assertFalse(c.confirmed({**record,key:"wrong"}))
        record["results"]["valid240"]["source_sha256"] = "wrong"
        self.assertFalse(c.confirmed(record))
        record["results"]["valid240"]["passed"] = False
        self.assertFalse(c.confirmed(record))
        del record["results"]["valid240"]
        self.assertFalse(c.confirmed(record))
