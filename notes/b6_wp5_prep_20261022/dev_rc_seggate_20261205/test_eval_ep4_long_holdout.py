"""Only the passing locked dev policy may trigger a held-out run."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from test_ep4_detection import item, MODEL
import eval_ep4_long_holdout as h


class Holdout(unittest.TestCase):
    def test_unpinned_or_failed_decision_prevents_data_access(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p/"dev").mkdir()
            (p/"dev/report.json").write_text('{"passed":true}')
            with patch.object(h.e.bi,"panel",side_effect=AssertionError("premature access")):
                with self.assertRaisesRegex(ValueError,"Digest mismatch"):
                    h.evaluate(p,p,p,p,p)

    def test_denied_if_any_gate_failed_or_mismatched(self):
        with self.assertRaises(ValueError):
            h.require_dev({"passed":True,"panel":"holdout"})
        with self.assertRaises(ValueError):
            h.require_dev({"passed":False,"panel":"dev"})

    def test_picks_no_runners_up_and_keeps_all_old_locations(self):
        a,b,c=item(0,120,-4),item(240,360,-4),item(420,540,4)
        with patch.object(h.f,"decode",return_value=(h.f.render([a]),h.f.render([a,b,c]),
                                                     [a,b,c],[False,True,True])):
            base,pred=h.filtered("A"*540,None,None,None,MODEL,0)
        self.assertEqual(h.f.structures(base),{a.key})
        self.assertEqual(h.f.structures(pred),{a.key,c.key})

    def test_control_must_reproduce_all_registered_counts(self):
        base=dict(tx_f1=130/317,ref_hits=108,emp_fp=2,bp_f1=.786446045195526,n_win=102,
                  pred_genes=137,ref_genes=147,tot_emp=12,ic_f1=.4330708661417323)
        h.control(base)
        for key in base:
            with self.assertRaises(ValueError):
                h.control({**base,key:0})
