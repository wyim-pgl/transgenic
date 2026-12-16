"""A single threshold is selected on exact new calls in reserved training windows."""
import math
import unittest

import ep4_long_filter as lf
from test_ep4_detection import MODEL, item


class Filter(unittest.TestCase):
    def test_only_overlap_of_coding_bases_on_the_same_strand_is_protected(self):
        old = {("+", ((30,90),(270,330)))}
        corrected = [item(0,60,-12),item(90,270,-12),item(270,330,-12,strand="-"),
                     item(330,390,4)]
        flags = lf.new_locations(old,corrected)
        self.assertEqual(flags,[False,True,True,True])
        self.assertEqual(lf.keep(corrected,flags,MODEL,0),[corrected[0],corrected[3]])

    def test_keep_ties_with_the_exact_cost_adjustment(self):
        c = item(0,600,0)
        self.assertAlmostEqual(lf.value(MODEL,c),-math.log(2))
        self.assertEqual(lf.keep([c],[True],MODEL,lf.value(MODEL,c)),[c])
        self.assertEqual(lf.keep([],[],MODEL,0),[])
        with self.assertRaises(ValueError):
            lf.keep([c],[True],MODEL,float("nan"))

    def test_largest_cutoff_meets_both_the_pooled_and_length_quotas(self):
        a = {30720:list(range(10)),61440:list(range(10)),129024:list(range(10))}
        self.assertEqual(lf.cutoff(a),1)
        a[129024] = [-10,-9,-8,-7,-6]
        self.assertEqual(lf.cutoff(a),-9)
        a[129024] = []
        with self.assertRaises(ValueError):
            lf.cutoff(a)
        a[129024] = [math.inf]
        with self.assertRaises(ValueError):
            lf.cutoff(a)

    def test_one_exact_per_length_cannot_be_dropped(self):
        self.assertEqual(lf.cutoff({30720:[-3],61440:[-4],129024:[2]}),-4)

    def test_reserve_outcomes_cannot_train_the_model(self):
        fit = [lf.Example(30720,False,item(0,300,0),new,matched,False)
               for new,matched in ((False,90),(True,210))]
        reserve = [lf.Example(bp,True,item(0,300,0),True,300,True)
                   for bp in (30720,61440,129024)]
        negative = lf.Example(129024,True,item(0,900,0),True,0,False)
        first = lf.calibrate(fit+reserve)
        second = lf.calibrate(fit+reserve+[negative])
        self.assertEqual(first["model"],second["model"])
        self.assertEqual(first["threshold"],second["threshold"])
        self.assertEqual(second["fit_calls"],2)
        self.assertEqual(second["reserved"]["all"]["unmatched_removed"],900)
        self.assertEqual(second["reserved"]["all"]["exact_removed"],0)

    def test_corrupt_panel_fails_before_loading_the_ranker(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"train.jsonl").write_text("changed")
            path = root/"manifest.json"
            lf.CU.write_json_atomic(path,dict(training=lf.TRAINED,head=lf.HEAD,
                encoder=lf.rank.FROZEN_ENCODERS,corpus=lf.bi.CORPUS_SHA,indices=lf.bi.rank_panel.INDEX_SHA,
                prior=lf.rank.PANEL_SHA,excluded=lf.bi.PANELS,panel=lf.CU.file_sha256(root/"train.jsonl")))
            with self.assertRaisesRegex(ValueError,"Unregistered calibration inputs"):
                lf.train(root,lf.CU.file_sha256(path),root/"missing",root/"result")
