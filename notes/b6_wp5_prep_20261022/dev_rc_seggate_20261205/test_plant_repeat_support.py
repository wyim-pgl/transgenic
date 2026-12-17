"""Synthetic tests only. Real annotations stay gated by the completed panel."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import plant_repeat_support as s
from independent_inputs import digest


def model(a, b, st="+"):
    return "chr", st, ((a,b),)


class Evidence(unittest.TestCase):
    def setUp(self):
        self.genome = {"chr": "A"*60}
        self.genes = {"g1": {model(0,4), model(6,10)}, "g2": {model(20,24)}}
        self.gold = set.union(*self.genes.values())
        self.ref = s.reference_masks(self.genome, self.genes)
        self.rna = s.mark(self.genome, [model(12,13,"?"), model(32,35,"-")])
        self.protein = s.mark(self.genome, [model(35,37), model(36,37)])
        self.red = {"chr": bytearray(60)}
        for a,b in ((0,4),(20,24),(25,29),(32,34),(35,38),(42,44)):
            self.red["chr"][a:b]=b"\x01"*(b-a)
        self.order = {("chr",0):0}
        self.w = np.ones((10,1))
        self.args = (self.red, self.genes, self.rna, self.protein, self.order, self.w)

    def test_exact_differs_from_locus_support(self):
        for k,expected in [(model(0,4),0), (model(2,4),1), (model(0,4,"-"),2),
                           (model(4,6),3), (model(10,12),4)]:
            self.assertEqual(s.relationship(k,self.gold,self.ref), expected)
        self.assertEqual(s.relationship(("chr","+",((14,16),(26,27))), self.gold, self.ref),3)

    def test_mask_is_boolean_and_unknown_or_reverse_orientation_protects(self):
        self.assertEqual(s.support(model(12,15), self.rna),1)
        self.assertEqual(s.support(model(32,35), self.rna),1)
        self.assertEqual(s.support(model(32,35,"-"), self.rna),3)
        self.assertEqual(s.support(model(35,40), self.protein),2)
        self.assertEqual(s.support(model(35,39), self.protein),3)
        self.assertEqual(s.support(model(37,40), self.protein),0)

    def test_demonstrate_net_cost_and_protection_without_using_reference_as_filter(self):
        calls = self.gold | {model(25,29),model(32,35),model(35,39),model(42,46)}
        result=s.audit("x","HEL",calls,*self.args)
        base, = (u for u in result["filters"] if u["filter"]=="none")
        self.assertEqual((base["tp"],base["pred"],base["ref"],base["removed_fp"]),(3,7,3,0))
        a,b = (u for u in result["filters"] if u["cut"]=="ge50")
        self.assertEqual((a["removed_fp"],a["removed_tp"],a["lost_genes"]), (4,2,1))
        self.assertEqual((b["removed_fp"],b["removed_tp"],b["lost_genes"]), (2,2,1))
        self.assertEqual((b["pred"],b["tp"],b["recall"]),(3,1,1/3))
        self.assertAlmostEqual(b["delta_f1"],b["low"])
        self.assertEqual(b["low"],b["high"])
        self.assertEqual(sum(r["n"] for r in result["support"]),7)
        self.assertEqual(sum(r["pred"] for r in result["strata"]),7)
        self.assertEqual(sum(r["ref"] for r in result["strata"]),3)
        self.assertEqual(sum(r["tp"] for r in result["strata"]),3)
        self.assertEqual(len(calls),7)
        self.assertEqual((len(self.genes["g1"]),len(self.genes["g2"])),(2,1))

    def test_empty_prediction_denominator_and_reference_recall(self):
        result=s.audit("x","HEL",{model(0,4)},*self.args)
        row=next(r for r in result["filters"] if r["cut"]=="full")
        self.assertEqual(row["pred"],0)
        self.assertIsNone(row["precision"])
        self.assertEqual(row["f1"],0.0)
        self.assertEqual(row["lost_genes"],1)

    def test_signed_fp_gap_is_not_raw_count_gap(self):
        x=s.audit("x","HEL",{model(0,4),model(6,10),model(25,29)},*self.args)
        y=s.audit("x","TG_DN",{model(6,10),model(30,32)},*self.args)
        g=s.paired_gap("x",x["blocks"],y["blocks"],self.w)
        rows={r["component"]:r for r in g if r["cut"]=="ge50"}
        self.assertEqual(rows["repeat_total"]["delta"],2)
        self.assertEqual(rows["repeat_tp"]["delta"],1)
        self.assertEqual(rows["repeat_fp"]["delta"],1)
        self.assertEqual(rows["repeat_outside_no_evidence"]["delta"],1)
        self.assertEqual(rows["other_fp"]["delta"],-1)

    def test_bootstrap_unique_total_before_quantiles(self):
        hel = np.zeros((2,6,5),dtype=int)
        tg = np.zeros_like(hel)
        # The repeated and non-repeated components trade off exactly.
        hel[0,3,0] = hel[1,0,1] = 2
        tg[0,0,1] = tg[1,3,0] = 1
        weights = np.array([[2,0],[0,2],[1,1]])
        rows = s.paired_gap("x",hel,tg,weights)
        row, = (r for r in rows if r["component"]=="unique_total")
        self.assertEqual((row["cut"],row["delta"],row["low"],row["high"]),("all",2,2,2))

    def test_matching_source_disclosure(self):
        for arm in ("HEL","ANN","TIB","TG_DN","Hybrid_HEL","TG_LR"):
            self.assertEqual(s.exposure(arm),"neither")
        for arm in ("TG_PROT","GAL","MP","A1_GAL"):
            self.assertEqual(s.exposure(arm),"protein")
        for arm in ("TG_EV","BR3","B_lr_ont_BR3"):
            self.assertEqual(s.exposure(arm),"both")

    def test_refuse_partial_panel_or_changed_summary(self):
        with TemporaryDirectory() as temp:
            d=Path(temp)
            inv=d/"inv.tsv"
            inv.write_text("state\nwaiting\n")
            (d/"COMPLETE.json").write_text(json.dumps(dict(arms=61)))
            with self.assertRaises(ValueError):
                s.panel_gate(d,inv,digest(inv),digest(d/"COMPLETE.json"))
            with self.assertRaises(ValueError):
                s.panel_gate(d,inv,digest(inv),"0"*64)
