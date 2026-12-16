"""Evaluate fixed heads, with no selection or tuning on the holdout."""
from copy import deepcopy
import unittest

import numpy as np

import eval_boundary_heads as e


def metrics(tx=.35, long=.218, hits=116, p=.844):
    return dict(all=dict(tx_f1=tx, ref_hits=hits, bp_p=p, bp_f1=.79, ic_f1=.34, emp_fp=2),
                tier_129024=dict(tx_f1=long), short_exact=1, ex1_exact=14)


class HeadEvaluation(unittest.TestCase):
    def test_thresholds_and_tiebreak(self):
        k5 = metrics(.331, .2069,113)
        self.assertFalse(e.reject(metrics(), k5))
        for change in ({'tx_f1':.331},{'bp_p':.827},{'bp_f1':.7849},{'ic_f1':.3349},
                       {'ref_hits':112},{'emp_fp':3}):
            altered = metrics()
            altered['all'].update(change)
            self.assertTrue(e.reject(altered,k5))
        self.assertTrue(e.reject(metrics(long=.2069),k5))
        self.assertTrue(e.reject({**metrics(),"short_exact":0},k5))
        self.assertTrue(e.reject({**metrics(),"ex1_exact":12},k5))
        self.assertEqual(e.choose(k5, {"a":metrics(p=.84),"b":metrics(p=.85)}), "b")
        self.assertEqual(e.choose(k5, {"a":metrics(hits=113),"b":metrics(hits=115)}), "b")
        self.assertIsNone(e.choose(k5, {"a":metrics(p=.82)}))

    def test_pin_must_match_heads_and_eligible_result_before_holdout(self):
        trials = {k: metrics(.34) for k in e.TRIALS}
        trials["e1_half"] = metrics()
        r = dict(panel="dev", training_sha256="ab", k5=metrics(.331,.2069), trials=trials,
                 chosen="e1_half", data_sha256=e.rank.DEV_SHA, k5_sha256=e.det.FROZEN)
        self.assertEqual(e.require_winner(r,"ab"), "e1_half")
        for change in (dict(panel="holdout"),dict(chosen=None),dict(training_sha256="cd"),
                       dict(trials={"e1_half":metrics()}),dict(data_sha256="changed"),dict(k5_sha256="changed"),
                       dict(trials={"e1_half":metrics(p=.8)})):
            with self.assertRaises(ValueError):
                e.require_winner({**r,**change},"ab")

    def test_holdout_requires_all_registered_guards(self):
        for k,v in [('tx_f1',.3499),('ref_hits',115),('emp_fp',3),('bp_f1',.784)]:
            current = deepcopy(metrics())
            current['all'][k]=v
            self.assertFalse(e.holdout_ok(metrics(), current))
        self.assertTrue(e.holdout_ok(metrics(),metrics()))

    def test_gain_and_loss_consider_the_complete_chain(self):
        row = dict(gff="0|CDS1|120|+|A>CDS1<gene>120|CDS1|300|+|A>CDS1",sequence="N"*30720)
        a,b = row['gff'].split("<gene>")
        result = e.score([row], [a], [b])
        self.assertEqual((result["all"]["gained_exact"],result["all"]["lost_exact"]), (1,1))

    def test_padding_maps_before_trimming_reverse_scores(self):
        rng=np.random.default_rng(20)
        x,y = rng.normal(size=(12,11)),rng.normal(size=(13,11))
        base=e.blend((x,y),(x+1,y+1),10)
        full=e.enc.oof.RE.ensemble_fwd_rc_logits(x,y,x+1,y+1,w_rc=.25,max_bnd_boost=.15)
        for got,vals,n in zip(base,full,[10,11]):
            np.testing.assert_array_equal(got,vals[:n].astype(np.float16))

    def test_final_tie_does_not_depend_on_serialization_order(self):
        base = metrics(.33,.2)
        a,b = {"e1_half":metrics(),"e1_full":metrics()}, {"e1_full":metrics(),"e1_half":metrics()}
        self.assertEqual(e.choose(base,a),e.choose(base,b))

    def test_stored_panel_and_full_tile_rounding(self):
        rng = np.random.default_rng(581)
        f = (rng.normal(size=(12,11)),rng.normal(size=(13,11)))
        r = (rng.normal(size=(12,11)),rng.normal(size=(13,11)))
        rounded = [x.astype(np.float16) for x in (*f,*r)]
        expected = e.enc.oof.RE.ensemble_fwd_rc_logits(*rounded,w_rc=.25,max_bnd_boost=.15)
        for x,y in zip(e.blend(f,r,12,panel=True), expected):
            np.testing.assert_array_equal(x, y.astype(np.float16))

    def test_broken_head_stops_before_loading_holdout_rows(self):
        import json
        import sys
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import patch,Mock
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            path = root/"dev/report.json"
            path.parent.mkdir()
            trials = {k:metrics(.34) for k in e.TRIALS}
            trials["e1_half"] = metrics()
            report = dict(trials=trials, k5=metrics(.331,.2069), chosen="e1_half", panel="dev",
                          k5_sha256=e.det.FROZEN, data_sha256=e.rank.DEV_SHA, training_sha256="test")
            path.write_text(json.dumps(report))
            args = SimpleNamespace(panel="holdout", trained=root, out=root, a2=root, base=root, sha256="test",
                                   dev_sha256=e.CU.file_sha256(path))
            with patch.dict(sys.modules, torch=Mock()), patch.object(e.bi,"panel",side_effect=AssertionError("panel opened")), \
                    patch.object(e,"load_heads",side_effect=ValueError("bad head")):
                with self.assertRaisesRegex(ValueError, "bad head"):
                    e.evaluate(args)
