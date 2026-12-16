"""The diagnostic chromosomes cannot bypass the registered validation or replay checks."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

import eval_ep4_long_chrom as c
from test_ep4_detection import item, MODEL


class Diagnostic(unittest.TestCase):
    def test_no_access_if_holdout_is_missing_or_wrong(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            with patch.object(c.cache,"chromosome",side_effect=AssertionError("premature access")):
                with self.assertRaises(FileNotFoundError):
                    c.validate(root)
                (root/"dev").mkdir()
                (root/"dev/report.json").write_text('{"passed":true}')
                with self.assertRaises(ValueError):
                    c.validate(root)

    def test_every_logit_verified_including_the_last_boundary(self):
        seg=np.zeros((24,11),dtype=np.float16)
        bnd=np.zeros((25,11),dtype=np.float16)
        changed=bnd.copy()
        changed[-1,10]=1
        c.same((seg,bnd),(seg,bnd))
        with self.assertRaises(ValueError):
            c.same((seg,bnd),(seg,changed))

    def test_tile_checks_original_then_renders_only_retained_calls(self):
        a,b,candidate=item(0,120,-4),item(240,360,-4),item(420,540,4)
        original=c.f.render([a])
        tile=dict(start0=90,end0=630)
        record=dict(tile_idx=9,ws=90,we=630,dag_de_novo=dict(gsf_v2s=original))
        with patch.object(c.f,"decode",return_value=(original,c.f.render([a,b,candidate]),
                                                   [a,b,candidate],[False,True,True])):
            new,features,removed=c.process(9,tile,record,"A"*540,None,None,None,MODEL,0)
            self.assertEqual(c.f.structures(new),{a.key,candidate.key})
            self.assertEqual(len(features),2)
            self.assertEqual(removed,1)
            with self.assertRaises(ValueError):
                c.process(8,tile,record,"A"*540,None,None,None,MODEL,0)

    def test_no_silent_partial_gff(self):
        x=dict(n_tiles=604,tile_status={"empty":10,"non-empty-valid":594},n_pred_genes=203,
               gffcompare=dict(status="ok"),gff3_integrity=dict(n_genes=203,n_mrnas=203,n_cds=450,
               bad_coords=0,bad_phase=0,bad_strand=0,dup_g=0,dup_m=0))
        c.check_report(x,604)
        with self.assertRaises(ValueError):
            c.check_report(x,605)
        x["gff3_integrity"]["bad_phase"]=1
        with self.assertRaises(ValueError):
            c.check_report(x,604)
