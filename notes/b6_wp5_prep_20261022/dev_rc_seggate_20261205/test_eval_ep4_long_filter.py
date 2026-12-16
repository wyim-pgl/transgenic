"""Development gates and paired-base accounting for the location filter."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from test_eval_boundary_heads import metrics
from test_ep4_detection import item, MODEL
import eval_ep4_long_filter as ev


class FilterDecision(unittest.TestCase):
    def test_all_three_lengths_and_both_types_of_error_are_required(self):
        baseline = metrics(.331,.2069)
        passed = metrics()
        for n in (30720,61440):
            baseline[f"tier_{n}"]={"tx_f1":.4}
            passed[f"tier_{n}"]={"tx_f1":.41}
        before = dict(unmatched_bp=30,new_zero=4)
        after = dict(unmatched_bp=20,new_zero=3)
        self.assertEqual(ev.reject(baseline,passed,before,after),[])
        for key in before:
            self.assertTrue(ev.reject(baseline,passed,before,{**after,key:before[key]}))
        for n in (30720,61440,129024):
            failed = deepcopy(passed)
            failed[f"tier_{n}"]["tx_f1"]=baseline[f"tier_{n}"]["tx_f1"]
            self.assertTrue(ev.reject(baseline,failed,before,after))
        passed["all"]["bp_p"]=.8279
        self.assertIn("base precision",ev.reject(baseline,passed,before,after))

    def test_zero_partial_exact_and_opposite_strand(self):
        a=item(0,60,-1)
        b=item(60,240,0)
        c=item(300,420,1,strand="-")
        d=item(0,60,0,strand="-")
        gold={a.key,("+",((120,180),)),c.key}
        counts=ev.counts(gold,[a,b,c,d],[False,True,True,True])
        self.assertEqual(counts["new_zero"],1)
        self.assertEqual(counts["new_exact"],1)
        self.assertEqual(counts["unmatched_bp"],180)
        self.assertEqual(counts["matched_bp"],240)
        self.assertEqual(counts["exact"],2)
        self.assertEqual(counts["calls"],4)

    def test_block_unknown_policy_before_dev(self):
        f=ev.lf
        with tempfile.TemporaryDirectory() as t:
            path=Path(t)/"policy.json"
            data=dict(features=f.rank.FEATURES,code=f.CU.file_sha256(Path(f.__file__)),
                      training=f.TRAINED,k5=f.e.det.FROZEN,panel=f.PANEL,head=f.HEAD,
                      model=dict(weights=MODEL.weights,intercept=0),threshold=-1.3)
            f.CU.write_json_atomic(path,data)
            model,limit=ev.read_policy(path,f.CU.file_sha256(path))
            self.assertEqual(limit,-1.3)
            self.assertEqual(tuple(model.weights),MODEL.weights)
            with self.assertRaises(ValueError):
                ev.read_policy(path,"bad")
            for patch in ({"code":"wrong"},{"head":"e2_full"},{"panel":"other"},
                          {"model":dict(weights=[1],intercept=3)},{"threshold":float("nan")}):
                f.CU.write_json_atomic(path,{**data,**patch})
                with self.assertRaises(ValueError):
                    ev.read_policy(path,f.CU.file_sha256(path))

    def test_score_archive_must_match_even_if_calls_do_not_change(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            file = root/"rn_1.npz"
            file.write_bytes(b"original")
            digests = {"rn_1.npz":ev.CU.file_sha256(file)}
            self.assertEqual(ev.checked(root,"rn_1.npz",digests).read(),b"original")
            file.write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError,"Digest mismatch"):
                ev.checked(root,"rn_1.npz",digests)
            with self.assertRaises(ValueError):
                ev.checked(root,"rn_2.npz",digests)

    def test_parsed_json_is_always_the_payload_that_was_hashed(self):
        from unittest.mock import Mock
        import json
        import hashlib
        f = Mock()
        data = b'{"pinned":true}'
        f.read_bytes.side_effect = [data,b'{"pinned":false}']
        self.assertTrue(json.loads(ev.verified(f,hashlib.sha256(data).hexdigest()))["pinned"])
        f.read_bytes.assert_called_once()
        with self.assertRaises(ValueError):
            ev.verified(f,hashlib.sha256(data).hexdigest())
