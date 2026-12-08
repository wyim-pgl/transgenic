"""CPU unit tests for eos_gate_fallback, eval_chr4_ev_b2, and analyze_dev_rc_seggate."""
from __future__ import annotations

import math
import tempfile
from pathlib import Path
import sys
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import eos_gate_fallback as EGF  # noqa: E402
import eval_chr4_ev_b2 as EVB2  # noqa: E402
import analyze_dev_rc_seggate as AN  # noqa: E402


class _FakeBase:
    @staticmethod
    def _reorder_cache(past_kv, idx_t):
        return past_kv


def _make_toy_model(torch_mod, steps_probs):
    class _ToyModel:
        """Deterministic toy decoder exercising EOS gating, dead-end p_eos=1.0, and fallback."""

        vocab_size = 6  # 0=pad, 1=bos, 2=eos, 3=empty, 4=good_tok, 5=bad_tok

        def __init__(self, probs_list):
            self.steps_probs = probs_list
            self.beta_poe = torch_mod.nn.Parameter(torch_mod.zeros(1))
            self.w_poe = torch_mod.ones(1)
            self.base = _FakeBase()

        def forward_decode_step(self, sequences, feats_cur, past_key_values=None, use_cache=True):
            step = sequences.shape[1] - 1
            probs = torch_mod.tensor(self.steps_probs[min(step, len(self.steps_probs) - 1)], dtype=torch_mod.float32)
            logits = torch_mod.log(probs.clamp_min(1e-12)).unsqueeze(0).expand(sequences.shape[0], -1).clone()
            return logits, None

    return _ToyModel(steps_probs)


def _identity_proc(sequences, scores):
    out = scores.clone()
    for i in range(sequences.shape[0]):
        # On step 2 after tok 5, disallow tok 4 so beam continues only via tok 5 (with low raw log-prob) or gated EOS
        if sequences.shape[1] == 3 and int(sequences[i, -1].item()) == 5:
            out[i, 4] = float("-inf")
        # Once sequence has two trailing tok 5s, grammar leaves ONLY EOS (2) -> forces p_eos = 1.0!
        if sequences.shape[1] >= 4 and int(sequences[i, -1].item()) == 5 and int(sequences[i, -2].item()) == 5:
            out[i] = float("-inf")
            out[i, 2] = 0.0
    return out


class TestDevRcSeggate(unittest.TestCase):
    def test_eos_gate_fallback_distinguishes_initial_and_accepted_peos(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")
        # Step 0 (len=1): prefer tok 4 (0.99)
        # Step 1 (len=2): tok 2 has p_eos=0.45 (<0.5), tok 5 has 0.55; [2,4,2] score ~ -0.27
        # Step 2 (len=3): tok 4 masked out; unrenorm tok 2=0.01 (renorm 0.167<0.5), tok 5=0.05 -> [2,4,5,5,2] score ~ -0.72 < -0.27!
        #                 So ungated picks [2,4,2]; gated continues to [2,4,5,5,2] -> p_eos=1.0 -> dead_end -> fallback to [2,4,2]!
        probs = [
            [1e-6, 1e-6, 0.005, 1e-6, 0.99, 0.005],
            [1e-6, 1e-6, 0.45, 1e-6, 1e-6, 0.55],
            [1e-6, 1e-6, 0.01, 1e-6, 0.94, 0.05],
            [1e-6, 1e-6, 1.00, 1e-6, 0.00, 0.00],
        ]
        model = _make_toy_model(torch, probs)
        feats = {"x": torch.zeros(1, 4)}

        def fake_val(seq_ids, *a, **kw):
            if 5 in seq_ids:
                return {"status": "grammar_dead_end", "gsf_v2s": ""}
            return {"status": "non-empty-valid", "gsf_v2s": "ok"}

        # 1) Ungated: picks earlier EOS at step 1 (seq=[2, 4, 2], p_eos=0.45)
        bd0, val0, tr0 = EGF.make_gated_decode_hooks(fake_val, lambda x: x, eos_min_prob=None)
        ids0 = bd0(model, feats, _identity_proc, num_beams=2, max_length=10, eos_token_id=2, empty_token_id=3)
        res0 = val0(ids0)
        self.assertEqual(res0["status"], "non-empty-valid")
        self.assertEqual(ids0, [2, 4, 2])
        self.assertAlmostEqual(tr0.initial_p_eos, 0.45, places=3)
        self.assertAlmostEqual(tr0.accepted_p_eos, 0.45, places=3)
        self.assertEqual(tr0.fallback, 0)

        # 2) Gated at 0.5: [2,4,2] & [2,4,5,2] gated; hits forced p_eos=1.0 at [2,4,5,5,2] -> dead_end -> fallback to [2,4,2]
        bd1, val1, tr1 = EGF.make_gated_decode_hooks(fake_val, lambda x: x, eos_min_prob=0.5)
        ids1 = bd1(model, feats, _identity_proc, num_beams=2, max_length=10, eos_token_id=2, empty_token_id=3)
        self.assertEqual(ids1, [2, 4, 5, 5, 2])
        res1 = val1(ids1)
        self.assertEqual(res1["status"], "non-empty-valid")
        self.assertGreaterEqual(tr1.fallback, 1)
        self.assertEqual(tr1.first_status, "grammar_dead_end")
        self.assertEqual(tr1.initial_p_eos, 1.0)
        self.assertAlmostEqual(tr1.accepted_p_eos, 0.45, places=3)

        # 3) Next call with fallback failing should not leak previous accepted results and keeps fallback=0
        bd2, val2, tr2 = EGF.make_gated_decode_hooks(lambda *a, **k: {"status": "grammar_dead_end", "gsf_v2s": ""}, lambda x: x, eos_min_prob=0.5)
        ids2 = bd2(model, feats, _identity_proc, num_beams=2, max_length=10, eos_token_id=2, empty_token_id=3)
        res2 = val2(ids2)
        self.assertEqual(res2["status"], "grammar_dead_end")
        self.assertEqual(tr2.fallback, 0)
        self.assertIsNone(tr2.accepted_p_eos)
        self.assertIn("fallback", tr2.to_dict())
        self.assertEqual(tr2.to_dict()["fallback"], 0)

    def test_same_strand_recovery_and_covered_prefix(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            ref = p / "ref.gff3"
            pred = p / "pred.gff3"
            # Two ref genes: g1 (+) at [100, 200], g2 (-) at [300, 400]
            ref.write_text(
                "Chr4\tref\tmRNA\t101\t200\t.\t+\t.\tID=m1;Parent=g1\n"
                "Chr4\tref\tCDS\t101\t200\t.\t+\t0\tParent=m1\n"
                "Chr4\tref\tmRNA\t301\t400\t.\t-\t.\tID=m2;Parent=g2\n"
                "Chr4\tref\tCDS\t301\t400\t.\t-\t0\tParent=m2\n"
            )
            # Pred hits g1 on +, but overlaps g2 ONLY on WRONG strand (+)
            pred.write_text(
                "Chr4\tpred\tmRNA\t151\t200\t.\t+\t.\tID=pm1;Parent=pg1\n"
                "Chr4\tpred\tCDS\t151\t200\t.\t+\t0\tParent=pm1\n"
                "Chr4\tpred\tmRNA\t301\t400\t.\t+\t.\tID=pm2;Parent=pg2\n"
                "Chr4\tpred\tCDS\t301\t400\t.\t+\t0\tParent=pm2\n"
            )
            cov = np.zeros(500, dtype=bool)
            cov[100:200] = True  # only g1 covered
            rec = EVB2.compute_same_strand_recovery(ref, pred, "Chr4", 500, tile_cov=cov)
            self.assertEqual(rec["n_ref_genes_with_cds"], 2)
            self.assertEqual(rec["ref_genes_cds_ov1bp_hit"], 1)
            self.assertEqual(rec["ref_genes_cds_ov1bp_miss"], 1)
            self.assertAlmostEqual(rec["covered_prefix_same_strand_cds_recall"], 0.5, places=4)

    def test_prereg_gate_and_helixer_parser(self):
        base = {"bp_f1": 0.70, "bnd_f1": 0.58, "iv_f1": 0.53, "tx_f1": 0.33, "ic_f1": 0.30, "emp_fp": 0}
        b129 = {"bp_f1": 0.57, "bnd_f1": 0.50, "iv_f1": 0.47, "tx_f1": 0.29, "ic_f1": 0.26, "emp_fp": 0}
        good = {**base, "bp_f1": 0.72}
        g129 = {**b129, "bp_f1": 0.62}
        ok, rs = AN.check_prereg_gate(good, base, g129, b129)
        self.assertTrue(ok, rs)

        # Fail if 129k does not improve even when overall improves
        ok2, _ = AN.check_prereg_gate(good, base, b129, b129)
        self.assertFalse(ok2)

        # Fail if emp_fp increases or tx_f1 drops > 0.005
        ok3, _ = AN.check_prereg_gate({**good, "emp_fp": 1}, base, g129, b129)
        self.assertFalse(ok3)
        ok4, _ = AN.check_prereg_gate({**good, "tx_f1": 0.324}, base, g129, b129)
        self.assertFalse(ok4)

        with tempfile.TemporaryDirectory() as td:
            hg = Path(td) / "helixer.gff3"
            hg.write_text(
                "loc_1\thelixer\tmRNA\t1\t100\t.\t+\t.\tID=t1;Parent=g1\n"
                "loc_1\thelixer\tCDS\t1\t40\t.\t+\t0\tParent=t1\n"
                "loc_1\thelixer\tCDS\t61\t100\t.\t+\t0\tParent=t1\n"
            )
            parsed = AN.load_helixer_cds_structures(hg)
            c_s, tx_s, ic_s, grps = parsed["loc_1"]
            self.assertEqual(c_s, {(0, 40, "+"), (60, 100, "+")})
            self.assertEqual(tx_s, {("+", ((0, 40), (60, 100)))})
            self.assertEqual(ic_s, {("+", ((40, 60),))})
            self.assertEqual(len(grps), 1)


if __name__ == "__main__":
    unittest.main()
