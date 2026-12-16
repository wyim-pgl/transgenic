"""Coverage, weighting and restart checks for the frozen representation."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import boundary_features as bf


class Features(unittest.TestCase):
    def test_positive_short_and_high_score_negatives_are_not_subsampled(self):
        n = 1024
        labels = np.zeros(n+1, dtype=np.int64)
        labels[[0, 20, 101, n]] = (1, 4, 2, 8)
        short = np.zeros(n+1, dtype=bool)
        short[400:450] = True
        logit = np.zeros(n+1)
        logit[106] = 9.0
        idx, w = bf.choose(31, labels, short, logit)
        self.assertTrue(set([0, 20, 101, 106, n]+list(range(400,450))) <= set(idx))
        self.assertEqual(len(idx), len(set(idx)))
        self.assertAlmostEqual(float(w.sum()), n+1, places=2)
        np.testing.assert_array_equal(idx, bf.choose(31, labels, short, logit)[0])
        self.assertEqual(w[idx == 106].item(), 1.0)

    def test_short_means_strictly_below_300_and_terminal_boundary_is_valid(self):
        gsf = "0|CDS1|300|+|A>CDS1<gene>320|CDS2|401|-|A;420|CDS1|600|-|A>CDS1|CDS2"
        yes = bf.short_sites(gsf, 600)
        self.assertTrue(yes[320:402].all() and yes[420:601].all())
        self.assertFalse(yes[:320].any() or yes[402:420].any())

    def test_small_window_with_no_remaining_positions(self):
        idx, w = bf.choose(1, np.ones(4), np.zeros(4, dtype=bool), np.zeros(4))
        np.testing.assert_array_equal(idx, np.arange(4))
        np.testing.assert_array_equal(w, np.ones(4))

    def test_fast_tokenizer_rejects_symbols_outside_the_checked_mapping(self):
        lut = bf.token_map(lambda dna: {"input_ids": ["ACGTNRYSWKMBDHV".index(c)+7 for c in dna]+[1]})
        np.testing.assert_array_equal(bf.token_ids(np.array([b"TGNA", b"GCAC"]), lut),
                                      [[10,9,11,7],[9,8,7,8]])
        with self.assertRaises(ValueError):
            bf.token_ids(np.array([b"ACZX"]), lut)

    def test_checkpoint_cannot_be_reused_with_changed_inputs_or_bytes(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "p.npz"
            path.write_bytes(b"stored")
            inputs = {"source": "first", "encoder": "same"}
            bf.finish(path, inputs, 40)
            self.assertEqual(bf.completed(path, inputs)["positions"], 40)
            with self.assertRaises(ValueError):
                bf.completed(path, {**inputs, "source": "second"})
            path.write_bytes(b"underwrite")
            with self.assertRaises(ValueError):
                bf.completed(path, inputs)

    def test_iupac_lookup_uses_frozen_tokenizer_ids(self):
        symbols = "ACGTRYSWKMBDHVN"
        def tokenizer(s):
            return {"input_ids":[{"A":7,"C":8,"G":9,"T":10,"N":11}.get(c,6) for c in s]+[1]}
        table = bf.token_map(tokenizer)
        np.testing.assert_array_equal(bf.token_ids(np.array([symbols.encode()]),table)[0],
                                      tokenizer(symbols)["input_ids"][:-1])
