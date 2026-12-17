"""One pair of input modes may share pre-evidence activations for this window only."""
import unittest
from types import SimpleNamespace

try:
    import torch
except ImportError:
    torch = None

from plant_share import shared_dna


@unittest.skipIf(torch is None, "torch not installed")
class Share(unittest.TestCase):
    def setUp(self):
        class Encoder:
            calls = 0

            def forward(self, ids):
                self.calls += 1
                return ids.float()

        self.hyena = Encoder()
        self.model = SimpleNamespace(
            training=False, base=SimpleNamespace(get_encoder=lambda: SimpleNamespace(hyena=self.hyena))
        )
        self.ids = torch.tensor([[1, 2, 3]])

    def test_two_strands_once_and_restore(self):
        with torch.inference_mode():
            with shared_dna(self.model):
                x = self.hyena.forward(self.ids)
                y = self.hyena.forward(self.ids.flip(-1))
                self.assertIs(self.hyena.forward(self.ids.clone()), x)
                self.assertIs(self.hyena.forward(self.ids.flip(-1)), y)
                self.assertEqual(self.hyena.calls, 2)
            self.assertNotIn("forward", vars(self.hyena))
            with shared_dna(self.model):
                self.assertIsNot(self.hyena.forward(self.ids), x)

    def test_different_window_is_rejected_and_restored(self):
        with torch.inference_mode(), self.assertRaises(ValueError), shared_dna(self.model):
            for x in range(3):
                self.hyena.forward(self.ids + x)
        self.assertNotIn("forward", vars(self.hyena))
        with self.assertRaises(ValueError), shared_dna(self.model):
            pass
        self.model.training = True
        with torch.inference_mode(), self.assertRaises(ValueError), shared_dna(self.model):
            pass

    def test_paired_run_keeps_two_output_receipts(self):
        import gzip, json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        import numpy as np
        import plant_channels as c

        class Dummy:
            def eval(self):
                return self

            def requires_grad_(self, flag):
                return self

            def window(self, ch, a, b):
                return np.ones((b - a, 7), np.float16)

        def stream(dna, model, context, spec, seq, rn, lookups, verify):
            self.assertTrue(verify)
            self.assertEqual(set(lookups), {"TG_PROT", "TG_EV"})
            return {arm: (np.zeros((3, 11)), np.zeros((4, 11))) for arm in lookups}

        def make_track(root, sp, k, h, fa, seqs, spec):
            w = 1 if k == "protein" else 7
            return SimpleNamespace(window=lambda ch, a, b: np.ones((b - a, w), np.float16))

        dummy = SimpleNamespace(TRACK_SPEC_SHA="abc")
        tile = dict(chrom="a", start0=0, end0=3, model_len=3, is_leftmost=True, is_rightmost=True)
        panel = dict(nuclear_fasta_sha256="ff"), {"a": "ATG"}, [tile] * 7
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with (
                patch.object(c, "checked_modules"),
                patch.object(c.dna, "panel", return_value=panel),
                patch.object(c.cache.oof.RE, "load_b6_track_spec", return_value=dummy),
                patch.object(c.cache, "load_ep4", return_value=(Dummy(), None)),
                patch.object(c, "Tracks", side_effect=make_track),
                patch("plant_share.paired_logits", side_effect=stream),
                patch.object(c, "filtered", side_effect=lambda s, l, h, mode: mode),
                patch.object(torch.cuda, "max_memory_allocated", return_value=0),
            ):
                c.run(root, 0, root / "TG_EV" / "foo", "TG_EV", ["xx", "yy"], False, paired=True)
            for arm in ("TG_PROT", "TG_EV"):
                d = root / arm / "foo"
                meta = json.loads((d / "done.json").read_text())
                self.assertEqual(
                    meta["sources"],
                    {"protein": "yy"} if arm == "TG_PROT" else {"protein": "yy", "assembly_proxy": "xx"},
                )
                self.assertEqual(meta["dna_replays"], 1)
                with gzip.open(d / "tiles.jsonl.gz", "rt") as f:
                    r = json.loads(f.read())
                self.assertEqual(r[-1], {arm: "de_novo" if arm == "TG_PROT" else "evidence_on"})
