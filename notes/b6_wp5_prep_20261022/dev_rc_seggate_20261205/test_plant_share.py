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
