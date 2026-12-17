import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

import plant_channels as c


class IsolatedChannels(unittest.TestCase):
    def test_locked_modes_and_wrong_species(self):
        pac = np.ones((3, 7), dtype=np.float16)
        prot = np.ones((3, 1), dtype=np.float16)
        for arm, expected in (
            ("TG_LR", list(range(16, 24))),
            ("TG_PROT", [24]),
            ("TG_EV", list(range(8)) + [24]),
        ):
            exp = c.layout(arm, "Zjp")
            inp = {k: prot if k == "protein" else pac for k in exp}
            obj = c.Lookup(3, inp)
            tracks, _, _, mask = obj.get(3, 3)
            self.assertEqual(expected, np.flatnonzero(tracks.any(0)).tolist())
            self.assertFalse(mask.any())
            with self.assertRaises(ValueError):
                obj.get(4, 3)
        with self.assertRaises(ValueError):
            c.layout("TG_LR", "Vpi")

    def test_hash_bound_pack(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            sub = root / "inputs" / "Zjp" / "pacbio"
            sub.mkdir(parents=True)
            path = sub / "a.npz"
            np.savez(path, tracks=np.zeros((5, 7), dtype=np.float16))
            meta = dict(
                species="Zjp",
                mode="pacbio",
                fasta="ff",
                track_spec="spec",
                hashes={"a": c.CU.file_sha256(path)},
                sources=c.REVIO,
            )
            src = sub / "tracks.json"
            src.write_text(json.dumps(meta))
            pack = c.Tracks(root, "Zjp", "pacbio", c.CU.file_sha256(src), "ff", {"a": "CCCAT"}, "spec")
            self.assertEqual(pack.window("a", 2, 5).shape, (3, 7))
            src.write_text(json.dumps({**meta, "sources": {"SRR16979014": "wrong"}}))
            with self.assertRaises(ValueError):
                c.Tracks(root, "Zjp", "pacbio", c.CU.file_sha256(src), "ff", {"a": "CCCAT"}, "spec")

    def test_combined_dispatch_rejects_unregistered_pair(self):
        path = Path("results/TG_EV/404_1")
        self.assertEqual(
            c.output_dirs(path, "TG_EV", True), {"TG_PROT": Path("results/TG_PROT/404_1"), "TG_EV": path}
        )
        self.assertEqual(c.output_dirs(path, "TG_EV", False), {"TG_EV": path})
        with self.assertRaises(ValueError):
            c.output_dirs(path, "TG_LR", True)
        with self.assertRaises(ValueError):
            c.output_dirs(path.with_name("other").parent.parent / "wrong" / "output", "TG_EV", True)

    def test_modal_lookups_never_share_evidence(self):
        import numpy as np

        arrays = {
            "assembly_proxy": np.ones((4, 7), dtype=np.float16),
            "protein": np.full((4, 1), 3.0, dtype=np.float16),
        }
        pair = c.lookups(7, "Pse", ("TG_PROT", "TG_EV"), arrays)
        self.assertFalse(pair["TG_PROT"].tracks[:, :24].any())
        self.assertTrue(pair["TG_EV"].tracks[:, :8].all())
        for lk in pair.values():
            self.assertTrue(np.all(lk.tracks[:, 24] == 3))
            self.assertFalse(lk.tracks[:, 25:].any())
        pair["TG_EV"].tracks[0, 24] = 0
        self.assertEqual(pair["TG_PROT"].tracks[0, 24], 3)
        self.assertEqual(c.decoder_mode("TG_PROT"), "de_novo")
        self.assertEqual(c.decoder_mode("TG_EV"), "evidence_on")
