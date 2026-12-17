import tempfile
import unittest
from pathlib import Path

import plant_inventory as inv


class Freeze(unittest.TestCase):
    def test_missing_and_incomplete_and_changed(self):
        with tempfile.TemporaryDirectory() as d:
            w = Path(d)
            path = w / "results/Cro/HEL/pred.gff3"
            item = dict(species="Cro", arm="HEL", nuclear_fasta_sha256="registered")
            self.assertEqual(inv.inspect(w, w, item)["state"], "waiting")
            path.parent.mkdir(parents=True)
            path.write_text("reference-free dummy")
            self.assertEqual(inv.inspect(w, w, item)["state"], "unverified")
            (w / "runtime").mkdir()
            report = w / "runtime/Cro_HEL.tsv"
            report.write_text("Cro\tHEL\t54\t2\t2\t8\t8\t" + inv.digest(path) + "\n")
            self.assertEqual(inv.inspect(w, w, item)["state"], "verified")
            path.write_text("changed")
            with self.assertRaises(ValueError):
                inv.inspect(w, w, item)
            report.write_text("Vpi\tANN\t54\t2\t2\t8\t8\t" + inv.digest(path) + "\n")
            with self.assertRaises(ValueError):
                inv.inspect(w, w, item)

    def test_both_arms_must_use_the_species_protein_receipt(self):
        import json

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            inputs = root / "results/Cro/MP/tracks.json"
            inputs.parent.mkdir(parents=True)
            inputs.write_text("registered")
            arm = "TG_PROT"
            f = root / inv.prediction_path("Cro", arm)
            f.parent.mkdir(parents=True)
            f.write_text("dummy")
            receipt = f.parent.parent / "verified.json"
            data = dict(
                species="Cro",
                tool=arm,
                code="7bd66864a7c3374de7ec232ade007e963ec868ef94bb485aecca0b2365e3d767",
                fasta="ff",
                sources={"protein": "bad"},
                results={arm: dict(sha256=inv.digest(f), transcripts=2)},
            )
            receipt.write_text(json.dumps(data))
            row = dict(species="Cro", arm=arm, nuclear_fasta_sha256="ff")
            with self.assertRaises(ValueError):
                inv.inspect(root, root, row)
            data["sources"]["protein"] = inv.digest(inputs)
            receipt.write_text(json.dumps(data))
            self.assertEqual(inv.inspect(root, root, row)["state"], "verified")
