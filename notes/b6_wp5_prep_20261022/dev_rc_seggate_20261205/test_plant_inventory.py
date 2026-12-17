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
