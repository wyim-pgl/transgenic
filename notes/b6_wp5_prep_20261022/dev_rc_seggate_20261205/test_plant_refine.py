import gzip
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import plant_refine as p


class Refinement(unittest.TestCase):
    def test_imported_source_must_match_lock(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "decoder.py"
            lock = Path(d) / "tg_code.sha256"
            path.write_text("expected")
            lock.write_text(p.CU.file_sha256(path) + "  /host/decoder.py\n")
            p.check_source(lock, [path])
            path.write_text("shadowed")
            with self.assertRaises(ValueError):
                p.check_source(lock, [path])

    def test_pairs_and_dna_control_are_distinct(self):
        with patch.object(p, "filtered", side_effect=lambda seq, logits, hints: (logits, bool(hints))):
            calls = p.decode("ANN", "AAAA", "base", "conditioned", {"x": 1})
            self.assertEqual(calls, {"TG_DN": ("base", False), "A1_ANN": ("base", True),
                                     "B_lr_ont_ANN": ("conditioned", False), "Hybrid_ANN": ("conditioned", True)})
            calls = p.decode("HEL", "AAAA", "base", "conditioned", None)
            self.assertNotIn("TG_DN", calls)
            self.assertEqual(calls["B_lr_ont_HEL"], calls["Hybrid_HEL"])

    def test_full_index_required(self):
        tiles = [dict(chrom="a", start0=1, end0=4), dict(chrom="b", start0=0, end0=3)]
        with tempfile.TemporaryDirectory() as d:
            z = Path(d) / "t.gz"
            calls = {k: "" for k in p.arms("HEL")}
            rows = [[0, "a", 1, 4, calls], [1, "b", 0, 3, calls]]
            for variant in [rows, rows[1:], rows[::-1], rows + rows, [rows[0], [1, "a", 0, 3, calls]],
                            [rows[0], [1, "b", 0, 3, {"A1_HEL": ""}]]]:
                with gzip.open(z, "wt") as fh:
                    for r in variant:
                        fh.write(json.dumps(r) + "\n")
                if variant is rows:
                    self.assertEqual(len(list(p.read_calls(z, range(2), tiles, "HEL"))), 2)
                else:
                    with self.assertRaises(ValueError):
                        list(p.read_calls(z, range(2), tiles, "HEL"))
