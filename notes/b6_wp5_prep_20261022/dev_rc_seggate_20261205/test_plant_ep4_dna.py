"""Tests for DNA window ownership, coverage and locked input checks."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

import plant_ep4_dna as dna


class PlantCache(unittest.TestCase):
    def test_every_tile_once(self):
        expected = {"Cro": 8947, "Zjp": 8900, "Pse": 12414, "Vpi": 17073}
        all_ids = {s: [] for s in expected}
        for task in range(sum(dna.PARTS.values())):
            sp, part = dna.partition(task)
            ids = dna.owned(sp, part, expected[sp])
            self.assertLessEqual(len(ids), 1400)
            all_ids[sp].extend(ids)
        for sp, n in expected.items():
            self.assertEqual(all_ids[sp], list(range(n)))
        for bad in (-1, 36):
            with self.assertRaises(ValueError):
                dna.partition(bad)

    def test_reference_and_archive_guards(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "plant.fa"
            path.write_text(">a\n" + "A"*61442 + "\n>b\n" + "C"*61440 + "\n")
            row = dict(n_seq="2", bp="122882", nuclear_fasta_sha256=dna.CU.file_sha256(path))
            seqs, tiles = dna.windows(path, row)
            self.assertEqual(list(seqs), ["a", "b"])
            self.assertEqual([t["start0"] for t in tiles], [0, 2, 0])
            for field in row:
                with self.assertRaises(ValueError):
                    dna.windows(path, {**row, field: "1"})

            seg = np.zeros((2, 61440, 11), dtype=np.float16)
            bnd = np.zeros((2, 61441, 11), dtype=np.float16)
            p = Path(d) / "x.npz"
            dna.CU.savez_atomic(p, seg=seg, bnd=bnd)
            sha = dna.CU.file_sha256(p)
            self.assertEqual(len(list(dna.read_group(p, sha, 2))), 2)
            for digest, n in (("bad", 2), (sha, 1)):
                with self.assertRaises(ValueError):
                    list(dna.read_group(p, digest, n))
            seg[-1, 0, 0] = np.inf
            dna.CU.savez_atomic(p, seg=seg, bnd=bnd)
            with self.assertRaises(ValueError):
                list(dna.read_group(p, dna.CU.file_sha256(p), 2))
