"""Checks for the full, frozen Step 3 input order."""
import unittest
from pathlib import Path
import tempfile

import numpy as np

import boundary_inputs as bi


class Corpus(unittest.TestCase):
    def test_unordered_rows_reject_duplicate_unknown_or_crossing_members(self):
        expected = {3, 4}
        rows = [(4, "sp", "c", 30720, 61440), (3, "sp", "c", 0, 30720)]
        valid = [{"rn": 1, "species": "sp", "chromosome": "c", "start": 61440, "fin": 70000}]
        self.assertEqual(bi.audit(rows, expected, [valid]), {30720: 2})
        for bad in (rows[:-1], rows + rows[:1], rows + [(5, "sp", "c", 0, 30720)]):
            with self.assertRaises(ValueError):
                bi.audit(bad, expected, [valid])
        for changes in ({"rn": 3}, {"start": 61439}):
            with self.assertRaises(ValueError):
                bi.audit(rows, expected, [[{**valid[0], **changes}]])

    def test_incomplete_batch_stays_in_the_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = [(i, "ACGT", "<empty>") for i in range(5)]
            records = list(bi.write_parts(root, iter(rows), rows_per_file=3))
            self.assertEqual([record["rows"] for record in records], [3, 2])
            self.assertEqual(sum((list(bi.read_part(root, rec)[0]) for rec in records), []), list(range(5)))
            with self.assertRaises(ValueError):
                bi.read_part(root, {**records[0], "sha256": "0"*64})
            with self.assertRaises(ValueError):
                bi.read_part(root, {**records[1], "rows": 3})
