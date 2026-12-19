"""The reader must return every hit in its original within-target order."""
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import plant_busco_index as index


TEST_SOURCE = '''from collections import defaultdict
import numpy as np
class Reader:
    def sort_hmmer_results(self, arr):
        result = {}
        for match in np.unique(arr["target_name"]):
            all_domain_hits = arr[arr["target_name"] == match]
            result[match] = list(all_domain_hits["score"])
        return list(result), result

    def parse(self, arr):
        target_hits_sorted, hmm_match_lengths = self.sort_hmmer_results(arr)
        data = []
        for target in target_hits_sorted:
            all_domain_hits = arr[arr["target_name"] == target]
            data.append((target, list(all_domain_hits["score"]), hmm_match_lengths[target]))
        return data
'''


def reader(src):
    ns = {}
    exec(src, ns)
    return ns["Reader"]()


class TestIndex(unittest.TestCase):
    def test_repeats_empty_targets_and_ties(self):
        orig = reader(TEST_SOURCE)
        new = reader(index.grouped(TEST_SOURCE))
        for items in ([], [("z", 2)], [("z", 9), ("a", 4), ("z", 1), ("a", 4), ("a", 2)]):
            arr = np.array(items, dtype=[("target_name", "U500"), ("score", float)])
            self.assertEqual(new.parse(arr), orig.parse(arr))

    def test_reject_wrong_source_duplicate_and_existing_output(self):
        with self.assertRaises(ValueError):
            index.grouped(TEST_SOURCE * 2)
        with self.assertRaises(ValueError):
            index.grouped(TEST_SOURCE.replace("== match", "!= match"))
        with tempfile.TemporaryDirectory() as d:
            src, dst = Path(d)/"source.py", Path(d)/"copy.py"
            src.write_text(TEST_SOURCE)
            with self.assertRaises(ValueError):
                index.prepare(src, dst)
            self.assertFalse(dst.exists())
            with patch.object(index, "ORIGINAL", hashlib.sha256(src.read_bytes()).hexdigest()):
                index.prepare(src, dst)
                with self.assertRaises(FileExistsError):
                    index.prepare(src, dst)
            self.assertEqual(src.read_text(), TEST_SOURCE)
            self.assertEqual(dst.read_text(), index.grouped(TEST_SOURCE))
