import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import plant_omark_index as opt


class OMArkInput(unittest.TestCase):
    def test_exact_order_and_each_matching_position(self):
        namespace = {}
        exec(opt.INDEX, namespace)
        targets = namespace["_HogPositions"]()
        raw = ["X", "a", "X", "A", "X", "x", "b"]
        for name in raw:
            targets.append(name)
        for name in raw + ["missing"]:
            self.assertEqual(name in targets, name in raw)
            self.assertEqual(targets.count(name), raw.count(name))
            for start in range(len(raw)+2):
                if name in raw[start:]:
                    self.assertEqual(targets.index(name,start),raw.index(name,start))
                else:
                    with self.assertRaises(ValueError):
                        targets.index(name,start)

    def test_fresh_copy_and_pins(self):
        sample = {"scoring.py":"all_subf = list()\nseen_hog_id = list()\n"
                              "seen_hog_id.append(subhog)\nseen_hog_id.append(superhog)\n",
                  "files.py":"def select():\n    for seqid, seq in seqs_by_id.items():\n        pass\n"}
        with TemporaryDirectory() as d:
            root = Path(d)
            out = root/"patch"
            for f, data in sample.items():
                (root/f).write_text(data)
            with self.assertRaises(ValueError):
                opt.prepare(root,out)
            self.assertFalse(out.exists())
            with patch.object(opt, "SOURCE", {k:hashlib.sha256(v.encode()).hexdigest() for k,v in sample.items()}):
                opt.prepare(root,out)
                with self.assertRaises(FileExistsError):
                    opt.prepare(root,out)
            for f, data in sample.items():
                self.assertEqual((root/f).read_text(),data)
                self.assertNotEqual((out/f).read_text(),data)
            with self.assertRaises(ValueError):
                opt.replace_once("x x","x","y")
