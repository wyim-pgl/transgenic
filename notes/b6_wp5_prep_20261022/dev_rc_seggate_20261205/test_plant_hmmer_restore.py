from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import plant_hmmer_restore as restore
from plant_hmmer_audit import SEARCH, digest


class Restore(unittest.TestCase):
    def setUp(self):
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name).resolve()
        self.src = self.root / "protein_qc/6344683_2" / SEARCH
        self.checked = self.root / "search_audit/123_2"
        self.checked.mkdir(parents=True)
        (self.src/"initial_run_results").mkdir(parents=True)
        self.profiles = ["8at3193", "9at3193"]
        (self.root/"qtools/embryophyta_odb10/hmms").mkdir(parents=True)
        self.paths = [".checkpoint"]
        for gene in self.profiles:
            (self.root/"qtools/embryophyta_odb10/hmms"/(gene+".hmm")).write_text(gene)
            self.paths.append("initial_run_results/"+gene+".out")
        for path in self.paths:
            (self.src/path).write_text(path)
        self.t = self.checked/"steps.tsv"
        self.t.write_text("6344683_2|TIMEOUT|0:0||214Gn|12:00:02|12:00:00\n")
        self.hashes = self.checked/"search.sha256"
        self.hashes.write_text("".join(f"{digest(self.src/path)}  {path}\n" for path in self.paths))
        self.dst = self.root/"fresh"
        self.dst.mkdir()

    def stage(self):
        token = "123:" + ":".join([digest(self.hashes)]*4)
        with patch.object(restore,"PROFILES",2):
            restore.stage(self.root, 2, token, self.dst)

    def test_only_completed_search_and_marker_are_copied(self):
        (self.src.parent/"full_table.tsv").write_text("stale")
        self.stage()
        for path in self.paths:
            fresh = self.dst/SEARCH/path
            self.assertEqual(fresh.read_text(), path)
            self.assertFalse(fresh.samefile(self.src/path))
        self.assertFalse((self.dst/SEARCH.parent/"full_table.tsv").exists())
        with self.assertRaises(FileExistsError):
            self.stage()

    def test_reject_corruption_partial_or_unapproved_sources(self):
        for name in ("RUNNING","COMPLETED","FAILED"):
            self.t.write_text(f"6344683_2|{name}|0:0\n")
            with self.assertRaises(ValueError):
                self.stage()
        self.t.write_text("6344683_2|TIMEOUT|0:0\n")
        with self.assertRaises(ValueError):
            restore.stage(self.root, 2, "123:"+":".join(["a"*64]*4), self.dst)
        with self.assertRaises(ValueError):
            restore.stage(self.root, 5, "123", self.dst)
        path = self.src/self.paths[-1]
        path.write_text("changed")
        with self.assertRaises(ValueError):
            self.stage()

    def test_reject_duplicate_and_non_search_paths(self):
        self.hashes.write_text(self.hashes.read_text().replace(self.paths[2], self.paths[1]))
        with self.assertRaises(ValueError):
            self.stage()
        self.hashes.write_text(self.hashes.read_text().replace(self.paths[1], "../full_table.tsv"))
        with self.assertRaises(ValueError):
            self.stage()
