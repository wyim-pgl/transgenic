import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from plant_hmmer_audit import verify, command

HEADER = "# fixture\n# domtblout\n# columns\n"


class HmmerReceipt(unittest.TestCase):
    @patch("plant_hmmer_audit.HEADER_SHA", hashlib.sha256(HEADER.encode()).hexdigest(), create=True)
    def test_complete_search_is_bound_to_input_and_profile(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "2at3193.out"
            row = "p1 - 101 2at3193 - 25 0.01 12 0 1 1 0.01 1e-4 5 0 1 7 9 14 6 19 0.81 -\n"
            trailer = ("#\n# Program: hmmsearch\n# Version: 3.4 (Aug 2023)\n# Pipeline mode: SEARCH\n"
                       "# Query file: /embryophyta_odb10/hmms/2at3193.hmm\n# Target file: /query.pep\n"
                       "# Option settings: " + command("2at3193") + " \n# Current dir: /out\n"
                       "# Date: Fri Dec 18 19:21:01 2026\n# [ok]\n")
            first = row.replace("0 1 1 ", "0 1 2 ")
            second = row.replace("0 1 1 ", "0 2 2 ")
            for raw, n in [(trailer, 0), (row+trailer, 1), (first+second+trailer, 2)]:
                path.write_text(HEADER+raw)
                self.assertEqual(verify(path, "2at3193", 25, [0,101]), (n,hashlib.sha256((HEADER+raw).encode()).hexdigest()))
            for bad in (trailer[:-7], trailer+"other\n", trailer.replace("2at3193","5at3193"),
                        trailer.replace("query.pep","different.pep"), trailer.replace("--cpu 1","--cpu 4"),
                        row.replace("101", "99")+trailer, row.replace("p1 ", "p2 ")+trailer,
                        row.replace("25 ", "30 ")+trailer, "short\n"+trailer, first+trailer,
                        first+first+trailer, second+trailer, row+row+trailer,
                        row.replace("0.01", "nan")+trailer, row.replace("0.01", "bad")+trailer,
                        trailer.replace("# [ok]", row+"# [ok]")):
                path.write_text(HEADER+bad)
                with self.subTest(case=bad[:40]), self.assertRaises(ValueError):
                    verify(path, "2at3193", 25, [0,101])
            path.write_text(trailer)
            with self.assertRaises(ValueError):
                verify(path, "2at3193", 25, [0,101])

    def test_reject_linked_artifact_or_directory(self):
        from plant_hmmer_audit import direct
        with TemporaryDirectory() as d:
            folder = Path(d).resolve()/"source"
            folder.mkdir()
            real = folder/".checkpoint"
            real.write_text("fixture")
            self.assertEqual(direct(real), real)
            alias = folder.parent/"other"
            alias.symlink_to(folder, target_is_directory=True)
            linked = folder/"link"
            linked.symlink_to(real)
            for path in (linked, alias, alias/".checkpoint"):
                with self.assertRaises(ValueError):
                    direct(path)
