import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from plant_hmmer_audit import verify, command


class HmmerReceipt(unittest.TestCase):
    def test_complete_search_is_bound_to_input_and_profile(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "2at3193.out"
            row = "p1 - 101 2at3193 - 25 " + " ".join(["1"]*16) + " -\n"
            trailer = ("# Program: hmmsearch\n# Version: 3.4 (Aug 2023)\n# Pipeline mode: SEARCH\n"
                       "# Query file: /embryophyta_odb10/hmms/2at3193.hmm\n# Target file: /query.pep\n"
                       "# Option settings: " + command("2at3193") + " \n# Current dir: /out\n"
                       "# Date: Fri Dec 18 19:21:01 2026\n# [ok]\n")
            for raw, n in [(trailer, 0), (row+trailer, 1)]:
                path.write_text(raw)
                self.assertEqual(verify(path, "2at3193", 25, [0,101]), (n,hashlib.sha256(raw.encode()).hexdigest()))
            for bad in (trailer[:-7], trailer+"other\n", trailer.replace("2at3193","5at3193"),
                        trailer.replace("query.pep","different.pep"), trailer.replace("--cpu 1","--cpu 4"),
                        row.replace("101", "99")+trailer, row.replace("p1 ", "p2 ")+trailer,
                        row.replace("25 ", "30 ")+trailer, "short\n"+trailer):
                path.write_text(bad)
                with self.assertRaises(ValueError):
                    verify(path, "2at3193", 25, [0,101])
