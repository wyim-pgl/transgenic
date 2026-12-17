"""External predictions are checked without opening the benchmark annotations."""
import unittest

from plant_gff import verify


class ExternalGff(unittest.TestCase):
    def test_parents_and_coordinates(self):
        fields = [("gene", "ID=g"), ("mRNA", "ID=t;Parent=g;"), ("CDS", "Parent=t")]
        lines = [f"chr\ttest\t{k}\t1\t9\t.\t+\t0\t{v}\n" for k, v in fields]
        self.assertEqual(verify(lines, {"chr": 9})["transcripts"], 1)
        for bad in (lines[:2], lines + lines, [*lines[:-1], lines[-1].replace("t\n", "x\n")],
                    [*lines[:-1], lines[-1].replace("+", "-")], [*lines[:-1], lines[-1].replace("9", "10")]):
            with self.assertRaises(ValueError):
                verify(bad, {"chr": 9})
        with self.assertRaises(ValueError):
            verify(lines, {"chr": 9, "missing": 1})
        with self.assertRaises(ValueError):
            verify(lines, {"chr": 8})
