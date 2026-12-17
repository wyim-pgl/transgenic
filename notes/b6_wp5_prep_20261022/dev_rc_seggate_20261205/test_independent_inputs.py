import unittest
from independent_inputs import targets, write_fasta

class Preparation(unittest.TestCase):
    def test_no_unplaced_or_organellar_records(self):
        rows=["Chr2\tassembled-molecule\t2\tChromosome\tAC2.1\t<>\tna\tPrimary Assembly\t9\tna",
              "random\tunplaced-scaffold\tna\tna\tAC3.1\t<>\tna\tPrimary Assembly\t20\tna",
              "mt\tassembled-molecule\tMT\tMitochondrion\tAC4.1\t<>\tna\tPrimary Assembly\t100\tna"]
        self.assertEqual(targets(rows),{"AC2.1":("Chr2",9)})
        with self.assertRaises(ValueError):
            targets(rows+rows[:1])

    def test_uppercase_aliases_and_no_silent_loss(self):
        from io import StringIO
        rows=[">AC2.1 assembly\n","acgTnry\n",">AC3.1\n","ggc\n"]
        keep={"AC2.1":("Chr2",7)}
        out=StringIO()
        written=write_fasta(rows,keep,out)
        self.assertEqual(written,{"AC2.1":7})
        self.assertEqual(out.getvalue(),">AC2.1\nACGTNRY\n")
        for data in (rows+rows,rows[:1],[],[">AC2.1","AGCCUXX"]):
            with self.assertRaises(ValueError):
                write_fasta(data,keep,StringIO())
