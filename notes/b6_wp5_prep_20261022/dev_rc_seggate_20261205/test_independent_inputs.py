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

    def test_reject_unpinned_aliases_wrong_units_and_illegal_strand(self):
        import independent_inputs as tool
        from pathlib import Path
        import tempfile
        row="Chr2\tassembled-molecule\t2\tChromosome\tAC2.1\t<>\tna\tAlternate Assembly\t9\tna"
        self.assertEqual(targets([row]),{})
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"input.txt"
            p.write_text(row)
            with self.assertRaises(ValueError):
                tool.verified_targets(p,"Cro")
        with self.assertRaises(ValueError):
            tool.check_cds(["Chr2","src","CDS","1","9",".","?",".","ID=test"])

    def test_publish_checks_preexisting_output(self):
        import independent_inputs as tool
        from pathlib import Path
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            a,b=p/"new",p/"final"
            a.write_bytes(b"same")
            b.write_bytes(b"same")
            tool.publish(a,b)
            self.assertEqual(b.read_bytes(),b"same")
            a.write_bytes(b"changed")
            with self.assertRaises(FileExistsError):
                tool.publish(a,b)
            self.assertEqual(b.read_bytes(),b"same")

    def test_coordinate_only_reference_preserves_unknown_phase(self):
        import independent_inputs as tool
        row=["Chr01","src","CDS","1","9",".","+",".","Parent=a"]
        for species in ("Cro","Zjp"):
            tool.check_cds(row,species)
            self.assertEqual(row[7],".")
        for species in ("Vpi","Pse"):
            with self.assertRaises(ValueError):
                tool.check_cds(row,species)
