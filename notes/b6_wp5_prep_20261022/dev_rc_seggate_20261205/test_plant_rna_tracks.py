import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import plant_rna_tracks as tr


class ChannelCheck(unittest.TestCase):
    def test_seam_and_reverse_strand(self):
        ts, ex = tr.frozen(Path(__file__).resolve().parents[3])
        b = ex.WindowBucket()
        b.blocks = [("pacbio", "+", "a", 1, 7), ("pacbio", "+", "a", 3, 9),
                    ("pacbio", "+", "b", 6, 8), ("pacbio", "?", "c", 20, 23)]
        b.junctions = [("pacbio", "+", "a", 10, 19), ("pacbio", "-", "d", 6, 17)]
        tx = [("+", "a", [(1, 7), (3, 9)], [(10, 19)]), ("+", "b", [(6, 8)], []),
              ("?", "c", [(20, 23)], []), ("-", "d", [], [(6, 17)])]
        direct = ex.build_window_arrays(b, "Zjp", 0, 25, "test", [], {"pacbio"}, ts)[0]
        rows = tr.rasterize(tx, "Zjp", "pacbio", 25, ts, ex, chunk=8)
        self.assertTrue(np.array_equal(direct[:,16:23], rows))
        self.assertEqual(rows[6, 0], np.float16(np.log(3)))
        for j, c in ((10, 3), (18, 4), (16, 5), (6, 6), (20, 2)):
            self.assertGreater(rows[j, c], 0)

    def test_cross_library_block_and_no_guide(self):
        text = '# stringtie aligned.bam -p 4 -o assembled.gtf\n'
        for tid in ("x", "y"):
            for kind, a, b in (("transcript", 1, 13), ("exon", 1, 5), ("exon", 11, 13)):
                text += f'a\tStringTie\t{kind}\t{a}\t{b}\t.\t-\t.\ttranscript_id "{tid}";\n'
        with TemporaryDirectory() as d:
            gtf = Path(d) / "a.gtf"
            gtf.write_text(text)
            rows, n = tr.assembled(gtf, {"a":13})
            self.assertEqual((n, len(rows["a"])), (2,1))
            self.assertEqual(rows["a"][0][2:], ([(0, 5), (10, 13)], [(5, 10)]))
            for bad in (text.replace("-p 4", "-G ref.gtf"), text.replace("StringTie", "AUGUSTUS")):
                gtf.write_text(bad)
                with self.assertRaises(ValueError):
                    tr.assembled(gtf, {"a":13})
