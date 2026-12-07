"""CPU unit tests for diag_dev_boundaries_and_chr4_bridges.py."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import diag_dev_boundaries_and_chr4_bridges as DG  # noqa: E402
import step4_proteome_eval as P4P  # noqa: E402


class TestDiagBoundariesAndBridges(unittest.TestCase):
    def test_role_extraction_plus_and_minus_strands(self):
        gsf = (
            "10|CDS1|40|+|A;70|CDS2|100|+|A>CDS1|CDS2"
            "<gene>"
            "200|CDS2|230|-|A;260|CDS1|290|-|A>CDS1|CDS2"
        )
        roles = DG.extract_role_boundaries_from_gsf(gsf)
        self.assertEqual(roles["start"], {(10, "+"), (290, "-")})
        self.assertEqual(roles["donor"], {(40, "+"), (260, "-")})
        self.assertEqual(roles["acceptor"], {(70, "+"), (230, "-")})
        self.assertEqual(roles["stop"], {(100, "+"), (200, "-")})

        tp, pr, rf = DG.match_role_recall(roles["stop"], [(102, "+"), (198, "-")], tol=3)
        self.assertEqual((tp, pr, rf), (2, 2, 2))
        tp0, _, _ = DG.match_role_recall(roles["stop"], [(102, "+"), (198, "-")], tol=0)
        self.assertEqual(tp0, 0)

    def test_internal_stop_fusion_and_split_recovery_plus_and_minus(self):
        # Construct '+' gene A: [0..15) ATG GCT GCC TAA -> terminal stop at [12..15)
        # Intergenic gap [12..30) containing GT...AG and internal stop; gene B: [30..45) ATG GGT GCC TAA
        # Fused transcript skips [12..33) as fake intron [12..33) or [10..30), bridging A [0..12) + B [30..45)
        seq_list = ["N"] * 120
        # '+' strand A: ATG GCT AAA ATT | TGA ... GT ... AG | ATG GGT GCC TAA
        a_dna = "ATGGCTAAAATT"  # 12 bp (4 codons)
        # Put TGA stop right at [12..15) inside bridge gap [12..33), and ATG at [30..33)
        seq_list[0:12] = list(a_dna)
        seq_list[12:15] = list("TGA")
        seq_list[30:33] = list("ATG")
        seq_list[33:45] = list("GGTGCCGCCTAA")  # valid ORF from [30..45)

        # '-' strand gene C + D in [60..115): C downstream lower [60..75), D upstream higher [95..110)
        # Real D 5'->3' revcomp: ATG GCT AAA ATT TGA (at [92..95) rc='TCA')
        d_rc = P4P._revcomp("ATGGCTAAAATTTGA")  # 15 bp at [95..110), stop at [95..98)! Put D exon=[98..110) + stop at [95..98)
        seq_list[95:110] = list(d_rc)
        c_rc = P4P._revcomp("ATGGGTGCCGCCTAA")  # 15 bp: ATG is [72..75) rc='CAT', rest [60..72)
        seq_list[60:75] = list(c_rc)
        seq = "".join(seq_list)

        # Check plus split recovery
        p_split = DG._split_and_recover_transcript_pair(seq, "+", [(0, 12), (33, 45)], split_idx=0)
        self.assertIsNotNone(p_split)
        l_p, r_p = p_split
        self.assertEqual(l_p, [(0, 15)])  # extended to TGA at [12..15)
        self.assertEqual(r_p, [(30, 45)])  # pulled back to ATG at [30..33)
        self.assertFalse(DG.check_tx_internal_stop(seq, "+", l_p))
        self.assertFalse(DG.check_tx_internal_stop(seq, "+", r_p))

        # Check minus split recovery (D=[98..110), C=[60..72) bridged by [72..98))
        m_split = DG._split_and_recover_transcript_pair(seq, "-", [(60, 72), (98, 110)], split_idx=0)
        self.assertIsNotNone(m_split)
        l_m, r_m = m_split
        self.assertEqual(r_m, [(95, 110)])  # 5' half extended down to stop at [95..98)
        self.assertEqual(l_m, [(60, 75)])   # 3' half extended up to ATG at [72..75)
        self.assertFalse(DG.check_tx_internal_stop(seq, "-", l_m))
        self.assertFalse(DG.check_tx_internal_stop(seq, "-", r_m))

    def test_local_maxima_nms(self):
        arr = np.array([0.1, 0.5, 0.9, 0.9, 0.4, 0.1, 0.7], dtype=np.float32)
        m = DG.extract_local_maxima_1d(arr, radius=2)
        self.assertEqual(list(np.flatnonzero(m)), [2, 6])


if __name__ == "__main__":
    unittest.main()
