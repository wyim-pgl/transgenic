import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import audit_ep4_phase_a as AE


def _write_gff3(path: Path, tx_specs):
    lines = ["##gff-version 3"]
    for gi, (gid, st, cds_list) in enumerate(tx_specs, start=1):
        lo = min(a for a, _ in cds_list) + 1
        hi = max(b for _, b in cds_list)
        lines.append(f"Chr4\tT\tgene\t{lo}\t{hi}\t.\t{st}\t.\tID={gid}")
        mid = f"{gid}.m1"
        lines.append(f"Chr4\tT\tmRNA\t{lo}\t{hi}\t.\t{st}\t.\tID={mid};Parent={gid}")
        for ci, (a, b) in enumerate(cds_list, start=1):
            lines.append(f"Chr4\tT\tCDS\t{a + 1}\t{b}\t.\t{st}\t0\tID={mid}.c{ci};Parent={mid}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


class AuditEp4PhaseATests(unittest.TestCase):
    def test_classify_ref_genes_covers_exact_fused_missed_and_inexact(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            ref_p = p / "ref.gff3"
            pred_p = p / "pred.gff3"
            _write_gff3(
                ref_p,
                [
                    ("G1_exact", "+", [(100, 300), (400, 600)]),
                    ("G2_fuse_a", "+", [(1000, 1200)]),
                    ("G3_fuse_b", "+", [(1500, 1700)]),
                    ("G4_term", "+", [(2000, 2200), (2400, 2600)]),
                    ("G5_missed_short", "-", [(3000, 3120)]),
                ],
            )
            _write_gff3(
                pred_p,
                [
                    ("P1", "+", [(100, 300), (400, 600)]),
                    ("P2_fused", "+", [(1000, 1200), (1500, 1700)]),
                    ("P3_term", "+", [(2003, 2200), (2400, 2600)]),
                ],
            )
            res = AE.classify_ref_genes(ref_p, pred_p, "Chr4")
            self.assertEqual(res["counts"], {"exact": 1, "inexact_other": 1, "fused": 2, "missed": 1})
            self.assertEqual(res["inexact"]["introns_exact_terminal_start_or_stop"], 1)
            self.assertEqual(res["missed_detail"], {"single": 1, "multi": 0, "lt180bp": 1})

    def test_compute_premerge_exact_ref_recovery(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            ref_p = p / "ref.gff3"
            tiles_p = p / "tiles.jsonl"
            _write_gff3(
                ref_p,
                [
                    ("G1", "+", [(100, 400)]),
                    ("G2", "+", [(5000, 5300)]),
                ],
            )
            row = {
                "tile_idx": 0,
                "ws": 0,
                "we": 10000,
                "dag_de_novo": {
                    "status": "non-empty-valid",
                    "gsf_v2s": "100|CDS1|400|+|A>CDS1<gene>5000|CDS1|5350|+|A>CDS1",
                    "gene_feats": [
                        {"gene_idx": 0, "p_cds_same": 0.90, "p_ig": 0.05, "cds_bp": 300},
                        {"gene_idx": 1, "p_cds_same": 0.90, "p_ig": 0.05, "cds_bp": 350},
                    ],
                },
            }
            tiles_p.write_text(json.dumps(row) + "\n", encoding="utf-8")
            out = AE.compute_premerge_exact_ref_recovery(
                tiles_p, ref_p, "Chr4", 10000, arm_key="dag_de_novo", min_p_cds_same=0.55,
            )
            self.assertEqual(out["exact_premerge_ref_genes"], 1)
            self.assertEqual(out["n_ref_genes"], 2)


if __name__ == "__main__":
    unittest.main()
