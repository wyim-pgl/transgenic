#!/usr/bin/env python3
"""Unit tests for Track B pre-flight dev/chromosome stratification diagnostics."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import diag_trackb_preflight as DT  # noqa: E402
import step2_dag_decoder as SD  # noqa: E402


class TestDiagTrackbPreflight(unittest.TestCase):
    def test_gene_strata_and_window_ev_group(self):
        self.assertEqual(
            DT.gene_strata_tags(150, 1, window_len=30720, ev_grp="with_chains"),
            ["len_lt180", "len_lt300", "ex_1", "tier_30720", "ev_with_chains"],
        )
        self.assertEqual(
            DT.gene_strata_tags(240, 12, window_len=129024, ev_grp="tracks_only"),
            ["len_180_299", "len_lt300", "ex_10plus", "tier_129024", "ev_tracks_only"],
        )
        self.assertEqual(DT.window_ev_group({"n_chains": 2, "tracks_nonzero_bp": 100}), "with_chains")
        self.assertEqual(DT.window_ev_group({"n_chains": 0, "tracks_nonzero_bp": 100}), "tracks_only")
        self.assertEqual(DT.window_ev_group({"n_chains": 0, "tracks_nonzero_bp": 0}), "no_evidence")

    def test_synthetic_dev_preflight_and_chrom_stratification(self):
        # Build a valid 360-bp gene (ATG + 118 codons + TAA) inside a 600-bp coding window + 1 empty window.
        codon = "GCT"
        seq = ("C" * 90) + "ATG" + (codon * 118) + "TAA" + ("T" * 150)
        assert len(seq) == 600
        start0, stop0 = 90, 90 + 3 * 120
        assert stop0 == 450
        gsf = f"{start0}|CDS1|{stop0}|+|A>CDS1"

        rows = [
            {
                "rn": 1,
                "locus_id": "g1",
                "window_len": 600,
                "n_chains": 0,
                "tracks_nonzero_bp": 200,
                "sequence": seq,
                "gff": gsf,
            },
            {
                "rn": 2,
                "locus_id": "empty1",
                "window_len": 600,
                "n_chains": 0,
                "tracks_nonzero_bp": 0,
                "sequence": "A" * 600,
                "gff": "<empty>",
            },
        ]

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            j_path = root / "dev.jsonl"
            j_path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            c_root = root / "cache"
            for mode in ("de_novo", "evidence_on"):
                mdir = c_root / mode
                mdir.mkdir(parents=True)
                # Window 1: clear CDS and start/stop logits
                sl = np.full((600, 11), -4.0, dtype=np.float16)
                sl[:start0, 0] = 4.0
                sl[stop0:, 0] = 4.0
                for pos in range(start0, stop0):
                    ph = (pos - start0) % 3
                    sl[pos, 5 + ph] = 4.0
                bl = np.full((601, 11), -6.0, dtype=np.float16)
                bl[:, 0] = 4.0
                bl[start0, 1] = 6.0
                bl[stop0, 2] = 6.0
                np.savez(mdir / "rn_1.npz", seg_logits=sl, bnd_logits=bl)

                # Window 2: strong IG background -> 0 empty FP
                sl2 = np.full((600, 11), -5.0, dtype=np.float16)
                sl2[:, 0] = 5.0
                bl2 = np.full((601, 11), -6.0, dtype=np.float16)
                bl2[:, 0] = 5.0
                np.savez(mdir / "rn_2.npz", seg_logits=sl2, bnd_logits=bl2)

            rep = DT.audit_dev_preflight(c_root, j_path, cfg=SD.resolve_mode_configs())
            dn = rep["modes"]["de_novo"]
            self.assertEqual(dn["strata"]["ex_1"]["exact"], 1)
            self.assertEqual(dn["strata"]["len_300_999"]["n_ref"], 1)
            self.assertEqual(dn["pred_breakdown_by_ev"]["tracks_only"]["exact_tp"], 1)
            self.assertEqual(rep["counterfactuals"][0]["modes"]["de_novo"]["emp_fp"], 0)

            ref_g = root / "ref.gff3"
            pred_g = root / "pred.gff3"
            ref_g.write_text(
                "##gff-version 3\n"
                "Chr4\tT\tgene\t1\t150\t.\t+\t.\tID=Gshort\n"
                "Chr4\tT\tmRNA\t1\t150\t.\t+\t.\tID=Gshort.1;Parent=Gshort\n"
                "Chr4\tT\tCDS\t1\t150\t.\t+\t0\tID=c1;Parent=Gshort.1\n"
            )
            pred_g.write_text(ref_g.read_text())
            chr4 = DT.audit_chrom_stratification(ref_g, {"dn": pred_g}, chrom="Chr4")
            self.assertEqual(chr4["arms"]["dn"]["len_lt180"]["exact"], 1)
            md = DT.format_markdown(rep, chr4)
            self.assertIn("locked_candc", md)
            self.assertIn("len_lt180", md)

    def test_audit_dev_preflight_clamps_overhanging_cds_bounds(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            j_path = root / "ovh.jsonl"
            # Partial gene overhanging past window [0, 600) plus a completely out-of-range CDS [650, 720)
            ovh_row = {
                "rn": 7,
                "locus_id": "ovh",
                "window_len": 600,
                "n_chains": 0,
                "tracks_nonzero_bp": 0,
                "sequence": "A" * 600,
                "gff": "580|CDS1|650|+|A>CDS1<gene>650|CDS1|720|-|A>CDS1",
            }
            j_path.write_text(json.dumps(ovh_row) + "\n")
            c_root = root / "cache"
            for mode in ("de_novo", "evidence_on"):
                mdir = c_root / mode
                mdir.mkdir(parents=True)
                sl = np.full((600, 11), -5.0, dtype=np.float16)
                sl[:, 0] = 5.0
                bl = np.full((601, 11), -5.0, dtype=np.float16)
                bl[:, 0] = 5.0
                np.savez(mdir / "rn_7.npz", seg_logits=sl, bnd_logits=bl)
            rep = DT.audit_dev_preflight(c_root, j_path, cfg=SD.resolve_mode_configs())
            self.assertEqual(rep["modes"]["de_novo"]["strata"]["len_lt180"]["missed"], 2)


if __name__ == "__main__":
    unittest.main()
