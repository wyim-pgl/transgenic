"""CPU unit tests for step2_dag_decoder.py covering +/- strands, split codons, internal stops, and intergenic separation."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import diag_dev_boundaries_and_chr4_bridges as DG  # noqa: E402
import step2_dag_decoder as SD  # noqa: E402
import step4_proteome_eval as P4P  # noqa: E402


def _paint_synthetic_signals(L: int, genes_spec):
    """Build synthetic clean seg_logits [L, 11] and bnd_logits [L+1, 11] for exact unit test."""
    sl = np.full((L, 11), -6.0, dtype=np.float32)
    sl[:, 0] = 4.0  # Intergenic default
    bl = np.full((L + 1, 11), -6.0, dtype=np.float32)
    bl[:, 0] = 4.0

    for st, exons in genes_spec:
        ex_ord = sorted(exons) if st == "+" else sorted(exons, reverse=True)
        in_cls = 3 if st == "+" else 4
        cds0 = 5 if st == "+" else 8
        cum = 0
        for idx, (a, b) in enumerate(ex_ord):
            for p in range(a, b):
                sl[p, :] = -6.0
                off = (p - a) if st == "+" else (b - 1 - p)
                ph = (cum + off) % 3
                sl[p, cds0 + ph] = 5.0
            cum += (b - a)
            pa, pb = (a, b) if st == "+" else (b, a)
            ra = DG.ROLE_TO_IDX[(st, "start" if idx == 0 else "acceptor")]
            rb_ = DG.ROLE_TO_IDX[(st, "stop" if idx == len(ex_ord) - 1 else "donor")]
            bl[pa, :] = -6.0
            bl[pa, ra] = 5.0
            bl[pb, :] = -6.0
            bl[pb, rb_] = 5.0
        ex_g = sorted(exons)
        for i in range(len(ex_g) - 1):
            for p in range(ex_g[i][1], ex_g[i + 1][0]):
                sl[p, :] = -6.0
                sl[p, in_cls] = 5.0
    return sl, bl


class TestStep2DagDecoder(unittest.TestCase):
    def test_exact_multi_exon_split_codon_and_intergenic_no_fusion(self):
        # Window L=600:
        # Gene 1 (+): Exon1=[30..100) (len=70, rem=1), Intron=[100..160) GT..AG, Exon2=[160..222) (len=62, tot=132%3==0, ends TAA)
        # Put false TAA at position 50 in another frame (ok) and ensure valid frame stops nowhere internally.
        # Intergenic [222..320) -> Gene 2 (-): Exon2=[320..380), Intron=[380..450) (rc GT..AG), Exon1=[450..510)
        seq = ["C"] * 600
        # Gene 1 (+)
        g1_e1 = "ATG" + "GCC" * 22 + "A"  # 3 + 66 + 1 = 70 bp; ends in 'A'
        g1_e2 = "AA" + "GCT" * 19 + "TAA"  # 2 + 57 + 3 = 62 bp; split codon 'AAA' across [99:100]+'AA' = Lys (not stop!)
        seq[30:100] = list(g1_e1)
        seq[100:102] = list("GT")
        seq[158:160] = list("AG")
        seq[160:222] = list(g1_e2)

        # Gene 2 (-) in [320..510): Exon1 (5')=[450..510) len=60, Exon2 (3')=[320..380) len=60
        g2_5to3 = "ATG" + "GCT" * 38 + "TGA"  # 120 bp -> first 60bp = [450..510), last 60bp = [320..380)
        g2_rc = P4P._revcomp(g2_5to3)
        seq[320:380] = list(g2_rc[:60])
        seq[450:510] = list(g2_rc[60:])
        # Reverse-complement canonical splice on '-' strand: donor at 450 means [448..450] is revcomp('GT')='AC';
        # acceptor at 380 means [380..382] is revcomp('AG')='CT'
        seq[448:450] = list("AC")
        seq[380:382] = list("CT")
        dna = "".join(seq)

        # Even if we ALSO make a second '+' gene downstream after an intergenic gap [222..290) where IG has IG signal,
        # two separate '+' genes must NEVER be fused!
        sl, bl = _paint_synthetic_signals(600, [("+", [(30, 100), (160, 222)]), ("-", [(320, 380), (450, 510)])])
        for mode in ("llr_bg", "log_prob"):
            cfg = SD.DagConfig(bnd_score_mode=mode, gene_open_pen=2.0, min_cds_bp=40, min_multi_exon_cds_bp=0)
            gsf, gf = SD.decode_window_dag(dna, sl, bl, cfg)
            txs = DG.extract_tx_cds_list(gsf)
            self.assertEqual(len(txs), 2, msg=f"mode={mode}")
            self.assertIn(("+", [(30, 100), (160, 222)]), txs)
            self.assertIn(("-", [(320, 380), (450, 510)]), txs)
        self.assertFalse(DG.check_tx_internal_stop(dna, "+", [(30, 100), (160, 222)]))
        self.assertFalse(DG.check_tx_internal_stop(dna, "-", [(320, 380), (450, 510)]))

    def test_rejects_internal_stop_even_if_seg_prefers_cds(self):
        # Single gene [30..120) has a forced internal TAA at [60..63), so NO path through 60..63 to 120 is valid;
        # instead only [30..63) stopping cleanly at 63 is allowed!
        dna = list("C" * 200)
        dna[30:33] = list("ATG")
        for p in range(33, 117, 3):
            dna[p : p + 3] = list("GCC")
        dna[60:63] = list("TAA")  # premature stop at 60..63!
        dna[117:120] = list("TGA")
        dna_s = "".join(dna)
        sl, bl = _paint_synthetic_signals(200, [("+", [(30, 120)])])
        cfg = SD.DagConfig(gene_open_pen=2.0, min_cds_bp=30)
        gsf, _ = SD.decode_window_dag(dna_s, sl, bl, cfg)
        txs = DG.extract_tx_cds_list(gsf)
        self.assertEqual(txs, [("+", [(30, 63)])])
        self.assertFalse(DG.check_tx_internal_stop(dna_s, "+", txs[0][1]))

    def test_adjacent_same_strand_genes_stay_separate(self):
        dna = ["C"] * 420
        g1 = "ATG" + "GCC" * 18 + "TAA"  # [20..80), len=60
        g2 = "ATG" + "GCT" * 18 + "TGA"  # [220..280), len=60
        dna[20:80] = list(g1)
        dna[80:82] = list("GT")  # even plant fake GT..AG right across IG gap!
        dna[218:220] = list("AG")
        dna[220:280] = list(g2)
        dna_s = "".join(dna)
        sl, bl = _paint_synthetic_signals(420, [("+", [(20, 80)]), ("+", [(220, 280)])])
        cfg = SD.DagConfig(gene_open_pen=2.0, min_cds_bp=40)
        gsf, _ = SD.decode_window_dag(dna_s, sl, bl, cfg)
        txs = DG.extract_tx_cds_list(gsf)
        self.assertEqual(txs, [("+", [(20, 80)]), ("+", [(220, 280)])])

    def test_donor_score_lookup_uses_genomic_pos_not_list_idx(self):
        # Regression test: if a decoy GT sits 6bp past true donor (even with high CDS_adv between donor..decoy),
        # and low indices bl[0..10, 3] hold bogus high logits, true donor at d >> 10 must win cleanly.
        dna = ["C"] * 300
        # Exon1 [30..90), Intron [90..150) with extra decoy GT at 96..98, Exon2 [150..210)
        dna[30:90] = list("ATG" + "GCC" * 19)
        dna[90:92] = list("GT")
        dna[96:98] = list("GT")  # 6bp decoy donor
        dna[148:150] = list("AG")
        dna[150:210] = list("GCT" * 19 + "TAA")
        dna_s = "".join(dna)
        sl, bl = _paint_synthetic_signals(300, [("+", [(30, 90), (150, 210)])])
        # Plant huge decoy logit at index 0..5 to catch any accidental list-index lookup donor_scores[d_i]!
        bl[:10, 3] = 50.0
        # Also bias seg logits slightly CDS on [90..96] so ONLY donor score separates 90 vs 96!
        sl[90:96, 5:8] = 4.0
        bl[96, 3] = -8.0
        bl[90, 3] = 6.0
        cfg = SD.DagConfig(gene_open_pen=2.0, min_cds_bp=40, min_multi_exon_cds_bp=0, w_bnd=2.0, w_seg=0.15)
        gsf, _ = SD.decode_window_dag(dna_s, sl, bl, cfg)
        txs = DG.extract_tx_cds_list(gsf)
        self.assertEqual(txs, [("+", [(30, 90), (150, 210)])])

        # With default min_multi_exon_cds_bp=180, a 120-bp 2-exon chain must be suppressed!
        cfg_m = SD.DagConfig(gene_open_pen=2.0, min_cds_bp=40, min_multi_exon_cds_bp=180, w_bnd=2.0, w_seg=0.15)
        gsf_m, _ = SD.decode_window_dag(dna_s, sl, bl, cfg_m)
        self.assertEqual(gsf_m, "<empty>")

    def test_max_p_ig_and_mode_default_configs(self):
        dn_cfg = SD.default_dag_config("de_novo")
        ev_cfg = SD.default_dag_config("evidence_on")
        self.assertAlmostEqual(dn_cfg.max_p_ig, 0.25)
        self.assertEqual(dn_cfg.cand_per_mb, 3500)
        self.assertAlmostEqual(ev_cfg.max_p_ig, 0.25)
        self.assertEqual(ev_cfg.cand_per_mb, 1500)
        self.assertAlmostEqual(ev_cfg.gene_open_pen, 23.0)
        with self.assertRaises(ValueError):
            SD.default_dag_config("unknown_mode")

        dna = list("C" * 240)
        dna[30:180] = list("ATG" + "GCC" * 48 + "TAA")  # 150 bp single exon
        dna_s = "".join(dna)
        sl, bl = _paint_synthetic_signals(240, [("+", [(30, 180)])])
        # Boost IG probability inside exon [30..180) so p_cds_same ~ 0.65 and p_ig ~ 0.35 (> 0.10 and > 0.25)
        sl[30:180, :] = -6.0
        sl[30:180, 0] = 4.38  # exp(4.38)/(exp(4.38)+exp(5.0)) ~= 0.35
        for p in range(30, 180):
            sl[p, 5 + ((p - 30) % 3)] = 5.0
        cfg_keep = SD.DagConfig(gene_open_pen=2.0, min_cds_bp=40, min_p_cds_same=0.55, max_p_ig=1.0)
        gsf_keep, gf_keep = SD.decode_window_dag(dna_s, sl, bl, cfg_keep)
        self.assertEqual(len(gf_keep), 1)
        self.assertGreater(gf_keep[0]["p_ig"], 0.25)

        cfg_filt = SD.DagConfig(gene_open_pen=2.0, min_cds_bp=40, min_p_cds_same=0.55, max_p_ig=0.10)
        gsf_filt, gf_filt = SD.decode_window_dag(dna_s, sl, bl, cfg_filt)
        self.assertEqual(gsf_filt, "<empty>")
        self.assertEqual(gf_filt, [])


if __name__ == "__main__":
    unittest.main()
