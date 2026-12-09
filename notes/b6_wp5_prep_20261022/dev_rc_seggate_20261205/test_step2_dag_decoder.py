"""CPU unit tests for step2_dag_decoder.py covering +/- strands, split codons, internal stops, and intergenic separation."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import _dag_cache_utils as CU  # noqa: E402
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
        dna[102:105] = list("TAA")  # in-frame intron stop prevents readthrough single-exon [30..210)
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
        cfg = SD.DagConfig(gene_open_pen=2.0, min_cds_bp=120, min_multi_exon_cds_bp=0, w_bnd=2.0, w_seg=0.15)
        gsf, _ = SD.decode_window_dag(dna_s, sl, bl, cfg)
        txs = DG.extract_tx_cds_list(gsf)
        self.assertEqual(txs, [("+", [(30, 90), (150, 210)])])

        # With default min_multi_exon_cds_bp=180, a 120-bp 2-exon chain must be suppressed!
        cfg_m = SD.DagConfig(gene_open_pen=2.0, min_cds_bp=120, min_multi_exon_cds_bp=180, w_bnd=2.0, w_seg=0.15)
        gsf_m, _ = SD.decode_window_dag(dna_s, sl, bl, cfg_m)
        self.assertEqual(gsf_m, "<empty>")

    def test_max_p_ig_and_mode_default_configs(self):
        dn_cfg = SD.default_dag_config("de_novo")
        ev_cfg = SD.default_dag_config("evidence_on")
        self.assertAlmostEqual(dn_cfg.max_p_ig, 0.25)
        self.assertAlmostEqual(dn_cfg.debias_seg_alpha, 0.50)
        self.assertAlmostEqual(dn_cfg.gene_open_pen, 23.0)
        self.assertEqual(dn_cfg.cand_per_mb, 3500)
        self.assertAlmostEqual(ev_cfg.max_p_ig, 0.25)
        self.assertAlmostEqual(ev_cfg.debias_seg_alpha, 0.60)
        self.assertEqual(ev_cfg.cand_per_mb, 1500)
        self.assertAlmostEqual(ev_cfg.gene_open_pen, 25.0)
        mode_map = SD.resolve_mode_configs()
        self.assertEqual(mode_map["de_novo"], dn_cfg)
        self.assertEqual(mode_map["evidence_on"], ev_cfg)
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

    def test_gain_sc_unpacked_per_gene_and_canonical_minus_strand_gsf(self):
        # Regression for #85: gene_feats['gain_sc'] per gene and ascending features for '-' multi-exon genes.
        dna = ["C"] * 650
        # Gene 1 (+): [30..90) + [150..210) (120 bp)
        dna[30:90] = list("ATG" + "GCC" * 19)
        dna[90:92] = list("GT")
        dna[148:150] = list("AG")
        dna[150:210] = list("GCT" * 19 + "TAA")
        # Gene 2 (-): split codon across intron: Exon1 (5')=[450..520) (len=70), Exon2 (3')=[320..370) (len=50) -> 120 bp
        g2_5to3 = "ATG" + "GCC" * 22 + "A" + "AA" + "GCT" * 15 + "TGA"
        g2_rc = P4P._revcomp(g2_5to3)
        dna[320:370] = list(g2_rc[:50])
        dna[450:520] = list(g2_rc[50:])
        dna[448:450] = list("AC")
        dna[370:372] = list("CT")
        dna_s = "".join(dna)

        sl, bl = _paint_synthetic_signals(650, [("+", [(30, 90), (150, 210)]), ("-", [(320, 370), (450, 520)])])
        # Make Gene 1 (+) score substantially higher than Gene 2 (-) by boosting + boundary logits.
        bl[30, 1] = 12.0
        bl[210, 2] = 12.0
        cfg = SD.DagConfig(gene_open_pen=2.0, min_cds_bp=40, min_multi_exon_cds_bp=0)
        gsf, gf = SD.decode_window_dag(dna_s, sl, bl, cfg)
        self.assertEqual(len(gf), 2)
        self.assertEqual(gf[0]["strand"], "+")
        self.assertEqual(gf[1]["strand"], "-")
        self.assertGreater(gf[0]["gain_sc"], gf[1]["gain_sc"] + 10.0)

        # Verify direct solve_strand_dag gains match gf[*]['gain_sc'] cleanly.
        _, cds_p, in_p, bnd_p, _ = SD.build_strand_view(dna_s, sl, bl, "+", cfg)
        _, cds_m, in_m, bnd_m, _ = SD.build_strand_view(dna_s, sl, bl, "-", cfg)
        p_gain = SD.solve_strand_dag(dna_s, cds_p, in_p, bnd_p, cfg)[0][0]
        m_gain = SD.solve_strand_dag(P4P._revcomp(dna_s), cds_m, in_m, bnd_m, cfg)[0][0]
        self.assertAlmostEqual(gf[0]["gain_sc"], round(float(p_gain), 4), places=4)
        self.assertAlmostEqual(gf[1]["gain_sc"], round(float(m_gain), 4), places=4)

        # Verify canonical coordinate-sorted GSF passes gsf_grammar.validate_gsf(..., v3=True) == []
        gsf_grammar = CU.load_gsf_grammar()
        self.assertEqual(gsf_grammar.validate_gsf(gsf, len(dna_s), v3=True), [])
        blocks = gsf.split("<gene>")
        self.assertEqual(blocks[1], "320|CDS2|370|-|C;450|CDS1|520|-|A>CDS1|CDS2")

    def test_solve_strand_dag_nondominated_length_frontier_probe(self):
        # Regression for #85 (Codex's failing probe):
        # Starts at 0 and 60, donor 120, acceptor 180, stop 240, min_cds_bp=150 -> must pick 180bp spliced path [(0,120),(180,240)].
        dna = ["C"] * 300
        dna[0:3] = list("ATG")
        for p in range(3, 120, 3):
            dna[p : p + 3] = list("GCC")
        dna[60:63] = list("ATG")  # competing inner start at 60 (frame 0)
        dna[120:122] = list("GT")
        dna[141:144] = list("TAA")  # in-frame stop inside intron [120..180) blocks unspliced 0->240!
        dna[178:180] = list("AG")
        for p in range(180, 237, 3):
            dna[p : p + 3] = list("GCT")
        dna[237:240] = list("TAA")
        dna_s = "".join(dna)

        sl, bl = _paint_synthetic_signals(300, [("+", [(0, 120), (180, 240)])])
        # Penalize [0..60) slightly and boost start@60 so 60->120 beats 0->120 at donor 120!
        sl[0:60, :] = -6.0
        sl[0:60, 0] = 0.2
        for p in range(0, 60):
            sl[p, 5 + (p % 3)] = 0.0
        bl[0, 1] = 1.0
        bl[60, :] = -6.0
        bl[60, 1] = 8.0

        for min_multi in (0, 180):
            cfg = SD.DagConfig(
                gene_open_pen=2.0,
                min_cds_bp=150,
                min_multi_exon_cds_bp=min_multi,
                min_p_cds_same=0.40,
            )
            _, cds_adv, in_adv, bnd_r, _ = SD.build_strand_view(dna_s, sl, bl, "+", cfg)
            genes = SD.solve_strand_dag(dna_s, cds_adv, in_adv, bnd_r, cfg)
            self.assertEqual(len(genes), 1, msg=f"min_multi={min_multi}")
            self.assertEqual(genes[0][1], [(0, 120), (180, 240)], msg=f"min_multi={min_multi}")
            gsf, gf = SD.decode_window_dag(dna_s, sl, bl, cfg)
            self.assertEqual(DG.extract_tx_cds_list(gsf), [("+", [(0, 120), (180, 240)])])
            self.assertEqual(gf[0]["cds_bp"], 180)

        # Also check that when min_cds_bp=120 and min_multi_exon_cds_bp=180, the invalid 120bp 2-exon path
        # (60->120->180->240) does NOT suppress the valid 180bp 2-exon path (0->120->180->240)!
        cfg2 = SD.DagConfig(gene_open_pen=2.0, min_cds_bp=120, min_multi_exon_cds_bp=180, min_p_cds_same=0.40)
        gsf2, gf2 = SD.decode_window_dag(dna_s, sl, bl, cfg2)
        self.assertEqual(DG.extract_tx_cds_list(gsf2), [("+", [(0, 120), (180, 240)])])
        self.assertEqual(gf2[0]["cds_bp"], 180)

    def test_evidence_on_candc_calibration_rejects_weak_ig_borderline_gene(self):
        # Verify higher debias_seg_alpha=0.60 + gene_open_pen=25.0 in evidence_on filters marginal FP calls.
        dna = list("C" * 240)
        dna[30:180] = list("ATG" + "GCC" * 48 + "TAA")
        dna_s = "".join(dna)
        sl, bl = _paint_synthetic_signals(240, [("+", [(30, 180)])])
        sl[30:180, :] = -8.0
        sl[30:180, 0] = 3.25
        for p in range(30, 180):
            sl[p, 5 + ((p - 30) % 3)] = 5.0
        bl[30, 0] = 0.0
        bl[30, 1] = 5.2
        bl[180, 0] = 0.0
        bl[180, 2] = 5.2

        base_ev = SD.DagConfig(
            debias_seg_alpha=0.50,
            cand_per_mb=1500,
            gene_open_pen=23.0,
            max_p_ig=0.25,
        )
        candc_ev = SD.default_dag_config("evidence_on")
        _, gf_base = SD.decode_window_dag(dna_s, sl, bl, base_ev)
        gsf_candc, gf_candc = SD.decode_window_dag(dna_s, sl, bl, candc_ev)
        self.assertEqual(len(gf_base), 1)
        self.assertEqual(gf_candc, [])
        self.assertEqual(gsf_candc, "<empty>")


if __name__ == "__main__":
    unittest.main()
