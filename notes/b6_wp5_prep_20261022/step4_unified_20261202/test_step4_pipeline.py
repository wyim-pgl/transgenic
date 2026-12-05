"""Unit & integration tests for Stage 4 unified pipeline (no GPU/DB required)."""
from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
NOTES_ROOT = HERE.parent

if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import step4_core as S4  # noqa: E402
import step4_pipeline as P4  # noqa: E402
import step4_proteome_eval as P4P  # noqa: E402
import extract_c0_eval_ev as EXEV  # noqa: E402

PATHS = S4.auto_detect_paths()
V2S_DIR = PATHS["v2s"]
STEP25_SCRIPTS = PATHS["step25_scripts"]


def test_plan_tiles_multi_tier_and_short_contig():
    chroms = {"Chr1": 100000, "ChrTiny": 5000, "ChrExact": 61440}
    tiles = S4.plan_tiles(chroms, tile_len=61440, stride=30720)
    c1 = [t for t in tiles if t["chrom"] == "Chr1"]
    assert [(t["start0"], t["end0"]) for t in c1] == [(0, 61440), (30720, 92160), (38560, 100000)]
    assert c1[0]["is_leftmost"] and not c1[0]["is_rightmost"]
    assert not c1[1]["is_leftmost"] and not c1[1]["is_rightmost"]
    assert not c1[2]["is_leftmost"] and c1[2]["is_rightmost"]
    assert all((t["end0"] - t["start0"]) % 6 == 0 for t in c1)

    ct = [t for t in tiles if t["chrom"] == "ChrTiny"]
    assert len(ct) == 1
    assert ct[0]["start0"] == 0 and ct[0]["end0"] == 5000 and ct[0]["model_len"] == 5004

    ce = [t for t in tiles if t["chrom"] == "ChrExact"]
    assert len(ce) == 1 and ce[0]["is_leftmost"] and ce[0]["is_rightmost"]


def test_reconcile_dedups_and_prunes_edge_fragments(tmp_path):
    rb = S4.load_module("refine_boundaries", V2S_DIR / "refine_boundaries.py")
    # Overlapping tiles on Chr1: tile 1 [0, 61440) has full 2-CDS gene near edge vs tile 2 [30720, 92160) centered interior
    gsf_edge = "30100|CDS1|30400|+|A;31000|CDS2|31300|+|A>CDS1|CDS2"
    gsf_full = "9000|five_prime_UTR1|9100|+|.;9100|CDS1|9400|+|A;9600|CDS2|9900|+|A>five_prime_UTR1|CDS1|CDS2"
    gsf_frag = "30000|CDS1|30300|+|A>CDS1"  # Truncated single-CDS edge fragment at tile boundary

    # Map tile 1 (ws=0) full gene & edge fragment; tile 2 (ws=21000) centered full gene
    c_edge = S4.extract_tile_gene_candidates(gsf_full, "Chr1", 0, 30720, 100000, rb, is_leftmost=True, is_rightmost=False, edge_margin=1000)
    c_center = S4.extract_tile_gene_candidates(
        "24050|five_prime_UTR1|24100|+|.;24100|CDS1|24400|+|A;24600|CDS2|24900|+|A>five_prime_UTR1|CDS1|CDS2",
        "Chr1", 20000, 81440, 100000, rb, is_leftmost=False, is_rightmost=False, edge_margin=1000,
    )
    # Also simulate an edge fragment inside a genuine interior multi-exon gene on tile boundaries
    c_multi = S4.extract_tile_gene_candidates(gsf_full, "Chr2", 0, 61440, 100000, rb, is_leftmost=True, is_rightmost=False, edge_margin=1000)
    c_subfrag = S4.extract_tile_gene_candidates(
        "60|CDS1|360|+|A>CDS1", "Chr2", 9040, 70480, 100000, rb, is_leftmost=False, is_rightmost=False, edge_margin=1000
    )
    # Distinct valid isoform on Chr2 should be preserved!
    c_distinct = S4.extract_tile_gene_candidates(
        "20000|CDS1|20300|+|A;20500|CDS2|20800|+|A>CDS1|CDS2", "Chr2", 0, 61440, 100000, rb, is_leftmost=True, is_rightmost=False, edge_margin=1000
    )

    # Also simulate cross-tile interior partial overlap (different source_tile, shares >=50% CDS bp & CDS boundary)
    c_t1_big = S4.extract_tile_gene_candidates(
        "20000|CDS1|20400|-|A;20500|CDS2|20900|-|A;21100|CDS3|21400|-|A>CDS1|CDS2|CDS3",
        "Chr3", 0, 61440, 120000, rb, is_leftmost=True, is_rightmost=False, edge_margin=1000, source_tile=0,
    )
    c_t2_sub = S4.extract_tile_gene_candidates(
        "10000|CDS1|10400|-|A;10500|CDS2|10900|-|A;11100|CDS3|11350|-|A>CDS1|CDS2|CDS3",
        "Chr3", 10000, 71440, 120000, rb, is_leftmost=False, is_rightmost=False, edge_margin=1000, source_tile=1,
    )

    reconciled = S4.reconcile_whole_genome_candidates(c_edge + c_center + c_multi + c_subfrag + c_distinct + c_t1_big + c_t2_sub)
    # Chr2 should have 2 genes (multi + distinct), fragment [9100, 9400) pruned!
    chr2 = [g for g in reconciled if g.chrom == "Chr2"]
    assert len(chr2) == 2
    assert chr2[0].cds_sig == ((9100, 9400), (9600, 9900))
    assert chr2[1].cds_sig == ((20000, 20300), (20500, 20800))
    # Chr3 cross-tile overlap pruned down to the larger complete model (20000..21400)
    chr3 = [g for g in reconciled if g.chrom == "Chr3"]
    assert len(chr3) == 1 and chr3[0].cds_sig == ((20000, 20400), (20500, 20900), (21100, 21400))

    # Write GFF3 and score against identical reference -> F1 must be exact 1.0
    out_gff = tmp_path / "pred.gff3"
    n_g = S4.write_candidates_gff3(reconciled, out_gff, source="tg_test", cds_only=False)
    assert n_g == len(reconciled)
    m = S4.score_whole_genome_cds(out_gff, out_gff)
    assert m["cds_bp_f1"] == 1.0
    assert m["boundary_f1"] == 1.0
    assert m["interval_f1"] == 1.0
    assert m["cds_tx_exact"] == 1.0
    assert m["intron_chain_exact"] == 1.0


def test_poe_scale_restores_weights_and_handles_shrinking_beams():
    class DummyDecoder:
        def _reorder_cache(self, past, idx):
            return past

    class DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.vocab_size = 20
            self.beta_poe = torch.nn.Parameter(torch.tensor([0.5, 0.5], dtype=torch.float32))
            self.base = DummyDecoder()
            self.seen_poe = []

        @property
        def w_poe(self):
            return torch.nn.functional.softplus(self.beta_poe)

        def forward_decode_step(self, seqs, feats, past_key_values=None, use_cache=True):
            B = seqs.shape[0]
            assert feats["m_enriched"].shape[0] == B  # Crucial invariant when beam shrinks!
            self.seen_poe.append(float(self.w_poe[0].item()))
            logits = torch.full((B, self.vocab_size), -10.0)
            if seqs.shape[1] == 1:
                logits[:, 4] = 5.0  # force BOS
            elif seqs.shape[1] == 2:
                logits[:, 3] = 2.0  # empty prob ~ high if allowed
                logits[:, 5] = 1.9
            else:
                logits[:, 2] = 5.0  # EOS
            return logits, None

    model = DummyModel()
    orig_w = float(model.w_poe[0].item())
    feats = {"m_enriched": torch.zeros((1, 4, 8))}

    def identity_proc(seqs, scores):
        return scores

    # With poe_scale=2.0 and empty_prob_threshold=0.99 (so empty won't short-circuit cleanly)
    out_ids = S4.beam_decode_from_feats(
        model, feats, identity_proc, num_beams=4, max_length=16,
        eos_token_id=2, empty_token_id=3, use_cache=False,
        empty_prob_threshold=0.99, poe_scale=2.0,
    )
    assert abs(model.seen_poe[0] - 2.0 * orig_w) < 1e-4
    # Parameter strictly restored after call!
    assert abs(float(model.w_poe[0].item()) - orig_w) < 1e-6
    assert out_ids[-1] == 2

    # Regression: never admit -inf-masked forbidden tokens (<unk>/<pad>) when < num_beams finite non-EOS continuations exist
    def strict_proc(seqs, scores):
        for r in range(seqs.shape[0]):
            for t in seqs[r].tolist():
                if t not in (2, 4, 5):
                    raise KeyError(f"forbidden token {t} leaked into beam")
        mask = torch.full_like(scores, float("-inf"))
        if seqs.shape[1] == 1:
            mask[:, [4]] = 0.0
        elif seqs.shape[1] == 2:
            mask[:, [2, 5]] = 0.0
        else:
            mask[:, [2]] = 0.0
        return scores + mask

    out_strict = S4.beam_decode_from_feats(
        model, feats, strict_proc, num_beams=4, max_length=16,
        eos_token_id=2, empty_token_id=3, use_cache=False,
        empty_prob_threshold=None, poe_scale=1.0,
    )
    assert out_strict == [2, 4, 2] or out_strict == [2, 4, 5, 2]


def test_build_tuning_candidates_grid():
    class Args:
        tune_configs = None
        tune_beams = "2,4"
        tune_tau_empty = "none,0.85"
        tune_poe_scale = "1.0,1.25"
        tune_v2s_lam = "0.05"
        v2s_k = 50

    cands = P4.build_tuning_candidates(Args())
    assert len(cands) == 8
    assert cands[0].label() == "b2_taunone_poe1_lam0.05"
    assert cands[-1].label() == "b4_tau0.85_poe1.25_lam0.05"

    Args.tune_configs = "2:0.85:1.0,4:none:1.25:0.1"
    exp = P4.build_tuning_candidates(Args())
    assert [c.label() for c in exp] == [
        "b2_tau0.85_poe1_lam0.05",
        "b4_taunone_poe1.25_lam0.1",
    ]


def test_load_jsonl_resume(tmp_path):
    meta_p = tmp_path / "meta.json"
    rec_p = tmp_path / "recs.jsonl"
    meta = {"decode_config": {"num_beams": 2}}
    P4._write_json_atomic(meta_p, meta)
    rec_p.write_text('{"tile_idx": 0, "status": "empty"}\n{"tile_idx": 1, "status": "non-empty-valid"}\n{"tile_idx": 2, "broken')
    loaded = P4._load_jsonl_resume(meta_p, rec_p, meta, "tile_idx")
    assert set(loaded.keys()) == {0, 1}
    assert rec_p.read_text().endswith('}\n')
    assert P4._load_jsonl_resume(meta_p, rec_p, {"decode_config": {"num_beams": 4}}, "tile_idx") == {}


def test_evidence_lookup_dense_and_csr(tmp_path):
    # 1. Dense per-rn NPZ
    d_p = tmp_path / "dense.npz"
    tr = np.zeros((12, 31), dtype=np.float16)
    tr[3, 5] = 2.0
    cpos = np.zeros((512, 2), dtype=np.int64)
    cpos[0] = [1, 8]
    cfeat = np.zeros((512, 6), dtype=np.int16)
    cmsk = np.zeros((512,), dtype=bool)
    cmsk[0] = True
    np.savez_compressed(d_p, **{"7_tracks": tr, "7_chain_pos": cpos, "7_chain_feat": cfeat, "7_chain_mask": cmsk})
    ld = S4.EvidenceLookup(d_p)
    assert ld.has_rn(7) and not ld.has_rn(8)
    tr_o, cp_o, _, cm_o = ld.get(7, 12)
    assert float(tr_o[3, 5]) == 2.0 and cm_o[0] and tuple(cp_o[0].tolist()) == (1, 8)
    ld.close()

    # 2. CSR SparseEvidenceStore NPZ
    c_p = tmp_path / "csr.npz"
    np.savez_compressed(
        c_p,
        rns=np.array([42], dtype=np.int64),
        tile_keys=np.array(["Chr4:0-12"]),
        tr_ptr=np.array([0, 1], dtype=np.int64),
        tr_idx=np.array([4], dtype=np.int64),
        tr_val=tr[3:4],
        ch_ptr=np.array([0, 1], dtype=np.int64),
        ch_idx=np.array([0], dtype=np.int64),
        ch_pos=cpos[:1],
        ch_feat=cfeat[:1],
    )
    lc = S4.EvidenceLookup(c_p)
    assert lc.has_rn(42) and not lc.has_rn(7)
    assert lc.resolve_tile_rn(999, "Chr4", 0, 12) == 42
    assert lc.resolve_tile_rn(42, "Chr4", 0, 24) is None
    tr_c, cp_c, _, cm_c = lc.get(42, 12)
    assert float(tr_c[4, 5]) == 2.0 and cm_c[0] and tuple(cp_c[0].tolist()) == (1, 8)
    lc.close()


def test_parse_busco_and_omark_summaries():
    busco_txt = """
# BUSCO version is: 6.1.0
\tC:16.5%[S:15.8%,D:0.7%],F:0.5%,M:83.0%,n:2326
\t383\tComplete BUSCOs (C)
\t367\tComplete and single-copy BUSCOs (S)
\t16\tComplete and duplicated BUSCOs (D)
\t12\tFragmented BUSCOs (F)
\t1931\tMissing BUSCOs (M)
\t2326\tTotal BUSCO groups searched
"""
    b = P4P.parse_busco_summary(busco_txt)
    assert b is not None
    assert b["complete_pct"] == 16.5 and b["single_cnt"] == 367 and b["fragmented_cnt"] == 12 and b["n_total"] == 2326

    omark_txt = """#The selected clade was Brassicaceae
#Number of conserved HOGs is: 17996
S:3116,D:159[U:43,E:116],M:14721
S:17.31%,D:0.88%[U:0.24%,E:0.64%],M:81.80%
#On the whole proteome, there are 4186 proteins
A:3951[P:138,F:101],I:20[P:11,F:4],C:0[P:0,F:0],U:215
A:94.39%[P:3.30%,F:2.41%],I:0.48%[P:0.26%,F:0.10%],C:0.00%[P:0.00%,F:0.00%],U:5.14%
Arabidopsis thaliana\t3702\t3971\t94.86%
"""
    o = P4P.parse_omark_sum(omark_txt)
    assert o is not None
    assert o["clade"] == "Brassicaceae" and o["n_hogs"] == 17996 and o["hog_single_pct"] == 17.31
    assert o["n_proteins"] == 4186 and o["consistent_pct"] == 94.39 and o["consistent_frag_cnt"] == 101
    assert o["detected_species"][0]["taxid"] == 3702


def test_extract_primary_proteins_from_fasta(tmp_path):
    gff_p = tmp_path / "toy.gff3"
    gff_p.write_text(
        "##gff-version 3\n"
        "Chr4\tsrc\tgene\t1\t100\t.\t+\t.\tID=g1\n"
        "Chr4\tsrc\tmRNA\t1\t100\t.\t+\t.\tID=tx/1;Parent=g1\n"
        "Chr4\tsrc\tmRNA\t1\t100\t.\t+\t.\tID=tx/2;Parent=g1\n"
        "Chr4\tsrc\tgene\t200\t300\t.\t+\t.\tID=g2\n"
        "Chr4\tsrc\tmRNA\t200\t300\t.\t+\t.\tID=tx3;Parent=g2\n"
    )
    raw_p = tmp_path / "raw.pep"
    raw_p.write_text(">tx/1 desc\nMAA.*\n>tx/2 desc\nMVVVV*\n>tx3\n.*\n")
    out_p = tmp_path / "prim.pep"
    st = P4P.extract_primary_proteins_from_fasta(raw_p, gff_p, out_p)
    assert st["n_gff_genes"] == 2 and st["n_raw_proteins"] == 2 and st["n_primary_proteins"] == 1
    assert out_p.read_text() == ">tx_2\nMVVVV\n"

    # Verify pure-Python CDS translation across + strand, - strand (phase=1 drops leading 'A'), and stop-only 3-bp CDS
    fa_p = tmp_path / "toy.fa"
    fa_p.write_text(">Chr4\nATGGCTTAATGGATGAAGCTTAAGCCATT\n")
    cds_gff = tmp_path / "cds_test.gff3"
    cds_gff.write_text(
        "##gff-version 3\n"
        "Chr4\tsrc\tgene\t1\t9\t.\t+\t.\tID=gp\n"
        "Chr4\tsrc\tmRNA\t1\t9\t.\t+\t.\tID=gp.t1;Parent=gp\n"
        "Chr4\tsrc\tCDS\t1\t9\t.\t+\t0\tID=gp.c1;Parent=gp.t1\n"
        "Chr4\tsrc\tgene\t20\t29\t.\t-\t.\tID=gm\n"
        "Chr4\tsrc\tmRNA\t20\t29\t.\t-\t.\tID=gm.t1;Parent=gm\n"
        "Chr4\tsrc\tCDS\t20\t29\t.\t-\t1\tID=gm.c1;Parent=gm.t1\n"
        "Chr4\tsrc\tgene\t7\t9\t.\t+\t.\tID=gshort\n"
        "Chr4\tsrc\tmRNA\t7\t9\t.\t+\t.\tID=gs.t1;Parent=gshort\n"
        "Chr4\tsrc\tCDS\t7\t9\t.\t+\t0\tID=gs.c1;Parent=gs.t1\n"
    )
    tr_pep = tmp_path / "translated.pep"
    st2 = P4P.extract_primary_proteins(cds_gff, fa_p, tr_pep)
    assert st2["n_primary_proteins"] == 2
    txt2 = tr_pep.read_text()
    assert ">gp.t1\nMA\n" in txt2 and ">gm.t1\nMA\n" in txt2 and "gs.t1" not in txt2


def test_format_markdown_report_with_proteome():
    comp = {
        "busco_lineage": "eudicots_odb10",
        "omark_db": "LUCA.h5",
        "omark_taxid": 3702,
        "arms": {
            "transgenic_v2": {
                "proteome": {"n_primary_proteins": 4100},
                "busco": {"status": "ok", "complete_pct": 16.8, "complete_cnt": 391, "single_pct": 16.0, "duplicated_pct": 0.8, "fragmented_pct": 0.2, "missing_pct": 83.0, "n_total": 2326},
                "omark": {"status": "ok", "n_proteins": 4100, "hog_single_pct": 17.5, "hog_dup_pct": 0.8, "hog_dup_unexpected_pct": 0.2, "hog_missing_pct": 81.7, "consistent_pct": 95.0, "consistent_partial_pct": 2.4, "consistent_frag_pct": 0.7, "inconsistent_pct": 0.4, "contamination_pct": 0.0, "unknown_pct": 4.6},
            },
            "transgenic_v2_ev": {
                "proteome": {"n_primary_proteins": 4120},
                "busco": {"status": "ok", "complete_pct": 17.1, "complete_cnt": 398, "single_pct": 16.3, "duplicated_pct": 0.8, "fragmented_pct": 0.1, "missing_pct": 82.8, "n_total": 2326},
                "omark": {"status": "ok", "n_proteins": 4120, "hog_single_pct": 17.8, "hog_dup_pct": 0.8, "hog_dup_unexpected_pct": 0.2, "hog_missing_pct": 81.4, "consistent_pct": 95.5, "consistent_partial_pct": 2.1, "consistent_frag_pct": 0.5, "inconsistent_pct": 0.3, "contamination_pct": 0.0, "unknown_pct": 4.2},
            },
            "helixer": {
                "proteome": {"n_primary_proteins": 4186},
                "busco": {"status": "ok", "complete_pct": 16.5, "complete_cnt": 383, "single_pct": 15.8, "duplicated_pct": 0.7, "fragmented_pct": 0.5, "missing_pct": 83.0, "n_total": 2326},
                "omark": {"status": "ok", "n_proteins": 4186, "hog_single_pct": 17.31, "hog_dup_pct": 0.88, "hog_dup_unexpected_pct": 0.24, "hog_missing_pct": 81.8, "consistent_pct": 94.39, "consistent_partial_pct": 3.3, "consistent_frag_pct": 2.41, "inconsistent_pct": 0.48, "contamination_pct": 0.0, "unknown_pct": 5.14},
            },
        },
    }
    comp["deltas_tg_vs_helixer"] = P4P._compute_arm_deltas(comp["arms"], "transgenic_v2", "helixer")
    comp["deltas_tg_ev_vs_helixer"] = P4P._compute_arm_deltas(comp["arms"], "transgenic_v2_ev", "helixer")
    md = P4.format_markdown_report({
        "ckpt": "ckpt.pt",
        "ckpt_update": 960,
        "selected_decode_label": "b2",
        "selected_decode_config": {"num_beams": 2},
        "stage3_whole_genome": {
            "chrom_lengths": {"Chr4": 18585056},
            "n_tiles": 606,
            "reconciled_genes": 4100,
            "reconciled_genes_ev": 4120,
            "scores": {},
            "proteome_benchmark": comp,
        },
    })
    assert "### BUSCO Completeness" in md and "### OMArk Quality & Conserved HOGs" in md
    assert "Delta (`transgenic_v2 - helixer`)" in md and "Delta (`transgenic_v2_ev - helixer`)" in md
    assert "`transgenic_v2`" in md and "`transgenic_v2_ev`" in md and "`helixer`" in md


def test_extract_c0_window_and_csr_roundtrip(tmp_path):
    sys.path.insert(0, str(PATHS["repo"] / "src"))
    from transgenic.evidence import b6_track_spec as TS

    b = EXEV.WindowBucket()
    b.blocks.append(("est", "+", "m1", 102, 108))
    b.junctions.append(("ont", "+", "m2", 104, 110))
    b.proteins.append(("3708_0", 102, 106))
    b.phases.append(("m1", "+", 1, 102, 108))
    b.chains.append(("ont", "+", "m2", "104-109", "1"))
    tr, cp, cf, cm = EXEV.build_window_arrays(
        b, "Athaliana", 100, 112, "row_0", [(104, 106)], {"est", "ont"}, TS
    )
    assert tr.shape == (12, 31) and tr.dtype == np.float16
    assert float(tr[0, 7]) == 1.0 and float(tr[0, 15]) == 1.0 and float(tr[0, 23]) == 0.0  # est/ont masks=1, pb=0
    assert float(tr[2, 0]) > 0.0 and float(tr[2, 24]) > 0.0  # est cov+ & protein
    assert float(tr[4, 25 + 1]) == 0.0 and float(tr[2, 25 + 1]) > 0.0  # zero_list zeroes [104,106) -> local idx 4..5
    assert not cm[0] and cm[1] and tuple(cp[1].tolist()) == (4, 9)

    npz_p = tmp_path / "wg_ev.npz"
    EXEV.save_csr_npz([(0, "Chr4:100-112", tr, cp, cf, cm)], npz_p)
    lk = S4.EvidenceLookup(npz_p)
    assert lk.resolve_tile_rn(999, "Chr4", 100, 112) == 0
    assert lk.resolve_tile_rn(0, "Chr4", 100, 120) is None
    tr2, cp2, cf2, cm2 = lk.get(0, 12)
    assert np.array_equal(tr, tr2) and np.array_equal(cp, cp2) and np.array_equal(cf, cf2) and np.array_equal(cm, cm2)
    lk.close()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as td:
        test_plan_tiles_multi_tier_and_short_contig()
        test_reconcile_dedups_and_prunes_edge_fragments(Path(td))
        test_poe_scale_restores_weights_and_handles_shrinking_beams()
        test_build_tuning_candidates_grid()
        test_load_jsonl_resume(Path(td))
        test_evidence_lookup_dense_and_csr(Path(td))
        test_parse_busco_and_omark_summaries()
        test_extract_primary_proteins_from_fasta(Path(td))
        test_format_markdown_report_with_proteome()
        test_extract_c0_window_and_csr_roundtrip(Path(td))
    print("ALL_STEP4_UNIT_TESTS_PASSED")
