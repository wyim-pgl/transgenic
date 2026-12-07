"""CPU unit tests for step2_dag_rc_ensemble.py verifying exact FWD<->RC class permutations and ensemble rescue."""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
NOTES_ROOT = HERE.parent
STEP25_DIR = Path(
    os.environ.get(
        "STEP25_DIR",
        str(NOTES_ROOT / "step25_gate_20261202" / "scripts")
        if (NOTES_ROOT / "step25_gate_20261202" / "scripts").is_dir()
        else "/home/pgl/scratch1/wyim/wp5_decode/a2/step25_gate_20261202/scripts",
    )
)
S4_DIR = Path(
    os.environ.get(
        "S4_DIR",
        str(NOTES_ROOT / "step4_unified_20261202")
        if (NOTES_ROOT / "step4_unified_20261202").is_dir()
        else "/home/pgl/scratch1/wyim/wp5_decode/a2/step4_unified_20261202",
    )
)
for _p in (HERE, S4_DIR, STEP25_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import diag_dev_boundaries_and_chr4_bridges as DG  # noqa: E402
import step25_biptr_model as SM  # noqa: E402
import step2_dag_decoder as SD  # noqa: E402
import step2_dag_rc_ensemble as RE  # noqa: E402
import test_step2_dag_decoder as TSD  # noqa: E402


class TestStep2DagRcEnsemble(unittest.TestCase):
    def test_rev_seg_and_bnd_perm_exact_against_step25_targets(self):
        # Verify RC permutation against step25_biptr_model ground-truth target extraction on + and - split-codon genes!
        L = 600
        fwd_gsf = (
            "20|five_prime_UTR1|30|+|.;30|CDS1|100|+|A;160|CDS2|222|+|C;222|three_prime_UTR1|240|+|."
            ">five_prime_UTR1|CDS1|CDS2|three_prime_UTR1"
            "<gene>"
            "300|three_prime_UTR1|320|-|.;320|CDS2|380|-|A;450|CDS1|510|-|A;510|five_prime_UTR1|530|-|."
            ">five_prime_UTR1|CDS1|CDS2|three_prime_UTR1"
        )
        # Reverse-complement GSF: a..b -> L-b..L-a, flip strand + <-> -, preserve feature names & CDS phases!
        rc_gsf = (
            f"{L-240}|three_prime_UTR1|{L-222}|-|.;{L-222}|CDS2|{L-160}|-|C;{L-100}|CDS1|{L-30}|-|A;{L-30}|five_prime_UTR1|{L-20}|-|."
            ">five_prime_UTR1|CDS1|CDS2|three_prime_UTR1"
            "<gene>"
            f"{L-530}|five_prime_UTR1|{L-510}|+|.;{L-510}|CDS1|{L-450}|+|A;{L-380}|CDS2|{L-320}|+|A;{L-320}|three_prime_UTR1|{L-300}|+|."
            ">five_prime_UTR1|CDS1|CDS2|three_prime_UTR1"
        )
        seg_fwd_tgt = SM.extract_seg_targets(fwd_gsf, seq_len=L)
        seg_rc_tgt = SM.extract_seg_targets(rc_gsf, seq_len=L)
        bnd_fwd_tgt = SM.extract_boundary_targets(fwd_gsf, max_pos=L)
        bnd_rc_tgt = SM.extract_boundary_targets(rc_gsf, max_pos=L)

        # Build one-hot logits on RC targets, map back to FWD via rc_logits_to_fwd, and check exact argmax equality!
        sl_rc = np.full((L, 11), -5.0, dtype=np.float32)
        sl_rc[np.arange(L), seg_rc_tgt] = 5.0
        bl_rc = np.full((L + 1, 11), -5.0, dtype=np.float32)
        bl_rc[np.arange(L + 1), bnd_rc_tgt] = 5.0

        sl_mapped, bl_mapped = RE.rc_logits_to_fwd(sl_rc, bl_rc)
        self.assertTrue(np.array_equal(sl_mapped.argmax(axis=1), seg_fwd_tgt))
        self.assertTrue(np.array_equal(bl_mapped.argmax(axis=1), bnd_fwd_tgt))

    def test_ensemble_rescues_weak_minus_donor(self):
        # Window where FWD under-scores a - donor while RC catches it; 50/50 ensemble recovers exact structure!
        dna = ["C"] * 400
        g_5to3 = "ATG" + "GCC" * 19 + "GCT" * 19 + "TAA"  # 120 bp
        import step4_proteome_eval as P4P
        rc = P4P._revcomp(g_5to3)
        # Exon1 [240..300), Intron [180..240) (rc GT..AG -> AC at 238..240, CT at 180..182), Exon2 [120..180)
        dna[120:180] = list(rc[:60])
        dna[240:300] = list(rc[60:])
        dna[238:240] = list("AC")
        dna[180:182] = list("CT")
        dna_s = "".join(dna)

        sl_f, bl_f = TSD._paint_synthetic_signals(400, [("-", [(120, 180), (240, 300)])])
        sl_r = sl_f[::-1][:, RE.REV_SEG_PERM].copy()
        bl_r = bl_f[::-1][:, RE.REV_BND_PERM].copy()
        # Destroy FWD -donor logit at pos 240 so FWD misses it (fallback/truncate), while RC keeps strong -donor at 400-240=160!
        bl_f[240, 7] = -8.0
        sl_ens, bl_ens = RE.ensemble_fwd_rc_logits(sl_f, bl_f, sl_r, bl_r, w_rc=0.25, max_bnd_boost=0.15)
        cfg = SD.DagConfig(gene_open_pen=2.0, min_cds_bp=40, min_multi_exon_cds_bp=0)
        gsf, _ = SD.decode_window_dag(dna_s, sl_ens, bl_ens, cfg)
        txs = DG.extract_tx_cds_list(gsf)
        self.assertEqual(txs, [("-", [(120, 180), (240, 300)])])

    def test_load_b6_track_spec_rc_contracts(self):
        ts = RE.load_b6_track_spec()
        tr = np.zeros((20, 31), dtype=np.float16)
        tr[2, 0] = 3.0  # + strand coverage at pos 2
        tr_rc = ts.rc_tracks(tr)
        self.assertEqual(float(tr_rc[17, 1]), 3.0)  # - strand coverage at pos 17!
        cp = np.zeros((512, 2), dtype=np.int32)
        cf = np.zeros((512, 6), dtype=np.int16)
        cm = np.zeros((512,), dtype=bool)
        cp[1] = [4, 15]
        cf[1, ts.FEAT_STRAND] = 0
        cf[1, ts.FEAT_SLOT] = 7
        cm[1] = True
        cp_r, cf_r, cm_r = ts.rc_chain(cp, cf, cm, 20)
        self.assertTrue(bool(cm_r[1]))
        self.assertEqual(cp_r[1].tolist(), [15, 4])
        self.assertEqual(int(cf_r[1, ts.FEAT_STRAND]), 1)
        self.assertEqual(int(cf_r[1, ts.FEAT_SLOT]), 7)

    def test_score_bnd_recall_by_strand_nonzero(self):
        gsf = "100|CDS1|200|+|A>CDS1<gene>300|CDS1|400|-|A>CDS1"
        _, bl = TSD._paint_synthetic_signals(500, [("+", [(100, 200)]), ("-", [(300, 400)])])
        res = RE.score_bnd_recall_by_strand([{"sequence": "A" * 500, "gff": gsf}], [bl], budgets_per_mb=(10000,))
        self.assertEqual(res["10000_per_mb"]["start"]["pos"], 1.0)
        self.assertEqual(res["10000_per_mb"]["start"]["neg"], 1.0)
        self.assertEqual(res["10000_per_mb"]["stop"]["all"], 1.0)


if __name__ == "__main__":
    unittest.main()
