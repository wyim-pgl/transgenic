# Clean Multi-Tier Dev, Reverse-Complement Dev, and Fresh Holdout Protocol (2026-12-05)

Status: **Pre-registered BEFORE GPU inference** (`pronghorn` job `6337813` COMPLETED `00:25:22`, `0` DeltaAI GPU-h, zero overlap verified on `pgl-gpu`).

## 1. Why a New Dev + Untouched Holdout Split Was Needed
- `dev_valid_48` is `30k`-only (`48 x 30,720`), so `129k` gating, `max_end`/early-`</s>` dynamics, and `EV+DN` or `seg_logits` filters cannot be tuned on it.
- `valid_clean_240` contains every `T1`-clean forward coding window in `split='valid'`, leaving only **9** coding `129k` windows (`valid_clean_240_summary.json`), and was already used for Step 3 Ep2 evaluation.
- `test_t1_clean_multitier_ev` (`test102`, `N=102`) had its quartiles and error windows inspected (`rn=72760`, `80351`, `82816`, `102891`, `173036`), so reusing it as a tuning set would contaminate its independence.
- Remaining unused `T1`-clean `split='test'` windows in `/work/b6_prep_20260925/corpus/b5_full_b6_v1.db` (`0`-bp overlap with `test102`, `valid240`, `cohort180`, `dev48`, `COHORT_E12`, and `split!='test'`) yielded:
  - `30,720 bp`: `1,392` coding (`1,213` clusters) + `790` `<empty>`
  - `61,440 bp`: `354` coding (`322` clusters) + `218` `<empty>`
  - `129,024 bp`: `68` coding (`63` clusters across 7 species) + `60` `<empty>`

## 2. Verified Zero-Overlap Bundles (`pgl-gpu` & `pronghorn`)
Locations:
- `pronghorn:/data/gpfs/assoc/pgl/wyim/clean_eval_20261205/`
- `pgl-gpu:/home/pgl/scratch1/wyim/wp5_decode/a2/step4_eval_bundles/clean_eval_20261205/`

Cross-bundle overlap check (`dev` vs `holdout` vs `{test102, valid240, cohort180}`, including cross-tier intervals): **`0` overlapping pairs**.

### A. `dev_multitier_t1clean_ev` (`N = 102`: `30 coding + 4 empty` per tier)
- Tiers: `{30720: 34, 61440: 34, 129024: 34}` (`9` species stratified)
- C0 Strata: `with_chains=69`, `tracks_only=28`, `no_evidence=5` (`129024`: `20 / 13 / 1`)
- SHA-256:
  - `dev_multitier_t1clean_ev.jsonl`: `7fb1043939de0bd52209ff7f6e605dddd931ee853baa734c2b43401e0f4ce5da`
  - `dev_multitier_t1clean.fa`: `867e5a2790dcf8c5c11b1ec800a783bd6093eee1a13cd7b27c6c82ba311c7b55`
  - `dev_multitier_t1clean_ev.npz`: `921f1f64a053c44a9bacec3b05124a96d4abc42505b91004bf90895858159a76`

### B. `dev_multitier_t1clean_rc_ev` (`N = 102`, exact Reverse-Complement twin of A)
- Built using `gsf_contract.reverse_complement_v3`, `TS.rc_tracks`, `TS.rc_chain` (`102/102` involution checks passed).
- SHA-256:
  - `dev_multitier_t1clean_rc_ev.jsonl`: `9a120f946488911791add65eb37876b071eade55a61b2a1371bd5a0901a18e8a`
  - `dev_multitier_t1clean_rc.fa`: `82fac995cceefbfe88893560fefc319e25dc8399b616fc0a5cd46159724873d1`
  - `dev_multitier_t1clean_rc_ev.npz`: `ab37933ef9a07fc200a9e904dd29a145c56c64eeb525ef226ffb708eb5452d68`

### C. `holdout_multitier_t1clean_fresh_ev` (`N = 102`: `30 coding + 4 empty` per tier — SEALED)
- Tiers: `{30720: 34, 61440: 34, 129024: 34}` (`9` species stratified)
- C0 Strata: `with_chains=67`, `tracks_only=34`, `no_evidence=1` (`129024`: `22 / 12 / 0`)
- SHA-256:
  - `holdout_multitier_t1clean_fresh_ev.jsonl`: `a22e4bfc68e5baab51cbeb496ecd8d9dd95e8ca599a9a1eae0afa14c1fec25a5`
  - `holdout_multitier_t1clean_fresh.fa`: `6aa3dc6f5e3ad60697b4bcb487510915e3059ef39ab15e4f166210e9f89264d`
  - `holdout_multitier_t1clean_fresh_ev.npz`: `fe24ffa5bee1596240edac95e65be1310d950fde6751f3bd1fb8eee52428e83f`

## 3. Pre-Registered Diagnostics & Pass/Fail Rules (Fixed Before GPU Run)
1. **RC Left-Edge Causality Test (`dev` vs `dev_rc`):**
   - Score model-input quartiles `Q1..Q4` and `EdgeBins` (`0-2k, 2-8k, MID, -8..-2k, -2k-end`) with 1,000x window bootstrap 95% CIs on paired `(FWD, RC)`.
   - Causal `HyenaDNA` left-edge deficit is supported **only if** `Q1 < Q4` persists in model-input orientation across **both** `FWD` and `RC` (i.e., genomic left moves to `Q4_rc` and improves while `Q1_rc` drops).
2. **Track A-2 (`seg_logits` gene confidence gate) & Exploratory `EV+DN` Complementation Rule:**
   - Tune `min_p_cds_same` (`seg_logits` mean same-strand CDS probability per gene) ONLY on `dev_multitier_t1clean_ev` (with `<empty>` FP kept `<= baseline`), plus inspect distribution against `cohort180` (`'='` vs `'u'` vs `'j'`).
   - Acceptance gate to advance any post-processing candidate (`seg_logits` gate, `EV+DN` non-overlapping complementation, or `B2` `eos>=0.5` fallback) to `holdout_multitier_t1clean_fresh_ev`:
     - Must strictly improve `cds_bp_f1` OR `boundary_f1`/`interval_f1` on `dev_multitier_t1clean_ev` (specifically including `129k` tier) **without** reducing `empty` specificity (`emp_fp <= baseline`) and without degrading `cds_tx_exact` / `ic_exact` beyond `-0.005`.
   - Evaluate frozen rule **once** on `holdout_multitier_t1clean_fresh_ev` alongside `Helixer`.

## 4. Dev Outcomes & Pre-Holdout Frozen Rule Lock (2026-12-06, Recorded BEFORE Holdout Run)
- **Rule 1 (`FWD` vs `RC` Causality): REFUTED (`Q1 > Q4` in both orientations).**
  - `129k DN`: `FWD` `Q1=0.719 > Q4=0.423`, `RC` `Q1=0.606 > Q4=0.417`; `129k EV`: `FWD` `Q1=0.782 > Q4=0.673`, `RC` `Q1=0.688 > Q4=0.525`; `30k` same pattern (`FWD` `0.793/0.843 > 0.539/0.649`, `RC` `0.691/0.765 > 0.632/0.720`).
- **Rule 2 (`dev` Gate Results -> Frozen Holdout Candidates):**
  - **Rejected:** `ev_plus_dn` (`bp 0.7319 -> 0.7063`, `tx/ic -0.0161`), gated `ev+dn(thr>=0.50)` (`0.8023 < 0.8155`), standalone `B2 eos>=0.5` on `EV` without `seg_logits` (`ic -0.0053 < -0.005`, `129k` no gain).
  - **Frozen Rule 1 (`Track A-2 seg_logits`, `min_p_cds_same = 0.50`, `eos_min_prob = 0.0`):** `DN` `0.6868 -> 0.7082` (`129k 0.6583 -> 0.7145`), `EV` `0.7319 -> 0.8155` (`129k 0.8067 -> 0.8201`, `emp_fp=4/12 == baseline`, `PREREG=PASS`).
  - **Frozen Rule 2 (`B2 eos>=0.5` + `Track A-2 min_p_cds_same = 0.50`):** `DN` `0.6868 -> 0.7219` (`129k 0.6583 -> 0.7418`), `EV` `0.7319 -> 0.8195` (`129k 0.8067 -> 0.8146`, `hit 123->128/163`, `emp_fp=4/12`, `PREREG=PASS`). Detail: [FROZEN_HOLDOUT_DECISION_20261206.md](dev_rc_seggate_20261205/FROZEN_HOLDOUT_DECISION_20261206.md).
