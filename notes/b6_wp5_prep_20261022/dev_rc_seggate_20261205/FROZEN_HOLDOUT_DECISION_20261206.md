# Frozen Pre-Holdout Rule Lock (2026-12-06)

Recorded **BEFORE** any GPU inference on `holdout_multitier_t1clean_fresh_ev` (`SHA-256` per [CLEAN_DEV_HOLDOUT_PREREG_20261205.md](../CLEAN_DEV_HOLDOUT_PREREG_20261205.md)).

## 1. Dev Findings Summary (`dev_multitier_t1clean_ev` & `dev_multitier_t1clean_rc_ev`, `N = 102`)
1. **RC Causality Test (`HyenaDNA` causal left-edge hypothesis REFUTED):**
   - Model-input `Q1 > Q4` persists in **both** `FWD` and `RC` across `30k` and `129k`:
     - `129k DN`: `FWD` `Q1=0.719 [0.48,0.88] > Q4=0.423 [0.20,0.73]` (`med_max_end=80,398`); `RC` `Q1=0.606 [0.32,0.83] > Q4=0.417 [0.14,0.65]` (`med_max_end=86,182`).
     - `129k EV`: `FWD` `Q1=0.782 [0.53,0.93] > Q4=0.673 [0.46,0.87]`; `RC` `Q1=0.688 [0.36,0.92] > Q4=0.525 [0.25,0.78]`.
     - `30k DN/EV`: `FWD` `Q1=0.793/0.843 > Q4=0.539/0.649`; `RC` `Q1=0.691/0.765 > Q4=0.632/0.720`.
   - Conclusion: The deficit is right-tail (`Q4`) autoregressive early termination, not causal encoder left-edge truncation.
2. **Excluded Candidates on Dev (`FAIL` / Inferior):**
   - Unfiltered `ev_plus_dn` vs `EV` baseline: `bp 0.7319 -> 0.7063`, `tx 0.3046 -> 0.2885` (`-0.0161`), `ic 0.2936 -> 0.2775` (`-0.0161`), `129k bp 0.8067 -> 0.7367` (`PREREG=FAIL`).
   - Gated `ev+dn (thr>=0.50)`: `bp=0.8023`, `tx=0.3046`, `ic=0.2892`, `129k bp=0.7992` (strictly inferior to `EV` `thr>=0.50` alone `0.8155`).
   - Standalone `B2 (eos>=0.5)` on `EV` without `seg_logits` gate: `ic_f1 0.2936 -> 0.2882` (`-0.0053 < -0.005`), `129k bp 0.8067 -> 0.8013` (`PREREG=FAIL`).
3. **`cohort180` Calibration (`= vs u` on existing decodes):**
   - `de_novo`: `=` (`n=40`) `p_cds_same` median `0.913` (`0` `<0.30`) vs `u` (`n=58`) median `0.442` (`22` `<0.30`).
   - `evidence_on`: `=` (`n=45`) `p_cds_same` median `0.956` (`0` `<0.30`) vs `u` (`n=53`) median `0.445` (`20` `<0.30`).

## 2. Frozen Rules Advancing to Single Holdout Evaluation
- **Rule 1 (`Track A-2 seg_logits` gate, frozen `min_p_cds_same = 0.50`, `eos_min_prob = 0.0`):**
  - On `dev`: `DN` `0.6868 -> 0.7082` (`129k 0.6583 -> 0.7145`, `emp_fp=4/12`); `EV` `0.7319 -> 0.8155` (`P=0.673->0.833, R=0.802->0.799`, `bnd 0.7147->0.7263`, `iv 0.6546->0.6655`, `tx 0.3046->0.3158`, `ic 0.2936->0.3000`, `129k 0.8067->0.8201`, `emp_fp=4/12`). `PREREG=PASS`.
- **Rule 2 (`B2 eos>=0.5` + `Track A-2 seg_logits` gate, frozen `min_p_cds_same = 0.50`, `eos_min_prob = 0.5`):**
  - On `dev`: `DN` `0.6868 -> 0.7219` (`129k 0.6583 -> 0.7418`, `hit 102->106/163`, `emp_fp=4/12`); `EV` `0.7319 -> 0.8195` (`P=0.666->0.816, R=0.826->0.823`, `129k 0.8067->0.8146`, `hit 123->128/163`, `emp_fp=4/12`, `tx +0.0062`, `ic +0.0007`). `PREREG=PASS`.
- No threshold sweeping is permitted on `holdout`; only baseline (`0.00`), frozen Rule 1 (`0.50`), frozen Rule 2 (`eos=0.5`, `0.50`), and `Helixer` are evaluated once.
