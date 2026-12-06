# Holdout & Dev/RC Results Summary (2026-12-06)

Single-shot frozen evaluation on `holdout_multitier_t1clean_fresh_ev` (`N = 102`, `0`-bp overlap with all prior sets, SHA-256 per [CLEAN_DEV_HOLDOUT_PREREG_20261205.md](../CLEAN_DEV_HOLDOUT_PREREG_20261205.md)) using rules locked in [FROZEN_HOLDOUT_DECISION_20261206.md](FROZEN_HOLDOUT_DECISION_20261206.md) (`min_p_cds_same = 0.50`, no threshold tuning on holdout).

## 1. Overall Holdout (`N = 102`, `147` ref genes, `12` `<empty>`)

| Arm | `bp_f1` (`P / R`) | `bnd_f1` | `iv_f1` | `tx_f1` | `ic_f1` | Ref Hits (`Pred`) | `<empty>` FP | Gate (`PREREG`) |
|---|---:|---:|---:|---:|---:|---:|---:|:---|
| `de_novo` `base` | `0.7210` (`0.725 / 0.717`) | `0.6066` | `0.5422` | `0.2346` | `0.2890` | `95/147` (`142`) | `3/12` | Baseline |
| **`de_novo` `seg>=0.50`** | `0.7568` (`0.808 / 0.712`) | **`0.6415`** | **`0.5744`** | `0.2542` | **`0.3128`** | `92/147` (`118`) | `3/12` | **`PASS`** |
| `de_novo` `b2_raw` | `0.7147` (`0.699 / 0.731`) | `0.5955` | `0.5320` | `0.2308` | `0.2794` | `98/147` (`155`) | `3/12` | `FAIL` |
| **`de_novo` `b2+seg>=0.50`** | **`0.7608`** (`0.799 / 0.726`) | `0.6387` | `0.5714` | **`0.2549`** | `0.3077` | `95/147` (`125`) | `3/12` | **`PASS`** |
| `evidence_on` `base` | `0.7567` (`0.722 / 0.795`) | `0.6798` | `0.6344` | `0.3540` | `0.3955` | `108/147` (`151`) | `3/12` | Baseline |
| **`evidence_on` `seg>=0.50`** | **`0.7865`** (`0.781 / 0.792`) | **`0.7059`** | **`0.6606`** | **`0.3715`** | **`0.4047`** | `105/147` (`135`) | `3/12` | **`PASS`** |
| `evidence_on` `b2_raw` | `0.7256` (`0.655 / 0.812`) | `0.6507` | `0.6070` | `0.3416` | `0.3746` | `111/147` (`174`) | `3/12` | `FAIL` |
| `evidence_on` `b2+seg>=0.50` | `0.7709` (`0.736 / 0.809`) | `0.6873` | `0.6429` | `0.3680` | `0.3895` | `108/147` (`148`) | `3/12` | `FAIL` (`ic -0.0060`) |
| `Helixer` (`land_plant.h5`) | `0.6519` (`0.626 / 0.680`) | `0.4879` | `0.4601` | `0.2899` | `0.3082` | `95/147` (`227`) | `3/12` | Reference |

## 2. Per-Tier Breakdown (`30k / 61k / 129k`, `n=34` each)
- **`tier_30720`:** `EV base/seg>=0.50` **`0.8443 / 0.7661 / 0.7033 / 0.3333 / 0.2571`** vs `DN seg>=0.50` `0.7944 / 0.7062 / 0.6432 / 0.2000 / 0.2500` vs `Helixer` `0.6684 / 0.6126 / 0.5748 / 0.2588 / 0.3333`.
- **`tier_61440`:** `EV base -> seg>=0.50` `0.7384 ->` **`0.8028 / 0.6786 / 0.6485 / 0.4252 / 0.5310`** vs `DN seg>=0.50` `0.7663 / 0.6019 / 0.5425 / 0.3652 / 0.4314` vs `Helixer` `0.5612 / 0.3271 / 0.3051 / 0.2222 / 0.2410`.
- **`tier_129024`:** `EV base -> seg>=0.50` `0.6596 ->` **`0.6809`** (`P 0.699, R 0.663`, **`bnd 0.6591`**, **`iv 0.6184`**, `tx 0.3400`, `ic 0.3514`); `EV b2+seg>=0.50` `0.6880` (`R 0.713`, `tx 0.3654`); `DN base -> seg>=0.50 -> b2+seg>=0.50` `0.6482 -> 0.6872 ->` **`0.7066`** (`R 0.642`); `Helixer` `0.7321` (`P 0.616, R 0.903`, `bnd 0.5939`, `iv 0.5669`, `tx 0.4348`, `ic 0.4186`).

## 3. Scientific Interpretation
1. **`Track A-2 seg_logits >= 0.50` (`eos=0.0`) generalizes cleanly out-of-sample:** Passes every pre-registered gate on unseen `holdout` in both `de_novo` (`+3.58%p bp`, `+2.38%p ic` exceeding Helixer) and `evidence_on` (`+2.98%p bp`, beating Helixer across all 5 metrics by `+8.16` to `+21.80%p` with identical `emp_fp=3/12`).
2. **Role of `B2 eos>=0.5`:** Helps `de_novo` multi-gene recall (`b2+seg>=0.50` `PASS` on holdout `0.7608`, `129k 0.7066`; `Chr4 DN` `0.8054 -> 0.8440/0.8636`), and improves `EV` `129k` recall (`0.663 -> 0.713`), but on `30k/61k` Evidence-ON single windows it induces extra tail gene FPs (`ic -0.0060`), failing the `EV` holdout gate. Whole-genome `Chr4 EV B2` (`eval_chr4_ev_b2.py`) is currently running (`EV_UNGATED_PARITY_PASS 3/3`).
3. **Remaining `129k` gap vs Helixer:** `EV seg>=0.50` already leads Helixer on `129k` Precision (`0.699` vs `0.616`), `bnd_f1` (`0.6591` vs `0.5939`), and `iv_f1` (`0.6184` vs `0.5669`); the remaining gap is `129k` Recall (`0.663` vs `0.903`) and right-tail termination (`Q4` in both `FWD` and `RC`), motivating Track B / Epoch 3–4 (`DeltaAI 3727029`).
