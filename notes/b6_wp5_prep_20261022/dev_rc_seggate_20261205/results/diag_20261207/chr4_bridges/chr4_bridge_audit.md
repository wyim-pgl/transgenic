# Chr4 EV_B2_seg050 Bridge-Intron `seg/bnd` Audit & Fusion Split Prototype

## 1. Intron `seg_logits` & `bnd_logits` Separation
| Category | N | Parent tx has `*` | `P(INTRON same)` (p10/med/p90) | `P(IG)` med (mean) | `P(IG+UTR)` (p10/med/p90) | `P(IG+UTR)>=0.35` | `max P(stop)` med | `max P(start)` med |
|---|---:|---:|---|---:|---|---:|---:|---:|
| `bridge_fused` | `529` | `0.692` | `0.045 / 0.206 / 0.654` | `0.139` (`0.198`) | `0.093 / 0.653 / 0.882` | `0.826` | `0.182` | `0.073` |
| `ref_exact` | `17854` | `0.317` | `0.731 / 0.911 / 0.954` | `0.032` (`0.059`) | `0.027 / 0.064 / 0.212` | `0.032` | `0.003` | `0.001` |
| `other_nonref` | `2320` | `0.432` | `0.035 / 0.622 / 0.905` | `0.068` (`0.143`) | `0.033 / 0.151 / 0.795` | `0.309` | `0.002` | `0.003` |

## 2. Fusion-Splitting + Local Terminal Stop/ATG Recovery Prototype (`Chr4` + Unseen `test` 1-Mb Block)

| Arm | Tx | Fused tx | Int `*` tx | Exact Ref genes | `cds_bp_f1` | `iv_f1` | `tx_f1` | `ic_f1` | Unseen `1-Mb` `tx_f1` / `cds_bp_f1` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `orig_tx_baseline` | `3995` | `370` | `1050` | **`1536`** | `0.8801` | `0.7322` | **`0.3480`** | **`0.3484`** | `0.3846` / `0.9058` |
| `split_seg_unsupervised_s1` | `5177` | `65` | `1644` | **`1478`** | `0.8777` | `0.7183` | **`0.3038`** | **`0.3637`** | `0.3483` / `0.9028` |
| `split_seg_plus_orf_s2` | `5315` | `64` | `1694` | **`1506`** | `0.8774` | `0.7167` | **`0.3063`** | **`0.3679`** | `0.3432` / `0.9025` |
| `split_oracle_bridges_ceiling` | `4359` | `31` | `1249` | **`1584`** | `0.8799` | `0.7339` | **`0.3506`** | **`0.3756`** | `0.3896` / `0.9052` |
