# Chr4 Whole-Genome De Novo + Holdout-Frozen `seg_logits >= 0.50` Filter Results

Frozen threshold applied BEFORE cross-tile `reconcile_whole_genome_candidates`: `min_p_cds_same = 0.50`.

| Arm | Threshold | Genes | `cds_bp_f1` | `bf1` | `iv_f1` | `tx_f1` | `ic_f1` | Base `Sn / Sp` | Exon `Sn / Sp` | Missed (`4,122`) | Novel (`gffcmp`) | Ref Hits (`4,128`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---:|---:|
| `dn_d2_raw` | `0.00` | `3,612` | `0.8812` | `0.7737` | `0.6802` | `0.2631` | `0.2739` | `87.4 / 88.8` | `68.0 / 72.6` | `615` | `242/3530` | `3,513` (`85.10%`) |
| `dn_d2_seg050` | `0.50` | `3,401` | `0.8967` | `0.7836` | `0.6899` | `0.2683` | `0.2789` | `86.7 / 92.9` | `67.9 / 74.9` | `675` | `98/3338` | `3,453` (`83.65%`) |

## Filtered Gene Audit (`0.00 -> 0.50`)

- **`dn_d2`:** `3612 -> 3401` reconciled genes (identical `3380`, removed `232` = **`151` non-Ref FP** + `81` Ref-overlapping; unmasked/modified `21` = `19` Ref-hit + `2` non-Ref)
