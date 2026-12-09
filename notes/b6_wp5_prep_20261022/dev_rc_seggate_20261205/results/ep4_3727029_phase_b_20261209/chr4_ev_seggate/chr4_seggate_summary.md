# Chr4 Whole-Genome Evidence-ON + Holdout-Frozen `seg_logits >= 0.50` Filter Results

Frozen threshold applied BEFORE cross-tile `reconcile_whole_genome_candidates`: `min_p_cds_same = 0.50`.

| Arm | Threshold | Genes | `cds_bp_f1` | `bf1` | `iv_f1` | `tx_f1` | `ic_f1` | Base `Sn / Sp` | Exon `Sn / Sp` | Missed (`4,122`) | Novel (`gffcmp`) | Ref Hits (`4,128`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---:|---:|
| `ev_b2_raw` | `0.00` | `3,523` | `0.8731` | `0.8027` | `0.7353` | `0.3574` | `0.3545` | `83.1 / 92.0` | `69.9 / 79.8` | `777` | `241/3469` | `3,350` (`81.15%`) |
| `ev_b2_seg050` | `0.50` | `3,343` | `0.8847` | `0.8103` | `0.7425` | `0.3637` | `0.3591` | `82.7 / 95.1` | `69.8 / 81.6` | `802` | `89/3298` | `3,325` (`80.55%`) |

## Filtered Gene Audit (`0.00 -> 0.50`)

- **`ev_b2`:** `3523 -> 3343` reconciled genes (identical `3331`, removed `192` = **`153` non-Ref FP** + `39` Ref-overlapping; unmasked/modified `12` = `12` Ref-hit + `0` non-Ref)
