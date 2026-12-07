# Chr4 Whole-Genome Evidence-ON + Holdout-Frozen `seg_logits >= 0.50` Filter Results

Frozen threshold applied BEFORE cross-tile `reconcile_whole_genome_candidates`: `min_p_cds_same = 0.50`.

| Arm | Threshold | Genes | `cds_bp_f1` | `bf1` | `iv_f1` | `tx_f1` | `ic_f1` | Base `Sn / Sp` | Exon `Sn / Sp` | Missed (`4,122`) | Novel (`gffcmp`) | Ref Hits (`4,128`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---:|---:|
| `ev_b2_raw` | `0.00` | `3,558` | `0.8613` | `0.7906` | `0.7219` | `0.3410` | `0.3423` | `83.0 / 89.5` | `68.9 / 77.8` | `797` | `287/3470` | `3,329` (`80.64%`) |
| `ev_b2_seg050` | `0.50` | `3,323` | `0.8801` | `0.8014` | `0.7322` | `0.3480` | `0.3484` | `82.5 / 94.3` | `68.8 / 80.4` | `840` | `105/3256` | `3,286` (`79.60%`) |
| `ev_base_raw` | `0.00` | `3,045` | `0.8031` | `0.7566` | `0.6949` | `0.3248` | `0.3329` | `72.5 / 90.0` | `62.9 / 79.8` | `1265` | `236/2993` | `2,861` (`69.31%`) |
| `ev_base_seg050` | `0.50` | `2,859` | `0.8190` | `0.7655` | `0.7034` | `0.3298` | `0.3377` | `72.1 / 94.8` | `62.7 / 82.3` | `1300` | `91/2825` | `2,826` (`68.46%`) |

## Filtered Gene Audit (`0.00 -> 0.50`)

- **`ev_b2`:** `3558 -> 3323` reconciled genes (identical `3308`, removed `250` = **`187` non-Ref FP** + `63` Ref-overlapping; unmasked/modified `15` = `14` Ref-hit + `1` non-Ref)
- **`ev_base`:** `3045 -> 2859` reconciled genes (identical `2851`, removed `194` = **`149` non-Ref FP** + `45` Ref-overlapping; unmasked/modified `8` = `7` Ref-hit + `1` non-Ref)
