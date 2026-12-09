# Chr4 Whole-Genome De Novo + Holdout-Frozen `seg_logits >= 0.50` Filter Results

Frozen threshold applied BEFORE cross-tile `reconcile_whole_genome_candidates`: `min_p_cds_same = 0.50`.

| Arm | Threshold | Genes | `cds_bp_f1` | `bf1` | `iv_f1` | `tx_f1` | `ic_f1` | Base `Sn / Sp` | Exon `Sn / Sp` | Missed (`4,122`) | Novel (`gffcmp`) | Ref Hits (`4,128`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---:|---:|
| `dn_d2_raw` | `0.00` | `980` | `0.2610` | `0.2155` | `0.1896` | `0.0831` | `0.0834` | `15.4 / 86.5` | `11.3 / 72.6` | `5395` | `97/966` | `918` (`14.53%`) |
| `dn_d2_seg050` | `0.50` | `904` | `0.2612` | `0.2165` | `0.1908` | `0.0839` | `0.0845` | `15.2 / 91.8` | `11.3 / 75.9` | `5414` | `38/891` | `899` (`14.23%`) |

## Filtered Gene Audit (`0.00 -> 0.50`)

- **`dn_d2`:** `980 -> 904` reconciled genes (identical `895`, removed `85` = **`61` non-Ref FP** + `24` Ref-overlapping; unmasked/modified `9` = `7` Ref-hit + `2` non-Ref)
