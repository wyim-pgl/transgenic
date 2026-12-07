# Chr4 Whole-Genome De Novo + Holdout-Frozen `seg_logits >= 0.50` Filter Results

Frozen threshold applied BEFORE cross-tile `reconcile_whole_genome_candidates`: `min_p_cds_same = 0.50`.

| Arm | Threshold | Genes | `cds_bp_f1` | `bf1` | `iv_f1` | `tx_f1` | `ic_f1` | Base `Sn / Sp` | Exon `Sn / Sp` | Missed (`4,122`) | Novel (`gffcmp`) | Ref Hits (`4,128`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---:|---:|
| `dn_b2_raw` | `0.00` | `3,437` | `0.8440` | `0.7350` | `0.6381` | `0.2282` | `0.2433` | `81.9 / 87.0` | `62.4 / 70.2` | `841` | `302/3364` | `3,285` (`79.58%`) |
| `dn_b2_seg050` | `0.50` | `3,197` | `0.8609` | `0.7448` | `0.6474` | `0.2334` | `0.2480` | `81.1 / 91.8` | `62.0 / 72.9` | `904` | `130/3148` | `3,222` (`78.05%`) |
| `dn_base_raw` | `0.00` | `3,001` | `0.8054` | `0.7132` | `0.6234` | `0.2199` | `0.2362` | `73.8 / 88.6` | `58.0 / 72.5` | `1234` | `237/2950` | `2,892` (`70.06%`) |
| `dn_base_seg050` | `0.50` | `2,815` | `0.8178` | `0.7194` | `0.6292` | `0.2240` | `0.2395` | `73.1 / 92.8` | `57.6 / 74.6` | `1281` | `98/2783` | `2,845` (`68.92%`) |
| `dn_d2_raw` | `0.00` | `3,619` | `0.8636` | `0.7510` | `0.6520` | `0.2306` | `0.2480` | `85.8 / 87.0` | `65.6 / 69.8` | `669` | `303/3536` | `3,459` (`83.79%`) |
| `dn_d2_seg050` | `0.50` | `3,381` | `0.8806` | `0.7637` | `0.6645` | `0.2358` | `0.2528` | `84.7 / 91.7` | `65.3 / 72.8` | `748` | `144/3312` | `3,380` (`81.88%`) |

## Filtered Gene Audit (`0.00 -> 0.50`)

- **`dn_b2`:** `3437 -> 3197` reconciled genes (identical `3169`, removed `268` = **`182` non-Ref FP** + `86` Ref-overlapping; unmasked/modified `28` = `24` Ref-hit + `4` non-Ref)
- **`dn_base`:** `3001 -> 2815` reconciled genes (identical `2803`, removed `198` = **`146` non-Ref FP** + `52` Ref-overlapping; unmasked/modified `12` = `9` Ref-hit + `3` non-Ref)
- **`dn_d2`:** `3619 -> 3381` reconciled genes (identical `3348`, removed `271` = **`172` non-Ref FP** + `99` Ref-overlapping; unmasked/modified `33` = `26` Ref-hit + `7` non-Ref)
