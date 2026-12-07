# Chr4 Whole-Genome Evidence-ON + B2 (`eos>=0.5`) Results (2026-12-06)

Driver: [eval_chr4_ev_b2.py](eval_chr4_ev_b2.py) (`pgl-gpu`, `0` DeltaAI GPU-h, `19,997.2s`).
Pre-check: `EV_UNGATED_PARITY_PASS 3/3 tiles exact match` vs `step4_step3_v2_20261204/whole_genome/tiles_progress.jsonl`.
Reference parity: `ref.cds_only.gff3` SHA-256 `bbeb5f8033b85c41e9a60f54a84ff8c1c143f33df251aafd31d99f80e138de69` (identical to baseline).
GFF3 integrity: `3,558` genes / `4,249` mRNAs / `25,550` CDS (`dup_g=0, dup_m=0, bad_coords=0, bad_strand=0, bad_phase=0`).

## 1. Whole-Genome Chr4 Comparison (`A. thaliana Chr4`, `18,585,056 bp`, Ref `4,128` genes / `4,989` tx)

| Arm | Genes | `cds_bp_f1` | `bf1` | `iv_f1` | `tx_f1` | `ic_f1` | `gffcompare` Base `Sn/Sp` | `Missed loci` (`4,122`) | Ref Hits (`4,128`) | `BUSCO` (`2,326`) | `OMArk` HOG `S%` / `A%` |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---|
| `Ref` (`TAIR10`) | `4,128` | — | — | — | — | — | — | `0` | `4,128` | `16.6%` (`386`) | `15.47%` / `94.28%` |
| `DN` baseline | `3,001` | `0.8054` | `0.7132` | `0.6234` | `0.2199` | `0.2362` | `73.8 / 88.6` | `1,234` (`29.9%`) | — | `9.3%` (`216`) | `10.60%` / `81.71%` |
| `DN B2 (eos>=0.5)` | `3,437` | `0.8440` | `0.7350` | `0.6381` | `0.2282` | `0.2433` | `81.9 / 87.0` | `841` (`20.4%`) | — | — | — |
| `DN D2 (adaptive)` | `3,619` | `0.8636` | `0.7510` | `0.6520` | `0.2306` | `0.2480` | `85.8 / 87.0` | `669` (`16.2%`) | — | — | — |
| `EV` baseline | `3,045` | `0.8031` | `0.7566` | `0.6949` | `0.3248` | `0.3329` | `72.5 / 90.0` | `1,265` (`30.7%`) | `2,868` (`69.5%`) | `10.3%` (`239`) | `13.39%` / `84.53%` |
| `EV + DN` rescue (`12-05`) | `3,605` | `0.8562` | `0.7890` | `0.7197` | `0.3373` | `0.3463` | `82.8 / 88.6` | `813` (`19.7%`) | `3,324` (`80.5%`) | `11.6%` (`270`) | `14.89%` / `82.16%` |
| **`EV B2 (eos>=0.5)`** | **`3,558`** | **`0.8613`** | **`0.7906`** | **`0.7219`** | **`0.3410`** | `0.3423` | **`83.0 / 89.5`** | **`797` (`19.3%`)** | **`3,329` (`80.6%`)** | `11.3%` (`263`) | **`15.11%`** / **`83.58%`** |
| `Helixer` | `4,186` | `0.9566` | `0.8982` | `0.8613` | `0.6260` | `0.6220` | `96.2 / 95.2` | `320` (`7.8%`) | — | `16.5%` (`383`) | `17.31%` / `94.39%` |

## 2. Tile Diagnostics (`604` Fixed Tiles, `61,440 / 30,720`)
- Tile status: `594` `non-empty-valid` (up from `575`), `1` `grammar_dead_end` (down from `20`), `9` `empty`.
- `fallback` used: `167/604`; `max_end < 30,720 bp`: `143/604` (down from `219/575`).
- Valid tile `max_end` median: `55,420.5 bp` (`55,300.5 bp` all; up from `38,303 bp`).
- `initial_p_eos` median: `0.9845`; `accepted_p_eos` median: `0.8546`.
- Covered prefix (`91.68%` of Chr4): same-strand CDS recall `0.8852` (vs `Helixer 0.9637`).
- `gffcompare` (`cds_only`): Base `83.0 / 89.5 / 86.13`, Exon `68.9 / 77.8 / 73.08`, Intron `75.2 / 84.0 / 79.36`, IC `30.8 / 36.7 / 33.49`, Tx `24.4 / 28.9 / 26.46`, Locus `29.8 / 35.4 / 32.36`.

## 3. Holdout-Frozen `seg_logits >= 0.50` Filter Follow-up (2026-12-07)

Driver: [eval_chr4_seggate.py](eval_chr4_seggate.py) (unit tests [test_chr4_seggate.py](test_chr4_seggate.py) + [test_dev_rc_seggate.py](test_dev_rc_seggate.py) `5/5 OK`; `pgl-gpu`, `0` DeltaAI GPU-h, `5m43s` GPU encoder-only + `1m41s` BUSCO/OMArk).
Pre-check: `PARITY_OK ev_b2` (`3,558` genes, `cds_bp_f1 = 0.861340`), `PARITY_OK ev_base` (`3,045` genes, `cds_bp_f1 = 0.803059`), `ref.cds_only.gff3` SHA-256 `bbeb5f8033b85c41e9a60f54a84ff8c1c143f33df251aafd31d99f80e138de69`.

| Arm | Genes | `cds_bp_f1` | `bf1` | `iv_f1` | `tx_f1` | `ic_f1` | `gffcompare` Base `Sn/Sp` | Exon `F1` | Intron `F1` | Missed (`4,122`) | Novel (`gffcmp`) | Ref Hits (`4,128`) | `BUSCO` (`2,326`) | `OMArk` HOG `S%` / `A%` / `U%` |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|---|
| `EV baseline` (`0.00`) | `3,045` | `0.8031` | `0.7566` | `0.6949` | `0.3248` | `0.3329` | `72.5 / 90.0` | `70.35` | `76.49` | `1,265` | `236/2993` | `2,861` (`69.31%`) | `10.3%` (`239`) | `13.39% / 84.53% / 14.19%` |
| `EV baseline + seg>=0.50` | `2,859` | `0.8190` | `0.7655` | `0.7034` | `0.3298` | `0.3377` | `72.1 / 94.8` | `71.18` | `77.22` | `1,300` | `91/2825` | `2,826` (`68.46%`) | — | — |
| `EV B2` (`0.00`) | `3,558` | `0.8613` | `0.7906` | `0.7219` | `0.3410` | `0.3423` | `83.0 / 89.5` | `73.08` | `79.36` | `797` | `287/3470` | `3,329` (`80.64%`) | `11.3%` (`263`) | `15.11% / 83.58% / 15.10%` |
| **`EV B2 + seg>=0.50`** | **`3,323`** | **`0.8801`** | **`0.8014`** | **`0.7322`** | **`0.3480`** | **`0.3484`** | **`82.5 / 94.3`** | **`74.15`** | **`80.27`** | `840` | **`105/3256`** | `3,286` (`79.60%`) | `11.3%` (`263`, `F:0.8%`) | **`14.86% / 88.08% / 11.19%`** |

- **GFF3 & Tile Audit (`ev_b2_seg050`):** `3,323` genes / `3,995` mRNAs / `24,698` CDS (`dup_g=0, dup_m=0, bad_coords=0, bad_strand=0, bad_phase=0`). Filtered `284/5,450` tile gene blocks (`569` `non-empty-valid`, `25` `filtered_empty`, `9` `empty`, `1` `grammar_dead_end`, valid `max_end` median `55,350 bp`).
- **Removed-Gene Classification (`0.00 -> 0.50`):** `ev_b2` removed `250` reconciled genes (**`187` non-Ref FP** vs `63` Ref-overlapping) and unmasked/modified `15` (`14` Ref-hit + `1` non-Ref). On proteome metrics, `BUSCO Complete` stays `11.3% (263)` while `OMArk Consistent` rises **`+4.50%p` (`83.58% -> 88.08%`)**, `Inconsistent` halves (`1.32% -> 0.72%`), and `Unknown` drops **`-3.91%p` (`15.10% -> 11.19%`)**.
- **Conclusion:** Unlike single-window `30k/61k` `holdout` (`EV b2+seg>=0.50` `FAIL` due to single-tile tail truncation), whole-chromosome tiling + cross-tile reconciliation makes `B2 (eos>=0.5)` and `Track A-2 (seg_logits >= 0.50)` **strictly complementary**: `B2` rescues `+468` Ref genes (`+425` net vs `EV_raw`), and `seg_logits >= 0.50` strips `-182` false-positive `Novel loci` (`Base Sp` `89.5% -> 94.3%`, nearly matching `Helixer` `95.2%`).
