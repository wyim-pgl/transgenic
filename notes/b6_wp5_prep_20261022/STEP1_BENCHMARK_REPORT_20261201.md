# Step 1 Independent T1-Clean Benchmark Report (`N = 180`, `epoch_22`, 0 DeltaAI GPU-h)

- **Date:** 2026-12-01 (PST)
- **Model & Checkpoint:** B6 `epoch_22` (update `45,094`, model SHA-256 `da780969ff736726380a4bb51cb9d0d30987a76bcc39e09d069116f6034da630`, production decoder **`P`** beam-2 with `txnum-v1`) vs **Helixer** (`land_plant.h5` via `Sylvan_20260630.sif`)
- **DeltaAI GPU-h spent:** **`0`** (cohort extraction on `pronghorn` CPU `cpu-s1-pgl-0`; TF digits, constrained decoding, Helixer inference, `v2s` refinement, CDS phase recomputation, `gffcompare v0.12.6`, and 2,000× paired bootstrap on `pgl-gpu`)
- **Source artifacts (all facts directly observed):**
  - [cohort180_manifest.json](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/step1_bench_20261201/cohort180_manifest.json)
  - [tf_digits_180_summary.json](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/step1_bench_20261201/tf_digits_180_summary.json)
  - [score_180_summary.json](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/step1_bench_20261201/score_180_summary.json)
  - Scripts: [build_cohort180.py](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/step1_bench_20261201/scripts/build_cohort180.py), [tf_digits_180.py](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/step1_bench_20261201/scripts/tf_digits_180.py), [decode_180.py](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/step1_bench_20261201/scripts/decode_180.py), [run_helixer_180.sh](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/step1_bench_20261201/scripts/run_helixer_180.sh), [score_180.py](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/step1_bench_20261201/scripts/score_180.py)

---

## 1. Executive Summary & Key Verdict

1. **Evidence-ON (`b6_evidence_v2s`) yields statistically clean, monotonic gains over Evidence-OFF (`b6_denovo_v2s`) on an independent T1-clean cohort (`0/60` overlap with `COHORT_E12`):**
   - Across `all_180` (`N = 180`), `b6_evidence_v2s - b6_denovo_v2s` improves **every** scored metric with 95% paired locus bootstrap CIs (`2,000` replicates, `seed = 20261201`) strictly above zero:
     - **CDS bp F1:** `0.6192 → 0.6570` (`Δ = +0.0372`, 95% CI `[+0.0073, +0.0697]`)
     - **Boundary F1:** `0.4206 → 0.4740` (`Δ = +0.0535`, 95% CI `[+0.0065, +0.1097]`)
     - **Exact CDS Interval F1:** `0.3134 → 0.3792` (`Δ = +0.0657`, 95% CI `[+0.0174, +0.1234]`)
     - **Exact CDS Transcript F1:** `0.1124 → 0.1559` (`25/173/272 → 35/177/272`, `Δ = +0.0438`, 95% CI `[+0.0152, +0.0760]`)
     - **Exact Intron-Chain F1:** `0.1013 → 0.1577` (`16/110/206 → 25/111/206`, `Δ = +0.0570`, 95% CI `[+0.0140, +0.1003]`)
   - On the unmasked exact-FASTA subset (`exact_fasta_92`, `N = 92`), Evidence-ON delivers even larger point-estimate gains (`cds_bp_f1` `0.5657 → 0.6173`, `boundary_f1` `0.3667 → 0.4613` [CI `+0.0117..+0.2001`], `interval_f1` `0.2720 → 0.3823` [CI `+0.0231..+0.2117`], `cds_tx_exact_f1` `0.0893 → 0.1397` [CI `+0.0146..+0.0940`], `intron_chain_exact_f1` `0.0769 → 0.1384`).
   - **Causal control check:** In the `no_evidence` stratum (`N = 89` all / `N = 38` exact-FASTA), `b6_evidence` and `b6_denovo` (and their `v2s` variants) produce **exact `0.0000` difference** on every metric and `0.0000` TF digit `ΔNLL`. All gains come strictly from windows carrying evidence (`with_chains`, `N = 29`; `tracks_only`, `N = 62`), with the strongest exact-structure boost in `with_chains` (`interval_f1` `0.3350 → 0.5388`, `intron_chain_exact_f1` `0.0909 → 0.2687`).

2. **`v2s` + deterministic CDS `phase_fix` remain essential and non-redundant:**
   - Without `v2s`, raw `epoch_22` produces near-zero exact boundaries (`boundary_f1` `0.0231` denovo / `0.0267` evidence) and `0` exact transcripts (`0/272`) on `all_180`. Applying frozen `v2s` (`SHA256SUMS_v2` `12/12` verified, `lam = 0.05`) shifts median boundary error from `11 bp` (`denovo`) / `8 bp` (`evidence`) to **`0 bp`**, jumping `boundary_f1` to `0.4206 / 0.4740` and `interval_f1` to `0.3134 / 0.3792`.
   - Deterministic `5'→3'` CDS phase recomputation (`recompute_cds_phases`) clears **`100%`** of post-`v2s` phase mismatches (`93 → 0` genes in `b6_denovo_v2s`; `90 → 0` genes in `b6_evidence_v2s`).
   - `dedup_tx` sensitivity (`dedup_isoforms_gsf`) produced **zero** rescued windows and identical counts/scores across all 4 B6 arms (`decode_status_counts`: `133/43/4` denovo, `135/40/5` evidence), confirming duplicate-isoform refusal did not occur in this cohort (instead, the `4`/`5` invalid windows are unused features, duplicate UTR content, or grammar `</s>` violations).

3. **B6 (`P + v2s + phase_fix`) vs Helixer (`land_plant.h5`) — split verdict:**
   - **CDS base-level F1 (`cds_bp_f1`):** **B6 decisively beats Helixer** on `all_180` (`b6_evidence_v2s` `0.6570` vs `helixer` `0.5284`, `Δ = +0.1303` CI `[+0.0474, +0.2162]`; even `b6_denovo_v2s` `0.6192` beats `helixer`, `Δ = +0.0931` CI `[+0.0028, +0.1807]`) because B6 achieves much higher CDS recall (`0.5897` vs `0.3904`) despite lower precision (`0.7418` vs `0.8173`). On `exact_fasta_92`, `b6_evidence_v2s` leads in point estimate (`0.6173` vs `0.5351`, `Δ = +0.0831` CI `[-0.0240, +0.1942]`).
   - **Exact 1-bp exon/transcript/intron-chain F1:** `b6_evidence_v2s` narrows the `boundary_f1` gap to statistical parity (`all_180`: `0.4740` vs `0.4930`, `Δ = -0.0171` CI `[-0.0932, +0.0575]`; `with_chains`: `0.6091` vs `0.5978`), **but Helixer still significantly beats `b6_evidence_v2s`** on exact CDS intervals (`0.4711` vs `0.3792`, `Δ = -0.0901` CI `[-0.1683, -0.0129]`), exact CDS transcripts (`0.3177` vs `0.1559`, `Δ = -0.1605` CI `[-0.2278, -0.0950]`), and exact intron chains (`0.3254` vs `0.1577`, `Δ = -0.1666` CI `[-0.2381, -0.0995]`).

4. **Teacher-forced digits explain the remaining gap:**
   - Across `2,623` novel coordinate positions (`all_180`), last-digit accuracy (`novel_fe1`) remains near random **`0.1304`** in both `denovo` (`mean_nll = 2.2753`) and `evidence` (`mean_nll = 2.2698`, `mean_delta_nll = +0.0056`), with `{0, 9}` predictions dominating (`0.5673` / `0.5463`). Even in `with_chains` (`n = 569`), where evidence sharply improves hundreds (`novel_fe3` `0.6995 → 0.7645`, `ΔNLL = +0.1552`) and tens (`novel_fe2` `0.4042 → 0.4569`, `ΔNLL = +0.2002`), `novel_fe1` stays at `0.1230 → 0.1248` (`ΔNLL = +0.0206`).
   - **Conclusion for Step 2:** The `epoch_22` model **already integrates evidence effectively at the 10–100 bp and gene-presence scales** (`+0.037..+0.110` F1), but **cannot natively decode 1-bp coordinates even when given splice-chain evidence**. Fixing the decoder's 1-bp coordinate bottleneck (per `D1 + D2`) is therefore the decisive lever for surpassing Helixer on exact exon/intron-chain/transcript F1.

---

## 2. Cohort Construction & `ISSUE T1` Audit Funnel

Constructed on `pronghorn` (`/data/gpfs/home/wyim/scratch/step1_bench_20261201/`) from `corpus/b5_full_b6_v1.db` + `obs_cache/train_v1` (`mode="valid_track"`, `arm="B6"`, `epoch=0`, `aug_seed=20261037`), strictly enforcing all `ISSUE T1` gates and excluding all `COHORT_E12` windows (`96` DB rows covering both `rn` and `rn+1` conventions + `12` `Athaliana` pilot windows). Deterministic `sha256(f"step1_bench_20261201:{rn}")` ordering selected up to `20` windows per species prioritizing Tier 1 (`exact_fasta`) and backfilling with Tier 2 (`tier2_masked`), then backfilling globally to `180` from species with surplus (`Gmax`, `Vvinifera`).

| Gate | Description | Total Windows | Athaliana | Bdistachyon | Gmax | Osativa | Ppatens | Ptrichocarpa | Sbicolor | Sitalica | Vvinifera |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Gate 1** | `split='valid'`, forward (`is_rc=FALSE`), `30,720` nt, non-empty GFF | **7,851** | 443 | 649 | 1,329 | 992 | 869 | 1,053 | 783 | 817 | 916 |
| **Gate 2** | `T1a`: zero genomic overlap with any `split='train'` row | **7,716** | 437 | 642 | 1,304 | 976 | 855 | 1,036 | 768 | 797 | 901 |
| **Gate 3** | `T1b`: all overlapping `tile_blocks` have `split='valid'` | **7,509** | 427 | 624 | 1,272 | 946 | 835 | 1,012 | 741 | 779 | 873 |
| **Gate 4** | `T1c`: all `window_genes` have `gene_split='valid'` | **369** | 7 | 20 | 84 | 29 | 40 | 56 | 35 | 39 | 59 |
| **Gate 5a** | Unseen: zero overlap with `COHORT_E12` (`96` DB rows + `12` pilots) | **368** | 7 | 20 | 83 | 29 | 40 | 56 | 35 | 39 | 59 |
| **Gate 5b** | Unmasked `xint`: zero overlap with non-`train_tiles` excluded intervals | **92** | 1 | 3 | 19 | 11 | 13 | 8 | 11 | 12 | 14 |
| **Gate 5c** | `exact_fasta`: DB sequence `100%` identical to reference genome FASTA | **92** | 1 | 3 | 19 | 11 | 13 | 8 | 11 | 12 | 14 |

- **Gate skips / checks:** `short_contig_skips_among_g5a = {"Sitalica": 1}`; `fasta_mismatches_among_g5b = {}` (`0` mismatches among unmasked Gate 5b survivors).
- **Selected cohort (`N = 180`):** `92` Tier 1 (`exact_fasta_92`) + `88` Tier 2 (`tier2_masked_88`).
- **Evidence strata (`all_180` / `exact_fasta_92`):** `with_chains = 29` (`13` exact_fasta), `tracks_only = 62` (`41` exact_fasta), `no_evidence = 89` (`38` exact_fasta).
- **Independent overlap check (`tf_digits_180.py` on `pgl-gpu`):** `e12_overlap_count = 0` (`0 / 60` overlap with `COHORT_E12.json`).
- **Frozen cohort files:** `cohort180.jsonl` (`5,712,863` B, SHA-256 `7bb1468694027bf8c2bf7c587738009331e08ad78c54e3e17f81554575221a81`), `evidence180.npz` (`867,770` B, SHA-256 `149ece8baf6f8e9fd2ccf5096dfddb2bb3d14e237dad47ff19b6a0c4e89ebae9`).

<details>
<summary>Per-species selection and evidence coverage (N = 180)</summary>

| Species | Selected | `exact_fasta` | `with_chains` | `tracks_only` | `no_evidence` | Mean nonzero track bp | Mean `n_chains` | Mean active channels |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Athaliana` | 7 | 1 | 0 | 3 | 4 | 13,165.71 | 0.00 | 1.71 |
| `Bdistachyon` | 20 | 3 | 2 | 8 | 10 | 13,845.15 | 0.10 | 1.80 |
| `Gmax` | 31 | 19 | 7 | 10 | 14 | 16,846.45 | 5.58 | 3.39 |
| `Osativa` | 20 | 11 | 8 | 4 | 8 | 18,432.00 | 6.80 | 4.65 |
| `Ppatens` | 20 | 13 | 1 | 7 | 12 | 12,288.00 | 0.05 | 1.35 |
| `Ptrichocarpa` | 20 | 8 | 2 | 4 | 14 | 9,216.00 | 3.80 | 2.00 |
| `Sbicolor` | 20 | 11 | 4 | 8 | 8 | 18,432.00 | 28.65 | 3.45 |
| `Sitalica` | 20 | 12 | 2 | 11 | 7 | 19,968.00 | 1.85 | 2.35 |
| `Vvinifera` | 22 | 14 | 3 | 7 | 12 | 13,963.64 | 13.27 | 2.77 |

</details>

---

## 3. Teacher-Forced Digit Resolution (`tf_digits_180_summary.json`)

Non-digit structural token accuracy across `n = 9,600` non-digit positions (`all_180`): **`0.9172`** (`b6_denovo`) vs **`0.9184`** (`b6_evidence`).

| Cohort / Stratum | Position | `n` | `denovo_acc` | `evidence_acc` | `denovo_nll` | `evidence_nll` | `mean_ΔNLL` | `frac_ev_better` | `denovo_{0,9}` | `evidence_{0,9}` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`all_180`** | `novel_fe1` | 2,623 | 0.1304 | 0.1304 | 2.2753 | 2.2698 | +0.0056 | 0.2920 | 0.5673 | 0.5463 |
| `all_180` | `novel_fe2` | 2,623 | 0.3477 | 0.3706 | 1.6785 | 1.6154 | +0.0631 | 0.3145 | 0.3458 | 0.3340 |
| `all_180` | `novel_fe3` | 2,623 | 0.6851 | 0.7026 | 0.8375 | 0.7953 | +0.0421 | 0.3161 | 0.2101 | 0.2070 |
| `all_180` | `copy_fe1` | 577 | 0.9931 | 0.9931 | 0.0308 | 0.0306 | +0.0002 | 0.2357 | 0.1941 | 0.1941 |
| `all_180` | `copy_fe2` | 577 | 0.9861 | 0.9879 | 0.0721 | 0.0714 | +0.0007 | 0.2426 | 0.1768 | 0.1768 |
| `all_180` | `copy_fe3` | 577 | 0.9411 | 0.9428 | 0.1813 | 0.1804 | +0.0010 | 0.2270 | 0.1716 | 0.1733 |
| **`exact_fasta_92`** | `novel_fe1` | 1,172 | 0.1331 | 0.1314 | 2.2786 | 2.2747 | +0.0039 | 0.3123 | 0.5666 | 0.5444 |
| `exact_fasta_92` | `novel_fe2` | 1,172 | 0.3038 | 0.3422 | 1.7998 | 1.7206 | +0.0792 | 0.3601 | 0.3618 | 0.3413 |
| `exact_fasta_92` | `novel_fe3` | 1,172 | 0.6433 | 0.6672 | 0.9639 | 0.9139 | +0.0500 | 0.3669 | 0.2125 | 0.2125 |
| `exact_fasta_92` | `copy_fe1` | 282 | 1.0000 | 1.0000 | 0.0125 | 0.0124 | +0.0002 | 0.2092 | 0.2021 | 0.2021 |
| **`with_chains`** | `novel_fe1` | 569 | 0.1230 | 0.1248 | 2.2647 | 2.2441 | **+0.0206** | 0.5677 | 0.5764 | 0.5149 |
| `with_chains` | `novel_fe2` | 569 | 0.4042 | **0.4569** | 1.5611 | 1.3609 | **+0.2002** | 0.6766 | 0.3462 | 0.3005 |
| `with_chains` | `novel_fe3` | 569 | 0.6995 | **0.7645** | 0.7644 | 0.6092 | **+0.1552** | 0.7504 | 0.1951 | 0.1828 |
| **`tracks_only`** | `novel_fe1` | 859 | 0.1362 | 0.1350 | 2.2886 | 2.2852 | +0.0033 | 0.5157 | 0.5751 | 0.5518 |
| `tracks_only` | `novel_fe2` | 859 | 0.3306 | **0.3655** | 1.7025 | 1.6423 | +0.0601 | 0.5122 | 0.3341 | 0.3283 |
| `tracks_only` | `novel_fe3` | 859 | 0.7113 | **0.7218** | 0.7866 | 0.7608 | +0.0259 | 0.4680 | 0.2095 | 0.2084 |
| **`no_evidence`** | `novel_fe1` | 1,195 | 0.1297 | 0.1297 | 2.2708 | 2.2708 | **0.0000** | 0.0000 | 0.5573 | 0.5573 |
| `no_evidence` | `novel_fe2` | 1,195 | 0.3331 | 0.3331 | 1.7172 | 1.7172 | **0.0000** | 0.0000 | 0.3540 | 0.3540 |
| `no_evidence` | `novel_fe3` | 1,195 | 0.6594 | 0.6594 | 0.9088 | 0.9088 | **0.0000** | 0.0000 | 0.2176 | 0.2176 |

*Key digit takeaway:* `copy_fe1` is `0.9931` (`1.0000` on `exact_fasta_92`), confirming the decoder copies repeated endpoints almost perfectly. On novel coordinates, evidence substantially lowers coarse-coordinate NLL (`with_chains`: `novel_fe2 ΔNLL = +0.2002`, `novel_fe3 ΔNLL = +0.1552`), yet `novel_fe1` remains locked near random (`0.1230 → 0.1248`, NLL `2.2441`) across all species (`0.1100` `Sbicolor` to `0.1458` `Gmax`).

---

## 4. Five-Arm Comparison, `dedup_tx`, `v2s` & Phase Diagnostics

### 4.1 Decode Status, `dedup_tx`, `v2s` & Phase Integrity (`all_180`)

- **Decode status (`decode_status_counts`):**
  - `b6_denovo` & `b6_denovo_dedup`: `non-empty-valid = 133`, `empty = 43`, `invalid = 4`.
  - `b6_evidence` & `b6_evidence_dedup`: `non-empty-valid = 135`, `empty = 40`, `invalid = 5`.
  - **`dedup_tx` sensitivity:** `0` rescued windows; all `dedup` arms match their non-dedup counterparts identically on every metric and `gffcompare` level.
- **Invalid decode reasons (`decode_invalid_reasons`):**
  - `b6_denovo` (`4`): unused features (`CDS23, CDS24, CDS25`: `1`; `five_prime_UTR9, five_prime_UTR10, three_prime_UTR9, three_prime_UTR10`: `1`), duplicate feature content (`five_prime_UTR6` and `five_prime_UTR8`: `1`), grammar violation at token `154 ('</s>')` (`1`).
  - `b6_evidence` (`5`): unused features (`CDS23..25`: `1`; `CDS10, CDS9`: `1`; `three_prime_UTR8, three_prime_UTR9`: `1`), grammar violation at token `1299 ('</s>')` (`1`) and token `154 ('</s>')` (`1`).
- **Frozen `v2s` diagnostics (`SHA256SUMS_v2` `12/12` verified, `lam = 0.05`):**
  - `b6_denovo_v2s`: `genes = 168` (`orf = 64`, `v1_fallback = 104`, `unchanged = 0`, `mixed_strand_genes = 0`, `lock_fail = 0`, `utr_ambiguous = 0`, `utr_revert = 3`, `role_conflicts = 0`).
  - `b6_evidence_v2s`: `genes = 170` (`orf = 74`, `v1_fallback = 96`, `unchanged = 0`, `mixed_strand_genes = 0`, `lock_fail = 0`, `utr_ambiguous = 0`, `utr_revert = 2`, `role_conflicts = 0`).
- **CDS phase checks (`phase_checks`):**
  - `b6_denovo_v2s` (`& dedup`): `before_mismatch_genes = 93` → `after_mismatch_genes = 0`.
  - `b6_evidence_v2s` (`& dedup`): `before_mismatch_genes = 90` → `after_mismatch_genes = 0`.

### 4.2 Five-Arm Scores on `all_180`, `exact_fasta_92`, and `tier2_masked_88`

| Cohort | Arm | CDS bp P / R / F1 | Boundary P / R / F1 | Interval P / R / F1 | `dist_med` | `cds_tx_exact` (`tp/pred/ref`, F1) | `intron_chain_exact` (`tp/pred/ref`, F1) | `mono_cds_exact` (`tp/pred/ref`, F1) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`all_180`** (`N=180`) | `b6_denovo` | 0.6654 / 0.5584 / 0.6072 | 0.0281 / 0.0197 / 0.0231 | 0.0000 / 0.0000 / — | 11 | 0/173/272 (0.0000) | 0/110/206 (0.0000) | 0/63/63 (0.0000) |
| `all_180` | `b6_denovo_v2s` | 0.6807 / 0.5678 / 0.6192 | 0.5109 / 0.3574 / 0.4206 | 0.3852 / 0.2642 / 0.3134 | 0 | 25/173/272 (0.1124) | 16/110/206 (0.1013) | 15/63/63 (0.2381) |
| `all_180` | `b6_evidence` | 0.7269 / 0.5802 / 0.6453 | 0.0326 / 0.0226 / 0.0267 | 0.0028 / 0.0019 / 0.0023 | 8 | 0/177/272 (0.0000) | 0/111/206 (0.0000) | 0/66/63 (0.0000) |
| `all_180` | **`b6_evidence_v2s`** | 0.7418 / **0.5897** / **0.6570** | 0.5782 / **0.4017** / 0.4740 | 0.4676 / 0.3189 / 0.3792 | **0** | 35/177/272 (0.1559) | 25/111/206 (0.1577) | 17/66/63 (0.2636) |
| `all_180` | `helixer` | **0.8173** / 0.3904 / 0.5284 | **0.7015** / 0.3800 / **0.4930** | **0.6806** / **0.3602** / **0.4711** | **0.0** | **61/112/272 (0.3177)** | **48/89/206 (0.3254)** | **16/23/63 (0.3721)** |
| **`exact_fasta_92`** (`N=92`) | `b6_denovo` | 0.6147 / 0.5072 / 0.5558 | 0.0260 / 0.0188 / 0.0218 | 0.0000 / 0.0000 / — | 11.5 | 0/83/141 (0.0000) | 0/48/108 (0.0000) | 0/35/33 (0.0000) |
| `exact_fasta_92` | `b6_denovo_v2s` | 0.6286 / 0.5143 / 0.5657 | 0.4373 / 0.3157 / 0.3667 | 0.3293 / 0.2318 / 0.2720 | 3.0 | 10/83/141 (0.0893) | 6/48/108 (0.0769) | 6/35/33 (0.1765) |
| `exact_fasta_92` | `b6_evidence` | 0.6961 / 0.5385 / 0.6073 | 0.0310 / 0.0221 / 0.0258 | 0.0031 / 0.0021 / 0.0025 | 8.0 | 0/88/141 (0.0000) | 0/51/108 (0.0000) | 0/37/33 (0.0000) |
| `exact_fasta_92` | **`b6_evidence_v2s`** | 0.7102 / **0.5459** / **0.6173** | 0.5542 / **0.3951** / 0.4613 | 0.4660 / 0.3240 / 0.3823 | **0.0** | 16/88/141 (0.1397) | 11/51/108 (0.1384) | 6/37/33 (0.1714) |
| `exact_fasta_92` | `helixer` | **0.8388** / 0.3928 / 0.5351 | **0.7294** / 0.3720 / **0.4927** | **0.6970** / **0.3455** / **0.4620** | **0.0** | **30/48/141 (0.3175)** | **22/35/108 (0.3077)** | **8/13/33 (0.3478)** |
| **`tier2_masked_88`** (`N=88`) | `b6_denovo` | 0.7079 / 0.6027 / 0.6511 | 0.0299 / 0.0204 / 0.0242 | 0.0000 / 0.0000 / — | 10 | 0/90/131 (0.0000) | 0/62/98 (0.0000) | 0/28/30 (0.0000) |
| `tier2_masked_88` | `b6_denovo_v2s` | 0.7242 / 0.6141 / 0.6646 | 0.5735 / 0.3910 / 0.4649 | 0.4326 / 0.2904 / 0.3476 | 0 | 15/90/131 (0.1357) | 10/62/98 (0.1250) | 9/28/30 (0.3103) |
| `tier2_masked_88` | `b6_evidence` | 0.7520 / 0.6163 / 0.6774 | 0.0339 / 0.0230 / 0.0274 | 0.0026 / 0.0017 / 0.0021 | 8 | 0/89/131 (0.0000) | 0/60/98 (0.0000) | 0/29/30 (0.0000) |
| `tier2_masked_88` | **`b6_evidence_v2s`** | 0.7674 / **0.6276** / **0.6905** | 0.5984 / **0.4069** / 0.4844 | 0.4689 / 0.3148 / 0.3767 | **0** | 19/89/131 (0.1727) | 14/60/98 (0.1772) | 11/29/30 (0.3729) |
| `tier2_masked_88` | `helixer` | **0.7993** / 0.3883 / 0.5227 | **0.6813** / 0.3865 / **0.4932** | **0.6687** / **0.3722** / **0.4782** | **0.0** | **31/64/131 (0.3179)** | **26/54/98 (0.3421)** | **8/10/30 (0.4000)** |

---

## 5. Evidence-Strata Dose-Response (`with_chains` vs `tracks_only` vs `no_evidence`)

Every gain from Evidence-ON is strictly concentrated in windows with non-zero evidence (`with_chains` and `tracks_only`), while `no_evidence` acts as an exact zero-difference control:

| Cohort & Stratum | `n` | Arm | CDS bp F1 | Boundary F1 | Interval F1 | `cds_tx_exact` F1 (`tp/pred/ref`) | `intron_chain_exact` F1 (`tp/pred/ref`) | `dist_med` |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `all_180` / **`with_chains`** | 29 | `b6_denovo_v2s` | 0.7342 | 0.4526 | 0.3350 | 0.0270 (1/28/46) | 0.0909 (3/26/40) | 0 |
| `all_180` / `with_chains` | 29 | **`b6_evidence_v2s`** | **0.7802** | **0.6091** | 0.5388 | 0.1795 (7/32/46) | 0.2687 (9/27/40) | 0 |
| `all_180` / `with_chains` | 29 | `helixer` | 0.5386 | 0.5978 | **0.5707** | **0.3692** (12/19/46) | **0.4138** (12/18/40) | 0.0 |
| `all_180` / **`tracks_only`** | 62 | `b6_denovo_v2s` | 0.5006 | 0.4079 | 0.3178 | 0.1493 (10/50/84) | 0.1111 (5/29/61) | 0.0 |
| `all_180` / `tracks_only` | 62 | **`b6_evidence_v2s`** | **0.5897** | 0.4624 | 0.3766 | 0.2090 (14/50/84) | 0.1778 (8/29/61) | 0.0 |
| `all_180` / `tracks_only` | 62 | `helixer` | 0.5487 | **0.5224** | **0.4981** | **0.3415** (21/39/84) | **0.2989** (13/26/61) | 0.0 |
| `all_180` / **`no_evidence`** | 89 | `b6_denovo_v2s` | **0.6489** | 0.4126 | 0.2995 | 0.1181 (14/95/142) | 0.1000 (8/55/105) | 0.0 |
| `all_180` / `no_evidence` | 89 | `b6_evidence_v2s` | **0.6489** | 0.4126 | 0.2995 | 0.1181 (14/95/142) | 0.1000 (8/55/105) | 0.0 |
| `all_180` / `no_evidence` | 89 | `helixer` | 0.5105 | **0.4144** | **0.3977** | **0.2857** (28/54/142) | **0.3067** (23/45/105) | 0.0 |
| `exact_fasta_92` / **`with_chains`** | 13 | `b6_denovo_v2s` | 0.6668 | 0.4032 | 0.3280 | 0.0588 (1/12/22) | 0.1290 (2/11/20) | 3 |
| `exact_fasta_92` / `with_chains` | 13 | **`b6_evidence_v2s`** | **0.7541** | 0.6486 | 0.5977 | 0.2051 (4/17/22) | 0.2353 (4/14/20) | 0 |
| `exact_fasta_92` / `with_chains` | 13 | `helixer` | 0.5772 | **0.6503** | **0.6195** | **0.3871** (6/9/22) | **0.4138** (6/9/20) | 0.0 |
| `exact_fasta_92` / **`tracks_only`** | 41 | `b6_denovo_v2s` | 0.4752 | 0.2778 | 0.1927 | 0.1176 (5/32/53) | 0.0364 (1/18/37) | 30.0 |
| `exact_fasta_92` / `tracks_only` | 41 | **`b6_evidence_v2s`** | 0.5471 | 0.3184 | 0.2660 | 0.1882 (8/32/53) | 0.1455 (4/18/37) | 3.0 |
| `exact_fasta_92` / `tracks_only` | 41 | `helixer` | **0.5497** | **0.4278** | **0.3915** | **0.3611** (13/19/53) | **0.2553** (6/10/37) | 0.0 |
| `exact_fasta_92` / **`no_evidence`** | 38 | `b6_denovo_v2s` | **0.5970** | 0.3987 | 0.2822 | 0.0762 (4/39/66) | 0.0857 (3/19/51) | 0 |
| `exact_fasta_92` / `no_evidence` | 38 | `b6_evidence_v2s` | **0.5970** | 0.3987 | 0.2822 | 0.0762 (4/39/66) | 0.0857 (3/19/51) | 0 |
| `exact_fasta_92` / `no_evidence` | 38 | `helixer` | 0.4971 | **0.4073** | **0.3830** | **0.2558** (11/20/66) | **0.2985** (10/16/51) | 0.0 |

*Note on `tracks_only`:* On `all_180` (`n=62`), Evidence-ON lifts `cds_bp_f1` `+0.0891` (`0.5006 → 0.5897`, bootstrap CI `[+0.0138, +0.1733]`). On `ef_tracks_only` (`n=41`), Evidence-ON pulls `dist_med` from `30.0 bp` down to `3.0 bp` and lifts `cds_bp_f1` from `0.4752` to `0.5471` (essentially matching `helixer`'s `0.5497`), while `with_chains` (`n=29` / `13`) boosts `boundary_f1` by `+0.1565` (`all`) / `+0.2454` (`exact_fasta`) to reach parity with Helixer (`0.6091` vs `0.5978` on `all_with_chains`, `0.6486` vs `0.6503` on `ef_with_chains`).

---

## 6. `gffcompare v0.12.6` Results (`cds_only` & `full_gff3`)

Values reported as `F1 (Sn / Sp)` in `%` from `gffcompare`:

| Cohort | Mode | Arm | Base | Exon | Intron | Intron Chain | Transcript | Locus | Matching IC / Tx / Loci |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`all_180`** | `cds_only` | `b6_denovo` | 60.68 (55.8/66.5) | 2.37 (2.0/2.9) | 0.13 (0.1/0.2) | — (0.0/0.0) | — (0.0/0.0) | — (0.0/0.0) | 0 / 0 / 0 |
| `all_180` | `cds_only` | `b6_denovo_v2s` | 61.94 (56.8/68.1) | 35.30 (29.8/43.3) | 37.73 (31.7/46.6) | 9.72 (7.8/12.9) | 6.73 (5.7/8.2) | 8.26 (7.3/9.5) | 16 / 16 / 16 |
| `all_180` | `cds_only` | `b6_evidence` | 64.52 (58.0/72.7) | 3.19 (2.7/3.9) | 0.13 (0.1/0.2) | — (0.0/0.0) | — (0.0/0.0) | — (0.0/0.0) | 0 / 0 / 0 |
| `all_180` | `cds_only` | **`b6_evidence_v2s`** | **65.73** (59.0/74.2) | 41.44 (34.9/51.0) | 44.75 (37.4/55.7) | 15.08 (12.1/20.0) | 10.43 (8.9/12.6) | 12.84 (11.4/14.7) | 25 / 25 / 25 |
| `all_180` | `cds_only` | `helixer` | 52.80 (39.0/81.7) | **47.38** (36.3/68.2) | **49.23** (38.2/69.2) | **32.54** (23.3/53.9) | **24.45** (17.1/42.9) | **28.91** (21.8/42.9) | **48 / 48 / 48** |
| **`all_180`** | `full_gff3` | `b6_denovo` | 59.32 (52.6/68.0) | 0.82 (0.7/1.0) | 0.13 (0.1/0.2) | — (0.0/0.0) | — (0.0/0.0) | — (0.0/0.0) | 0 / 0 / 0 |
| `all_180` | `full_gff3` | `b6_denovo_v2s` | 59.77 (52.9/68.7) | 27.30 (22.5/34.7) | 34.79 (28.6/44.4) | 8.13 (6.0/12.6) | 6.21 (5.0/8.2) | 8.32 (7.4/9.5) | 16 / 16 / 16 |
| `all_180` | `full_gff3` | `b6_evidence` | 62.06 (54.2/72.6) | 1.10 (0.9/1.4) | 0.13 (0.1/0.2) | — (0.0/0.0) | — (0.0/0.0) | — (0.0/0.0) | 0 / 0 / 0 |
| `all_180` | `full_gff3` | **`b6_evidence_v2s`** | **62.42** (54.4/73.2) | 31.53 (25.9/40.3) | 41.02 (33.5/52.9) | 12.13 (9.0/18.6) | 9.26 (7.5/12.1) | 12.42 (11.1/14.1) | 24 / 24 / 24 |
| `all_180` | `full_gff3` | `helixer` | 47.13 (34.3/75.3) | **37.78** (28.5/56.0) | **45.96** (35.4/65.5) | **23.48** (15.8/45.7) | **19.42** (13.1/37.5) | **25.57** (19.4/37.5) | **42 / 42 / 42** |
| **`exact_fasta_92`** | `cds_only` | `b6_denovo` | 55.58 (50.7/61.5) | 2.47 (2.1/3.0) | — (0.0/0.0) | — (0.0/0.0) | — (0.0/0.0) | — (0.0/0.0) | 0 / 0 / 0 |
| `exact_fasta_92` | `cds_only` | `b6_denovo_v2s` | 56.57 (51.4/62.9) | 30.99 (26.4/37.5) | 32.53 (28.0/38.8) | 7.44 (5.6/11.1) | 4.92 (4.0/6.4) | 6.18 (5.3/7.4) | 6 / 6 / 6 |
| `exact_fasta_92` | `cds_only` | `b6_evidence` | 60.69 (53.8/69.6) | 2.81 (2.4/3.4) | — (0.0/0.0) | — (0.0/0.0) | — (0.0/0.0) | — (0.0/0.0) | 0 / 0 / 0 |
| `exact_fasta_92` | `cds_only` | **`b6_evidence_v2s`** | **61.73** (54.6/71.0) | 41.52 (35.2/50.6) | 43.85 (37.2/53.4) | 13.35 (10.2/19.3) | 8.81 (7.3/11.1) | 10.97 (9.6/12.8) | 11 / 11 / 11 |
| `exact_fasta_92` | `cds_only` | `helixer` | 53.53 (39.3/83.9) | **46.42** (34.8/69.7) | **48.69** (37.5/69.4) | **30.81** (20.4/62.9) | **22.26** (14.7/45.8) | **27.16** (19.3/45.8) | **22 / 22 / 22** |
| **`exact_fasta_92`** | `full_gff3` | `b6_denovo` | 55.36 (48.1/65.2) | 0.86 (0.7/1.1) | — (0.0/0.0) | — (0.0/0.0) | — (0.0/0.0) | — (0.0/0.0) | 0 / 0 / 0 |
| `exact_fasta_92` | `full_gff3` | `b6_denovo_v2s` | 55.74 (48.3/65.9) | 23.77 (20.0/29.3) | 30.12 (25.3/37.2) | 7.21 (5.1/12.3) | 5.44 (4.3/7.4) | 7.34 (6.4/8.6) | 7 / 7 / 7 |
| `exact_fasta_92` | `full_gff3` | `b6_evidence` | 59.22 (50.9/70.8) | 0.86 (0.7/1.1) | — (0.0/0.0) | — (0.0/0.0) | — (0.0/0.0) | — (0.0/0.0) | 0 / 0 / 0 |
| `exact_fasta_92` | `full_gff3` | **`b6_evidence_v2s`** | **59.64** (51.2/71.4) | 30.29 (25.4/37.5) | 39.96 (33.1/50.4) | 11.23 (8.1/18.3) | 8.43 (6.8/11.1) | 11.23 (10.0/12.8) | 11 / 11 / 11 |
| `exact_fasta_92` | `full_gff3` | `helixer` | 47.12 (33.7/78.3) | **35.22** (25.9/55.0) | **45.31** (34.1/67.5) | **21.88** (14.0/50.0) | **18.06** (11.7/39.6) | **24.08** (17.3/39.6) | **19 / 19 / 19** |

(`b6_denovo_dedup_v2s` and `b6_evidence_dedup_v2s` are byte-equivalent in `gffcompare` metrics to `b6_denovo_v2s` and `b6_evidence_v2s` across all 4 cohort×mode cells.)

---

## 7. 2,000× Paired Locus Bootstrap 95% CIs (`seed = 20261201`)

### 7.1 Arm Bootstrap Means & 95% Percentile CIs (`all_180` & `exact_fasta_92`)

| Cohort | Arm | `cds_bp_f1` | `boundary_f1` | `interval_f1` | `cds_tx_exact_f1` | `intron_chain_exact_f1` |
|---|---|---:|---:|---:|---:|---:|
| **`all_180`** | `b6_denovo` | 0.6082 [0.5467, 0.6655] | 0.0231 [0.0162, 0.0300] | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] |
| `all_180` | `b6_denovo_v2s` | 0.6202 [0.5575, 0.6781] | 0.4206 [0.3521, 0.4857] | 0.3137 [0.2553, 0.3708] | 0.1131 [0.0703, 0.1602] | 0.1022 [0.0570, 0.1513] |
| `all_180` | `b6_evidence` | 0.6457 [0.5811, 0.7007] | 0.0266 [0.0189, 0.0350] | 0.0023 [0.0000, 0.0058] | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] |
| `all_180` | `b6_evidence_v2s` | **0.6574 [0.5917, 0.7138]** | 0.4741 [0.3954, 0.5487] | 0.3793 [0.3076, 0.4506] | 0.1569 [0.1070, 0.2121] | 0.1592 [0.1033, 0.2208] |
| `all_180` | `helixer` | 0.5271 [0.4435, 0.6084] | **0.4912 [0.3857, 0.5886]** | **0.4694 [0.3657, 0.5659]** | **0.3174 [0.2563, 0.3792]** | **0.3257 [0.2566, 0.3950]** |
| **`exact_fasta_92`** | `b6_denovo` | 0.5533 [0.4666, 0.6384] | 0.0215 [0.0122, 0.0309] | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] |
| `exact_fasta_92` | `b6_denovo_v2s` | 0.5632 [0.4747, 0.6498] | 0.3620 [0.2539, 0.4610] | 0.2685 [0.1777, 0.3621] | 0.0883 [0.0388, 0.1411] | 0.0757 [0.0244, 0.1353] |
| `exact_fasta_92` | `b6_evidence` | 0.6051 [0.5177, 0.6869] | 0.0255 [0.0135, 0.0378] | 0.0026 [0.0000, 0.0085] | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] |
| `exact_fasta_92` | `b6_evidence_v2s` | **0.6151 [0.5263, 0.6976]** | 0.4565 [0.3371, 0.5624] | 0.3781 [0.2633, 0.4871] | 0.1386 [0.0748, 0.2126] | 0.1370 [0.0588, 0.2223] |
| `exact_fasta_92` | `helixer` | 0.5320 [0.4173, 0.6377] | **0.4871 [0.3516, 0.6151]** | **0.4570 [0.3291, 0.5786]** | **0.3159 [0.2308, 0.4062]** | **0.3058 [0.2074, 0.4095]** |

### 7.2 Paired Contrasts (`mean [95% CI]`; bold = CI excludes `0`)

| Cohort | Contrast | `cds_bp_f1` | `boundary_f1` | `interval_f1` | `cds_tx_exact_f1` | `intron_chain_exact_f1` |
|---|---|---:|---:|---:|---:|---:|
| **`all_180`** (`N=180`) | `b6_evidence_v2s - b6_denovo_v2s` | **+0.0372 [+0.0073, +0.0697]** | **+0.0535 [+0.0065, +0.1097]** | **+0.0657 [+0.0174, +0.1234]** | **+0.0438 [+0.0152, +0.0760]** | **+0.0570 [+0.0140, +0.1003]** |
| `all_180` | `b6_evidence - b6_denovo` | **+0.0375 [+0.0079, +0.0692]** | +0.0035 [-0.0025, +0.0098] | +0.0023 [+0.0000, +0.0058] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| `all_180` | `b6_evidence_v2s - helixer` | **+0.1303 [+0.0474, +0.2162]** | -0.0171 [-0.0932, +0.0575] | **-0.0901 [-0.1683, -0.0129]** | **-0.1605 [-0.2278, -0.0950]** | **-0.1666 [-0.2381, -0.0995]** |
| `all_180` | `b6_denovo_v2s - helixer` | **+0.0931 [+0.0028, +0.1807]** | -0.0706 [-0.1632, +0.0246] | **-0.1558 [-0.2456, -0.0669]** | **-0.2043 [-0.2733, -0.1373]** | **-0.2235 [-0.3033, -0.1476]** |
| `all_180` | `b6_evidence_v2s - b6_evidence` | **+0.0117 [+0.0094, +0.0142]** | **+0.4475 [+0.3731, +0.5170]** | **+0.3771 [+0.3066, +0.4477]** | **+0.1569 [+0.1070, +0.2121]** | **+0.1592 [+0.1033, +0.2208]** |
| `all_180` | `b6_denovo_v2s - b6_denovo` | **+0.0119 [+0.0097, +0.0145]** | **+0.3975 [+0.3339, +0.4574]** | **+0.3137 [+0.2553, +0.3708]** | **+0.1131 [+0.0703, +0.1602]** | **+0.1022 [+0.0570, +0.1513]** |
| **`exact_fasta_92`** (`N=92`) | `b6_evidence_v2s - b6_denovo_v2s` | +0.0519 [-0.0003, +0.1064] | **+0.0945 [+0.0117, +0.2001]** | **+0.1096 [+0.0231, +0.2117]** | **+0.0503 [+0.0146, +0.0940]** | +0.0613 [-0.0007, +0.1278] |
| `exact_fasta_92` | `b6_evidence - b6_denovo` | **+0.0518 [+0.0008, +0.1058]** | +0.0040 [-0.0040, +0.0119] | +0.0026 [+0.0000, +0.0085] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| `exact_fasta_92` | `b6_evidence_v2s - helixer` | +0.0831 [-0.0240, +0.1942] | -0.0306 [-0.1185, +0.0611] | -0.0788 [-0.1679, +0.0094] | **-0.1773 [-0.2653, -0.0900]** | **-0.1688 [-0.2669, -0.0667]** |
| `exact_fasta_92` | `b6_denovo_v2s - helixer` | +0.0312 [-0.0783, +0.1448] | -0.1251 [-0.2686, +0.0100] | **-0.1884 [-0.3181, -0.0621]** | **-0.2275 [-0.3151, -0.1410]** | **-0.2301 [-0.3420, -0.1222]** |
| `exact_fasta_92` | `b6_evidence_v2s - b6_evidence` | **+0.0100 [+0.0067, +0.0133]** | **+0.4311 [+0.3190, +0.5313]** | **+0.3755 [+0.2602, +0.4836]** | **+0.1386 [+0.0748, +0.2126]** | **+0.1370 [+0.0588, +0.2223]** |
| `exact_fasta_92` | `b6_denovo_v2s - b6_denovo` | **+0.0100 [+0.0063, +0.0143]** | **+0.3405 [+0.2371, +0.4383]** | **+0.2685 [+0.1777, +0.3621]** | **+0.0883 [+0.0388, +0.1411]** | **+0.0757 [+0.0244, +0.1353]** |

<details>
<summary>Bootstrap paired contrasts by evidence stratum (`with_chains` N=29, `tracks_only` N=62, `no_evidence` N=89)</summary>

| Stratum | Contrast | `cds_bp_f1` | `boundary_f1` | `interval_f1` | `cds_tx_exact_f1` | `intron_chain_exact_f1` |
|---|---|---:|---:|---:|---:|---:|
| **`with_chains`** (`N=29`) | `b6_evidence_v2s - b6_denovo_v2s` | +0.0444 [-0.0528, +0.1265] | +0.1506 [-0.0215, +0.3258] | **+0.1983 [+0.0417, +0.3667]** | **+0.1550 [+0.0476, +0.2769]** | **+0.1822 [+0.0229, +0.3529]** |
| `with_chains` (`N=29`) | `b6_evidence_v2s - helixer` | **+0.2415 [+0.0639, +0.4398]** | +0.0133 [-0.1270, +0.1682] | -0.0310 [-0.1669, +0.1060] | **-0.1875 [-0.3231, -0.0631]** | **-0.1429 [-0.2696, -0.0254]** |
| **`tracks_only`** (`N=62`) | `b6_evidence_v2s - b6_denovo_v2s` | **+0.0874 [+0.0138, +0.1733]** | +0.0556 [-0.0051, +0.1418] | +0.0606 [-0.0138, +0.1520] | +0.0588 [-0.0059, +0.1314] | +0.0656 [-0.0242, +0.1606] |
| `tracks_only` (`N=62`) | `b6_evidence_v2s - helixer` | +0.0407 [-0.0891, +0.1801] | -0.0565 [-0.1718, +0.0681] | -0.1163 [-0.2589, +0.0289] | **-0.1323 [-0.2380, -0.0258]** | -0.1211 [-0.2504, +0.0019] |
| **`no_evidence`** (`N=89`) | `b6_evidence_v2s - b6_denovo_v2s` | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| `no_evidence` (`N=89`) | `b6_evidence_v2s - helixer` | **+0.1395 [+0.0075, +0.2754]** | -0.0007 [-0.1193, +0.1241] | -0.0970 [-0.2167, +0.0277] | **-0.1662 [-0.2730, -0.0673]** | **-0.2056 [-0.3073, -0.1053]** |

</details>

---

## 8. Per-Species Breakdown (`all_180` & `exact_fasta_92`)

### 8.1 `all_180` (`N = 180` across 9 Species)

| Species (`n`) | Arm | CDS bp P / R / F1 | Boundary F1 | Interval F1 | `cds_tx_exact` F1 (`tp/pred/ref`) | `intron_chain_exact` F1 (`tp/pred/ref`) |
|---|---|---:|---:|---:|---:|---:|
| **`Athaliana`** (`7`) | `b6_denovo_v2s` | 0.0425 / 0.0720 / 0.0534 | — | — | 0.0000 (0/10/9) | 0.0000 (0/2/5) |
| `Athaliana` (`7`) | `b6_evidence_v2s` | 0.0426 / 0.0720 / 0.0535 | — | — | 0.0000 (0/10/9) | 0.0000 (0/2/5) |
| `Athaliana` (`7`) | `helixer` | **0.6366 / 0.5728 / 0.6030** | **0.2286** | **0.1714** | **0.2353** (2/8/9) | 0.0000 (0/6/5) |
| **`Bdistachyon`** (`20`) | `b6_denovo_v2s` | 0.9011 / 0.4076 / 0.5613 | 0.3758 | 0.3019 | 0.2667 (6/15/30) | 0.2286 (4/11/24) |
| `Bdistachyon` (`20`) | `b6_evidence_v2s` | **0.9526 / 0.5399 / 0.6892** | **0.5176** | **0.4419** | 0.2979 (7/17/30) | 0.3333 (6/12/24) |
| `Bdistachyon` (`20`) | `helixer` | 0.7912 / 0.4263 / 0.5541 | 0.4520 | 0.4358 | **0.4348** (10/16/30) | **0.4324** (8/13/24) |
| **`Gmax`** (`31`) | `b6_denovo_v2s` | 0.7456 / 0.5948 / 0.6617 | 0.4831 | 0.3642 | 0.0811 (3/25/49) | 0.1333 (4/18/42) |
| `Gmax` (`31`) | `b6_evidence_v2s` | 0.7435 / **0.6357** / 0.6854 | 0.5059 | 0.4158 | 0.1600 (6/26/49) | 0.2222 (7/21/42) |
| `Gmax` (`31`) | `helixer` | **0.9057** / 0.5688 / **0.6988** | **0.5845** | **0.5655** | **0.4179** (14/18/49) | **0.4138** (12/16/42) |
| **`Osativa`** (`20`) | `b6_denovo_v2s` | 0.4898 / **0.4004 / 0.4406** | 0.2606 | 0.1806 | 0.0000 (0/19/30) | 0.0000 (0/12/23) |
| `Osativa` (`20`) | `b6_evidence_v2s` | **0.5055** / 0.3854 / 0.4374 | **0.2941** | **0.2194** | 0.0385 (1/22/30) | 0.0000 (0/11/23) |
| `Osativa` (`20`) | `helixer` | 0.4837 / 0.0832 / 0.1419 | 0.1600 | 0.1579 | **0.1176** (2/4/30) | **0.1481** (2/4/23) |
| **`Ppatens`** (`20`) | `b6_denovo_v2s` | 0.7453 / 0.6719 / 0.7067 | 0.4933 | 0.3316 | 0.1071 (3/24/32) | 0.0571 (1/15/20) |
| `Ppatens` (`20`) | `b6_evidence_v2s` | 0.7694 / **0.6770 / 0.7203** | **0.5040** | 0.3523 | 0.1071 (3/24/32) | 0.0588 (1/14/20) |
| `Ppatens` (`20`) | `helixer` | **0.9400** / 0.4075 / 0.5685 | 0.3704 | **0.3571** | **0.2564** (5/7/32) | **0.3077** (4/6/20) |
| **`Ptrichocarpa`** (`20`) | `b6_denovo_v2s` | 0.7470 / 0.7730 / 0.7597 | 0.5805 | 0.4955 | 0.0833 (2/22/26) | 0.1053 (2/17/21) |
| `Ptrichocarpa` (`20`) | `b6_evidence_v2s` | **0.8040 / 0.7778 / 0.7907** | **0.5923** | **0.5158** | 0.1277 (3/21/26) | 0.1579 (3/17/21) |
| `Ptrichocarpa` (`20`) | `helixer` | 0.6581 / 0.3295 / 0.4391 | 0.5131 | 0.5104 | **0.2927** (6/15/26) | **0.3333** (6/15/21) |
| **`Sbicolor`** (`20`) | `b6_denovo_v2s` | 0.9154 / 0.7099 / 0.7997 | 0.5982 | 0.4184 | 0.1176 (3/16/35) | 0.1026 (2/11/28) |
| `Sbicolor` (`20`) | `b6_evidence_v2s` | 0.9476 / **0.7200 / 0.8183** | 0.6339 | 0.4803 | 0.1538 (4/17/35) | 0.1026 (2/11/28) |
| `Sbicolor` (`20`) | `helixer` | **0.9955** / 0.5109 / 0.6753 | **0.7845** | **0.7481** | **0.3830** (9/12/35) | **0.3889** (7/8/28) |
| **`Sitalica`** (`20`) | `b6_denovo_v2s` | 0.6367 / **0.5614** / 0.5967 | 0.1970 | 0.1463 | 0.1667 (4/21/27) | 0.1111 (2/14/22) |
| `Sitalica` (`20`) | `b6_evidence_v2s` | 0.8046 / 0.5591 / **0.6597** | 0.2074 | 0.1474 | 0.2174 (5/19/27) | 0.1714 (3/13/22) |
| `Sitalica` (`20`) | `helixer` | **0.8100** / 0.2961 / 0.4337 | **0.3467** | **0.3175** | **0.2927** (6/14/27) | **0.2667** (4/8/22) |
| **`Vvinifera`** (`22`) | `b6_denovo_v2s` | 0.5576 / **0.5346** / 0.5459 | 0.2914 | 0.2049 | 0.1455 (4/21/34) | 0.0645 (1/10/21) |
| `Vvinifera` (`22`) | `b6_evidence_v2s` | 0.6824 / 0.5076 / **0.5822** | **0.4767** | 0.4078 | 0.2182 (6/21/34) | 0.1935 (3/10/21) |
| `Vvinifera` (`22`) | `helixer` | **0.7119** / 0.3628 / 0.4807 | 0.4562 | **0.4188** | **0.2692** (7/18/34) | **0.2941** (5/13/21) |

*(Note: `Athaliana` has only `n = 7` Gate 4+ survivors—mostly short/masked fragments—and `0` `with_chains`, where B6 predicts off-target CDS `0.0426 / 0.0720`.)*

### 8.2 `exact_fasta_92` (`N = 92` across 9 Species)

<details>
<summary>Per-species metrics on exact_fasta_92 (unmasked FASTA-exact subset, N = 92)</summary>

| Species (`n`) | Arm | CDS bp P / R / F1 | Boundary F1 | Interval F1 | `cds_tx_exact` F1 (`tp/pred/ref`) | `intron_chain_exact` F1 (`tp/pred/ref`) |
|---|---|---:|---:|---:|---:|---:|
| `Athaliana` (`1`) | `b6_denovo_v2s` / `b6_evidence_v2s` | — / 0.0000 / — | — | — | 0.0000 (0/0/1) | 0.0000 (0/0/1) |
| `Athaliana` (`1`) | `helixer` | 0.0000 / 0.0000 / — | — | — | 0.0000 (0/1/1) | 0.0000 (0/1/1) |
| `Bdistachyon` (`3`) | `b6_denovo_v2s` | 0.8501 / 0.1986 / 0.3219 | 0.0833 | — | 0.0000 (0/2/4) | 0.0000 (0/2/2) |
| `Bdistachyon` (`3`) | `b6_evidence_v2s` | 0.9374 / **0.4850 / 0.6393** | 0.0769 | — | 0.0000 (0/3/4) | 0.0000 (0/2/2) |
| `Bdistachyon` (`3`) | `helixer` | **1.0000** / 0.4641 / 0.6340 | **0.4000** | **0.4000** | **0.6667** (2/2/4) | 0.0000 (0/0/2) |
| `Gmax` (`19`) | `b6_denovo_v2s` | 0.8156 / 0.5512 / 0.6578 | 0.4379 | 0.3484 | 0.0952 (2/15/27) | 0.1290 (2/9/22) |
| `Gmax` (`19`) | `b6_evidence_v2s` | 0.7809 / **0.6253 / 0.6945** | **0.5290** | 0.4586 | 0.2326 (5/16/27) | 0.2941 (5/12/22) |
| `Gmax` (`19`) | `helixer` | **0.8663** / 0.5501 / 0.6729 | 0.5170 | **0.5101** | **0.4324** (8/10/27) | **0.4516** (7/9/22) |
| `Osativa` (`11`) | `b6_denovo_v2s` | 0.2035 / **0.1662 / 0.1830** | 0.1304 | 0.1159 | 0.0000 (0/10/15) | 0.0000 (0/4/12) |
| `Osativa` (`11`) | `b6_evidence_v2s` | 0.1989 / **0.1662** / 0.1811 | 0.1143 | 0.0857 | 0.0000 (0/13/15) | 0.0000 (0/4/12) |
| `Osativa` (`11`) | `helixer` | **0.3452** / 0.0857 / 0.1373 | **0.1429** | **0.1429** | **0.1176** (1/2/15) | **0.1429** (1/2/12) |
| `Ppatens` (`13`) | `b6_denovo_v2s` | 0.7775 / 0.5970 / **0.6754** | 0.4715 | 0.2969 | 0.1053 (2/15/23) | 0.0000 (0/9/14) |
| `Ppatens` (`13`) | `b6_evidence_v2s` | 0.7618 / **0.6052** / 0.6745 | **0.4800** | **0.3231** | 0.1026 (2/16/23) | 0.0000 (0/9/14) |
| `Ppatens` (`13`) | `helixer` | **1.0000** / 0.2367 / 0.3828 | 0.1750 | 0.1667 | **0.2308** (3/3/23) | **0.2500** (2/2/14) |
| `Ptrichocarpa` (`8`) | `b6_denovo_v2s` | 0.7513 / **0.6206 / 0.6797** | 0.5793 | 0.5205 | 0.0000 (0/7/11) | 0.0000 (0/4/8) |
| `Ptrichocarpa` (`8`) | `b6_evidence_v2s` | 0.7513 / **0.6206 / 0.6797** | 0.5793 | 0.5205 | 0.0000 (0/7/11) | 0.0000 (0/4/8) |
| `Ptrichocarpa` (`8`) | `helixer` | **0.8054** / 0.3946 / 0.5296 | **0.7299** | **0.7246** | **0.4000** (3/4/11) | **0.5000** (3/4/8) |
| `Sbicolor` (`11`) | `b6_denovo_v2s` | 0.9328 / 0.6497 / 0.7659 | 0.5047 | 0.3243 | 0.1935 (3/8/23) | 0.1739 (2/4/19) |
| `Sbicolor` (`11`) | `b6_evidence_v2s` | 0.9673 / **0.7137 / 0.8214** | 0.6577 | 0.5391 | 0.1875 (3/9/23) | 0.0833 (1/5/19) |
| `Sbicolor` (`11`) | `helixer` | **0.9902** / 0.4549 / 0.6235 | **0.7019** | **0.6296** | **0.3333** (5/7/23) | **0.1818** (2/3/19) |
| `Sitalica` (`12`) | `b6_denovo_v2s` | 0.5279 / **0.5861** / 0.5554 | 0.1658 | 0.1443 | 0.1481 (2/12/15) | 0.0909 (1/9/13) |
| `Sitalica` (`12`) | `b6_evidence_v2s` | 0.7755 / 0.5815 / **0.6647** | 0.1840 | 0.1463 | 0.2400 (3/10/15) | 0.1905 (2/8/13) |
| `Sitalica` (`12`) | `helixer` | **0.9792** / 0.3411 / 0.5060 | **0.4082** | **0.3514** | **0.3000** (3/5/15) | **0.2500** (2/3/13) |
| `Vvinifera` (`14`) | `b6_denovo_v2s` | 0.4431 / 0.4869 / 0.4640 | 0.2690 | 0.1905 | 0.0556 (1/14/22) | 0.0833 (1/7/17) |
| `Vvinifera` (`14`) | `b6_evidence_v2s` | 0.5841 / 0.4445 / 0.5048 | 0.5274 | 0.4730 | 0.1667 (3/14/22) | 0.2500 (3/7/17) |
| `Vvinifera` (`14`) | `helixer` | **0.7434 / 0.5174 / 0.6102** | **0.5816** | **0.5315** | **0.2778** (5/14/22) | **0.3571** (5/11/17) |

</details>

---

## 9. Implications for Step 2 & Nature Biotechnology Positioning

1. **What Step 1 proves today (before any Step 2 retraining):**
   - On an independent `T1`-clean 9-species holdout (`0/60` overlap with `COHORT_E12`), B6 `epoch_22 + P + v2s + phase_fix` **already surpasses Helixer on base-level CDS F1** (`0.6570` vs `0.5284`, `Δ = +0.1303` CI `[+0.0474, +0.2162]`; `exact_fasta_92`: `0.6173` vs `0.5351`), driven by substantially stronger CDS recall (`0.5897` vs `0.3904`).
   - **Evidence integration works causally and monotonically:** On `all_180`, Evidence-ON beats De Novo across all 5 metrics (`+0.0372` CDS bp F1, `+0.0535` boundary F1, `+0.0657` interval F1, `+0.0438` exact CDS transcript F1, `+0.0570` exact intron-chain F1, all 95% CIs `> 0`), with `0.0000` shift in `no_evidence` (`N = 89`) and the largest structural lift in `with_chains` (`intron_chain_exact` `0.0909 → 0.2687`, `boundary_f1` `0.4526 → 0.6091`).

2. **Why Step 2 must target the decoder 1-bp coordinate bottleneck (not raw loss-weighting or evidence plumbing):**
   - Helixer still doubles B6 on exact CDS transcripts (`0.3177` vs `0.1559`, `Δ = -0.1605`) and exact intron chains (`0.3254` vs `0.1577`, `Δ = -0.1666`), and leads on exact exon intervals (`0.4711` vs `0.3792`, `Δ = -0.0901`).
   - Teacher-forced diagnostics (`tf_digits_180_summary.json`) show why: even with full chain evidence (`with_chains`), `novel_fe1` stays at `0.1248` (`mean_nll = 2.2441`), forcing the pipeline to rely entirely on `v2s` post-hoc motif DP—which falls back to `v1_fallback` for `96/170` (`56.5%`) of predicted genes in `b6_evidence_v2s` (`104/168 = 61.9%` in `b6_denovo_v2s`).
   - Combining `D1 + D2` (encoder `downsample_states` preserves base identity and within-phase boundary offsets; decoder fails to read them) with Step 1 (evidence works at 10–100 bp resolution, fails at 1-bp resolution), **Step 2 should prioritize decoder/coordinate representation redesign** (e.g., `6-bp bin + in-bin offset (0..5)` representation or fine-grained cross-attention/skip conditioning) gated first on a **0 DeltaAI GPU-h `pgl-gpu` small-scale overfit test** before spending any of the remaining `530` DeltaAI GPU-h.

3. **Secondary observations for Step 2 / Step 3:**
   - **Empty / recall trade-off:** `b6_evidence` still emits `40/180` (`22.2%`) empty windows and `5/180` invalid windows (missed exons `447/1038 = 43.1%` in `gffcompare`), while `no_evidence` vs `with_chains` vs `tracks_only` shows high sensitivity to evidence availability and species (`Osativa` and `Athaliana` Gate 4+ survivors had low scores in both B6 and Helixer).
   - **Whole-genome / unseen-species readiness (Step 3):** Deterministic `phase_fix` (`90 → 0` mismatched genes) and `txnum-v1` + `v2s` already produce valid GFF3s compatible with `gffcompare v0.12.6`, ready to integrate into chromosome-scale tiling once Step 2 closes the 1-bp exact exon/intron-chain gap.
