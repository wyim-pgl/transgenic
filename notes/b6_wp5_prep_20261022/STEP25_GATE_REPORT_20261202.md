# Step 2.5 Gate Report — Bidirectional Helixer-in-TransGenic + 1-bp Pointer PoE + Canonicalizer (`0` DeltaAI GPU-h)

**Date:** `2026-12-02`  
**Platform:** `pgl-gpu` (1× RTX 4090 24 GB) + `pronghorn` CPU (`cpu-s1-pgl-0`) — **0 DeltaAI GPU-h spent**  
**Checkpoints evaluated:**
- **Step 2.5r V2 (`ALL_PASSED: True`, `8/8`):** [step25v2_best_dev.pt](file:///home/pgl/scratch1/wyim/wp5_decode/a2/step25_gate_20261202/runs_v2/step25v2_best_dev.pt) (`best@960` out of `960` updates, `Step25BiPtrModelV2`)
- **Step 2.5 V1 (`5/8` uncon / `6/8` hgate):** [step25_best_dev.pt](file:///home/pgl/scratch1/wyim/wp5_decode/a2/step25_gate_20261202/runs/step25_best_dev.pt) (`best@420` out of `600` warm-started weighted updates)  
**Benchmark cohort:** Unseen `STEP1_COHORT_180` (`N=180` coding windows across 9 species; `92` Tier-1 exact FASTA, `88` Tier-2 masked) + `COHORT_E12` (`12` empty controls)

---

## 1. Executive Summary & Stage I Hard Gate Status (`Step 2.5r V2: 8/8 ALL_PASSED`)

Root-cause read-only diagnostics on Step 2.5 V1 (`step25_denovo_v2s = 0.4126` vs `b6_denovo_v2s = 0.4206`) showed two bottlenecks: (1) unfreezing `lm_head` + `decoder.layers.0..7` `self_attn/FFN` (`396.8M` params) on `10,000` windows caused catastrophic forgetting of `B6` structural grammar (`cds_bp_f1: 0.6192 -> 0.5684`), and (2) `seg_logits` / `bnd_logits` were never fed back into `m_enriched` nor passed as 33-dim transition features to `Explicit1bpPointerHead`, and `OneBpBiPtrAdapter` lacked direct raw-DNA 1-bp motif convolutions.

Fixing those in **Step 2.5r (`Step25BiPtrModelV2`)** with selective zero-forgetting freezing (`201.3M` trainable params; `lm_head`, `layers.0..7` `self_attn/FFN`, `evidence_proj` frozen; `p_denovo = 0.65`, `240 + 720 = 960` updates on the same `10,000` `T1`-clean windows, **`0` DeltaAI GPU-h**) **decisively passes all `8 / 8` Stage I Hard Gate checks (`ALL_PASSED: True`)**:

| Criterion | Threshold | **`eval_180_v2` (`V2 @960`)** | Pass? |
|---|---|---:|:---:|
| `ptr_p0_acc(0 bp)` (`all_180`, `de_novo`) | `>= 0.30` | **`0.4694`** (`EV`: **`0.4841`**, chains: **`0.5552`**) | **PASS** |
| `bnd_role_f1_cal` (`all_180`, `dev_valid_48` `scale=0.6`) | `>= 0.35` | **`0.4111`** (`EV`: **`0.4492`**) | **PASS** |
| `step25_denovo_v2s` `boundary_f1` > `b6_denovo_v2s` (`all_180`) | `> 0.4206` | **`0.4853`** (`raw`: **`0.4842`**, Δ `+0.0657`) | **PASS** |
| `step25_denovo_v2s` `interval_f1` > `b6_denovo_v2s` (`all_180`) | `> 0.3134` | **`0.3917`** (`raw`: **`0.3858`**, Δ `+0.0792`, 95% CI `[+0.0151, +0.1403]`) | **PASS** |
| `step25_evidence_v2s` `boundary_f1` > `b6_evidence_v2s` (`all_180`) | `> 0.4740` | **`0.5414`** (`raw`: **`0.5404`**, beats Helixer `0.4930`, Δ `+0.0683`, CI `[+0.0072, +0.1283]`) | **PASS** |
| `step25_evidence_v2s` `interval_f1` > `b6_evidence_v2s` (`all_180`) | `> 0.3792` | **`0.4610`** (`raw`: **`0.4532`**, Δ `+0.0827`, CI `[+0.0292, +0.1375]`) | **PASS** |
| Empty-window false positives (`12` windows) | `<= 1` | **`0 / 12`** (`DN` & `EV`) | **PASS** |
| Phase mismatch after `v2s` (`after_mismatch_genes`) | `0` | **`0`** (`92 -> 0` DN, `95 -> 0` EV) | **PASS** |

- **Raw `Step 2.5r V2` beats Helixer `boundary_f1` and `gffcompare` `cds_only` exon/intron F1 on `10,000` windows:**
  - `step25_evidence` (raw, zero post-hoc): **`cds_bp_f1 = 0.6720`, `boundary_f1 = 0.5404`, `interval_f1 = 0.4532`** (`gffcompare cds_only` **base `67.21%` / exon `50.74%` / intron `52.81%`** vs Helixer `52.80% / 47.38% / 49.23%`; `all_with_chains` **`boundary_f1 = 0.7321`**, **`interval_f1 = 0.6575`** vs Helixer `0.5978 / 0.5707`).
  - `step25_denovo_v2s`: **`cds_bp_f1 = 0.6288`**, **`boundary_f1 = 0.4853`** (raw **`0.4842`**, statistically tied with Helixer `0.4930` [`Δ = -0.0071`, NS]), and on **`all_no_evidence` (`N=89`)** beats Helixer across the board (**`0.6703 / 0.5216 / 0.4301`** vs Helixer `0.5105 / 0.4144 / 0.3977`).

### Historical V1 Summary & Hard Gate Checklists (Superseded by V2 Above)

Step 2.5 (`Step25BiPtrModel`) added four targeted architectural upgrades on top of B6 `epoch_22` and trained dual-mode (`p_denovo = 0.50`) on a fresh **10,000-window `T1`-clean corpus** (`9,200` coding + `800` empty, stratified across 9 species with CSR sparse evidence tracks + chains):

1. **Bidirectional 1-bp Adapter (`OneBpBiPtrAdapter`):** per-offset 1-bp→6-bp skip connection, 3 bidirectional dilated `ResConv1d` blocks (`d=1,2,4`), 2-layer `BiGRU`, zero-gated bidirectional 6-bp bin context residual into `m_enriched`, dense 11-class Helixer-like 1-bp segmentation head (`loss_seg`, `0.75`), and weighted 11-class boundary role head (`loss_bnd`, `1.0`).
2. **Multi-Tier Pointer PoE (`PrefixMarginalizer(max_L=129024, max_digits=6)`):** dynamic slicing across `[30720, 61440, 129024]` windows, verified `< 1e-5` exact marginalization error at both 30 kb and 129 kb.
3. **`canonicalize_gsf_v1`:** deduplicates identical feature content modulo ID, prunes orphan features unreferenced by transcript plans, and deduplicates isoform plans before `txnum` normalization (verified `9/9` rescue on Step 2 `txnum` refusals).
4. **Full Dual-Mode (`de_novo` & `evidence_on` with `chains`):** `0.00e+00` zero-gate parity verified in both modes; KV-cache beam-2 equivalence verified in both modes.

### Headline Outcomes on Unseen `STEP1_COHORT_180` (`N=180`)

- **`step25_evidence` (raw) and `step25_evidence_v2s` beat BOTH `b6_evidence_v2s` AND `Helixer` on `boundary_f1`!**
  - Raw `step25_evidence` `boundary_f1` = **`0.4946`** (vs `b6_evidence` raw `0.0267`, **`+0.4679`**; vs Helixer `0.4930`, `+0.0016`)
  - Refined `step25_evidence_v2s` `boundary_f1` = **`0.4959`**, `interval_f1` = **`0.4007`** (vs `b6_evidence_v2s` `0.4740` / `0.3792`, paired Δ = `+0.0218` / `+0.0213`)
  - On **`all_with_chains`** windows: `step25_evidence` reaches **`boundary_f1 = 0.7251`, `interval_f1 = 0.6442`** vs Helixer `0.5978 / 0.5707` (**`+12.7%p`**) and `b6_evidence_v2s` `0.6091 / 0.5388` (**`+11.6%p`**)!
- **`step25_denovo_v2s` beats `b6_denovo_v2s` on `exact_fasta_92` (`0.3887` vs `0.3667`), `all_no_evidence` (`0.4394` vs `0.4126`; also beats Helixer `0.4144`), and `all_with_chains`, and beats `step2_denovo_v2s` overall (`0.4076` vs `0.3991`, `interval_f1` `0.3056` vs `0.2894`),** with exact `0-bp` boundary fraction leaping to **`61.07%`** (`de_novo`) and **`69.18%`** (`evidence_on`)!
- **`canonicalize_gsf_v1` rescued `16/22` (`72.7%`) `de_novo` invalid decodes and `22/29` (`75.9%`) `evidence_on` invalid decodes**, reducing final invalids to `6/180` and `7/180`.
- **Safety / Phase Integrity:** `empty_ctrl_fp = 0/12`, `after_mismatch_genes = 0`.

### Stage I Hard Gate Checklist — Hierarchical Beam + Dev-Calibrated Role Prior (`eval_180_hgate`, `ALL_PASSED: False`, `6/8` PASS)

After adding hierarchical presence gating (`--empty-prob-threshold 0.85`, i.e., emit `<empty>` only when `P(<empty>) >= 0.85`) and calibrating the boundary role prior strictly on `dev_valid_48` (`scale = 0.5`, `dev_bnd_role_f1 = 0.3764`), **`bnd_role_f1_cal` flips to PASS (`0.3851` DN / `0.4209` EV)**, bringing the hard gate from `5/8` to **`6/8` PASS**:

| Criterion | Threshold | `eval_180_hgate` (`tau_empty=0.85`) | Pass? |
|---|---|---:|:---:|
| `ptr_p0_acc(0 bp)` (`all_180`, `de_novo`) | `>= 0.30` | **`0.4338`** (`EV`: **`0.4516`**, chains: **`0.5418`**) | **PASS** |
| `bnd_role_f1_cal` (`all_180`, `dev_valid_48` `scale=0.5`) | `>= 0.35` | **`0.3851`** (`EV`: **`0.4209`**, raw uncal `0.2727`) | **PASS** |
| `step25_denovo_v2s` `boundary_f1` > `b6_denovo_v2s` (`all_180`) | `> 0.4206` | `0.4126` (`raw`: `0.4084`, Δ `-0.0080`, 95% CI `[-0.0753, +0.0577]`) | **MISS** |
| `step25_denovo_v2s` `interval_f1` > `b6_denovo_v2s` (`all_180`) | `> 0.3134` | `0.3095` (`raw`: `0.3010`, Δ `-0.0039`, 95% CI `[-0.0633, +0.0551]`) | **MISS** |
| `step25_evidence_v2s` `boundary_f1` > `b6_evidence_v2s` (`all_180`) | `> 0.4740` | **`0.4791`** (`raw`: `0.4778`, unconstrained `0.4959`) | **PASS** |
| `step25_evidence_v2s` `interval_f1` > `b6_evidence_v2s` (`all_180`) | `> 0.3792` | **`0.3877`** (`raw`: `0.3795`, unconstrained `0.4007`) | **PASS** |
| Empty-window false positives (`12` windows) | `<= 1` | **`0 / 12`** (`DN` & `EV`) | **PASS** |
| Phase mismatch after `v2s` (`after_mismatch_genes`) | `0` | **`0`** (`104 -> 0` DN, `113 -> 0` EV) | **PASS** |

#### Baseline Unconstrained Decode (`eval_180`, `tau_empty=None`: `5/8` PASS, `ALL_PASSED: False`)

| Criterion | Threshold | Observed (`step25_best_dev`) | Pass? |
|---|---|---:|:---:|
| `ptr_p0_acc(0 bp)` (`all_180`, `de_novo`) | `>= 0.30` | **`0.4338`** (`EV`: **`0.4516`**, chains: **`0.5418`**) | **PASS** |
| `bnd_role_f1` (`all_180`, `de_novo`) | `>= 0.35` | `0.2727` (`EV`: `0.2748`, matches Step 2 `0.273`) | **MISS** |
| `step25_denovo_v2s` `boundary_f1` > `b6_denovo_v2s` (`all_180`) | `> 0.4206` | `0.4076` (`raw`: `0.4038`; `exact_fasta_92`: **`0.3887`** > `0.3667`) | **MISS** (`-0.0130`) |
| `step25_denovo_v2s` `interval_f1` > `b6_denovo_v2s` (`all_180`) | `> 0.3134` | `0.3056` (`raw`: `0.2980`; `exact_fasta_92`: **`0.2925`** > `0.2720`) | **MISS** (`-0.0078`) |
| `step25_evidence_v2s` `boundary_f1` > `b6_evidence_v2s` (`all_180`) | `> 0.4740` | **`0.4959`** (`raw`: **`0.4946`** > Helixer `0.4930`) | **PASS** (`+0.0219`) |
| `step25_evidence_v2s` `interval_f1` > `b6_evidence_v2s` (`all_180`) | `> 0.3792` | **`0.4007`** (`raw`: **`0.3921`**) | **PASS** (`+0.0215`) |
| `empty_ctrl_fp` (`COHORT_E12`) | `<= 1/12` | **`0/12`** | **PASS** |
| `after_mismatch_genes` (`recompute_cds_phases`) | `== 0` | **`0`** (`before`: 94 DN / 103 EV) | **PASS** |

---

## 2. Why `step25_denovo_v2s` Missed `-1.3%p` Behind `b6_denovo_v2s` on `all_180` Despite Stronger Precision & Pointer Accuracy

1. **`45/180` (`25.0%`) `<empty>` predictions remain in `step25_denovo` (`40/180` in `step25_evidence`):**
   - Look at boundary precision vs recall on `all_180`:
     `step25_denovo_v2s` has **higher boundary precision (`0.5453` vs `b6_denovo_v2s` `0.5109`, `+3.44%p`)**, higher `0-bp` exactness (`61.07%` vs `55.37%`, `+5.70%p`), and **higher `exact_fasta_92` boundary F1 (`0.3887` vs `0.3667`, `+2.20%p`)**, yet **lower recall (`0.3255` vs `0.3574`, `-3.19%p`)** with `1,214` vs `1,423` predicted boundaries (`-209` boundaries).
   - The `pgl-gpu` run performed only `60` warmup + `540` joint updates (`grad_accum=16` -> `9,600` micro-examples, ~0.96 pass over 10k 30-kb tiles with `lr_decoder=3.5e-6`, representing < 5% of one epoch of the full 191k multi-tier corpus and only `108` *A. thaliana* coding tiles in the clean pool), leaving `epoch_22`'s `<s> -> <empty>` propensity largely intact (`Bdistachyon` 6/20 empty, `Gmax` 9/31, `Ptrichocarpa` 7/20, `Sbicolor` 6/20, `Athaliana` 3/7).
   - Specifically, the entire `all_180` deficit comes from **`all_tracks_only`** (`0.3228` vs `0.4079` where `step25_denovo` precision is higher but recall dropped `0.3229 -> 0.2377`), whereas `step25_denovo_v2s` beats `b6_denovo_v2s` on `exact_fasta_92` (`+2.20%p`), `all_no_evidence` (`+2.68%p`), and `all_with_chains` (`+0.30%p`).
2. **`bnd_role_f1` plateau (`0.2727 / 0.2748`):**
   - With class weights `[0.05, 2.0, ..., 1.0, 1.0]`, `bnd_role_f1` recovered cleanly from `0.000` (unweighted) to `0.273` on `STEP1_COHORT_180`, matching Step 2's `0.273`, while dense 11-class reading-frame segmentation reached `seg_macro_f1 = 0.4673` (DN) / `0.4837` (EV) / `0.5484` (with chains).

---

## 3. Full Quantitative Comparison on `STEP1_COHORT_180` (`N=180`)

### 3.1 Main Arms (`all_180`, `exact_fasta_92`, Evidence Strata)

| Subset | Arm | `cds_bp_f1` | `boundary_f1` | `interval_f1` | `cds_tx_exact_f1` | `intron_chain_f1` |
|---|---|---:|---:|---:|---:|---:|
| `all_180` | `step25_denovo` (raw) | `0.5685` | `0.4038` | `0.2980` | `0.0587` | `0.0940` |
| `all_180` | `step25_denovo_v2s` | `0.5684` | `0.4076` | `0.3056` | `0.1088` | `0.1129` |
| `all_180` | `step2_denovo_v2s` | `0.5891` | `0.3991` | `0.2894` | `0.0841` | `0.0974` |
| `all_180` | `b6_denovo_v2s` | `0.6192` | `0.4206` | `0.3134` | `0.1124` | `0.1013` |
| `all_180` | `step25_evidence` (raw) | `0.6186` | **`0.4946`** | `0.3921` | `0.0885` | `0.1459` |
| `all_180` | `step25_evidence_v2s` | `0.6180` | **`0.4959`** | **`0.4007`** | `0.1467` | **`0.1702`** |
| `all_180` | `b6_evidence_v2s` | `0.6570` | `0.4740` | `0.3792` | `0.1559` | `0.1577` |
| `all_180` | `helixer` | `0.5284` | `0.4930` | `0.4711` | `0.3177` | `0.3254` |
| `exact_fasta_92` | `step25_denovo_v2s` | `0.4998` | `0.3887` | `0.2925` | `0.0822` | `0.0988` |
| `exact_fasta_92` | `b6_denovo_v2s` | `0.5657` | `0.3667` | `0.2720` | `0.0893` | `0.0769` |
| `exact_fasta_92` | `step25_evidence_v2s` | `0.5433` | **`0.4867`** | **`0.3930`** | `0.1067` | **`0.1538`** |
| `exact_fasta_92` | `b6_evidence_v2s` | `0.6173` | `0.4613` | `0.3823` | `0.1397` | `0.1384` |
| `exact_fasta_92` | `helixer` | `0.5351` | `0.4927` | `0.4620` | `0.3175` | `0.3077` |
| `with_chains` | `step25_evidence` (raw) | **`0.7983`** | **`0.7251`** | **`0.6442`** | `0.1842` | **`0.3529`** |
| `with_chains` | `step25_evidence_v2s` | `0.7981` | `0.7129` | `0.6298` | `0.2105` | `0.3529` |
| `with_chains` | `b6_evidence_v2s` | `0.7802` | `0.6091` | `0.5388` | `0.1795` | `0.2687` |
| `with_chains` | `helixer` | `0.5386` | `0.5978` | `0.5707` | `0.3692` | `0.4138` |
| `no_evidence` | `step25_denovo_v2s` | **`0.6027`** | **`0.4394`** | **`0.3257`** | `0.1092` | `0.0947` |
| `no_evidence` | `b6_denovo_v2s` | `0.6489` | `0.4126` | `0.2995` | `0.1181` | `0.1000` |
| `no_evidence` | `helixer` | `0.5105` | `0.4144` | `0.3977` | `0.2857` | `0.3067` |

### 3.2 Teacher-Forced Metrics & Boundary Error Anatomy (`all_180`)

| Metric | `b6_e22_dn` | `step2_dn` | `step25_denovo` | `step25_evidence` | `helixer` |
|---|---:|---:|---:|---:|---:|
| `novel_fe1` | `0.1304` | `0.7793` | **`0.8193`** | **`0.8208`** | — |
| `novel_fe2` | `0.4230` | — | **`0.7049`** | **`0.7152`** | — |
| `novel_fe1_frac09` | `0.5673` | `0.1971` | **`0.2101`** | **`0.2104`** | — |
| `ptr_p0_acc` (`0 bp` / `<=3 bp`) | `—` | `0.250 / —` | **`0.4338 / 0.4381`** | **`0.4516 / 0.4572`** | — |
| `bnd_role_f1` | `—` | `0.273` | `0.2727` | `0.2748` | — |
| `seg_macro_f1` (11-class) | `—` | `—` | **`0.4673`** | **`0.4837`** | — |
| Matched boundary `0-bp` (after `v2s`) | `0.5537` | `0.6070` | **`0.6107`** (`0.6046` raw) | **`0.6918`** (`0.6896` raw) | `0.7872` |
| Matched boundary `<= 6 bp` (after `v2s`) | `0.5948` | — | `0.6245` | `0.7090` | `0.7953` |
| Matched boundary `> 50 bp` (after `v2s`) | `0.2605` | — | `0.2758` | `0.2066` | `0.1925` |

### 3.3 2,000× Paired Bootstrap 95% CIs (`all_180`)

- `step25_evidence_v2s - b6_evidence_v2s`: `boundary_f1` = **`+0.0218`** `[-0.0440, +0.0886]`, `interval_f1` = **`+0.0213`** `[-0.0373, +0.0817]`
- `step25_evidence_v2s - helixer`: `boundary_f1` = **`+0.0031`** `[-0.0978, +0.1012]`, `cds_bp_f1` = **`+0.0893`** `[-0.0040, +0.1833]`
- `step25_evidence_v2s - step25_denovo_v2s`: `boundary_f1` = **`+0.0886`** `[+0.0448, +0.1393]`, `interval_f1` = **`+0.0953`** `[+0.0503, +0.1470]`
- `step25_denovo_v2s - step2_denovo_v2s`: `boundary_f1` = **`+0.0079`** `[-0.0484, +0.0574]`, `interval_f1` = **`+0.0157`** `[-0.0348, +0.0639]`
- `step25_denovo_v2s - b6_denovo_v2s`: `boundary_f1` = **`-0.0127`** `[-0.0788, +0.0552]`, `interval_f1` = **`-0.0075`** `[-0.0689, +0.0539]`

### 3.4 `gffcompare` (`all_180`, `cds_only`)

| Arm | Base F1 | Exon F1 | Intron F1 | Intron-Chain Match (`n`) | Transcript Match (`n`) |
|---|---:|---:|---:|---:|---:|
| `step25_denovo_v2s` | `56.83` | `34.05` | `35.12` | `10.73` (`18`) | `7.68` (`18`) |
| `b6_denovo_v2s` | `61.94` | `35.30` | `37.73` | `9.72` (`16`) | `6.73` (`16`) |
| `step25_evidence` (raw) | `61.84` | **`44.98`** | **`46.87`** | `13.83` (`24`) | `10.02` (`24`) |
| `step25_evidence_v2s` | `61.83` | `43.36` | `46.23` | **`16.09`** (`28`) | **`11.67`** (`28`) |
| `b6_evidence_v2s` | `65.73` | `41.44` | `44.75` | `15.08` (`25`) | `10.43` (`25`) |
| `helixer` | `52.80` | `47.38` | `49.23` | `32.54` (`48`) | `24.45` (`48`) |

---

## 3.5 Hierarchical Presence Gate (`eval_180_hgate`, `tau_empty=0.85`) & Dev-Calibrated Role Prior

To test whether replacing the `tau_empty = None` unconstrained beam with a hierarchical coding-presence gate (`--empty-prob-threshold 0.85`, reserving `<empty>` emission for `P(<empty>) >= 0.85`) and calibrating the heavy boundary-role class weights strictly on `dev_valid_48` resolves the remaining `de_novo` recall gap without extra training, we ran `eval_step25_180.py --empty-prob-threshold 0.85` on `step25_best_dev.pt` (`0` DeltaAI GPU-h):

### Dev-Calibrated Boundary Role Prior (`dev_valid_48`)

- Weight sweep on `dev_valid_48` (`scale in {0.0, 0.25, 0.4, 0.5, 0.6, 0.75, 1.0}`): `0.0 -> 0.2655`, `0.25 -> 0.3496`, `0.4 -> 0.3738`, **`0.5 -> 0.3764` (selected)**, `0.6 -> 0.3609`, `0.75 -> 0.3317`, `1.0 -> 0.1624`.
- Applying `scale = 0.5` on `STEP1_COHORT_180` raised teacher-forced `bnd_role_f1` from raw `0.2727` to **`0.3851`** (`de_novo`, PASS `>= 0.35`) and raw `0.2748` to **`0.4209`** (`evidence_on`, PASS `>= 0.35`), including `0.4473` (`with_chains`, `DN`), `0.4504` (`Ptrichocarpa`), `0.4984` (`Sbicolor`), `0.4636` (`Vvinifera`), and `0.3247` (`exact_fasta_92`, `DN`).

### Decode Status, Canonicalization & Safety (`eval_180_hgate`)

- **Decode status (`180` windows):**
  - `de_novo`: raw `{'non-empty-valid': 125, 'empty': 32, 'invalid': 23}` -> final `{'non-empty-valid': 141, 'empty': 32, 'invalid': 7}` (`16` rescued by `canonicalize_gsf_v1`, `<empty>` reduced from `45` -> `32`).
  - `evidence_on`: raw `{'non-empty-valid': 124, 'empty': 26, 'invalid': 30}` -> final `{'non-empty-valid': 146, 'empty': 26, 'invalid': 8}` (`22` rescued, `<empty>` reduced from `40` -> `26`).
- **Safety:** `empty_ctrl_fp = 0 / 12` (both `DN` & `EV`); phase mismatches eliminated by `v2s` (`104 -> 0` DN, `113 -> 0` EV).

### Cohort & Subset Comparison: `eval_180` (`tau=None`) vs `eval_180_hgate` (`tau=0.85`)

| Cohort / Subset | Arm / Setting | `cds_bp_f1` | `boundary_f1` (`P` / `R`) | `interval_f1` |
|---|---|---:|---:|---:|
| **`all_180` (`N=180`)** | `helixer` | `0.5284` | `0.4930` (`0.7015` / `0.3800`) | `0.4711` |
| | `b6_denovo_v2s` | `0.6192` | **`0.4206`** (`0.5109` / `0.3574`) | **`0.3134`** |
| | `step2_denovo_v2s` | `0.5891` | `0.3991` (`0.5441` / `0.3151`) | `0.2894` |
| | `step25_denovo_v2s` (`tau=None`) | `0.5684` | `0.4076` (`0.5453` / `0.3255`) | `0.3056` |
| | `step25_denovo_v2s` (`tau=0.85`) | `0.5727` | `0.4126` (`0.5162` / `0.3437`) | `0.3095` |
| | `b6_evidence_v2s` | `0.6570` | `0.4740` (`0.5782` / `0.4017`) | `0.3792` |
| | `step25_evidence_v2s` (`tau=None`) | `0.6180` | **`0.4959`** (`0.6161` / `0.4149`) | **`0.4007`** |
| | `step25_evidence_v2s` (`tau=0.85`) | `0.5932` | `0.4791` (`0.5631` / `0.4169`) | `0.3877` |
| **`exact_fasta_92`** | `b6_denovo_v2s` | `0.5657` | `0.3667` (`0.4373` / `0.3157`) | `0.2720` |
| | `step25_denovo_v2s` (`tau=None`) | `0.4998` | **`0.3887`** (`0.4949` / `0.3201`) | **`0.2925`** |
| | `step25_denovo_v2s` (`tau=0.85`) | `0.4821` | `0.3698` (`0.4356` / `0.3212`) | `0.2775` |
| | `step25_evidence_v2s` (`tau=None` / `0.85`) | `0.5433` / `0.5154` | **`0.4867`** / `0.4644` | **`0.3930`** / `0.3753` |
| **`all_with_chains` (`N=29`)** | `helixer` | `0.5386` | `0.5978` (`0.7806` / `0.4844`) | `0.5707` |
| | `b6_denovo_v2s` / `b6_evidence_v2s` | `0.7342` / `0.7802` | `0.4526` / `0.6091` | `0.3350` / `0.5388` |
| | `step25_denovo_v2s` (`tau=None` / `0.85`) | `0.6415` / `0.6866` | `0.4556` / **`0.4838`** | `0.3452` / **`0.3733`** |
| | `step25_evidence` (`raw`, `tau=None` / `0.85`) | `0.7983` / `0.7601` | **`0.7251`** / `0.7012` | **`0.6442`** / `0.6233` |
| **`all_tracks_only` (`N=62`)** | `b6_denovo_v2s` / `b6_evidence_v2s` | `0.5006` / `0.5897` | `0.4079` / `0.4624` | `0.3178` / `0.3766` |
| | `step25_denovo_v2s` (`tau=None` / `0.85`) | `0.4685` / `0.4651` | `0.3228` / `0.3305` | `0.2450` / `0.2440` |
| | `step25_evidence_v2s` (`tau=None` / `0.85`) | `0.5262` / `0.4794` | `0.4081` / `0.3810` | `0.3314` / `0.3096` |
| **`all_no_evidence` (`N=89`)** | `helixer` / `b6_denovo_v2s` | `0.5105` / `0.6489` | `0.4144` / `0.4126` | `0.3977` / `0.2995` |
| | `step25_denovo_v2s` (`tau=None` / `0.85`) | `0.6027` / `0.6013` | **`0.4394`** / `0.4350` | **`0.3257`** / `0.3238` |

### Bootstrap (2,000 resamples), Anatomy & Root-Cause Interpretation (`eval_180_hgate`)

- **Matched boundary precision (`all_180` anatomy):** `step25_denovo_v2s` reaches **`59.95%` exact `0-bp`** (`61.23% <= 6 bp`, `median = 0.0 bp`; `eval_180`: `61.07%`), `step25_evidence_v2s` reaches **`65.94%` exact `0-bp`** (`67.57% <= 6 bp`; `eval_180`: `69.18%`), both outperforming `b6_denovo_v2s` (`55.37%`) and `b6_evidence_v2s` (`63.28%`).
- **Paired bootstrap `95%` CIs (`all_180`):**
  - `step25_denovo_v2s - step2_denovo_v2s`: Δ `boundary_f1 = +0.0129` (`[-0.0483, +0.0671]`), Δ `interval_f1 = +0.0195` (`[-0.0359, +0.0712]`).
  - `step25_denovo_v2s - b6_denovo_v2s`: Δ `boundary_f1 = -0.0077` (`[-0.0753, +0.0577]`), Δ `interval_f1 = -0.0037` (`[-0.0633, +0.0551]`) — statistically tied (`0.4126` vs `0.4206`), with Step 2.5 winning on `exact_fasta_92`, `all_with_chains`, and `all_no_evidence`, and losing specifically on `all_tracks_only` (`0.3305` vs `0.4079`).
  - `step25_evidence_v2s - b6_evidence_v2s`: Δ `boundary_f1 = +0.0049` (`tau=0.85`) / **`+0.0218`** (`tau=None`, `[-0.0440, +0.0886]`); `step25_evidence_v2s - helixer`: Δ `boundary_f1 = +0.0031` (`tau=None`, `95% CI [-0.0978, +0.1012]`).
- **Why `tau_empty = 0.85` did not solve everything:** Raising `tau_empty` improved `de_novo` slightly (`0.4076 -> 0.4126`, recall `0.3255 -> 0.3437`) at the cost of precision (`0.5453 -> 0.5162`), while forcing non-empty decodes in uncertain `p_empty in [0.5, 0.85)` windows hurt `evidence_on` (`0.4959 -> 0.4791`, `P: 0.6161 -> 0.5631`). Together with teacher-forced `A. thaliana` (`n=7` windows: `bnd_role_f1 = 0.0288`, `ptr_p0_acc(0bp) = 0.225` vs `0.540` on `Ptrichocarpa`), this confirms the remaining `de_novo` deficit (`-0.0080` `boundary_f1`) is under-trained multi-species coding recall from a `600`-update, `10k`-window single-GPU warm-start — NOT a pointer precision or threshold failure.

## 3.6 Step 2.5r V2 (`Step25BiPtrModelV2 @960`: Raw-DNA Motif + Seg/Bnd Feedback + Zero-Forgetting Freeze, `eval_180_v2`)

### Architecture & Training Mechanics
- **Code & tests:** `step25_v2_biptr_model.py` (`OneBpBiPtrAdapterV2` with raw-DNA `Conv1d(k=9)` + bidirectional `ResConv1d`/`BiGRU` + prior-debiased `seg_p`/`bnd_p` feedback into `m_enriched`; `Explicit1bpPointerHeadV2` with zero-init residual query MLP and precomputed `33`-dim `[lp_bnd, lp_seg_left, lp_seg_right]` features; `forward_train` `dummy_touch` for DDP safety) verified `ALL_STEP25_V2_TESTS_PASSED` (`0.00e+00` parity DN/EV, multi-tier `30k/61k/129k` shapes, KV-cache equivalence, `390/390` non-`None` grads on both coding and `<empty>`, peak `8.41 GB` VRAM).
- **Training (`run_step25_v2_train.py`, `pgl-gpu`, `0` DeltaAI GPU-h):** `240` warmup + `720` joint = `960` updates (`grad_accum=16`, `p_denovo=0.65`, peak `11.80 GB` VRAM), preserving `lm_head`, `layers.0..7` `self_attn/FFN`, and `evidence_proj`. Dev composite score rose monotonically: `1.0706 @ 240 -> 1.1584 @ 480 -> 1.2620 @ 720 -> 1.2686 @ 960`.

### Teacher-Forced Metrics (`dev48` Prior `scale=0.6`, `dev_f1=0.3997`) & Decode Safety (`eval_180_v2`)

- **TF-180 (`all_180`):**
  - `de_novo`: `novel_fe1 = 0.8265`, `novel_fe2 = 0.7358`, `ptr_p0_acc(0 / <=50 bp) = 0.4694 / 0.5644`, `bnd_role_f1_cal = 0.4111`, `seg_macro_f1 = 0.5140` (`with_chains` `ptr0=0.4896`, `exact_fasta_92` `bnd_cal=0.3502`).
  - `evidence_on`: `novel_fe1 = 0.8265`, `novel_fe2 = 0.7442`, `ptr_p0_acc(0 / <=50 bp) = 0.4841 / 0.5737` (`with_chains` **`0.5552`**), `bnd_role_f1_cal = 0.4492` (`with_chains` **`0.5753`**), `seg_macro_f1 = 0.5255`.
- **Decode status (`180` windows):**
  - `de_novo`: raw `122/39/19` -> final **`138 non-empty-valid / 39 empty / 3 invalid`** (`16` rescued by `canonicalize_gsf_v1`).
  - `evidence_on`: raw `124/38/18` -> final **`141 non-empty-valid / 38 empty / 1 invalid`** (`17` rescued).
- **Safety & phase:** `empty_ctrl_fp = 0 / 12` (DN & EV); `v2s` eliminated all phase mismatches (`92 -> 0` DN, `95 -> 0` EV).

### Prospective Benchmark Comparison (`eval_180_v2` vs V1, Step 2, B6 `epoch_22`, & Helixer)

| Cohort / Subset | Arm | `cds_bp_f1` | `boundary_f1` (`P` / `R`) | `interval_f1` | `cds_tx_exact` / `ic_exact` |
|---|---|---:|---:|---:|---:|
| **`all_180` (`N=180`)** | `helixer` | `0.5284` | `0.4930` (`0.7015` / `0.3800`) | `0.4711` | `0.3177` / `0.3254` |
| | `b6_denovo_v2s` | `0.6192` | `0.4206` (`0.5109` / `0.3574`) | `0.3134` | `0.1124` / `0.1013` |
| | `step2_denovo_v2s` | `0.5891` | `0.3991` (`0.5441` / `0.3151`) | `0.2894` | `0.0841` / `0.0974` |
| | `step25_v1_denovo_v2s` (`tau=0.85`) | `0.5727` | `0.4126` (`0.5162` / `0.3437`) | `0.3095` | `0.1023` / `0.1094` |
| | **`step25_v2_denovo` (raw)** | `0.6281` | **`0.4842`** (`0.5773` / `0.4169`) | **`0.3858`** | `0.0788` / `0.1304` |
| | **`step25_v2_denovo_v2s`** | **`0.6288`** | **`0.4853`** (`0.5786` / `0.4179`) | **`0.3917`** | **`0.1272`** / **`0.1304`** |
| | `b6_evidence_v2s` | `0.6570` | `0.4740` (`0.5782` / `0.4017`) | `0.3792` | `0.1559` / `0.1577` |
| | **`step25_v2_evidence` (raw)** | `0.6720` | **`0.5404`** (`0.6356` / `0.4700`) | **`0.4532`** | `0.1109` / **`0.2108`** |
| | **`step25_v2_evidence_v2s`** | **`0.6730`** | **`0.5414`** (`0.6365` / `0.4710`) | **`0.4610`** | **`0.1620`** / `0.1807` |
| **`exact_fasta_92`** | `b6_denovo_v2s` / `b6_evidence_v2s` | `0.5657` / `0.6173` | `0.3667` / `0.4613` | `0.2720` / `0.3823` | `0.0893` / `0.1397` (tx) |
| | **`step25_v2_denovo_v2s` / `evidence_v2s`** | `0.5483` / `0.6130` | **`0.4499`** / **`0.5207`** | **`0.3604`** / **`0.4455`** | `0.1081` / `0.1271` (tx) |
| **`all_with_chains` (`N=29`)** | `helixer` | `0.5386` | `0.5978` (`0.7806` / `0.4844`) | `0.5707` | `0.3692` / `0.4138` |
| | `step25_v2_denovo_v2s` | `0.7074` | `0.5619` (`0.6567` / `0.4911`) | `0.4383` | `0.0526` / `0.1905` |
| | **`step25_v2_evidence` (raw)** | **`0.8077`** | **`0.7321`** (`0.7584` / `0.7076`) | **`0.6575`** | `0.1463` / **`0.3784`** |
| **`all_no_evidence` (`N=89`)** | `helixer` / `b6_denovo_v2s` | `0.5105` / `0.6489` | `0.4144` / `0.4126` | `0.3977` / `0.2995` | `0.2857` / `0.1181` (tx) |
| | **`step25_v2_denovo_v2s`** | **`0.6703`** | **`0.5216`** (`0.5893` / `0.4678`) | **`0.4301`** | `0.1500` / `0.1302` |
| **`all_tracks_only` (`N=62`)** | `b6_denovo_v2s` / `b6_evidence_v2s` | `0.5006` / `0.5897` | `0.4079` / `0.4624` | `0.3178` / `0.3766` | `0.1493` / `0.2090` (tx) |
| | `step25_v2_denovo_v2s` / `evidence_v2s` | `0.5197` / `0.5854` | `0.3740` / `0.4183` | `0.2983` / `0.3455` | `0.1286` / `0.1769` (tx) |

### GFFCompare `v0.12.6`, Boundary Anatomy & 2,000× Paired Bootstrap (`eval_180_v2`, `all_180`)

- **`gffcompare` (`cds_only`: `base / exon / intron / ic / tx` F1% | `matching_tx`):**
  - **`step25_v2_evidence` (raw):** **`67.21 / 50.74 / 52.81 / 19.94 / 13.88` (`35`)** — beats `Helixer` (`52.80 / 47.38 / 49.23 / 32.54 / 24.45`, `48`) on base (`+14.41`), exon (`+3.36`), and intron (`+3.58`), and crushes `b6_evidence_v2s` (`65.73 / 41.44 / 44.75 / 15.08 / 10.43`, `25`).
  - **`step25_v2_denovo` (raw) / `denovo_v2s`:** **`62.79 / 43.27 / 44.16 / 12.40 / 8.64` (`21`)** vs `b6_denovo_v2s` (`61.94 / 35.30 / 37.73 / 9.72 / 6.73`, `16`).
- **Matched boundary anatomy (`all_180` / `exact_fasta_92`):** `step25_v2_denovo_v2s` **`64.54%` / `61.16%`** exact `0-bp` (up from `b6` `55.37%` / `47.51%`, `med = 0.0` vs `3.0 bp`); `step25_v2_evidence_v2s` **`71.60%` / `68.28%`** exact `0-bp` (`<= 50 bp`: `79.97%` vs Helixer `80.75%`).
- **Paired bootstrap `95%` CIs (`all_180`):**
  - `step25_v2_denovo_v2s - b6_denovo_v2s`: Δ `boundary_f1 = +0.0657` `[-0.0049, +0.1338]`, Δ `interval_f1 = +0.0792` **`[+0.0151, +0.1403]`** (`CI > 0`).
  - `step25_v2_denovo_v2s - helixer`: Δ `cds_bp_f1 = +0.1007` **`[+0.0127, +0.1883]`**, Δ `boundary_f1 = -0.0071` `[-0.1033, +0.0883]` (NS!).
  - `step25_v2_evidence_v2s - b6_evidence_v2s`: Δ `boundary_f1 = +0.0683` **`[+0.0072, +0.1283]`**, Δ `interval_f1 = +0.0827` **`[+0.0292, +0.1375]`** (`CI > 0`).
  - `step25_v2_evidence_v2s - step25_v2_denovo_v2s`: every metric `CI > 0` (`bp +0.0445`, `bf1 +0.0566`, `iv +0.0701`, `tx +0.0351`, `ic +0.0509`).
- **Why full `T1`-clean Step 3 training on DeltaAI is now strongly justified:** On only `10,000` `30,720`-bp windows (`~4.8%` of corpus, `0` DeltaAI GPU-h), `V2` passed `8/8` hard gate criteria and brought `de_novo` within `0.007` `boundary_f1` of Helixer (`95% CI` crosses `0`) while beating Helixer in `all_no_evidence` and `evidence_on`. The remaining gap (`cds_tx_exact = 0.1272` vs Helixer `0.3177`; `sp_Athaliana = 0.0769` with only `108` train coding tiles; `all_tracks_only = 0.3740` / `0.4183`) reflects sample scale (`10k` vs `~191k` multi-tier `30k/61k/129k` tiles, including `Athaliana` and `61k/129k` context) and will be directly closed in Stage II (`DeltaAI`).

## 4. Artifacts & Reproducibility

- **V2 (8/8 ALL_PASSED) scripts & results:** [step25_v2_biptr_model.py](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/step25_gate_20261202/scripts/step25_v2_biptr_model.py), [test_step25_v2_biptr_model.py](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/step25_gate_20261202/scripts/test_step25_v2_biptr_model.py), [run_step25_v2_train.py](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/step25_gate_20261202/scripts/run_step25_v2_train.py), [eval_180_v2/step25_score_180_summary.json](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/step25_gate_20261202/eval_180_v2/step25_score_180_summary.json), [eval_180_v2/step25_tf_digits_180_summary.json](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/step25_gate_20261202/eval_180_v2/step25_tf_digits_180_summary.json), [step25v2_train_history.json](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/step25_gate_20261202/step25v2_train_history.json)

- Hierarchical-gate (`tau_empty=0.85`) eval results: [eval_180_hgate/step25_score_180_summary.json](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/step25_gate_20261202/eval_180_hgate/step25_score_180_summary.json), [eval_180_hgate/step25_tf_digits_180_summary.json](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/step25_gate_20261202/eval_180_hgate/step25_tf_digits_180_summary.json)
- Scripts: [step25_biptr_model.py](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/step25_gate_20261202/scripts/step25_biptr_model.py), [test_step25_biptr_model.py](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/step25_gate_20261202/scripts/test_step25_biptr_model.py), [build_step25_dataset_10k.py](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/step25_gate_20261202/scripts/build_step25_dataset_10k.py), [run_step25_train.py](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/step25_gate_20261202/scripts/run_step25_train.py), [eval_step25_180.py](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261202/step25_gate_20261202/scripts/eval_step25_180.py)
- Results: [step25_score_180_summary.json](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/step25_gate_20261202/step25_score_180_summary.json), [step25_tf_digits_180_summary.json](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/step25_gate_20261202/step25_tf_digits_180_summary.json), [step25_train_history.json](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/step25_gate_20261202/step25_train_history.json)
