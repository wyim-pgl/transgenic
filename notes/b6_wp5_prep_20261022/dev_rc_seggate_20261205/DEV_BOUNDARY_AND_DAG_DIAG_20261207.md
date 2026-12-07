# Zero-Retraining Diagnostic & Semi-Markov Boundary-DAG Decoder Report (2026-12-07)

All experiments below ran with **zero retraining** on the frozen Epoch 2 checkpoint (`step3_biptr_v2_20261202/best_valid.pt`) using `pgl-gpu` (`0` DeltaAI GPU-h spent) while `DeltaAI 3727029` (`step3-ep34-v2`, Epoch 3–4) remains `PENDING (Priority)`.

## 1. Stage 1 `dev (N = 102, 7.5203 Mb)` Boundary & ORF/Fusion Bottleneck Proof

Driver: [diag_dev_boundaries_and_chr4_bridges.py](diag_dev_boundaries_and_chr4_bridges.py) ([test_diag_boundaries_bridges.py](test_diag_boundaries_bridges.py) `3/3 OK`).

| Mode | Stage / Budget (`nms=3`) | `start` `±0/±3/±50` | `stop` `±0/±3/±50` | `donor` `±0/±3/±50` | `acceptor` `±0/±3/±50` | `tx` (`internal *`, `fused`) |
|---|---|---:|---:|---:|---:|---|
| `de_novo` | `bnd_logits 400/Mb` | `0.806/0.806/0.840` | `0.736/0.736/0.805` | `0.911/0.914/0.919` | `0.881/0.888/0.904` | — |
| `de_novo` | `bnd_logits 800/Mb` | `0.874/0.874/0.903` | `0.805/0.805/0.856` | `0.931/0.934/0.941` | `0.901/0.908/0.927` | — |
| `de_novo` | `eos00_gsf_raw` -> `eos00_gsf_v2s` | `0.360` -> `0.366` | `0.356` -> `0.414` | `0.556` -> `0.543` | `0.534` -> `0.523` | `172` (`*=107` -> `56`, `0`) |
| `de_novo` | `eos05_b2_seg050` | `0.371/0.371/0.394` | `0.431/0.431/0.448` | `0.557/0.559/0.586` | `0.538/0.544/0.589` | `169` (`*=55`, `0`) |
| `evidence_on` | `bnd_logits 400/Mb` | `0.874/0.874/0.903` | `0.851/0.851/0.879` | `0.945/0.947/0.951` | `0.927/0.934/0.945` | — |
| `evidence_on` | `bnd_logits 800/Mb` | `0.903/0.903/0.926` | `0.868/0.868/0.891` | `0.958/0.961/0.966` | `0.935/0.942/0.958` | — |
| `evidence_on` | `eos05_b2_seg050` | `0.509/0.509/0.509` | `0.644/0.644/0.655` | `0.766/0.767/0.787` | `0.742/0.747/0.788` | `213` (`*=46`, `7`) |

- **Causal Conclusion:** Even in pure `de_novo`, dense `bnd_logits` already recovers **87.4% starts, 80.5% stops, 93.1% donors, 90.1% acceptors** at exact **0-bp offset** (`800/Mb`), whereas the autoregressive `beam=2` pointer decoder discards `-28` to `-50%p` of those exact boundaries and emits `46–55` internal-stop transcripts (`43–62%` before `v2s`).

## 2. `Chr4` Split Audit & Bridge-Intron Fusion Analysis

- **TAIR10 `Chr4` Training Overlap Check (`b5_full_b6_v1.db` + `step3_t1_clean_indices.json`):** `15` `train` blocks (`0..18,585,056`, `1,180` rows, `1,114` in `step3_train`), `3` `valid` blocks (`253` rows, `5` in `step3_valid`), `1` unseen `test` block (`12,386,304..13,418,496`, `119` rows, `excluded`). Roughly **~76% of `Chr4`** was in Step 3 training, making the held-out `12,386,304..13,418,496` `test` block plus non-`Chr4` `dev`/`holdout` essential out-of-sample controls. (`Helixer` `/usr/local/src/Helixer/models/land_plant.h5` attrs contain Keras config only.)
- **Bridge-Intron Separation (`Chr4 EV_B2_seg050`, `533` tiles):**
  - `bridge_fused` introns (`N = 529`, parent tx `* = 0.692`): `P(INTRON same)` median **`0.206`**, `P(IG+UTR)` median **`0.653`** (`82.6% >= 0.35`), `max P(stop)` median **`0.182`**.
  - `ref_exact` introns (`N = 17,854`): `P(INTRON same)` median **`0.911`**, `P(IG+UTR)` median **`0.064`** (`3.2% >= 0.35`), `max P(stop)` median **`0.003`**.
  - Post-hoc splitting GFF3 transcripts at flagged bridges hits a strict ceiling (`orig 1,536` -> `oracle 1,584`, `tx_f1 0.3480 -> 0.3506`; unsupervised `s1/s2 1,478/1,506`, `tx_f1 0.3038/0.3063`) because upstream splice frames remain corrupted without re-decoding structure.

## 3. Step 2 Phase-Exact Semi-Markov Boundary-DAG Decoder ([step2_dag_decoder.py](step2_dag_decoder.py))

Decodes both strands globally in `5'->3'` frame coordinates over canonical motifs (`ATG`, `TAA|TAG|TGA`, `GT|GC`, `AG`, top `3500/Mb` ranked by centered boundary log-odds `llr_bg`), enforcing O(1) prefix-sum frame-0/1/2 `seg_logits` rewards, O(1) zero internal stop codons, O(1) split-codon stop exclusion across donor–acceptor junctions, length `>= 90` CDS bp, opposite-strand overlap resolution, and `min_p_cds_same = 0.50`. All hyperparameters were calibrated **exclusively on `dev (N=102)`**, then locked for single-shot out-of-sample tests (`eval_step2_dag_oof.py`).

### 3a. Clean `dev` (`N=102`, non-`Chr4`) & Unseen `holdout` (`N=102`, `0`-bp overlap)

| Split | Mode / Arm (`0` Retraining) | `bp_f1` (`P/R`) | `bnd_f1` | `iv_f1` | `tx_f1` | `ic_f1` | Ref Hits (`Pred`) | `<empty> FP` | `Int *` / `Fused` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `dev` | `DN eos05_b2 + seg>=0.50` | `0.7219` (`0.785/0.668`) | `0.5784` | `0.5003` | `0.2102` | `0.2384` | `106/163` (`142`) | `4/12` | `55` / `0` |
| `dev` | **`DN Step 2 DAG`** | **`0.7821`** (`0.808/0.758`) | **`0.6888`** | **`0.6322`** | **`0.2910`** | **`0.3145`** | **`118/163`** (`163`) | `4/12` | **`0`** / `1` |
| `dev` | `EV eos05_b2 + seg>=0.50` | **`0.8195`** (`0.816/0.823`) | `0.7238` | `0.6599` | `0.3108` | `0.2943` | `128/163` (`167`) | `4/12` | `46` / `7` |
| `dev` | **`EV Step 2 DAG`** | `0.8174` (`0.747/0.902`) | **`0.7450`** | **`0.7033`** | **`0.4223`** | **`0.4205`** | **`139/163`** (`216`) | **`3/12`** | **`0`** / `1` |
| `dev` | `Helixer` (`land_plant.h5`) | `0.6258` (`0.646/0.607`) | `0.5142` | `0.4848` | `0.2333` | `0.2278` | `97/163` (`248`) | `3/12` | — |
| `holdout` | `DN b2 + seg>=0.50` | **`0.7608`** (`0.799/0.726`) | `0.6387` | `0.5714` | `0.2549` | `0.3077` | `95/147` (`125`) | `3/12` | — |
| `holdout` | **`DN Step 2 DAG`** (locked) | `0.7607` (`0.742/0.781`) | **`0.6645`** | **`0.6099`** | **`0.3003`** | **`0.3630`** | **`107/147`** (`153`) | `3/12` | **`0`** / **`0`** |
| `holdout` | `EV seg>=0.50` (`eos=0`) | **`0.7865`** (`0.781/0.792`) | **`0.7059`** | **`0.6606`** | `0.3715` | `0.4047` | `105/147` (`135`) | `3/12` | — |
| `holdout` | **`EV Step 2 DAG`** (locked) | `0.7447` (`0.653/0.866`) | `0.6431` | `0.6094` | **`0.4074`** | **`0.4158`** | **`118/147`** (`198`) | `3/12` | **`0`** / **`0`** |
| `holdout` | `Helixer` (`land_plant.h5`) | `0.6519` (`0.626/0.680`) | `0.4879` | `0.4601` | `0.2899` | `0.3082` | `95/147` (`227`) | `3/12` | — |

### 3b. Whole `A. thaliana Chr4` (`604` Tiles) + Unseen `1.03-Mb test` Block (`12,386,304..13,418,496`)

| Arm (`0` Retraining) | Genes | `cds_bp_f1` | `bf1` | `iv_f1` | **`tx_f1`** | **`ic_f1`** | Exact Ref (`4,128`) | `Int *` / Fused (`Ref`) | `BUSCO` (`2,326`) | `OMArk` `HOG S% / A% / U%` | Unseen `1-Mb` `tx / ic / bp` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `DN D2 + seg>=0.50` | `3,381` | `0.8806` | `0.7637` | `0.6645` | `0.2358` | `0.2528` | `1,041` | `1,557/4,012` / `425 (556)` | `10.3%` (`240`) | `15.12% / 84.15% / 14.61%` | `0.2764 / 0.3115 / 0.9196` |
| **`dag_de_novo`** (~`5.6m`) | `3,475` | **`0.9096`** | **`0.8570`** | **`0.8074`** | **`0.4674`** | **`0.5011`** | **`1,978`** | **`0/3,475`** / `75 (153)` | **`14.7%` (`343`)** | `16.20% /` **`97.81% / 1.81%`** | **`0.5192 / 0.5839 / 0.9435`** |
| `EV B2 + seg>=0.50` | `3,323` | `0.8801` | `0.8014` | `0.7322` | `0.3480` | `0.3484` | `1,536` | `1,050/3,995` / `370 (418)` | `11.3%` (`263`) | `14.86% / 88.08% / 11.19%` | `0.3846 / 0.3965 / 0.9058` |
| **`dag_evidence_on`** (~`5.6m`) | `3,806` | **`0.9437`** | **`0.9134`** | **`0.8807`** | **`0.6492`** | **`0.6775`** | **`2,854`** | **`0/3,806`** / `45 (92)` | **`16.3%` (`378`)** | `17.03% /` **`97.90% / 1.68%`** | **`0.6943 / 0.7445 / 0.9668`** |
| `Helixer` (`land_plant.h5`) | `4,186` | `0.9566` | `0.8982` | `0.8613` | `0.6260` | `0.6220` | `2,871` | `0/4,186` / `11 (22)` | `16.5%` (`383`) | `17.31% / 94.39% / 5.14%` | `0.6755 / 0.7071 / 0.9798` |

## 4. Verification & Reproducibility

- **Unit Tests (`pgl-gpu`, 14/14 OK):** `test_chr4_seggate.py` (`3`), `test_dev_rc_seggate.py` (`3`), `test_diag_boundaries_bridges.py` (`3`), `test_step2_dag_decoder.py` (`4`), `test_eval_step2_dag_oof.py` (`1`) — `Ran 14 tests in 0.010s OK`.
- **Saved Results:** `results/diag_20261207/` (`dev_boundary_stage_audit.*`, `chr4_bridge_audit.*`, `step2_dag_dev.*`, `step2_dag_holdout.*`, `step2_dag_chr4.*`, `proteome_dag_{de_novo,evidence_on}.json`).
- **Remaining Limitations & Next Focus:** (1) On `holdout evidence_on`, DAG over-generates partial fragments (`P=0.653`, `198` pred vs `135`), suggesting stronger gene-open prior / fragment filtering calibrated for EV precision; (2) on `de_novo`, dense `bnd_logits` precision/recall (especially `stop` and multi-exon `129k` interiors, `dag_de_novo` `Chr4` `tx_f1 0.4674` vs `dag_evidence_on 0.6492`) remains bounded by dense head accuracy — directly motivating post-`3727029` Epoch 3–4 dense head audit + targeted Track B improvements.
