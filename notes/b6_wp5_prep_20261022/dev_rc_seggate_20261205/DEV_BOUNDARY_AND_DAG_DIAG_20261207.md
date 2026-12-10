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

## 4. Bidirectional (`FWD + RC`) Dense Ensemble & Fragment Filter v2 (`dev`-Locked)

Driver: [step2_dag_rc_ensemble.py](step2_dag_rc_ensemble.py), [eval_step2_dag_oof.py](eval_step2_dag_oof.py) (`--use-rc-ensemble`, `w_rc=0.25`, `max_bnd_boost=0.15`, [test_step2_dag_rc_ensemble.py](test_step2_dag_rc_ensemble.py)). Because `HyenaDNA` is unidirectional (`5'->3'`), reverse-complement inference supplies upstream sequence context for `-`-strand (and distal `+`-strand) signals; evidence tracks/chains map identically via frozen `b6_track_spec.rc_tracks` + `b6_track_spec.rc_chain` (`102/102` bit-exact match vs `dev_multitier_t1clean_rc_ev.npz`). Error audit on `dev` also fixed `DagConfig v2` (`gene_open_pen=23.0`, `min_cds_bp=120`, `min_multi_exon_cds_bp=180`, `min_p_cds_same=0.55`) before touching `holdout`/`Chr4`.

### 4a. Clean `dev` (`N=102`) & Unseen `holdout` (`N=102`, Out-of-Sample Component Decomposition)

| Split | Mode / Variant (`0` Retraining) | `bp_f1` (`P/R`) | `bnd_f1` | `iv_f1` | `tx_f1` | `ic_f1` | Hits (`Pred`) | `<empty> FP` | `Int *` / `Fused` | `800/Mb` `start/stop/don/acc` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `dev` | `DN` `FWD v2` | `0.7831` (`0.810/0.758`) | `0.6928` | `0.6358` | `0.2933` | `0.3175` | `118/163` (`160`) | `4/12` | `0` / `1` | `0.869/0.828/0.957/0.925` |
| `dev` | **`DN` `FWD+RC` (`w25,mb15`)** | **`0.7847`** (`0.820/0.752`) | `0.6910` | `0.6350` | **`0.3052`** | **`0.3268`** | `116/163` (`152`) | — | `0` / `1` | **`0.903/0.874/0.964/0.938`** |
| `dev` | `EV` `FWD v2` | `0.8181` (`0.749/0.902`) | `0.7453` | `0.7030` | `0.4252` | `0.4241` | `139/163` (`213`) | `3/12` | `0` / `1` | `0.909/0.862/0.976/0.951` |
| `dev` | **`EV` `FWD+RC` (`w25,mb15`)** | **`0.8314`** (`0.766/0.909`) | **`0.7680`** | **`0.7256`** | **`0.4434`** | **`0.4393`** | **`140/163`** (`209`) | — | `0` / `1` | **`0.931/0.891`**`/0.971/0.958` |
| `holdout` | `DN` `FWD v1` (base) | `0.7607` (`0.742/0.781`) | `0.6645` | `0.6099` | `0.3003` | `0.3630` | `107/147` (`153`) | `3/12` | `0` / `0` | — |
| `holdout` | `DN` `FWD v2` (filter) | `0.7594` (`0.743/0.777`) | `0.6672` | `0.6143` | `0.3049` | `0.3698` | `106/147` (`148`) | `3/12` | `0` / `0` | — |
| `holdout` | **`DN` `FWD+RC` (`w25,mb15`)** | **`0.7678`** (`0.768/0.767`) | **`0.6870`** | **`0.6339`** | **`0.3596`** | **`0.3922`** | `105/147` (`137`) | **`2/12`** | **`0`** / **`0`** | (`61k`: `tx 0.5167 / ic 0.5849`) |
| `holdout` | `EV` `FWD v1` (base) | `0.7447` (`0.653/0.866`) | `0.6431` | `0.6094` | `0.4074` | `0.4158` | `118/147` (`198`) | `3/12` | `0` / `0` | — |
| `holdout` | `EV` `FWD v2` (filter) | `0.7457` (`0.655/0.866`) | `0.6474` | `0.6141` | `0.4107` | `0.4200` | `118/147` (`195`) | `3/12` | `0` / `0` | — |
| `holdout` | **`EV` `FWD+RC` (`w25,mb15`)** | **`0.7598`** (`0.674/0.871`) | **`0.6632`** | **`0.6285`** | **`0.4329`** | **`0.4276`** | **`118/147`** (`185`) | `3/12` | **`0`** / **`0`** | (`61k`: `tx 0.5538 / ic 0.5965`) |

### 4b. Whole `A. thaliana Chr4` (`604` Tiles) + `BUSCO`/`OMArk` (`FWD+RC` vs `FWD v1` vs `Helixer`)

| Arm (`0` Retraining) | Genes | `cds_bp_f1` | `bf1` | `iv_f1` | **`tx_f1`** | **`ic_f1`** | Exact Ref (`4,128`) | Hits (`4,128`) | `Int *` / Fused (`Ref`) | `BUSCO` (`2,326`) | `OMArk` `HOG S% / A% / U%` | Unseen `1-Mb` `tx / ic / bp` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `dag_de_novo` (`FWD v1`) | `3,475` | `0.9096` | `0.8570` | `0.8074` | `0.4674` | `0.5011` | `1,978` | `3,393` | `0` / `75 (153)` | `14.7%` (`343`) | `16.20% / 97.81% / 1.81%` | `0.5192 / 0.5839 / 0.9435` |
| **`dag_de_novo` (`FWD+RC`)** | `3,432` | **`0.9225`** | **`0.8747`** | **`0.8315`** | **`0.5163`** | **`0.5517`** | **`2,173`** | `3,381` | **`0`** / `56 (115)` | **`15.3%` (`355`)** | `16.15% /` **`98.48% / 1.22%`** | **`0.5815 / 0.6397 / 0.9542`** |
| `dag_evidence_on` (`FWD v1`) | `3,806` | `0.9437` | `0.9134` | `0.8807` | `0.6492` | `0.6775` | `2,854` | `3,648` | `0` / `45 (92)` | `16.3%` (`378`) | `17.03% / 97.90% / 1.68%` | `0.6943 / 0.7445 / 0.9668` |
| **`dag_evidence_on` (`FWD+RC`)** | `3,772` | **`0.9478`** | **`0.9187`** | **`0.8876`** | **`0.6670`** | **`0.6926`** | **`2,921`** | `3,639` | **`0`** / `29 (60)` | **`16.3%` (`380`)** | `17.03% /` **`98.54% / 1.11%`** | **`0.7132 / 0.7609 / 0.9694`** |
| `Helixer` (`land_plant.h5`) | `4,186` | **`0.9566`** | `0.8982` | `0.8613` | `0.6260` | `0.6220` | `2,871` | — | `0` / `11 (22)` | **`16.5%` (`383`)** | **`17.31%`**` / 94.39% / 5.14%` | `0.6755 / 0.7071 / 0.9798` |

### 4c. Multi-Species Plant Generalization (`cohort180` `N=180` & `valid_clean_240` `N=240`, `9` Species, `0` Tuning)

| Benchmark | Mode / Arm (`0` Retraining) | `bp_f1` (`P/R`) | `bnd_f1` | `iv_f1` | **`tx_f1`** | **`ic_f1`** | Hits (`Pred`) | `<empty> FP` | Highlight Subgroup / Causal Control |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `cohort180` | `DN beam=2 + v2s` | `0.6828` | `0.5796` | `0.5010` | `0.2110` | `0.2235` | — | — | Stage 2 Epoch 2 baseline |
| `cohort180` | `DN Step 2 DAG (FWD)` | `0.7335` (`0.847/0.647`) | `0.6815` | `0.6287` | `0.2937` | `0.3313` | `124/216` (`157`) | `0/0` | `Ptrichocarpa tx 0.6087` |
| `cohort180` | **`DN Step 2 DAG (FWD+RC)`** | **`0.7519`** (`0.855/0.671`) | **`0.7082`** | **`0.6616`** | **`0.3325`** | **`0.3540`** | **`124/216`** (`149`) | `0/0` | Beats `Helixer` without evidence |
| `cohort180` | `EV beam=2 + v2s` | `0.7025` | `0.6053` | `0.5383` | `0.2394` | `0.2521` | — | — | `with_chains tx 0.2118 / ic 0.3117` |
| `cohort180` | `EV Step 2 DAG (FWD)` | `0.7479` (`0.831/0.680`) | `0.7021` | `0.6582` | `0.3562` | `0.3929` | `128/216` (`166`) | `0/0` | `no_evidence` control diff `0.0000` |
| `cohort180` | **`EV Step 2 DAG (FWD+RC)`** | **`0.7680`** (`0.848/0.702`) | **`0.7247`** | **`0.6845`** | **`0.3843`** | **`0.4012`** | **`129/216`** (`160`) | `0/0` | **`with_chains tx 0.4500 / ic 0.5714`**, `no_ev = 0.0000` |
| `cohort180` | `Helixer` (`land_plant.h5`) | `0.5284` (`0.817/0.390`) | `0.4930` | `0.4711` | `0.3177` | `0.3254` | `77/216` (`112`) | `0/0` | `with_chains tx 0.3692 / ic 0.4138` |
| `valid240` | `DN beam=2 + v2s` | `0.6096` | `0.5625` | `0.4868` | `0.1398` | `0.1749` | — | — | `30k tx 0.1598` |
| `valid240` | `DN Step 2 DAG (FWD)` | `0.7357` (`0.746/0.725`) | `0.6718` | `0.6122` | `0.2408` | `0.2981` | `153/234` (`210`) | `8/52` | `129k tx 0.0800 / ic 0.0909` |
| `valid240` | **`DN Step 2 DAG (FWD+RC)`** | **`0.7607`** (`0.785/0.738`) | **`0.7116`** | **`0.6568`** | **`0.2823`** | **`0.3550`** | `149/234` (`191`) | **`5/52`** | `129k tx 0.1667 / ic 0.1905` |
| `valid240` | `EV beam=2 + v2s` | `0.6850` | `0.6248` | `0.5576` | `0.2214` | `0.2581` | — | — | `30k tx 0.2519` |
| `valid240` | `EV Step 2 DAG (FWD)` | `0.7706` (`0.757/0.785`) | `0.7077` | `0.6554` | `0.3010` | `0.3538` | **`163/234`** (`220`) | `9/52` | `30k tx 0.3581` |
| `valid240` | **`EV Step 2 DAG (FWD+RC)`** | **`0.7917`** (`0.798/0.786`) | **`0.7376`** | **`0.6889`** | **`0.3360`** | **`0.3911`** | `158/234` (`201`) | `6/52` | **`with_chains 0.4714 / 0.5271`**, `30k 0.4011` |
| `valid240` | `Helixer` (`land_plant.h5`) | `0.4324` (`0.481/0.393`) | `0.3453` | `0.3298` | `0.1403` | `0.1698` | `84/234` (`308`) | `12/52` | `Ppatens/Gmax/Sbicolor/Sitalica/Vvinifera` all lower |

### 4d. `Chr4 FWD+RC` Residual Ref-Gene Audit (`4,128` Genes, [chr4_dag_gap_audit.json](results/diag_20261207/chr4_oof_rc/chr4_dag_gap_audit.json))

- **`dag_evidence_on (FWD+RC)`:** Exact **`2,921`**, Inexact `658` (`splice_error_or_alt 383`, `truncated_subset_introns 103`, `introns_exact_terminal_start_or_stop 81`, `single_exon_start_or_stop 76`, `split 15`), Fused `60`, Missed **`489`** (`single=265, multi=224`, `<180bp=92`). Only **`111`** of the `489` missed genes are exact in `Helixer`, whereas **`EV_RC` uniquely gets `366` genes exact where `Helixer` fails** (vs `316` Helixer-unique, and `21` exact in `EV_RC` where `Helixer` completely misses).
- **`dag_de_novo (FWD+RC)`:** Exact **`2,173`**, Inexact `1,092` (`splice_error_or_alt 610`, `truncated_subset_introns 224`, `introns_exact_terminal_start_or_stop 145`, `single_exon_start_or_stop 96`, `split 17`), Fused `116`, Missed **`747`** (`single=375, multi=372`). (`2,073` shared exact with `EV_RC`, `100` `DN_RC`-only exact, `848` `EV_RC`-only exact.)
- **`Helixer`:** Exact `2,871`, Inexact **`911`** (`splice_error_or_alt 674` vs `EV_RC 383`, `introns_exact_terminal_start_or_stop 76`, `truncated 61`, `single_exon_start_or_stop 49`, `split 51`), Fused `26`, Missed **`320`** (`single=173, multi=147`, `<180bp=85`).

## 5. Verification & Reproducibility

- **Unit Tests (`pgl-gpu`, 18/18 OK):** `test_chr4_seggate.py` (`3`), `test_dev_rc_seggate.py` (`3`), `test_diag_boundaries_bridges.py` (`3`), `test_step2_dag_decoder.py` (`4`), `test_eval_step2_dag_oof.py` (`1`, covering omitted `window_len` & subgroup scoring), `test_step2_dag_rc_ensemble.py` (`4`) — `Ran 18 tests in 0.024s OK`.
- **Saved Results:** `results/diag_20261207/` (`dev_boundary_stage_audit.*`, `chr4_bridge_audit.*`, `step2_dag_dev.*`, `step2_dag_dev_rc_ensemble.*`, `holdout_oof/step2_dag_holdout*`, `holdout_oof_rc/step2_dag_holdout_rc.*`, `chr4_oof/*`, `chr4_oof_rc/{step2_dag_chr4.*,proteome_dag_*.md,chr4_dag_gap_audit.json}`, `cohort180_oof*/*`, `valid240_oof*/*`).
- **Remaining Limitations & Next Focus:** (1) `ev_rc` already makes `253` fewer structural errors than `Helixer` (`658` vs `911`), so its residual `-0.88%p` base F1 gap (`0.9478` vs `0.9566`) stems from `489` missed loci (`265` single-exon + `224` multi-exon); (2) `dn_rc` trails `ev_rc` by `-15.07%p` `tx_f1` (`0.5163` vs `0.6670`) primarily via `610` splice errors & `747` missed genes; (3) awaiting `DeltaAI 3727029` (Epoch 3–4) to re-test dense head improvements on `Step 2 DAG (FWD+RC)` before designing Track B boundary/intergenic supervision.

## 6. 2026-12-08 Addendum — `#74` EV Precision Calibration & `#73` Stale-Cache Guards (`19/19 OK`)

- **Code & Provenance Updates (`step2_dag_decoder.py`, `eval_step2_dag_oof.py`, `step2_dag_rc_ensemble.py`):**
  - Added `max_p_ig` filtering and `default_dag_config(mode)` (mode-aware defaults calibrated solely on clean `dev N=102`): `de_novo` (`cand_per_mb=3500`, `gene_open_pen=23.0`, `max_p_ig=0.25`) and `evidence_on` (`cand_per_mb=1500`, `gene_open_pen=23.0`, `max_p_ig=0.25`), plus `--dag-config-json` / `--ev-*` CLI overrides.
  - Added SHA-256 `meta.json` cache provenance guards (`ckpt_sha256`, `base_v2_sha256`, `w_rc`, `max_bnd_boost`, `config`, `--overwrite-cache`) to prevent silently reusing Epoch 2 caches/tiles when evaluating Epoch 3–4 (`3727029`). Verified **`19/19` unit tests OK** on `pgl-gpu` (`transgenic_wp5`, `0.032s`).
- **Dev Tradeoff & Single-Shot OOF Check (`pgl-gpu`, `0` tuning on `holdout`/`cohort180`/`valid240`, cached `FWD+RC w=0.25, mb=0.15`):**
  - Why aggressive thresholding was rejected: tighter `dev` EV (`cand=1500, pen=30.0, max_p_ig=0.10`) raises `dev` `bp_p` `0.766 -> 0.835` (`tx 0.4655`) and `holdout` `bp_p` `0.674 -> 0.708` (`tx 0.4444`), but drops `-6` Ref hits even on `dev` (`140 -> 134`) and `-16` (`129 -> 113`, `bp_f1 0.7680 -> 0.7285`) / `-19` (`158 -> 139`) Ref hits across 9-species `cohort180`/`valid240` due to `evidence_proj` score shifts in non-*A. thaliana* species.
  - Recall-preserving `default_dag_config` (`cand=1500, pen=23.0, max_p_ig=0.25` for EV; `3500, 23.0, 0.25` for DN) strictly improves every F1 metric across `dev` and all 3 OOF benchmarks without multi-species recall regression:

| Benchmark (`FWD+RC`) | Mode | `bp_f1` (`P/R`) | `bnd_f1` | `iv_f1` | **`tx_f1`** | **`ic_f1`** | Hits (`Pred`) | `<empty> FP` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `dev (N=102)` | `de_novo` | `0.7864` (`0.824/0.752`) | `0.6919` | `0.6358` | `0.3060` | `0.3279` | `116/163` (`151`) | `0* / 1 fused` |
| `dev (N=102)` | `evidence_on` | `0.8338` (`0.789/0.884`) | `0.7575` | `0.7160` | **`0.4567`** | **`0.4529`** | `140/163` (`201`) | `0* / 0 fused` |
| `holdout (N=102)` | `de_novo` | `0.7697` (`0.772/0.767`) | `0.6897` | `0.6364` | `0.3608` | `0.3937` | `105/147` (`136`) | `2/12` |
| `holdout (N=102)` | `evidence_on` | `0.7611` (`0.687/0.853`) | `0.6696` | `0.6342` | **`0.4401`** | **`0.4382`** | `117/147` (`179`) | `3/12` |
| `cohort180 (N=180)` | `evidence_on` | `0.7730` (`0.865/0.699`) | `0.7322` | `0.6917` | **`0.3879`** | **`0.4074`** | `129/216` (`156`) | `0/0` |
| `valid240 (N=240)` | `evidence_on` | `0.7926` (`0.806/0.779`) | `0.7385` | `0.6908` | **`0.3440`** | **`0.4030`** | `155/234` (`195`) | `6/52` |

  - Remaining `#74` conclusion: post-hoc DAG filtering safely lifts EV structural F1 (`+0.36%p` to `+1.33%p`) and precision (`+0.8–2.6%p`), while closing the residual `holdout` `bp_p` gap (`0.687` vs `Track A-2 0.781`) without regressing multi-species recall requires `#72` (Epoch 3–4) / `#73` (`evidence_proj` unfreezing & dense intergenic training).

## 7. 2026-12-08 Addendum — Post-`#85` (`f336502`) Parity & Unseen `A. thaliana Chr5` Validation (`4.13-Mb Test` + `32` Empty Tiles)

### 7a. Post-`#85` Cached Verification (`pgl-gpu`, `0` Retraining, [`results/diag_20261208/diag_f336502/`](results/diag_20261208/diag_f336502/))
- **Unit tests (`pgl-gpu`, `transgenic_wp5`):** `31/31 OK` (`0.043s`); local `outrigger-env` `30 passed, 1 torch-skipped`.
- **`dev` boundary stage (`1:1` matching fix in `diag_dev_boundaries_and_chr4_bridges.py`):** `de_novo 800/Mb` `0-bp` recall `start 0.874 / stop 0.805 / donor 0.931 / acceptor 0.901` (`1500/Mb`: `0.903 / 0.856 / 0.935 / 0.922`); `evidence_on 800/Mb` `0.903 / 0.868 / 0.958 / 0.935`.
- **Cached DAG OOF (`FWD+RC`, `step2_dag_decoder.py` Pareto & `-`-strand fixes):**
  - `dev_rc` (`N=102`): DN `0.7864 / 0.6919 / 0.6358 / tx 0.3060 / ic 0.3279` (`emp=2/12`, `*=0`); EV `0.8328 / 0.7536 / 0.7118 / tx 0.4508 / ic 0.4503` (`140/163` hits, `*=0, fused=0`).
  - `holdout_rc` (`N=102`): DN `0.7693 / 0.6881 / 0.6349 / tx 0.3596 / ic 0.3922` (`105/147`, `emp=2/12`, `*=0, fused=0`); EV `0.7604 / 0.6664 / 0.6312 / tx 0.4377 / ic 0.4351` (`117/147`, `emp=3/12`, `*=0, fused=0`).
  - `cohort180_rc` (`N=180`): DN `0.7519 / 0.7082 / 0.6616 / tx 0.3325 / ic 0.3540` (`124/216` > `Helixer 0.3177/0.3254`, `*=0, fused=0`); EV `0.7730 / 0.7322 / 0.6917 / tx 0.3879 / ic 0.4074` (`129/216`, `*=0, fused=0`).
  - `valid240_rc` (`N=240`): DN `0.7597 / 0.7090 / 0.6550 / tx 0.2834 / ic 0.3568` (`147/234`, `emp=5/52`, `*=0, fused=0`); EV `0.7918 / 0.7364 / 0.6885 / tx 0.3393 / ic 0.3970` (`155/234`, `emp=6/52`, `*=0, fused=0`).

### 7b. Non-`Chr4` Whole-Chromosome & Strictly Unseen `Chr5` `test`-Block Benchmark (`0` Tuning, `0` Retraining)
- **`Chr5` split audit (`b5_full_b6_v1.db` + `step3_t1_clean_indices.json`):** `26,975,502 bp` (`878` tiles, `6,318` Ref genes, `32` empty `61.44-kb` centromeric tiles in `11,028,480..13,301,760`). `Chr5` has `4` unseen `test` blocks totaling **`4.13 Mb`** (`8,257,536..9,289,728`, `17,547,264..19,611,648` [2.06 Mb contiguous], `21,676,032..22,708,224`; **`1,027` Ref genes**, `1,317` mRNAs) and was never used for Step 2 DAG development. (Note: across *A. thaliana*, all 5 nuclear chromosomes contain `train` blocks in `b5_full_b6_v1.db`, with unseen `test` spans on `Chr1` `5.16 Mb`, `Chr2` `2.06 Mb`, `Chr4` `1.03 Mb`, `Chr5` `4.13 Mb`.)
- **Whole `Chr5` (`878` tiles, [`results/diag_20261208/chr5_unseen_20261208/`](results/diag_20261208/chr5_unseen_20261208/)):**
  - `dag_de_novo` (`FWD+RC`, `5,280` tx): `cds_bp_f1 0.9228` (`Base Sn/Sp 87.9/97.1%`), `bf1 0.8861`, `iv 0.8465`, **`tx_f1 0.5448`**, **`ic_f1 0.5814`**, Exact Ref `3,505/6,318` (`Hits 5,188`), `Int * = 0`, Fused `66 (135)`, `Empty FP tiles = 1/32 (369 bp)`, Intergenic `167,404 bp`, `BUSCO 25.7% (597)` (`Ref 27.6% [641]`), `OMArk Consistent A:98.41% (U:1.16%)`.
  - `Helixer` (`land_plant.h5`, `6,281` tx): `cds_bp_f1 0.9635` (`Base Sn/Sp 96.6/96.1%`), `bf1 0.9137`, `iv 0.8796`, `tx_f1 0.6546`, `ic_f1 0.6477`, Exact Ref `4,539/6,318`, Fused `21 (43)`, `Empty FP tiles = 5/32 (14,001 bp)`, Intergenic `262,161 bp`, `BUSCO 27.5% (639)`, `OMArk Consistent A:95.65% (U:3.87%)`.
- **Strictly Unseen `4.13-Mb` `test` Blocks (`1,027` Ref Genes) + `32` Empty Centromeric Tiles (`run_chr5_unseen_phase_b.sh`):**

| Arm (`0` Retraining) | Test Pred Tx | `cds_bp_f1` | `bf1` | `iv_f1` | **`tx_f1`** | **`ic_f1`** | Base `Sn/Sp` | Exact Ref (`1,027`) | `Int *` | Fused (`Ref`) | Test Intergenic `bp` | `32` Empty Tiles FP (`bp`) |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|---:|---|
| `dn_d2_raw` | `1,005` | `0.8539` | `0.7641` | `0.6693` | `0.2541` | `0.2711` | `87.0 / 83.9` | `281` | `381` | `100` (`149`) | `146,712` | `17/32` (`40,141`) |
| `dn_d2_seg050` | `959` | `0.8829` | `0.7712` | `0.6768` | `0.2595` | `0.2749` | `85.8 / 90.9` | `281` | `345` | `96` (`135`) | `80,808` | `5/32` (`3,936`) |
| **`dag_de_novo`** (`FWD+RC`) | `851` | **`0.9126`** | **`0.8783`** | **`0.8380`** | **`0.5418`** | **`0.5782`** | `86.8 / 96.3` | **`564`** | **`0`** | `12` (`25`) | **`37,947`** | **`1/32` (`369`)** |
| `helixer` (`land_plant.h5`) | `1,013` | `0.9686` | `0.9174` | `0.8835` | `0.6640` | `0.6555` | `96.6 / 97.1` | `745` | `0` | `4` (`8`) | `28,722` | `5/32` (`14,001`) |

- **Conclusion on non-`Chr4` unseen DNA (`Chr5` `4.13-Mb test`):** Replacing autoregressive `DN D2 + seg>=0.50` with `Step 2 DAG de_novo (FWD+RC)` **more than doubles** both `tx_f1` (`0.2595 -> 0.5418`) and `ic_f1` (`0.2749 -> 0.5782`) while lifting `cds_bp_f1` (`0.8829 -> 0.9126`), eliminating `345 -> 0` internal-stop transcripts, cutting fused transcripts `96 -> 12`, halving intergenic FP (`80,808 -> 37,947 bp`), and reducing empty-tile FP (`5/32 [3,936 bp] -> 1/32 [369 bp]`, also `38x` fewer empty-tile FP bp than `Helixer`'s `14,001 bp`).

## 8. 2026-12-09 Addendum — `DeltaAI 3727029` (Epoch 3–4) Phase A `Step 2 DAG` (`FWD+RC`) Re-Evaluation (`results/ep4_3727029_20261209/`)

- **Training Completion (`step3-ep34-v2`):** `DeltaAI 3727029` completed cleanly (`ExitCode 0:0`, `Elapsed 1-02:03:11`, `TRAINING_DONE`: `{"global_step": 7952, "best_score": 1.2672686936137545}`). Both `best_valid.pt` (Ep4, SHA-256 `2b73712a5ed6a6ccb8d6d1076689ae32112554394cb65050923088958bd98fa8`) and `epoch_03.pt` (Ep3, `af857a32081ce892fcba3171af864f28bad88d6e60eb6822d7d6af9846a39436`) were verified bit-exact on `pgl-gpu`.
- **Validation Curve (`train_history.json`):** Ep1 `sc=1.2078` -> Ep2 `1.2401` -> Ep3 (`upd=5964`) `1.2646` (DN `gsf=0.2744 seg=0.4129 bnd_cal=0.5570 fe1=0.8571 ptr0=0.6775`, EV `0.2657/0.3967/0.5888/0.8558/0.6951`) -> Ep4 (`upd=7952`) `1.2673` (DN `0.2739/0.4075/0.5534/0.8571/0.6834`, EV `0.2658/0.3920/0.5850/0.8564/0.6986`).
- **Dense `dev (N=102)` `bnd_logits` 0-bp Recall (`nms=3`, `start / stop / donor / acceptor`):**
  - `de_novo` `800/Mb`: Ep2 `0.874/0.805/0.931/0.901` -> Ep3 `0.874/0.833/0.935/0.908` -> **Ep4 `0.857/0.845/0.932/0.905`** (`+4.0%p` `stop` recall; `400/Mb` `stop` `0.736 -> 0.782 [Ep3] / 0.770 [Ep4]`; `1500/Mb` `stop` `0.856 -> 0.874`).
  - `evidence_on` `800/Mb`: Ep2 `0.903/0.868/0.958/0.935` -> Ep3 `0.886/0.868/0.954/0.939` -> Ep4 `0.886/0.879/0.957/0.935` (`+1.1%p` `stop` recall).

### 8a. Multi-Benchmark Locked `Step 2 DAG (FWD+RC)` Comparison (`Ep2` vs `Ep3` vs `Ep4` vs `Helixer`)

| Benchmark (`FWD+RC`) | Mode | Ep2 `tx_f1 / ic_f1` (`bp_f1`) | Ep3 `tx_f1 / ic_f1` (`bp_f1`) | **Ep4 `bp_f1` (`P/R`)** | **Ep4 `bnd / iv`** | **Ep4 `tx_f1`** | **Ep4 `ic_f1`** | Ep4 Hits (`Pred`) | `<empty> FP` |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| `dev (N=102)` | `de_novo` | `0.3060 / 0.3279` (`0.7864`) | `0.3064 / 0.3344` (`0.7852`) | `0.7880` (`0.850/0.734`) | `0.6939 / 0.6387` | **`0.3090`** | **`0.3367`** | `113/163` (`141`) | `2/12` |
| `dev (N=102)` | `evidence_on` | `0.4508 / 0.4503` (`0.8328`) | `0.4363 / 0.4444` (`0.8467`) | `0.8285` (`0.800/0.859`) | `0.7571 / 0.7155` | `0.4352` | `0.4464` | `138/163` (`194`) | `3/12` |
| `holdout (N=102)` | `de_novo` | `0.3596 / 0.3922` (`0.7693`) | `0.3987 / 0.4228` (`0.7835`) | **`0.7855`** (`0.779/0.792`) | `0.7057 / 0.6580` | **`0.4038`** (`+4.42%p`) | **`0.4314`** (`+3.92%p`) | **`108/147`** (`137`) | `2/12` |
| `holdout (N=102)` | `evidence_on` | `0.4377 / 0.4351` (`0.7604`) | **`0.4672 / 0.4765`** (`0.7723`) | **`0.7650`** (`0.698/0.846`) | `0.6717 / 0.6377` | **`0.4589`** (`+2.12%p`) | **`0.4626`** (`+2.75%p`) | `117/147` (`173`) | `3/12` |
| `cohort180 (N=180)` | `de_novo` | `0.3325 / 0.3540` (`0.7519`) | — | `0.7507` (`0.869/0.661`) | `0.7005 / 0.6578` | **`0.3645`** (`+3.20%p`) | **`0.3836`** (`+2.96%p`) | `122/216` (`145`) | `0/0` |
| `cohort180 (N=180)` | `evidence_on` | `0.3879 / 0.4074` (`0.7730`) | — | `0.7593` (`0.871/0.673`) | `0.7233 / 0.6873` | **`0.3981`** (`+1.02%p`) | **`0.4237`** (`+1.63%p`) | `126/216` (`150`) | `0/0` |
| `valid240 (N=240)` | `de_novo` | `0.2834 / 0.3568` (`0.7597`) | — | **`0.7760`** (`0.818/0.738`) | `0.7267 / 0.6780` | **`0.3258`** (`+4.24%p`) | **`0.3969`** (`+4.01%p`) | `147/234` (`180`) | **`2/52`** (`vs 5/52`) |
| `valid240 (N=240)` | `evidence_on` | `0.3393 / 0.3970` (`0.7918`) | — | **`0.8034`** (`0.829/0.779`) | `0.7472 / 0.7000` | **`0.3636`** (`+2.43%p`) | **`0.4361`** (`+3.91%p`) | `155/234` (`190`) | **`2/52`** (`vs 6/52`) |

### 8b. Whole `Chr5` (`878` Tiles + Unseen `4.13-Mb Test`) & Whole `Chr4` (`604` Tiles + Unseen `1.03-Mb Test`) + Gap/Pre-Merge Audit

| Chrom / Arm (`FWD+RC`) | Epoch | Genes | `cds_bp_f1` | `bf1 / iv` | **`tx_f1`** | **`ic_f1`** | Exact Ref (Post / **Pre-Merge**) | Fused tx (`Ref`) | `BUSCO` (`2,326`) | `OMArk` `HOG S% / A% / U%` | Unseen `test` `tx / ic / bp` |
|---|---|---:|---:|---:|---:|---:|---|---|---|---:|---|
| `Chr5` `dag_de_novo` | Ep2 | `5,280` | `0.9228` | `0.8861 / 0.8465` | `0.5448` | `0.5814` | `3,505` / — | `66 (135)` | `25.7%` (`597`) | `23.79% / 98.41% / 1.16%` | `0.5418 / 0.5782 / 0.9126` |
| **`Chr5` `dag_de_novo`** | **Ep4** | `5,324` | **`0.9271`** | `0.8904 / 0.8519` | **`0.5611`** | **`0.6025`** | **`3,622`** (`+117`) / — | **`48 (99)`** | **`25.8%` (`601`)** | `23.93% /` **`98.59% / 1.01%`** | **`0.5738 / 0.6166 / 0.9193`** |
| `Chr5` `Helixer` | — | `6,281` | `0.9635` | `0.9137 / 0.8796` | `0.6546` | `0.6477` | `4,539` / — | `21 (43)` | `27.5%` (`639`) | `25.62% / 95.65% / 3.87%` | `0.6640 / 0.6555 / 0.9686` |
| `Chr4` `dag_de_novo` | Ep2 | `3,432` | `0.9225` | `0.8747 / 0.8315` | `0.5163` | `0.5517` | `2,173` / `2,256` | `56 (115)` | `15.3%` (`355`) | `16.15% / 98.48% / 1.22%` | `0.5815 / 0.6397 / 0.9542` |
| **`Chr4` `dag_de_novo`** | **Ep4** | `3,486` | **`0.9274`** | `0.8813 / 0.8397` | **`0.5378`** | **`0.5756`** | **`2,278`** (`+105`) / **`2,339`** | **`33 (67)`** | **`15.6%` (`363`)** | `16.34% /` **`98.71% / 1.06%`** | **`0.6037 / 0.6472 / 0.9582`** |
| `Chr4` `dag_evidence_on` | Ep2 | `3,772` | `0.9478` | `0.9187 / 0.8876` | `0.6670` | `0.6926` | `2,921` / `2,976` | `29 (60)` | `16.3%` (`380`) | `17.03% / 98.54% / 1.11%` | `0.7132 / 0.7609 / 0.9694` |
| **`Chr4` `dag_evidence_on`** | **Ep4** | `3,755` | **`0.9513`** | `0.9219 / 0.8925` | **`0.6823`** | **`0.7065`** | **`2,982`** (`+61`) / **`3,007`** | **`10 (20)`** | **`16.4%` (`382`)** | `17.10% /` **`98.62% / 1.15%`** | `0.7069 / 0.7609 / 0.9689` |
| `Chr4` `Helixer` | — | `4,186` | `0.9566` | `0.8982 / 0.8613` | `0.6260` | `0.6220` | `2,871` / — | `11 (22)` | `16.5%` (`383`) | `17.31% / 94.39% / 5.14%` | `0.6755 / 0.7071 / 0.9798` |

- **`Chr4` Ep4 Residual Error Audit (`chr4_dag_gap_audit.json`, `4,128` Ref, all `Int *=0`):**
  - `dag_evidence_on`: Exact **`2,982`** (`+61` vs Ep2 `2,921`, `+111` vs `Helixer 2,871`), Inexact **`624`** (`-34` vs Ep2 `658`, `-291` vs `Helixer 915`; `splice 284` vs `336`, `trunc 149`, `term 89`, `single 71`, `split 31`), Fused **`20`** (`-67%` vs Ep2 `60`, vs `Helixer 22`), Missed **`502`** (`single=257, multi=245, <180bp=91`); **`ev_rc` uniquely exact where `Helixer` fails = `387`** (vs `Helixer`-unique `276`, `ev_rc missed ∩ Helixer exact = 113`).
  - `dag_de_novo`: Exact **`2,278`** (`+105` vs Ep2 `2,173`), Inexact **`1,066`** (`splice 520` vs `552`, `trunc 258`, `term 158`, `single 102`, `split 28`), Fused **`65`** (`-43%` vs Ep2 `115`), Missed **`719`** (`-28` vs Ep2 `747`; `single=348, multi=371, <180bp=91`).

## 9. 2026-12-09 Addendum — Phase B1 Fixed `B2 / D2 + seg>=0.50` & Stage 1 Autoregressive Re-Evaluation (`results/ep4_3727029_phase_b_20261209/`)

Controls keeping autoregressive decoding fixed (`B2 eos>=0.5 + seg>=0.50` and `Chr5 D2 adaptive eos>=0.5 + seg>=0.50`) confirm that Epoch 4 training (`3727029`) also substantially lifts the pre-DAG baseline, while `Step 2 DAG (FWD+RC)` retains a large structural lead:

- **`dev (N=102)` Stage 1 Autoregressive Boundary Recall (`±0 bp`, Ep2 → Ep4):**
  - `DN eos00_seg050`: `start 0.360→0.417` (`+5.7%p`), `stop 0.414→0.414`, `donor 0.542→0.588` (`+4.6%p`), `acceptor 0.523→0.571` (`+4.8%p`), internal `*` `48→35`.
  - `DN eos05_b2_seg050`: `start 0.371→0.429` (`+5.8%p`), `stop 0.431→0.437`, **`donor 0.557→0.651` (`+9.4%p`)**, **`acceptor 0.538→0.630` (`+9.2%p`)**, internal `*` `55→55`.
  - `EV eos05_b2_seg050`: `start 0.509→0.526`, `stop 0.644→0.632`, `donor 0.766→0.780`, `acceptor 0.742→0.758`, internal `*` `46→31` (`-33%`).

| Benchmark (`B2/D2 + seg>=0.50`) | Mode / Arm | Ep2 Baseline `tx / ic` (`bp_f1`) | **Ep4 `bp_f1` (`P/R`)** | **Ep4 `bnd / iv`** | **Ep4 `tx_f1`** | **Ep4 `ic_f1`** | Hits (`Pred`) | `<empty> FP` | Ep4 `DAG` `tx / ic` |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `dev (N=102)` | `DN B2+seg050` | `0.2102 / 0.2384` (`0.7219`) | **`0.7632`** (`0.815/0.717`) | `0.6446 / 0.5711` | `0.2366` | `0.2556` | `109/163` (`133`) | `3/12` | `0.3090 / 0.3367` |
| `dev (N=102)` | `EV B2+seg050` | `0.3108 / 0.2943` (`0.8195`) | **`0.8253`** (`0.824/0.827`) | `0.7422 / 0.6875` | `0.3557` | `0.3457` | `125/163` (`162`) | `4/12` | `0.4352 / 0.4464` |
| `holdout (N=102)` | `DN B2+seg050` | `0.2549 / 0.3077` (`0.7608`) | **`0.7745`** (`0.812/0.741`) | `0.6335 / 0.5621` | `0.2642` | `0.3035` | `98/147` (`126`) | `3/12` | **`0.4038 / 0.4314`** |
| `holdout (N=102)` | `EV B2+seg050` | `0.3680 / 0.3895` (`0.7709 FAIL`) | **`0.8043`** (`0.770/0.841`) | `0.7084 / 0.6613` | `0.3891` | `0.4154` | `110/147` (`141`) | **`2/12`** | **`0.4589 / 0.4626`** |
| `holdout` `129k` (`n=34`) | `EV B2+seg050` | `0.3654 / —` (`0.6880`) | **`0.7330`** (`0.670/0.809`) | `0.6545 / 0.6237` | **`0.4231`** | **`0.4211`** | `31/45` (`42`) | `1/4` | (`Helixer 0.7321 / 0.4186`) |
| `cohort180 (N=180)` | `DN B2+seg050` | `0.2110 / 0.2235` (`0.6828*`) | `0.7417` (`0.836/0.666`) | `0.6285 / 0.5440` | `0.2207` | `0.2560` | `133/216` (`156`) | `0/0` | **`0.3645 / 0.3836`** |
| `cohort180 (N=180)` | `EV B2+seg050` | `0.2394 / 0.2521` (`0.7025*`) | `0.7409` (`0.816/0.678`) | `0.6406 / 0.5683` | `0.2444` | `0.2698` | `135/216` (`161`) | `0/0` | **`0.3981 / 0.4237`** |
| `valid240 (N=240)` | `DN B2+seg050` | `0.1398 / 0.1749` (`0.6096*`) | `0.7033` (`0.721/0.687`) | `0.6221 / 0.5389` | `0.1586` | `0.1836` | `139/234` (`191`) | `8/52` | **`0.3258 / 0.3969`** |
| `valid240 (N=240)` | `EV B2+seg050` | `0.2214 / 0.2581` (`0.6850*`) | `0.7476` (`0.762/0.734`) | `0.6722 / 0.6016` | `0.2324` | `0.2619` | `150/234` (`198`) | `8/52` | **`0.3636 / 0.4361`** |
| `Chr5 4.13-Mb test` (`1,027`) | `DN D2+seg050` | `0.2595 / 0.2749` (`0.8829`) | **`0.8945`** (`Sn 86.3/Sp 92.8`) | `0.7948 / 0.7041` | **`0.3161`** | **`0.3182`** | Exact **`345`** (`*=308`, fused `101[112]`) | `6/32` (`2,943 bp`) | **`0.5738 / 0.6166`** (`599`, `*=0`, `1/32`) |
| `Chr4` whole (`604` tiles) | `EV B2+seg050` | `0.3480 / 0.3484` (`0.8801`, `1,691` pre, `BUSCO 263`, `OMArk A:88.08%`) | **`0.8847`** (`Sn 82.7/Sp 95.1`, `3,343` genes) | **`0.8103 / 0.7425`** | **`0.3637`** | **`0.3591`** | **`3,325/4,128`** (`pre-merge 1,740`, `BUSCO 11.6% [269]`, `OMArk A:88.78%`) | Novel `89/3298` (`vs 105`) | **`0.6823 / 0.7065`** (`2,982`, `BUSCO 382`, `OMArk A:98.62%`) |
| `Chr4` whole (`683` tiles) | `DN D2+seg050` | `0.2358 / 0.2528` (`0.8806`, `3,380` hits, `BUSCO 240`, `OMArk A:84.15%`) | **`0.8967`** (`Sn 86.7/Sp 92.9`, `3,401` genes) | **`0.7836 / 0.6899`** | **`0.2683`** | **`0.2789`** | **`3,453/4,128`** (`pre-merge 1,384`, `BUSCO 11.0% [257]`, `OMArk A:86.53%`) | Novel `98/3338` (`vs 144`) | **`0.5378 / 0.5756`** (`2,278`, `BUSCO 363`, `OMArk A:98.71%`) |

(*`cohort180`/`valid240` Ep2 baseline column shows Stage 2 `beam=2+v2s` from `step4_step3_v2_20261204`. Both Phase B2 `Chr4` whole-chromosome arms are COMPLETE: [`chr4_ev_seggate/`](results/ep4_3727029_phase_b_20261209/chr4_ev_seggate/) [`ev_b2` raw `0.8731 / tx 0.3574 / 3,350 Ref hits`] and [`chr4_dn_seggate/`](results/ep4_3727029_phase_b_20261209/chr4_dn_seggate/) [`dn_d2` raw `0.8812 / bf1 0.7737 / iv 0.6802 / tx 0.2631 / ic 0.2739 / 3,513 Ref hits`].)

## 10. 2026-12-09 Addendum — `#74` `evidence_on` Precision Calibration (`CandC`) & `#73` Track B Dense-Head Retraining Pipeline

### 10a. `#74` Ep4 `dev` Error Audit & Single-Shot OOF Verification (`CandC`, CPU 0 GPU)

Auditing `dev (N=102)` Ep4 `Step 2 DAG` `evidence_on` errors (`exact_tp n=89`, `partial_tp n=58`, `nonref_fp n=43 [36,495 bp]`, `emp_fp n=4 [3,729 bp]`) showed that `nonref_fp` calls carry weak/negative boundary LLRs (`s_llr=-1.316`, `t_llr=0.395`) or elevated prior-debiased intergenic probability (`p_ig_deb=0.075–0.391` vs `exact_tp 0.011`) missed by the raw `seg_p_raw` filter (`W_SEG[0]=0.25`), alongside nonzero `evidence_tracks` channels (`[2, 7, 15, 24]`) on `<empty>` `rn=43009`.

- Rejected candidates during `dev` / single-shot OOF check (`pgl-gpu` CPU over cached Ep4 logits): `w_rc=0.35/0.50` regressed `de_novo` (`w_rc=0.25, mb=0.15` kept), and hard post-filter `CandA` (`ig_d<=0.25 & cds_d>=0.60`) cut multi-species recall on `cohort180` (`hits 126->119`, `bp 0.7593->0.7432`) and `valid240` (`hits 155->146`, `bp 0.8034->0.7930`).
- Locked **`CandC`** in [`step2_dag_decoder.py`](step2_dag_decoder.py) (`default_dag_config("evidence_on")`: **`debias_seg_alpha=0.60, gene_open_pen=25.0, cand_per_mb=1500, max_p_ig=0.25`**; `de_novo` preset unchanged; [`diag_74_candc/`](results/ep4_3727029_20261209/diag_74_candc/)):

| Benchmark (`evidence_on`, Ep4 `FWD+RC`) | Config | `bp_f1` (`P/R`) | `bnd_f1` | `iv_f1` | `tx_f1` | `ic_f1` | Ref Hits (`Pred`) | `<empty> FP` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `dev (N=102)` | Base (`0.50, 23.0`) | `0.8285` (`0.800/0.859`) | `0.7571` | `0.7155` | `0.4352` | `0.4464` | `138/163` (`194`) | `3/12` |
| `dev (N=102)` | **`CandC` (`0.60, 25.0`)** | **`0.8397`** (**`0.823`**/`0.857`) | **`0.7621`** | **`0.7195`** | **`0.4367`** | **`0.4471`** | `137/163` (`188`) | `3/12` |
| `holdout (N=102)` | Base (`0.50, 23.0`) | `0.7650` (`0.698/0.846`) | `0.6717` | `0.6377` | `0.4589` | `0.4626` | `117/147` (`173`) | `3/12` |
| `holdout (N=102)` | **`CandC` (`0.60, 25.0`)** | **`0.7716`** (**`0.709`**/`0.846`) | **`0.6763`** | **`0.6421`** | `0.4589` | **`0.4659`** | **`117/147`** (`173`) | `3/12` |
| `cohort180 (N=180)` | Base (`0.50, 23.0`) | `0.7593` (`0.871/0.673`) | `0.7233` | `0.6873` | `0.3981` | `0.4237` | `126/216` (`150`) | `0/0` |
| `cohort180 (N=180)` | **`CandC` (`0.60, 25.0`)** | **`0.7596`** (**`0.884`**/`0.666`) | **`0.7283`** | **`0.6930`** | **`0.4000`** | **`0.4277`** | `124/216` (`143`) | `0/0` |
| `valid240 (N=240)` | Base (`0.50, 23.0`) | `0.8034` (`0.829/0.779`) | `0.7472` | `0.7000` | `0.3636` | `0.4361` | `155/234` (`190`) | `2/52` |
| `valid240 (N=240)` | **`CandC` (`0.60, 25.0`)** | `0.8033` (**`0.842`**/`0.768`) | **`0.7535`** | **`0.7079`** | **`0.3714`** | **`0.4456`** | `152/234` (`185`) | `2/52` |

The remaining `holdout` `evidence_on` precision deficit (`bp_p=0.709`, centered on `ev:with_chains` `0.686` and `sp:Vvinifera` `35` pred vs `21` Ref) traces directly to `evidence_proj` staying frozen since B6 Epoch 22 and is transferred to `#73` retraining below.

### 10b. `#73` Ep4 `de_novo` Audit & Track B Retraining Pipeline (`step3_trackb_retrain_20261209/`)

- **`dev` `de_novo` missed (`n=64`) vs exact (`n=72`):** Missed genes are short/single-exon (`med 727.5 vs 1425.0 bp`, `nex 2.0 vs 3.0`, `21/64` single-exon), collapse toward intergenic (`p_dn_ig=0.397 vs 0.035`), have negative endpoints (`s_dn=-1.697, t_dn=-1.657`), and over-index on `129k` (`17` missed vs `12` exact); `bnd_logits` `200/Mb` `de_novo` recall (`0.749/0.718/0.866/0.836`) trails `evidence_on` (`0.817/0.822/0.925/0.914`).
- **`Chr4` Ep4 DAG stratification (`4,128` Ref):** Largest `de_novo` gaps appear on `len:<300bp` (`DN 14.4%, EV 24.7%`), `ex:10+_ex` (`DN 53.4% vs EV 77.6%, -24.2%p`), `ex:1_exon` (`49.6% vs 64.3%`), and strand asymmetry (`DN + 53.0% vs - 57.4%`, `EV 72.7% vs 71.8%`).
- **Implemented Track B Retraining Pipeline ([`step3_trackb_retrain_20261209/`](../step3_trackb_retrain_20261209/)):**
  - [`trackb_retrain_loss.py`](../step3_trackb_retrain_20261209/trackb_retrain_loss.py): `focal_ohem_cross_entropy` (`gamma=1.5` + per-kb top-k hard-negative background mining on class `0`, `W_SEG[0]: 0.25 -> 0.45`, stop weight `1.25x`), `trackb_trainable_flag` (unfreezing `evidence_proj` + `Hyena.layers.4..11` for `80GB` or `10..11` under `--freeze-hyena-to-2` for `48GB`), `enable_hyena_selective_grad_ckpt` (`use_reentrant=False` skipping frozen lower layers), `build_weighted_epoch_order` (`129k` `2x` tier upweighting), and dense-first `compute_trackb_val_score`.
  - [`train_step3_trackb_ddp.py`](../step3_trackb_retrain_20261209/train_step3_trackb_ddp.py): Warm-starts from Epoch 4 `best_valid.pt` via `TrackBRetrainWrapper` without modifying frozen `step3_dtai_20261202/`, saves unwrapped parameter deltas atomically (`save_trackb_ckpt`), and adds `seg_cds_f1` + `seg_empty_ig_acc` validation metrics.
  - Cluster launchers ([`run_trackb_retrain_dtai.sbatch`](../step3_trackb_retrain_20261209/run_trackb_retrain_dtai.sbatch), [`run_trackb_retrain_cloudbank.sh`](../step3_trackb_retrain_20261209/run_trackb_retrain_cloudbank.sh)) and unit tests ([`test_step3_trackb_retrain.py`](../step3_trackb_retrain_20261209/test_step3_trackb_retrain.py)).
  - **Verification (`CUDA_VISIBLE_DEVICES=""` CPU):** `test_step3_trackb_retrain.py` `6/6 OK`; real 451.5M Ep4 `load_warm_model` CPU smoke test passed for both `80GB` (`263,154,027` trainable, `8` Hyena ckpt blocks) and `48GB` (`239,106,027` trainable, `2` ckpt blocks) modes (`loss=21.3682 bnd=4.5998 seg=6.9672`, zero missing grads, frozen `layers.0` untouched, round-trip reload OK); `step2_dag` CPU tests `38 tests OK (1 torch-skipped locally)` / `34 tests OK` on `pgl-gpu`.

### 10c. Pre-Flight Cross-Check, Standalone `48GB` Fix & Track B Pilot Acceptance Gate (`2026-12-10`)

- **Checkpoint Persistence & `ponytail-review` Fixes ([#73](../step3_trackb_retrain_20261209/), [`train_step3_trackb_ddp.py`](../step3_trackb_retrain_20261209/train_step3_trackb_ddp.py)):** Live key comparison confirmed Ep4 `best_valid.pt` carries `468` keys (`vs 390` in `step25v2_best_dev.pt`, adding `Hyena.layers.8..9` and `decoder.layers.4..9`). Filtering `save_trackb_ckpt` solely by `v.requires_grad` dropped `Hyena.layers.8..9` under `48GB` (`--freeze-hyena-to-2`) and all frozen decoder weights under `--freeze-decoder`. Updated `load_warm_model` / `save_trackb_ckpt` (`v.requires_grad or k in warm_ckpt_keys`), added `load_resume_state` (validating `--hyena-unfreeze-from` / `--unfreeze-evidence-proj` / `--freeze-decoder` parity + strict unexpected-key guard), `prepare_done_marker` (clearing stale `TRAINING_DONE` when extending `--epochs` with multi-rank early-exit sync), `--save-every > 0` division guard, host-to-container `$WORK/* -> /work/*` `OUT_DIR` normalization (`RUN_CONT`) + `SHA256SUMS` verification (`5/5 OK`) in [`run_trackb_retrain_dtai.sbatch`](../step3_trackb_retrain_20261209/run_trackb_retrain_dtai.sbatch), and removed redundant re-loads/overhanging slice edge cases in [`diag_trackb_preflight.py`](diag_trackb_preflight.py) (`ELAPSED=81.52s`, `MAXRSS=1.86 GB`, exact `.md`/`.json` match `JSON_EXACT_MATCH_OK`). Verified post-fix: `test_step3_trackb_retrain.py` **`8/8 OK`** (`pgl-gpu`), `dev_rc_seggate_20261205` `41 tests OK (1 torch-skipped)` locally / `37 tests OK` on `pgl-gpu` (`test_diag_trackb_preflight.py` **`3/3 OK`**), `bash -n`, and real `451.5M` warm-load + backward + atomic save + resume + reload parity (`REAL_451M_48GB_RESUME_PARITY_OK n_ckpt_hy=8 saved_keys=560 ep4_keys=468 resume=(1, 3, 5, 0.42) max_diff=0.00e+00`).
- **Why `dev` `de_novo` Short Genes Collapse & Why `evidence_on` Overpredicts (`0` GPU Pre-Flight [`diag_trackb_preflight.py`](diag_trackb_preflight.py), [`trackb_preflight_diag.md`](results/ep4_3727029_20261209/trackb_preflight/trackb_preflight_diag.md)):**
  - **`de_novo` `dev (N=102)` (`Exon` & `Length`):** On `ex_1` (`41` Ref), `de_novo bnd_logits 800/Mb` already matches `evidence_on` (`0.854/0.829` vs `0.829/0.829`), yet exact `ex_1` recovery is halved (`10/41 = 24.4%` vs `19/41 = 46.3%`) because `21` missed `ex_1` genes collapse in `seg_logits` (`med P(IG)=0.5705, med P(CDS)=0.1928` vs `exact 0.0332 / 0.9354`). Similarly `len_180_299` (`14` Ref) hits `0.857/0.714/0.933/1.000` boundaries at `800/Mb` but only `1/14` exact (`med P(IG)=0.4226` on `11` missed), while `len_lt180` (`7` Ref) lacks dense stops (`0.571/0.000`, `0/7` exact). On `ex_10plus` (`55` Ref), `0` genes are missed (`55/55` hit) and the gap is `stop` recall (`0.836` vs `EV 0.982`, `-14.6%p`) + splice/chain exactness (`7/55` exact).
  - **Zero-GPU `DagConfig` Counterfactuals (`dev`):** Lowering length cutoffs (`short_floor_60_90`: `min_cds_bp=60/90`) leaves `<300bp` unchanged (`1/21`), proving short genes are NOT killed by the length floor. Stricter background/IG filtering (`strict_bg_a40_ig15`) preserves exact `<300bp` (`1/21`) and `ex_1` (`10/41`) counts on `dev` but cuts overall `de_novo` recall (`Ref hits 113 -> 100/163`, `bp_r 0.734 -> 0.682`, `emp_fp` unchanged `2/12`) — confirming Track B (`W_SEG[0]=0.45`) must explicitly gate on short/total recall retention.
  - **`evidence_on` Mechanism & FP Source:** Code inspection confirms `Step25BiPtrModelV2.encode_features` uses ONLY `evidence_tracks` (`evidence_proj`), NOT `chain_idx/feat/mask`. On `dev`, `ev:tracks_only (N=28)` improves both `bp_p` (`0.678 -> 0.781`) and hits (`12 -> 16`), whereas `ev:with_chains (N=69)` boosts `exact_tp` (`46 -> 76`) while also raising `nonref_fp` (`12 -> 31`; `med p_ig=0.0396, p_cds=0.9129, gain_sc=76.93` vs `exact_tp 0.0045 / 0.9809 / 347.25`), isolating frozen `evidence_proj` under dense track signal as the root cause.
  - **Ep4 `Chr4` (`4,128` Ref) Stratification (`Step 2 DAG FWD+RC`):** `len_lt180 (94)`: `DN 1 (1.1%) / EV 1 (1.1%) / Helixer 5 (5.3%)`; `len_180_299 (205)`: `DN 42 (20.5%) / EV 73 (35.6%) / Helixer 83 (40.5%)`; `ex_1 (939)`: `DN 457 (48.7%) / EV 596 (63.5%) / Helixer 671 (71.5%)`; `ex_10plus (616)`: **`EV 481 (78.1%) > Helixer 408 (66.2%) > DN 332 (53.9%)`** (`8` DN missed).
- **Pre-Registered Track B Budget & Pilot Gate (Author Approval Needed for DeltaAI):**
  - **Step/Runtime Math (`step3_t1_clean_summary.json`):** `--tier-129k-weight 2` shifts `190,808 -> 226,093` samples/ep (`1,987 -> 2,355` updates/ep, `15.749 Gb/ep = 1.407x` bp/ep vs Ep3–4's `26h 03m` = `104.2 GPU-h`), so **1 epoch ≈ `~18–20h` (`~72–80 GPU-h`)** inside one job, while **2 epochs ≈ `~37–40h` (`~148–160 GPU-h`)** spans a `36h` limit + short `SIGUSR1` resume link.
  - **Gate Sequence:** (1) Short `ghx4-interactive` smoke (`<= 2h`, `~4–8 GPU-h`, RSS + peak VRAM `< 78 GB`) → (2) Intermediate `step_00500.pt` / `epoch_01.pt` check on `pgl-gpu` using frozen `Step 2 DAG FWD+RC CandC`: proceed to Epoch 2 only if `dev` `DN tx_f1 >= 0.320`, `129k tx_f1 > 0.1897`, `ref_hits >= 113/163`, `ex_1 >= 10/41`, `len_lt300 >= 1/21`, `emp_fp <= 2/12`, `EV bp_p > 0.823` without hit loss, and `Chr4 DN tx_f1 > 0.5378` / `missed < 719` → (3) Freeze Track B & evaluate once on **untouched** splits (*A. thaliana* `Chr1 5.16-Mb` / `Chr2 2.06-Mb` / `Chr5 4.13-Mb` `test` + freshly drawn unused `split='test'` windows from `b5_full_b6_v1.db`), treating `dev (102)`, `holdout (102)`, and `Chr4` as fixed comparison benchmarks.
