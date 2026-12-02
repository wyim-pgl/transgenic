# B6 low-digit arm: 4-epoch continuation from epoch 22 (design draft, 2026-12-01, NOT approved)

Status: draft for review by Codex and Fable. Nothing is implemented, nothing is submitted. GPU jobs need the author's
explicit confirmation with GPU-h stated (CLAUDE.md "GPU"). Author instruction 12-01: "4에포크 이어 학습" (continue for
4 epochs), then "codex랑 fable 에게 검사" (have Codex and Fable check it).

## 1. Why
- B6 finished at epoch 22 (TRAINING_DONE; released checkpoint epoch 22, decoder P, refinement v2s).
- Teacher-forced accuracy of the **last digit** of coordinates the model has not yet seen in the sequence ("novel"):
  about 0.10 (chance) at epochs 8 / 12 / 16; epoch 20 train 0.125, valid 0.138; epoch 22 train 0.119 (95 % CI
  0.098–0.142), valid 0.138 (0.111–0.168). Tens digit ≈ 0.42, hundreds ≈ 0.78; repeated coordinates are copied at 1.000.
- So base-level boundaries are not learned; the v2s post-hoc refinement compensates (valid boundary recall 0.016 → 0.528).
- Question for this arm: does putting more loss weight on the low-order coordinate digits move last-digit accuracy
  within 4 epochs, without hurting the gene-structure output?

## 2. Facts read from the code (DeltaAI `repo_b6_a2_a4b37ca`, copies of the files used for this draft are in the
session scratchpad; line numbers are of that snapshot)
- Loss (`src/transgenic/model/modeling_HyenaTransgenic.py` ≈ 980–993): `nn.CrossEntropyLoss(weight=weight,
  ignore_index=-100)` with **per-class** weights: `</s>` 5.0, `>` 4.0, `;` 3.0, `<iso>` 3.0, feature-name tokens
  22–271 2.0, everything else (including digit tokens) 1.0. A "digit:structure ratio penalty" block follows; whether it
  is active under the B6 config ("Loss = L_GSF only (A50.2)") has **not** been checked.
- Digit tokens are shared by all digit positions, so a per-class weight cannot single out the last digit. A per-token
  weight (by position of the digit inside its number) is needed.
- LR (`train/train_HyenaTransgenic_B6.py` 474–478): `get_linear_schedule_with_warmup(optimizer, 5 % warm-up, t_total =
  steps_per_epoch × max_epochs)`, peak 5e-5. At update 42,440 the logged LR was 3.1e-6; at the end of epoch 22 it is
  ≈ 0. **A continuation therefore cannot reuse the schedule: the LR for the extra epochs is a new design choice.**
- The run directory is finished (`TRAINING_DONE`), `MAX_EPOCHS = 22` in `b6_runtime.py`, and a bridged run "only
  continues" by `--resume auto`. A continuation needs a **new run directory** started from the epoch-22 weights and a
  code path that does not exist yet.
- Measured cost: 4 epochs = 45.35 h on 4 GPUs = 181.4 GPU-h (job 3613806), inside one 48 h ghx4 link.
- Account balance 530 GPU-h (12-01).

## 3. Proposed design
Two new runs, identical except for the loss weights, both started from B6 `epoch_22` (model sha256 da780969…):

| Run | Loss | Purpose |
|---|---|---|
| **K** (control) | unchanged | measures what 4 more epochs with the restarted LR do by themselves |
| **W** (weighted) | unchanged class weights × per-token digit-position weight | the arm |

Without K, a change in W cannot be separated from "more training" and "LR restart".

### 3.1 Start state and schedule (same for K and W)
- Model weights from `epoch_22`. Optimizer state (AdamW moments) restored from the epoch-22 state.
- New LR schedule over exactly 4 epochs (8,198 optimizer updates): linear warm-up over the first 2 % of updates to a
  peak of **1e-5** (20 % of the original peak), then linear decay to 0.
  - Alternatives: peak 5e-6 (gentler, smaller effect expected), constant 1e-5 (no decay).
- Data: the same corpus, evidence ON, same sampler; epoch seeds continue as epochs 23–26, so K and W see the same
  samples in the same order (to be verified by the `data_order_first1000_sha256` lines).
- No early stop: fixed 4 epochs. A checkpoint is kept at each epoch end.

### 3.2 Per-token digit weight (W only)
- For every coordinate number in the target, by position from the end: last digit × **4**, tens × **3**,
  hundreds × **2**; all other tokens × 1. The per-token weight multiplies the existing class weight.
- Normalisation: the loss stays a weighted mean (sum of weighted token losses / sum of weights), as
  `CrossEntropyLoss(weight=…)` does now. So the weights shift emphasis between tokens and do not scale the gradient
  as a whole.
- All coordinates are weighted, repeated ones too (they are already copied at 1.000, so their loss is near zero).
- Reported validation loss: for both runs the **unweighted-by-position** loss (today's definition) is logged, so the
  two runs and epochs 1–22 stay comparable; W also logs its training objective.

### 3.3 Code
- Implemented behind an explicit option that is off by default; with the option off the code path must give the same
  result as `a4b37ca` (test first, failing on the base; full-suite FAILED/ERROR set compared base vs new).
- New start mode "fork from a finished run's epoch checkpoint into a fresh run directory with a new schedule", with
  its own identity record (source run, checkpoint hashes, schedule, weights) and refusal rules; the existing bridge and
  resume paths are not edited.
- Independent Codex review of each commit; deployed as a new read-only snapshot on DeltaAI; a short GPU smoke on
  `ghx4-interactive` (host RSS, GPU peak, a few updates, loss values of K and W on the same batch) before the links.

### 3.4 Evaluation (registered before any output of K or W)
- Primary: novel-coordinate last-digit accuracy, teacher forced (`tf_digits.py`, unchanged), **W epoch 4 vs K epoch 4**
  on the same coordinates: paired comparison (McNemar exact test on per-coordinate hit / miss), train and valid
  separately; "W better" only if p < 0.05 and W > K in both splits.
  - The 36 train/valid windows give 850 / 610 novel coordinates. A larger window set for this measurement (it is cheap,
    no decoding) would give more power; this is an open choice (section 5).
- Guard rails (W must not be worse than K): registered decode audit on the 60 windows (PARITY, non-empty-valid count,
  control positives, CDS bp precision / recall), boundary recall before refinement, unweighted validation loss.
- Secondary: tens and hundreds digit accuracy; boundary recall after v2s.
- The 60 windows would be used for the sixth time and the decoder / refinement were chosen on them; this is stated in
  the registration. The released checkpoint stays epoch 22 unless the author decides otherwise.

### 3.5 Budget and time
- 2 runs × 181 GPU-h ≈ 363 GPU-h, plus a smoke ≈ 8 GPU-h → ≈ 371 of the 530 GPU-h balance; ≈ 159 would remain.
  Each run is one 48 h link (cap 192 GPU-h each, 384 total).
- This leaves no room for the C2 continuation (≈ 640 GPU-h) without a new allocation.
- Calendar: design + implementation + tests + reviews 2–4 days; queue ≈ 2 days per submission (both links can be
  queued together); training ≈ 45 h each; evaluation ≈ 1 day. About 1.5–2 weeks.

## 4. Risks and limits
- 4 epochs may be too short: the last digit took 20 epochs to leave chance. A null result would not separate "wrong
  method" from "too short".
- The LR restart changes the model by itself; K controls for it but both runs may drift from epoch 22 on the guard
  rails.
- Weights 4 / 3 / 2 and the peak LR are not tuned; there is budget for one setting only.
- The digit measurement is teacher forced; a gain there may not carry over to free decoding (hence boundary recall
  before refinement as a guard rail / secondary).
- If the last digit is limited by input resolution rather than by the loss (the encoder downsamples the sequence), no
  loss weighting can fix it. This has **not** been checked and would be worth checking before spending GPU-h.

## 5. Open decisions (author)
1. Control run K: yes (recommended, ≈ 363 GPU-h total) or W only (≈ 181 GPU-h, result not interpretable alone).
2. Peak LR: 1e-5 (recommended) / 5e-6 / other.
3. Digit weights: 4 / 3 / 2 (recommended) / other.
4. Digit evaluation set: the 36 windows as before, or a larger registered set.
5. Priority against the C2 continuation, given the balance.

## 6. Reviews (2026-12-01): Codex REVISE (9 findings), Fable REVISE (9 findings). Design NOT to be run as written.
Corrections to section 2 (both reviewers read commit a4b37ca):
- Production B6 uses `B6TransgenicForConditionalGeneration` (`modeling_b6.py`, loss `b5_gsf_loss`), not the forward I
  cited. Same class weights. The digit:structure ratio penalty **is** added to the reported loss (including the
  validation loss used by the stop rule) but has zero gradient (argmax counts under no_grad).
- 4 epochs = 8,199 optimizer updates (not 8,198). The scheduler ticks 4 times per update (world size 4): a new schedule
  must be sized in ticks, or it ends after one epoch.
- `epoch_22` holds 12 pending micro-batch gradients per rank; a fork must clear them in both arms.
- `max_epochs` 22 is pinned by `B6_CONFIG_REQUIRED` and the memory-gate certificate hashes the config: a fork must
  carry its schedule outside the config.
- Encoder resolution is **not** a hard limit: one vector per 6 bases from learned strided convolutions over per-base
  states with positions; the offset inside a bin is representable. Whether epoch 22 retains it is unverified.
- `tf_digits.py` verifies checkpoints against the registered epoch 3–22 table and would reject a forked run.

Design defects:
- No evidence that loss weight is the limit (Fable 1). The public model reaches 0.80 without position weights; CE
  already gives an at-chance token the largest loss.
- Weighted-mean normalisation: last digit ≈ ×2.7, every structure token ≈ ×0.67 (Fable 5; Codex 6: relative emphasis
  kept, gradient norm changes).
- Peak 1e-5 decaying over 4 epochs repeats the LR profile of epochs 19–22, where the last digit hardly moved
  (Fable 4). 2 % warm-up is shorter than the AdamW second-moment adaptation under a changed loss (Fable 6).
- Power: both-splits McNemar detects a gain only from about +0.06 (Fable 3); about 12 % power for +0.02 (Codex 7).
  Coordinates are clustered in 24 / 12 windows; epoch-to-epoch movement is already ±0.02.
- Open choices after results: hit definition, pairing key, sidedness, guard-rail margins, which epoch, multiplicity,
  the action each outcome triggers (Codex 8, Fable 8).
- Budget margin: 159 GPU-h left cannot cover one failed 181 GPU-h link (Fable 9).

No-training diagnostics proposed before any GPU-h:
- Codex: a motif rule on the raw DNA (AG/AC before starts, GT/CT after ends, gold prefix given) gets the last digit
  right 51.8 % (train) / 52.1 % (valid): the information is in the input. Next: epoch-22 inference with true vs
  shuffled DNA, comparing the true-digit log-probability by locus.
- Fable: stratified re-analysis of `e22.records.jsonl`; frozen-encoder probe for offset-in-bin and coordinate mod 10;
  epoch 22 on 6,144 bp single-gene crops (the public model's setting); a small overfit test of K vs W on the workstation.

## 7. Post hoc re-analysis of the existing epoch-22 records (2026-12-01, CPU, exploratory, not registered)
`a2/tf_digits_e22_20261130/e22.records.jsonl`, novel coordinates (train 850 / valid 610):

| digit from the end | accuracy train / valid | mean −ln p(true), nats | share of the digit loss |
|---|---|---|---|
| 1 (last) | 0.119 / 0.138 | 2.26 / 2.26 (ln 10 = 2.30) | 0.50 / 0.49 |
| 2 (tens) | 0.416 / 0.423 | 1.50 / 1.55 | 0.33 / 0.34 |
| 3 (hundreds) | 0.791 / 0.774 | 0.57 / 0.58 | 0.13 / 0.13 |
| 4 | 0.944 / 0.946 | 0.15 / 0.16 | 0.03 / 0.03 |
| 5 | 0.992 / 0.990 | 0.02 / 0.04 | 0.00 / 0.01 |

- The last digit already carries half of the coordinate-digit loss and the last two digits 83 %. Copied coordinates
  contribute about 1 % of the novel-digit loss.
- Last-digit accuracy does not depend on the tens digit being right: train 0.121 (tens hit, n 354) vs 0.117 (miss,
  n 496); valid 0.136 vs 0.139. Even where the model is within the right ten bases, the last digit is at chance.
- The predicted last digit is 0 or 9 in 56 % (train 476/850) and 59 % (valid 357/610) of cases; the true digits are
  spread evenly. The model outputs a fixed guess rather than a position-dependent one.
- Reading: more weight on a token whose loss is already the largest and whose output is a constant guess is unlikely
  to help; the open question is whether the decoder receives or uses base-level position at all.
