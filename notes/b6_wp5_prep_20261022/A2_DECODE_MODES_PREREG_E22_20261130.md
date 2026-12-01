# A2 decode modes, boundary refinement and digit accuracy: registration before epoch-22 outputs (2026-11-30, revision 1)

**Status.** Written after the final training link (DeltaAI job 3672189, epochs 21–22) ended and was
verified from its payload (11-30). No epoch-21 or epoch-22 checkpoint has been fetched to pgl-gpu, and no probe, decode,
audit, refinement or digit measurement has been run on one. The registration hash and timestamp are recorded in
PROGRESS.md at fixing time, and that record is made before the fetch starts (step 1b below). Codex review: round 1
REVISE (6 findings: fixing record not a stated prerequisite of the fetch; evidence-validation loss and best_epoch missing
from the disclosure; "prospective" in the script header; failure-handling text did not match the script's precondition
exits; relative paths in the section C command; "at chance" wording), all addressed; round 2 REVISE (2 text findings:
"before any epoch-22 output" was inexact because test logs are written first; the section C command lacked the
interpreter), both addressed; round 3 APPROVE (no finding). After the approval only this status paragraph and the
title were edited (the word DRAFT removed, round 3 recorded). Run script `a2_e22_prep/run_e22_B6.sh` sha256
722b1cf5dcce6947b83ef5e7e48d273f6844af45d838fd80808950fa5f2c7cdb.

**What is known at writing (disclosure).**
- Every epoch-8, 12, 16 and 20 result. Epoch 20 (registration b13ec877…, run 11-20): PARITY_OK 60/60; P non-empty-valid
  47/48, controls 0; valid CDS bp precision/recall 0.831/0.857; R′ = R2 differ from P on one train window; v2 and v2s
  better than v1 in both splits; novel last digit train 106/850 = 0.125 (95 % CI 0.103–0.149), valid 84/610 = 0.138
  (0.111–0.168), "above chance" in both.
- Author decisions of 2026-11-20, made on the epoch-20 results: production decoder P; boundary refinement v2s adopted.
- Training metrics of epochs 21 and 22, read from the payload log on 11-30: de novo validation loss 0.48588 and 0.48567
  (epoch 20: 0.48729); evidence validation loss 0.47336 and 0.47312; train loss 0.4417 and 0.4377. The stopper records
  best_epoch 22: the checkpoint evaluated here already has the lowest de novo validation loss of the run. All of this is
  known before this registration is fixed.
- Epoch 22 reuses the same 60 windows for the fifth time (epochs 8, 12, 16, 20, 22). It tests persistence as the model
  changes. It is not independent confirmation; the valid split is not a strict holdout. The decoder and the refinement
  rule were chosen by the author on these same windows at epoch 20, so agreement at epoch 22 does not validate that
  choice independently.

## A. Decode modes (P, R′, R2)

Every definition of `A2_DECODE_MODES_PREREG_E12_20261102.md` revision 2 (sha256
8f27c5116a60d281ca736f2cdb07b17de8954a56b051e27f6a571498e8013073) applies **unchanged**, as at epochs 16 and 20
(`A2_DECODE_MODES_PREREG_E20_20261116.md` revision 1, sha256
b13ec8770890c5c8b7d1e18194bf0edce1ae6ce1207e245043218d1d8f47fcf1), except the substitutions below. No threshold, mode
or metric is added, removed or tuned after epoch 20. P is the production decoder (author, 11-20); R′ and R2 are still
computed and reported, as in every earlier epoch.

### Substitutions
- **Checkpoint:** B6 `epoch_22` (global step 45,094, pending_micro 12, no stage stop) of `runs/b6_a2_bridge/B6`, with
  its companion `step_45094`. This is the end of the planned run (max_epochs 22). Accepted only if job 3672189 ended with
  sacct batch step COMPLETED 0:0, its payload log reports "final link verified", `TRAINING_DONE` exists, and the
  runner_v2 fetch verifies the hashes. (The first three were observed on 11-30; the fetch has not been run.) If epoch 22
  is unavailable, no other epoch substitutes; the report says "epoch 22 unavailable".
- **Epochs fetched and probed:** 21 and 22 (global steps 43,044 / 45,094) with the same runner_v2
  (`fetch_a2_ckpts.sh`, `run_a2_probe_epochs.sh`, SHA256SUMS checked before use), into `a2/ckpt_e22/B6`. Only epoch 22
  enters the audit.
- **Cohort:** unchanged, `COHORT_E12.json` (sha256 bd2a64d6…); input-batch digests must match for every window.
- **Parity:** every P must equal the runner_v2 epoch-22 txnum-v1 production decode token for token, all 60 windows.
- **Comparisons:**
  - each mode against P at epoch 22 (per-window transitions with locus_id);
  - P at epoch 22 against P at epoch 20 (`run_e20_20261116/audit/summary.json`, sha256
    c2fc205ed520a85f522bdf980dad5a906c685dc4162998d80e0ffda66217323e), reported separately as the training effect.
    Epochs 8, 12 and 16 are cited from earlier reports, not recomputed.
- **Code:** the epoch-12 audit copies, unchanged and verified by their SHA256SUMS before running:
  `decision_audit_ckpt.py` 9ed7ffd5…, `analyze_modes.py` 4c8dd99c…, `test_audit_modes.py` 5049a130….
  Run with `--epoch-label epoch_22`. No code change is made for epoch 22.

## B. Boundary refinement v1, v2 and v2s (one run, four arms)

- The rules, code, command, four arms (identity, v1 = r5 at k 15, v2, v2s) and metrics of
  `PREREG_BOUNDARY_REFINE_V2_20261116.md` revision 1 (sha256
  ea64648cb1671e5a8b67121b2876ac25ea9cabba5ddcf4f8390b91e1a978235b) are applied unchanged to the epoch-22 audit output.
  That document named epoch 20 as its prospective evaluation; epoch 22 is a further application of the same frozen
  rules, not a new prospective test. The criterion "better than v1" (per rule, per split; stated as better at epoch 22
  only if true in both train and valid) is reported for v2 and v2s as before.
- v2s was adopted by the author on 11-20. This run does not adopt, withdraw or tune any rule. If v2s is not better than
  v1 in both splits at epoch 22, that is reported as it is and the adoption question goes back to the author.
- For continuity the frozen_r5 `eval_refine.py --k 15` result is also written (its v1 numbers must equal the v1 arm; a
  mismatch is reported, not resolved by choosing one).
- Code: pgl-gpu `a2/boundary_refine_20261107/frozen_v2/` (`sha256sum -c SHA256SUMS_v2`, SHA256SUMS_v2 sha256
  60cd566aa4908b8e538fb5aa73703787622d4f101e2f759707c5c6b5c53cee54; full suite, 174 tests, must pass there first) and
  `frozen_r5` (`SHA256SUMS_r5`, 69 tests).
- Input: the epoch-22 audit output directory (P records only; `VERDICT.json` must be PARITY_OK) and `diag_rows.jsonl`
  (sha256 e6841e7617cc68f90b6fce4c0d7f12891c6c83a1ca08689b033ef9239f9a6952).
- Refinement remains NON-SCORING: it does not change P, R′, R2 or the A2 endpoint.

## C. Teacher-forced digit accuracy (exploratory, NON-SCORING)

- Code: `tf_digits.py` sha256 a447fc8a4fbe5f8a08351b58c2253f1d7b94d756354425cef45e9d398a377c63, unchanged, copied to
  `a2/tf_digits_e22_20261130/` and run there with absolute paths, as in the run script:
  `$PY -u tf_digits.py e22 $A/ckpt_e22/B6/epoch_22 $A/ckpt_e22/B6/HASHES.tsv epoch_22 step_45094 $A/tf_digits_e22_20261130/e22.json`
  (`A=/home/pgl/scratch1/wyim/wp5_decode/a2`, `PY=$HOME/micromamba/envs/transgenic_wp5/bin/python`) on the same 36 train/valid windows of COHORT_E12. `copy_split_e22.py` (sha256
  278d3454e41b728aef03642b7cb3a4c0f7794ba44c5e859f2d7bd2c75cbcdfa9) is `copy_split_e20.py` with the epoch label
  replaced (one-line diff); `last_digit_ci_e22.py` (sha256
  c3bc6b113950884e0b3714a8ba99f79974ec9e5e2aa8969eb2b8637b8580a947) is `last_digit_ci_e20.py` with the label replaced
  in its docstring only. All three are listed in `a2_e22_prep/SHA256SUMS_tf` and verified before running.
- Reported, per split (train, valid): digit accuracy by position from the end (1–5); for novel numbers the last, tens
  and hundreds digit accuracy with n; the copy accuracy; the last-digit prediction histogram.
- Reading of the last digit (unchanged from epoch 20, stated before the measurement): exact (Clopper–Pearson) two-sided
  95 % interval of the novel-number last-digit accuracy per split. "Above chance" in a split only if the lower bound
  exceeds 0.10; "at chance" if the interval contains 0.10; stated for train and valid separately and as "above chance at
  epoch 22" only if above chance in both. "At chance" is the frozen label and means only that the interval is compatible
  with the 0.10 uniform-guess benchmark, not that the accuracy equals 0.10. The interval pools all novel coordinates of
  a split into one binomial count and so ignores dependence between coordinates of the same locus; it is a
  coordinate-level comparison and its nominal 95 % coverage is not claimed. The calculation and threshold are kept as at
  epoch 20. Epochs 8 / 12 / 16 / 20 are cited, not rerun. No test of epoch 22 against
  epoch 20 is registered; a difference between the two point estimates is described, not called significant.

## Order and failure handling
1. Job 3672189 confirmed as in A (done 11-30). 1b. This registration is fixed: its sha256 and the time are written to
   PROGRESS.md and the `.sha256` file before the fetch command is started. 2. Fetch epochs 21–22 (runner_v2) and probe them. 3. Decode-mode audit on
   epoch_22. 4. analyze_modes with the epoch-20 summary as `--prev-summary`. 5. Four-arm refinement (frozen_v2) and the
   frozen_r5 k 15 continuity result. 6. Digit accuracy (C).
- Precondition checks (registration hash, epoch-20 summary hash, code SHA256SUMS of runner_v2, the audit copies,
  frozen_r5, frozen_v2 and the digit scripts, the output-exists refusal, the two frozen test suites, the epoch-22 hash
  lookup) run first; a failure there stops the whole run before any epoch-22 measurement, including step 6 (same script
  behaviour as at epoch 20). The test-suite logs may already exist at that point; they are moved aside before a restart,
  because the script refuses to start when they exist. The cause is then fixed outside the registered rules and the run restarted.
- Steps 3–5 depend on their predecessors: a failed step stops the later ones of 3–5. Step 6 needs only the fetched
  checkpoint and runs after 5 (or after a failure of the probe or of 3–5, labelled as such).
- Failed outputs are moved aside, never deleted; a corrected rerun is labelled as such.
- Every mode and every result is reported, whatever the outcome. No mode or rule is declared better because it scored
  best outside its stated criterion. Which epoch is the released model, and any change to the decoder or refinement
  choice, stay with the author.

## Compute
- pgl-gpu (local GPU), not the DeltaAI allocation; not charged to B6 training GPU-h. The epoch-20 run (four epochs
  probed) took 1 h 37 min after the fetch (TESTS_OK 02:42 → E20_DONE 04:19 PST, 11-20); two epochs are probed here.
- Disk: pgl-gpu root had 285 GB free on 11-30. The fetch script checks its own space need and refuses if short.
