# A2 decode modes, boundary refinement and digit accuracy: registration before epoch-20 outputs (2026-11-16, revision 1)

**Status.** Written while training job 3613806 (epochs 17–20) is PENDING on DeltaAI (sacct PENDING, elapsed 0, rechecked
immediately before fixing): no epoch-17–20 checkpoint exists, none has been fetched, and no probe, decode, audit,
refinement or digit measurement has been run on one. The registration hash and timestamp are recorded in PROGRESS.md
at fixing time. Codex review: round 1 REVISE (1 finding: output refusal did not cover test and digit logs; fixed),
round 2 APPROVE (no finding on rules, script, interval code or reading rule). Run script `a2_e20_prep/run_e20_B6.sh`
sha256 9e292200a11ac9de520ffc7df3b3cc2e1ae994b28e3531d6fe1cdab4de08e5f4.

**What is known at writing (disclosure).**
- Every epoch-8, epoch-12 and epoch-16 result: the registered decode-mode audits (epoch 16: PARITY_OK 60/60, P nev
  44/48, R′ = R2 differ from P on two train windows with 0 TP), the registered v1 refinement results, the retrospective
  v2 / v2s evaluation on epoch 16 (`run_e16_20261116/refine_v2/result.json` e1d90846…), and the exploratory
  teacher-forced digit accuracy at epochs 8 / 12 / 16 (`a2/tf_digits_20261116`; novel-coordinate last digit ≈ 0.10).
- Training metrics for epochs 17–20: none yet (job not started).
- Script check on existing epoch-16 records only (`a2/tf_digits_20261116/e16.records.jsonl`): `copy_split_e20.py`
  reproduces the epoch-16 novel/copy figures, and `last_digit_ci_e20.py` gives novel last digit train 83/850 = 0.098
  (95 % CI 0.079–0.120), valid 74/610 = 0.121 (0.096–0.150), both "at chance". The frozen_v2 suite (174) and
  frozen_r5 suite (69) pass in their frozen directories with the `transgenic_wp5` python (2026-11-16).
- Epoch 20 reuses the same 60 windows for the fourth time (epochs 8, 12, 16, 20). It tests persistence as the model
  changes. It is not independent confirmation; the valid split is not a strict holdout.

## A. Decode modes (P, R′, R2)

Every definition of `A2_DECODE_MODES_PREREG_E12_20261102.md` revision 2 (sha256
8f27c5116a60d281ca736f2cdb07b17de8954a56b051e27f6a571498e8013073) applies **unchanged**, as it did at epoch 16
(`A2_DECODE_MODES_PREREG_E16_20261116.md` revision 1, sha256
e45bbf8452d9af0850de8c9483144734f49fef615a4ef1a05c9afb130b16239f), except the substitutions below. No threshold, mode
or metric is added, removed or tuned after epoch 16.

### Substitutions
- **Checkpoint:** B6 `epoch_20` (global step 40,995) of `runs/b6_a2_bridge/B6`, with its companion `step_40995`.
  Accepted only if job 3613806 ends with sacct batch step COMPLETED 0:0, its payload log reports "stage stop verified"
  with epoch_20 / global_step 40995 / stop_at_global_step, no TRAINING_DONE exists, and the runner_v2 fetch verifies
  the hashes. If epoch 20 is unavailable, no other epoch substitutes; the report says "epoch 20 unavailable".
- **Epochs fetched and probed:** 17–20 (global steps 34,845 / 36,895 / 38,945 / 40,995) with the same runner_v2
  (`fetch_a2_ckpts.sh`, `run_a2_probe_epochs.sh`, SHA256SUMS checked before use). Only epoch 20 enters the audit.
- **Cohort:** unchanged, `COHORT_E12.json` (sha256 bd2a64d6…); input-batch digests must match for every window.
- **Parity:** every P must equal the runner_v2 epoch-20 txnum-v1 production decode token for token, all 60 windows.
- **Comparisons:**
  - each mode against P at epoch 20 (per-window transitions with locus_id);
  - P at epoch 20 against P at epoch 16 (`run_e16_20261116/audit/summary.json`, sha256
    eb60c23b53d706ef62e9cd7cd9774250295b2a6e57e9ac25b7e2779e064f9c90), reported separately as the training effect.
    Epochs 8 and 12 are cited from earlier reports, not recomputed.
- **Code:** the epoch-12 audit copies, unchanged and verified by their SHA256SUMS before running:
  `decision_audit_ckpt.py` 9ed7ffd5…, `analyze_modes.py` 4c8dd99c…, `test_audit_modes.py` 5049a130….
  Run with `--epoch-label epoch_20`. No code change is made for epoch 20.

## B. Boundary refinement v1, v2 and v2s (one run, four arms)

- `PREREG_BOUNDARY_REFINE_V2_20261116.md` revision 1 (sha256
  ea64648cb1671e5a8b67121b2876ac25ea9cabba5ddcf4f8390b91e1a978235b) applies unchanged. It names epoch 20 as its
  **prospective** evaluation and fixes the command, the four arms (identity, v1 = r5 at k 15, v2, v2s), the metrics and
  the criterion "better than v1" (per rule, per split; reported as better at epoch 20 only if true in both train and
  valid). The v1 arm is the unchanged `PREREG_BOUNDARY_REFINE_V1_20261107.md` revision 5 rule at k = 15, so a separate
  frozen_r5 run is not needed; for continuity with epochs 12 and 16 the frozen_r5 `eval_refine.py --k 15` result is also
  written (its v1 numbers must equal the v1 arm; a mismatch is reported, not resolved by choosing one).
- Code: pgl-gpu `a2/boundary_refine_20261107/frozen_v2/` (`sha256sum -c SHA256SUMS_v2`, SHA256SUMS_v2 sha256
  60cd566aa4908b8e538fb5aa73703787622d4f101e2f759707c5c6b5c53cee54; full suite, 174 tests, must pass there first) and
  `frozen_r5` (`SHA256SUMS_r5`, 69 tests).
- Input: the epoch-20 audit output directory (P records only; `VERDICT.json` must be PARITY_OK) and `diag_rows.jsonl`
  (sha256 e6841e7617cc68f90b6fce4c0d7f12891c6c83a1ca08689b033ef9239f9a6952).
- Refinement remains exploratory and NON-SCORING: it does not change P, R′, R2 or the A2 endpoint. No rule is adopted by
  this run; adoption is the author's decision.

## C. Teacher-forced digit accuracy (exploratory, NON-SCORING)

- Code: `a2/tf_digits_20261116/tf_digits.py` sha256
  a447fc8a4fbe5f8a08351b58c2253f1d7b94d756354425cef45e9d398a377c63, unchanged, copied to `a2/tf_digits_e20_20261116/`
  and run there as `tf_digits.py e20 a2/ckpt_e20/B6/epoch_20 a2/ckpt_e20/B6/HASHES.tsv epoch_20 step_40995 e20.json`
  (the epoch-16 argument pattern) on the same 36
  train/valid windows of COHORT_E12. The novel/copy split uses `copy_split_e20.py`: the logic of
  `copy_split.py` (sha256 9c4c7423…) with the epoch list replaced by the epoch-20 file only (one-line diff), sha256
  6db4c43bb5fed75aa91c6fdd8521effcc552aa1aff4df2e77edd62ed1c33ca79. The interval below is computed by
  `last_digit_ci_e20.py` sha256 30fcbf11b1c02ed573f69c4b7df11eb42af1acc1c780f51a4d396d3dcf992328 (pure-python exact
  binomial; agrees with scipy beta quantiles to 6 decimals). All three are listed in `a2_e20_prep/SHA256SUMS_tf` and
  verified before running; the run script is `a2_e20_prep/run_e20_B6.sh`.
- Reported, per split (train, valid): digit accuracy by position from the end (1–5); for novel numbers the last, tens
  and hundreds digit accuracy with n; the copy accuracy; the last-digit prediction histogram.
- Reading of the last digit (stated now, before the measurement): for novel numbers, compute the exact (Clopper–Pearson)
  two-sided 95 % interval of the last-digit accuracy per split. "Above chance" in a split only if the lower bound
  exceeds 0.10; "at chance" if the interval contains 0.10; the result is stated for train and valid separately and
  as "above chance at epoch 20" only if above chance in both. Epochs 8 / 12 / 16 are cited, not rerun. This reading
  does not decide anything by itself; it informs the author's decision on training changes (ISSUE P1).

## Order and failure handling
1. Confirm job 3613806 as in A (checkpoint). 2. Fetch epochs 17–20 (runner_v2) and probe them. 3. Decode-mode audit on
   epoch_20. 4. analyze_modes with the epoch-16 summary as `--prev-summary`. 5. Four-arm refinement (frozen_v2) and the
   frozen_r5 k 15 continuity result. 6. Digit accuracy (C).
- Steps 3–5 depend on their predecessors: a failed step stops the later ones of 3–5. Step 6 needs only the fetched
  checkpoint and runs after 5 (or after a failure of 3–5, labelled as such).
- Failed outputs are moved aside, never deleted; a corrected rerun is labelled as such.
- Every mode and every result is reported, whatever the outcome. No mode or rule is declared better because it scored
  best outside its stated criterion. The production decoder and any refinement adoption stay with the author.

## Compute
- pgl-gpu (local GPU), not the DeltaAI allocation; not charged to B6 training GPU-h. Epoch-16 audit took 839 s.
- Disk: the epoch-16 fetch reported a peak need of 18.6 GB; pgl-gpu had 48 GB free at writing (98 % used). If free space
  is below the fetch script's own check, the fetch refuses; space is then freed only by moving data the author approves.
