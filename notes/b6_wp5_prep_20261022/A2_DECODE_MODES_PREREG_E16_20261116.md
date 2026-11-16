# A2 decode modes and boundary refinement: registration before epoch-16 outputs (2026-11-16, revision 1)

**Status.** Written before any epoch-16 decode output exists. No epoch-16 checkpoint has been fetched to pgl-gpu, and
no probe, decode, audit or refinement has been run on it. The registration hash and timestamp are recorded in
PROGRESS.md at fixing time.

**What is known at writing (disclosure).**
- Training job 3551245 (epochs 13–16) COMPLETED 0:0; payload log `b6-a2-continue-3551245.out` reports "trainer exit 0"
  and "stage stop verified" (epoch_16, global_step 32,796, reason stop_at_global_step, stop_rule_triggered false).
- Training metrics only: eval_loss e12 0.5320 → e13 0.5238 → e14 0.5170 → e15 0.5114 → e16 0.5052 (each is_best);
  train_loss e16 0.4736.
- All epoch-12 results are known: the registered decode-mode audit (PROGRESS 2026-11-07 15:40 CST; R′ and R2 selected
  identical outputs at epoch 12), the exploratory exon / boundary-distance analyses, and the registered boundary
  refinement result (`e12/result.json` ebea6f9a…, criterion met in train and valid).
- Epoch 16 reuses the same 60 windows for the third time (epochs 8, 12, 16). It tests persistence as the model changes.
  It is not independent confirmation; the valid split is not a strict holdout.

## A. Decode modes (P, R′, R2)

Every definition of `A2_DECODE_MODES_PREREG_E12_20261102.md` revision 2 (sha256
8f27c5116a60d281ca736f2cdb07b17de8954a56b051e27f6a571498e8013073) applies **unchanged**, except the substitutions
below. That includes: roles (P primary, R′ secondary, R2 exploratory; neither R′ nor R2 can rescue a P failure), cohort,
input, decoder, first-decision probability and the inclusive threshold p_empty ≤ 0.5, FORCED decode, mode definitions,
status, endpoint, control rule, CDS metrics (train and valid separately), descriptive screen, completeness and
reporting rules. No threshold, mode or metric is added, removed or tuned after epoch 12.

### Substitutions
- **Checkpoint:** B6 `epoch_16` (global step 32,796) of `runs/b6_a2_bridge/B6`, with its companion `step_32796`.
  Accepted only if the payload reports "stage stop verified" (observed, above) and the runner_v2 fetch verifies its
  hashes. If unavailable, no other epoch substitutes; the report says "epoch 16 unavailable".
- **Epochs fetched and probed:** 13–16 (global steps 26,646 / 28,696 / 30,746 / 32,796) with the same runner_v2
  (`fetch_a2_ckpts.sh`, `run_a2_probe_epochs.sh`, SHA256SUMS checked before use). Only epoch 16 enters the audit.
- **Cohort:** unchanged, `COHORT_E12.json` (sha256 bd2a64d6…). Its input-batch digests are checkpoint-independent and
  must match for every window.
- **Parity:** every P must equal the runner_v2 epoch-16 txnum-v1 production decode token for token, all 60 windows.
- **Comparisons:**
  - each mode against P at epoch 16 (per-window transitions with locus_id);
  - P at epoch 16 against P at epoch 12 (`run_e12_20261107/audit/e12/summary.json`), reported separately as the
    training effect. P at epoch 8 is cited from the epoch-12 report, not recomputed.
- **Code:** the epoch-12 audit copies, unchanged and verified by their SHA256SUMS before running:
  `decision_audit_ckpt.py` 9ed7ffd5…, `analyze_modes.py` 4c8dd99c…, `test_audit_modes.py` 5049a130….
  Run with `--epoch-label epoch_16`. No code change is made for epoch 16.

## B. Boundary refinement v1

- `PREREG_BOUNDARY_REFINE_V1_20261107.md` revision 5 (sha256 5cb853b9…) applies unchanged. That registration already
  names epoch 16 as an evaluation point.
- Code: `frozen_r5` on pgl-gpu (SHA256SUMS_r5: `refine_boundaries.py` f70d52c2…, `eval_refine.py` c1edfd5c…), checked
  by sha256 and its 69 tests before running.
- Input: the epoch-16 audit output directory (P records only, `VERDICT.json` must be PARITY_OK) and `diag_rows.jsonl`
  (sha256 e6841e7617cc68f90b6fce4c0d7f12891c6c83a1ca08689b033ef9239f9a6952).
- k = 15 only (fixed on epoch-8 train). Criterion "helpful" per split as registered; train and valid reported
  separately, never pooled. An INCOMPLETE verdict is reported as such; no rerun with other k.
- Refinement remains exploratory and NON-SCORING: it does not change P, R′, R2 or the A2 endpoint.

## Order and failure handling
1. Fetch + probe epochs 13–16 (runner_v2). 2. Decode-mode audit on epoch_16. 3. analyze_modes with the epoch-12
   summary as `--prev-summary`. 4. Boundary refinement on the audit output.
- A failed step stops the later steps. Failed outputs are moved aside, never deleted; a corrected rerun is labelled
  as such.
- Every mode and every result is reported, whatever the outcome. No mode is declared better because it scored best.
  The choice of production decoder stays with the author.

## Compute
- pgl-gpu (local GPU), not the DeltaAI allocation; not charged to B6 training GPU-h. The epoch-12 audit took 751 s.
- Disk: about 11 GB for four epoch checkpoints (pgl-gpu had 56 GB free at writing).
