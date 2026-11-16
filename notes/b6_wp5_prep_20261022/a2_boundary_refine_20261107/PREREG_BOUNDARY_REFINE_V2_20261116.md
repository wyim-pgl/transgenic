# Boundary refinement v2 and v2s: registration before any evaluation run (2026-11-16, revision 1)

**Status.** Exploratory, NON-SCORING. Neither rule changes the frozen A2 endpoint; P stays primary; v1
(`PREREG_BOUNDARY_REFINE_V1_20261107.md` rev 5, code r5) stays registered and unchanged. No rule is adopted for output:
that is the author's decision. This file fixes both rule families and their evaluation **before** either is run on any
evaluation data. The fixing time and this file's sha256 are written to PROGRESS.md when it is fixed (after this text
is final), together with the record of the checksum and test run in the frozen directory.

## Rules (by reference)
- Specification: `DESIGN_BOUNDARY_REFINE_V2_20261116.md` draft 3 with amendments 1 and 2, sha256 `6fb8b233d4deb6d21fe8458b9d996560658bd8a4fbba64ca91488178c48f0624`.
  Draft 3 was approved by Codex before implementation (rounds 1–2 REVISE, round 3 APPROVE).
- **v2** = that document's "v2 rule" with amendment 2: ORF-constrained chain search at K = 50, fallback to the
  registered v1 output (r5, k = 15), UTR rule.
- **v2s** = "v2s rule" with amendment 1: v2 with the splice-site PWM score. Selected on dev data by the registered
  rule: **λ = 0.05, fallback = pwm** (all 10 grid points were eligible; λ 0.05 and λ 0.1 with the pwm fallback tie on
  epoch-12 train boundary recall 61/334, decided by epoch-8 train 23/668 vs 22/668).

## Frozen code and parameters (`SHA256SUMS_v2`)
- `refine_boundaries.py` f70d52c20423b29a83dcf373e279c5e4beaf31c623615904a57cdf77d0501f90 — registered r5 rule, unchanged
- `eval_refine.py` c1edfd5c3b8d4aa4997dbe06045788f5be9ebdb9d7fcce40f450e7fbce2daae8 — registered r5 evaluator, unchanged
- `test_eval.py` 30c9956af739c3c432668bef3717003ab2a360cc1dad7f743a1442b6dc5f8fa9 — r5 evaluator tests, unchanged
- `refine_v2.py` 594912d0543476afe09b604d11cf138cb000b568c7b0074d4cb480cb4da22cde — v2 rule; hooks for v2s
- `test_refine_v2.py` 847159825de60e9aee5d6f7d3fdbb14df976b6e870e10dc180f903fb8f7e6a70 — 35 tests
- `eval_refine_v2.py` 0968b61b633f836c533150d816b5b5b0a03fdbf5a613a236eaa6d770b71bf58f — four-arm evaluator
- `test_eval_v2.py` 7e1fe76dac766552cef2316cf807cfb6eeb664fdded701ed0baaba47fdd14341 — 7 tests
- `splice_pwm.py` 3c863c8e44bb906527b7bb32d7e5ab109dac44a2885c9e93fe15e39deb5ad464 — PWM scorer, pwm fallback, load_hooks
- `test_splice_pwm.py` 540c9c7e8fb57e9222c0d32d6ebbe42c1e14e9429ddc56293815bc04d9bd3627 — 93 tests
- `v2s_rule.json` 60eaf5fbb975308663aed2733457b0696a33595f799c8df78a6ba5a85ba16ece — PWMs (CDS-flanked junctions) + selection λ 0.05 / pwm
- `pwm_params_cds.json` fda0394dfe6dcbe4b66fb42341eef0339648ab2026672c9e6fb1b88b4714069c — the fitted PWMs alone (used by tests)
- Supporting records (not executed by the evaluation): `v2s/grid_table.json` 9e712b7c…, `v2s/extract/` (junction extraction: query script, retained/excluded row ids, junction table), `v2s/dev_v2s.py`, `v2/dev_v2.py`.

## What was seen before fixing (disclosure)
- Everything listed under "Prior exposure" in the design: all epoch-8 and epoch-12 results; epoch-16 unrefined and v1
  results for train and valid; the digit-accuracy and published-model tests.
- Dev data = P outputs of epochs 8 and 12, TRAIN split (24 windows each). Dev results (not evaluation):
  epoch-12 train boundary recall v1 27/334, v2 77/668, v2s 61/334; boundary precision 0.196 / 0.279 / 0.442;
  exact-interval precision 0.043 / 0.109 / 0.283; CDS bp precision 0.864 / 0.882 / 0.885. Epoch-8 train boundary recall
  11/668, 12/668, 23/668. These numbers selected K and the v2s grid point and are optimistic for that reason.
- Epoch-12 **valid** records: only the identity and v1 arms were run on them (a check that the v1 arm reproduces the
  registered result). The subagent that built v2s counted record sets and statuses over the whole epoch-8 and epoch-12
  record files to learn their layout (no refinement of valid records).
- **No v2 or v2s code has been run on any epoch-16 record or on any valid-split record.** Epoch 20 is not trained.
- PWM training material: 12,482 sampled corpus train rows; 281 train rows overlapping the 60 cohort windows by genomic
  coordinates are excluded. No valid or test row's sequence or annotation was used for fitting; split and
  coordinate metadata of all splits were inspected (`v2s/extract/survey.py`) to find overlaps. Not excluded and not verified here: 5,663 train rows
  overlap some other valid/test row of the corpus (none overlaps the 12 valid cohort windows).

## Evaluation (fixed)
- Frozen directory: pgl-gpu `/home/pgl/scratch1/wyim/wp5_decode/a2/boundary_refine_20261107/frozen_v2/` (read-only),
  holding the files of `SHA256SUMS_v2`, the design file and `SHA256SUMS_v2` itself side by side (flat). In the notes
  tree the code files are under `v2/` and the manifest and design file one level up.
- Command, run in the frozen directory after `sha256sum -c SHA256SUMS_v2` and the full test suite pass there:
  `python3 -I eval_refine_v2.py OUT_DIR /home/wyim/wp5/diag_20261024/diag_rows.jsonl --rows-sha256
  e6841e7617cc68f90b6fce4c0d7f12891c6c83a1ca08689b033ef9239f9a6952 --v2s v2s_rule.json`.
- Four arms from one snapshot of the raw P records: identity, v1 (unchanged r5 at k = 15), v2, v2s. Metrics as r5,
  train and valid separately, never pooled, with the counters of the design.
- **"Better than v1"** (per rule, per split): boundary recall strictly higher than v1's AND CDS bp precision and
  recall each not lower than v1's by more than 0.01 absolute (exact fractions); undefined → false. Reported as better
  at an epoch only if true in both train and valid.
- **Epoch 16 = retrospective** (`run_e16_20261116/audit/out`; its unrefined and v1 aggregates are already known).
  **Epoch 20 = prospective** (training job 3613806; the epoch-20 decode-mode audit will be registered separately
  before its outputs exist, and its P records are then evaluated with this file unchanged).
- Both reuse the same 60 loci: checkpoint persistence, not independent confirmation. The valid split is not a strict
  holdout.
- An INCOMPLETE verdict is reported as such. No parameter is retuned and no rule is changed after an evaluation run;
  every arm and every result is reported whatever the outcome. No rule is declared better because it scored best
  outside the stated criterion.

## Reviews
- Design: Codex rounds 1–3 (APPROVE). v2 implementation and evaluator: Codex rounds 1–4 (round 4 APPROVE).
  v2s implementation: Codex rounds 1–3 (round 1: 2 findings, round 2: 1 finding, all rule-file validation; round 3 APPROVE). The reviewer reproduced the extraction, the fitted parameters and the selection.
- Tests: 174 pass in the development directory `v2/` on pgl-gpu with exactly the files of `SHA256SUMS_v2` (recorded
  in PROGRESS.md); the same suite must pass in the frozen directory before any evaluation run (r5 evaluator 39, v2 rule 35, four-arm evaluator 7, splice PWM 93). Every fix after a review has tests that fail on the pre-fix code; the first v2 tests were checked by mutation (the module did not exist on the base).
