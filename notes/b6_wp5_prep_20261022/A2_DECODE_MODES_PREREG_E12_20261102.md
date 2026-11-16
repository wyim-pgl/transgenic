# A2 additional decode modes: registration before epoch-12 outputs (2026-11-02, revision 2)

**Status.** This was written before any epoch-12 output existed: job 3512574, which trains epochs 9–12, was still
PENDING.
- Revision 1 was reviewed by Codex in ccloop round 11 (REVISE). This revision addresses that review.
- The registration hash and timestamp are recorded in PROGRESS.md at fixing time.

**Roles.**
- **P** (production decode) is **primary**.
- **R′** is the designated secondary comparison. It replaces the original R in this registration.
- **R2** is exploratory.
- R′ and R2 do not change the frozen A2 endpoint (`A2_PROBE_SPEC_20261025.md`, sha256 683340b3…). Applying the same
  numerical thresholds to R′/R2 does not make their results official endpoint results, and a pass by R′/R2 cannot
  rescue a failure of P.

## Author decisions (2026-11-02)
- "1. R 추가": add rule R as an additional decode mode.
- "나": when p_empty > 0.5, keep P. This is **R′**; the original R output `<empty>` there.
- "R2 후보": register R2 now as a separately labelled exploratory candidate.

## What epoch 8 informed (disclosure)
- R was fixed before any forced-decode output was inspected, but after the epoch-8 train-tile p_empty distribution and
  the production outcomes were known.
- The threshold was chosen for its first-decision meaning, not tuned on forced outputs.
- No inspection of valid, pilot or control p_empty before R was fixed is documented.
- R′ and R2 were defined after the epoch-8 audit results (`decision_audit_e08_20261102`; PROGRESS 2026-11-02, 21:00 and
  22:00 PST).
- Epoch 12 reuses the same windows. It tests whether the decoder effect persists as the model changes. It is not
  independent confirmation and cannot show whether the epoch-8 result was chance. The valid split is not a strict
  holdout.

## Fixed now

### Checkpoint
- B6 `epoch_12` (global step 24,597) of `runs/b6_a2_bridge/B6`.
- It is accepted only if both hold:
  - the job payload reports "stage stop verified";
  - the runner_v2 fetch verifies its hashes.
- If it is unavailable, no other epoch substitutes for it. The report says "epoch 12 unavailable".

### Cohort
- `a2_decode_modes_prereg_e12_20261102/COHORT_E12.json` (sha256 bd2a64d6…), built by `cohort_e12.py` (7f2d46ef…) from
  the epoch-8 audit records.
- It lists all 60 windows with locus_id, split, species, reference row and the epoch-8 input-batch digest:
  - 24 train
  - 12 valid
  - 12 pilot (ranks 13–24)
  - 12 empty controls
- It also lists the input files with their sha256:
  - `diag_rows.jsonl` e6841e76…
  - `diag_empty_rows.jsonl` d89bb1f4…
  - `b6_panels_v1.tsv` 79367154…
  - `Athaliana_167_TAIR10.fa` 63d56962…
- The input-batch digest of every window must equal its COHORT_E12 value. The input depends only on DNA and arm, not on
  the checkpoint.
- CDS references exist for train and valid only. Pilot has no reference.

### Input
- De novo only: arm `b6_denovo`, checked per window by equality with `rt.de_novo_view` (all 31 evidence tracks zero,
  chains masked).

### Decoder
- Code: wp5_decode / a2_probe_tile_decode at src_40c96b8 (runner_v2 pins wrapper 0901c287…).
- Settings:
  - HF beam 2, do_sample False, length_penalty 1.0;
  - GFFTokenizer vocab v3; txnum-v1 grammar (start-aware processor, v2 = v3 = True);
  - window 30,720 bp; max_length 8,193 tokens; no max_time.
- A decode that hits the length cap or fails validation is invalid (`cap_error` / `invalid_gff` / other).

### First-decision probability
- Logits z come from one forward pass with decoder prefix `</s> <s>`, computed before any added ban.
- A = the txnum-v1 allowed first-token set, read from the grammar processor. At src_40c96b8 it is exactly
  {`0`…`9`, `<empty>`} (11 tokens, COHORT_E12.json).
- p_empty = exp(z_empty − logsumexp(z_t for t in A)), computed in float64.
- The threshold is applied to the unrounded value: **p_empty ≤ 0.5** (inclusive).
- 0.5 compares `<empty>` with the combined mass of the 10 digit starts. It is not the individual-token argmax boundary,
  and not a calibrated probability of gene absence.
- If A differs from the set above, or p_empty is non-finite or outside [0, 1], the run is an audit error. Such a window
  never silently falls back to P.

### FORCED decode
- The same decoder, with `<empty>` banned at the first decision only (step after `</s> <s>`).

### Modes
Each mode is applied to every window, controls included.

| Mode | Output |
|---|---|
| P | the production decode |
| R′ | FORCED if p_empty ≤ 0.5, otherwise P |
| R2 | FORCED if P is empty and p_empty ≤ 0.5, otherwise P |

- **P is empty** when its generated ids are exactly `</s> <s> <empty> </s>` (production status "empty").
- **Status** is assessed separately for each mode's selected output by production `window_outputs`, exactly as in the
  epoch-8 audit and `a2_probe_tile_decode.tile_record`:
  - empty
  - non-empty-valid
  - invalid
- An invalid output is a failure. There is no fallback to another output.

### Endpoint
- The frozen spec definitions are applied unchanged to each mode's selected outputs, and the same counts are reported
  for each mode:
  1. at least 16 of 48 gene windows non-empty valid;
  2. at least 2 distinct signatures (digit runs replaced by `N`);
  3. at most 4 of 12 control positives.
- A control is positive if its output is anything other than `<s> <empty> </s>`, valid or not. A failed decode counts
  as positive. The denominator stays 12.
- Invalid controls are also reported separately.

### CDS (train and valid separately, never pooled)
- Base sets and strand matching follow `analyze_decision_e08.py` (540432c1…):
  - CDS features of the GSF;
  - half-open bases, per strand.
- Members: every reference-bearing window of the split (24 train, 12 valid).
- Empty or invalid output: 0 predicted bases; its reference bases still count.
- Reported per split: TP, predicted and reference base totals.
  - precision = TP / predicted
  - recall = TP / reference
  - a zero denominator → NA

### Comparisons
- Each mode against P at epoch 12: per-window status transitions (gains and losses, with locus_id).
- P at epoch 12 against P at epoch 8, reported separately, so that training effects stay distinct from decoder effects.
- No confidence intervals.

### Descriptive screen
- Specified after epoch 8. It does not replace the endpoint.
- A mode **screens favourable** only if, against P at epoch 12:
  - it has more non-empty valid gene windows;
  - it passes the endpoint;
  - valid CDS precision does not decrease AND valid recall does not decrease (unrounded values);
  - control positives do not increase.
- Any required metric NA → not favourable.
- Passing shows a favourable observed trade-off on this reused cohort, not non-inferiority or generalisation.
- Failing leaves the mode reported as an exploratory trade-off and never triggers threshold tuning.

### Completeness
- Parity: every P must equal the runner_v2 epoch-12 txnum-v1 production decode token for token, for all 60 windows,
  with input digests equal.
- Any of the following makes the audit **incomplete**:
  - a parity mismatch;
  - a missing record;
  - an inference failure.
- Such a window is never dropped and never counted as an empty prediction.
- Failed attempts are preserved (moved aside). A corrected rerun is identified as such.

### Reporting
- Every mode and every result is reported, whatever the outcome.
- No mode is declared better because it scored best.

## Implementation (before epoch-12 outputs; not yet done)
- A new audit script parameterised by checkpoint, derived from `decision_audit_e08.py` / `analyze_decision_e08.py`.
- Adds R′ and R2, the allowed-set check and the completeness rules above.
- Failing-first tests:
  - the threshold tie (p_empty = 0.5 → FORCED);
  - R′ ≠ R2 on a production non-empty window with p_empty ≤ 0.5;
  - controls;
  - invalid outputs;
  - NA denominators;
  - an unexpected allowed set → error.
- A Codex review of the implementation; its commit identity is recorded before it runs.
- **Compute.** It runs on pgl-gpu, a local GPU, which is not part of the DeltaAI allocation and not charged to the
  B6 training budget. The epoch-8 audit took 1,009 s of one GPU. Diagnostic compute is reported separately from
  training GPU-h.
