# B6/C2 continuation — decision package for the author (2026-10-24, draft for review)

Written after observing the WP5 pilot result (both arms 300/300 `<empty>` at step 4,099). Nothing here is submitted;
any GPU job needs the author's explicit confirmation of the GPU-hour budget (CLAUDE.md).

## Evidence (executed, non-scoring; probe set = 24 train gene tiles + 12 train empty tiles, fixed seeds)
Probe: paired per-tile real vs shuffled-DNA (seeded permutation 20261024) teacher-forced mean log p(reference) →
conditioning gap (nats/token, paired bootstrap 2,000, seed 20261024); first-decision p(`<empty>`) after `</s> <s>`;
AUC of p(`<empty>`) separating empty tiles from gene tiles. Scripts: scratchpad/diag/{probe_b6ck,probe_b5,analyze_probe}.py.

| checkpoint (same loss recipe) | gap (95 % CI) | gene-tile p(empty) median | AUC empty-vs-gene | val L_GSF |
|---|---|---|---|---|
| B5 seed123 epoch 1 (2,071) | 0.004 (0.000, 0.008) | 0.93 | 0.59 | 0.871 |
| B6 step 2,049 | 0.002 (−0.001, 0.004) | 0.91 | 0.50 | 0.799 |
| B5 epoch 2 (4,142) | 0.003 (−0.003, 0.009) | 0.83 | 0.77 | 0.703 |
| **B6 step 4,099** | 0.004 (−0.001, 0.009) | 0.81 | 0.80 | — |
| **C2 step 4,099** | 0.003 (−0.002, 0.007) | 0.79 | 0.83 | — |
| B5 epoch 4 (8,284) | 0.024 (0.014, 0.034) | 0.70 | 0.94 | 0.653 |
| B5 epoch 8 (16,569) | 0.126 (0.098, 0.158), 24/24 | 0.32 | 0.97 | 0.608 |

Reading: B6 and C2 at the pilot step sit where B5 sat at epoch 2 under the same recipe; B5 acquired sequence
conditioning between epochs 2 and 8 (and kept improving to epoch 14, val 0.555). The empty preference is consistent
with a weighting mechanism of the per-sample token-mean weighted CE (empty decision weight 1/7 vs ~1/W for a gene label
of token weight W) plus delayed learning; decode parity is verified (cached = uncached = teacher-forced), and the
separate grammar numbering defect (fixed as txnum-v1, Codex-approved) is not the cause of the raw-probability empty preference.
The likelihood metric is the mean over all label tokens (structure and digits together; not decomposed).
Caveat: B5 differs from B6/C2 (no tracks/chains, unrepaired corpus mask); this shows learnability under the recipe, not
B6/C2 cost or outcome.

## Options
- **A1 WP6 full runs from scratch (protocol-native).** configs/b6_400m_win_v3.json; identical schedule and data order to the
  pilot, so the first 4,099 updates replay. Cost ≈ 41 GPU-h per epoch per arm (pilot: 4,099 updates in 20.6 h on 4 GH200).
- **A2 Continue each pilot run from its `latest_state` (step 4,000, optimizer/scheduler state present) under the full
  config.** Saves ≈ 82 GPU-h per arm. Requires a reviewed resume bridge (pilot → full identity transition, no stop target),
  a determinism check that the replayed 4,000→4,099 updates reproduce the archived step_04099 bytes, and disclosure.
- **B Recipe change (e.g. loss normalization).** Scientific change; new runs; not recommended before A shows whether the
  recipe converges for B6/C2.
- **C Stop.** Report WP5 strictly (G1 0−0 formal pass, G2 not evaluated, de novo G3 fails if same-panel B5 recall > 0); B5 headline if WP6 never runs.

## Recommended: A2, staged (A1 only by a separate author authorization)
- A2 bridge validation (before Stage 1, ≤ 12 GPU-h total): resume each run from `latest_state` (global_step 4,000) under
  a reviewed bridge and replay to 4,099; pass = the replayed model state tensors are bitwise equal (torch.equal on every
  tensor) to the archived step_04099 model.safetensors; no tolerance. A failed validation stops and returns to the author;
  it does not authorize A1. Validation may run inline in each arm's first continuation job (abort at 4,099 before any
  later update on any mismatch); B6 first, C2 submitted only after B6's replay passes; the 12 GPU-h validation sub-cap
  counts each job from start to its recorded replay pass, retries included (see amendment draft rule 3.1/3.2).
- Stage 1: B6 and C2 to the end of epoch 4 (global step 8,199; corrected from 8,196, see amendment draft): ≈ 83 GPU-h per arm. **Hard cap Stage 1 = 200 GPU-h total**
  (incl. bridge validation, retries, probes on pgl-gpu are free); a link that would exceed the cap is not submitted.
- Stage 2 (separate authorization): continue under the frozen stop rule (patience 3, ceiling 22) with a probe at each
  epoch; ≈ 41 GPU-h per epoch per arm. Through epoch 8 ≈ 330 GPU-h more; full ceiling ≈ 1,660 GPU-h for both arms
  (> current balance 1,541 GPU-h; the stop rule is expected to end earlier, B5 was still improving at 14).
- Prospective probe rule at each epoch checkpoint, per arm (thresholds fixed now, calibrated on B5 only):
  - progress = gap 95 % CI lower bound > 0 AND AUC ≥ 0.90 (B5 epoch 4: 0.014 / 0.94);
  - Stage 1 ends at epoch 4 regardless; results go back to the author. Stage 2 needs a separate author authorization with
    its own cap (no contingent auto-extension, including the one-arm case: if only one arm passes, both stop and the author
    decides).
  - Meaningful-progress endpoint (declared now, reported at every probe): on the fixed decode set, (i) ≥ 1/3 of gene
    windows give a non-empty, grammar-valid production decode (txnum-v1 primary per amendment rule 3.5, frozen reported alongside; definitions in A2_PROBE_SPEC_20261025.md),
    (ii) non-empty outputs differ across windows (not one template), and (iii) ≤ 1/3 of empty-control tiles give a
    non-empty decode (false-positive check). Gap/AUC alone never establishes progress.
- Fixed probe/decode sets (files, sha256): gene tiles `diag_rows.jsonl` e6841e76… (24 train for probes; the same 24 +
  12 valid for decodes), empty controls `diag_empty_rows.jsonl` d89bb1f4…, pilot windows = panel order ranks 13–24 (not
  yet probed or inspected individually; the pilot panel as a whole was decoded in WP5). Probability metrics use raw
  model softmax (no grammar); decodes use the production beam-2 grammar-constrained path. Repeated checkpoint testing is
  descriptive; no multiplicity claim.
- The pilot panel stays the pilot panel; the final panel is not touched until the frozen final evaluation.

## Protocol handling
- WP5 is reported exactly per the frozen rules (G1/G2/G3 as computed), labelled degenerate at 4,099 updates.
- Proceeding to WP6 without a WP5 "go" needs an author amendment that discloses: written after observing 300/300
  `<empty>`; the diagnostic and B5 comparison above; the staged continuation and stop rule; G1/G2/G3 text unchanged.
- The grammar defect is fixed as txnum-v1; adopted 2026-10-25 as the primary scored-decode grammar for all applicable
  arms by Codex under the author's delegation (amendment rule 3.5), with frozen-grammar results reported alongside.
