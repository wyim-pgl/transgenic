# Boundary refinement v1: registration before evaluation on epochs 12 and 16 (2026-11-07)

**Status.** Exploratory, non-scoring. It does not change the frozen A2 endpoint, P remains primary, and no output rule is
adopted. Author request: "B를 진행햐 보자" (post-hoc refinement of predicted CDS boundaries to DNA motifs).

## What was known before fixing
- Epoch-12 P outputs and their boundary statistics (median distance 30 bp, last-digit bias 8/0) were inspected before
  this plan. The refinement itself had not been computed on any epoch-12 output.
- Development used epoch-8 P outputs only (`dev_e08.json`). Valid epoch-8 values were computed for the same k values
  but were not used for selection.
- Epoch 16 does not exist yet (job 3551245 pending).

## Reference check (references only)
`ref_motif_check.py` on diag_rows.jsonl (e6841e76…):
- The window frame is 0-based half-open on the stored sequence, and the CDS includes the stop codon.
- + strand: AG 244/244, GT 242/244 (GC 2), ATG 67/67, stop 67/67.
- − strand: AG 229/229, GT 228/230 (GC 2), ATG 53/53, stop 52/52.
- Refining the reference GSF itself with k = 10 or 50 leaves all 36 rows unchanged.

## Rule (refine_boundaries.py, sha256 b2eaecdf…)
Each predicted CDS boundary moves to the nearest position within ±k bp where its motif holds:

| Boundary | + strand | − strand |
|---|---|---|
| start | seq[a:a+3] = ATG | seq[b-3:b] = CAT |
| stop (inside the CDS end) | seq[b-3:b] ∈ TAA/TAG/TGA | seq[a:a+3] ∈ TTA/CTA/TCA |
| acceptor | seq[a-2:a] = AG | seq[b:b+2] = CT |
| donor | seq[b:b+2] ∈ GT/GC | seq[a-2:a] ∈ AC/GC |

- Roles come from the first transcript plan that lists the feature. Transcript order is ascending on + and descending
  on −.
- A tie goes to the lower coordinate. With no candidate, the boundary is unchanged.
- If any transcript plan of a gene would then have an empty, reversed or overlapping CDS chain, all CDS features of
  that gene revert to the original.
- UTRs and phase fields are unchanged.
- The rule is applied to every non-empty-valid P output.

## k
- Pre-declared criterion (PROGRESS, before any computation on predictions): choose from {3, 5, 10, 15, 20, 30, 50} the k
  with the highest exact CDS-boundary recall on epoch-8 train; ties go to the smaller k.
- Epoch-8 train boundary recall by k:

  | k | 0 | 3 | 5 | 10 | 15 | 20 | 30 | 50 |
  |---|---|---|---|---|---|---|---|---|
  | recall | 0.0015 | 0.012 | 0.015 | 0.015 | 0.0165 | 0.0165 | 0.0165 | 0.0165 |

- **k = 15 (frozen).**

## Evaluation (eval_refine.py, sha256 9c7f9178…)
- Data: epoch-12 records (run_e12_20261107/audit/e12/out/records.jsonl) and, when they exist, the epoch-16 records from
  the same audit.
- Train and valid are reported separately, k = 15 against k = 0 (unrefined), with these metrics:
  - exact CDS-boundary recall and precision;
  - exact CDS-interval recall and precision;
  - median boundary distance;
  - strand-aware CDS bp precision and recall.
- Descriptive criterion, stated now: refinement is called **helpful** at an epoch only if, in both train and valid,
  - exact boundary recall increases, and
  - CDS bp precision and recall each decrease by no more than 0.01.
- Every result is reported whatever the outcome. k is not re-tuned on epoch 12 or 16.

## Tests
- `test_refine.py` (sha256 4cdb6105…): 9 tests, all passing on pgl-gpu.
- Without the module they fail, because there is nothing to import.
