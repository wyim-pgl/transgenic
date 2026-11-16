# Boundary refinement v1: registration before evaluation on epochs 12 and 16 (2026-11-07, revision 2)

Revision 2 addresses Codex ccloop round 15 (REVISE). Revision 1 and its files are kept in `r1/`.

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

## Rule (refine_boundaries.py r2; sha256 in SHA256SUMS_r2)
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
- After snapping, all CDS features of the gene revert to the original if either of these holds:
  - any transcript plan would have an empty, reversed or overlapping CDS chain;
  - a terminal codon would not lie wholly inside its CDS. A start or stop feature must be ≥ 3 bp, and a single
    feature that is both start and stop must be ≥ 6 bp.
- Known limitations, reported rather than handled:
  - Roles are order-dependent when a shared CDS has different roles in different plans. These are counted as
    `role_conflicts`.
  - UTRs are not moved, so a refined CDS can overlap a UTR of its gene. Such genes are counted as `utr_overlap_genes`.
  - Refined outputs therefore have no validity status of their own. The original non-empty-valid status does not
    carry over to the refined output.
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

## Evaluation (eval_refine.py r2; sha256 in SHA256SUMS_r2)
- The input contract is enforced, and the run exits 3 with INCOMPLETE otherwise:
  - VERDICT.json is PARITY_OK;
  - locus_ids are unique, with exactly 24 train and 12 valid records, and len == VERDICT.n;
  - the rows file has sha256 e6841e76…, with unique rn;
  - every record's row matches its split and species.
- Status counts are reported per split.
- Data: epoch-12 records (run_e12_20261107/audit/e12/out/records.jsonl) and, when they exist, the epoch-16 records from
  the same audit.
- Train and valid are reported separately, k = 15 against k = 0 (unrefined), with these metrics:
  - exact CDS-boundary recall and precision;
  - exact CDS-interval recall and precision;
  - median boundary distance;
  - strand-aware CDS bp precision and recall.
- Integer counts are reported for every metric:
  - boundary, interval and bp matched / predicted / reference;
  - the median distance with dist_n (contributing) and dist_omitted (no same-kind, same-strand reference boundary).
- Both k = 0 and k = 15 go through the same evaluator. The earlier union-of-boundaries medians (e.g. "30 bp at epoch
  12") are not comparable with this typed-boundary median.
- Descriptive criterion, stated now: the registered criterion is **met** at an epoch only if, in both train and valid,
  using exact integer fractions:
  - exact boundary recall strictly increases;
  - CDS bp precision decreases by at most 0.01 absolute (one percentage point);
  - CDS bp recall decreases by at most 0.01 absolute.
- Any undefined required value means the criterion is not met.
- Meeting it shows a narrow post-processing effect only. It does not constrain boundary precision, interval accuracy,
  median distance or validity, which are all reported. It is not evidence of better biological prediction or of model
  learning, and post-processing effects are reported separately from model changes across epochs.
- Development values under r2 (`dev_e08_r2.json`): the boundary counts are unchanged from r1. Epoch-8 train boundary
  matched by k:

  | k | 0 | 3 | 5 | 10 | 15 | 20 | 30 | 50 |
  |---|---|---|---|---|---|---|---|---|
  | matched (of 668) | 1 | 8 | 10 | 10 | 11 | 11 | 11 | 11 |

  - The selection stays k = 15.
  - At k = 15, utr_overlap_genes is 17/25 on train and 11/25 on valid (valid k = 0: 1/25).
  - At k = 15, the train median distance is 99.5 against 97.0 at k = 0, and the valid median is 122 against 119.
- Every result is reported whatever the outcome. k is not re-tuned on epoch 12 or 16.

## Tests
- `test_refine.py` (17 tests) and `test_eval.py` (12 tests, hand-counted): 29/29 pass on pgl-gpu.
- The r2 tests failed first against the r1 code: 17 failed, 12 passed. They cover:
  - terminal containment on + and −;
  - first-plan precedence and the role-conflict count;
  - gene-wide reversion when a different plan fails;
  - sequence edges;
  - minus-strand tie with a GC donor;
  - UTR-overlap reporting;
  - evaluator counts, omitted distances, undefined metrics, the unrounded tolerance, and CLI INCOMPLETE on a missing
    record, a duplicate record, a rows sha256 mismatch, a split mismatch, a duplicate rn and a non-PARITY_OK audit.
