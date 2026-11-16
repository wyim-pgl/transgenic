# Boundary refinement v1: registration before evaluation on epochs 12 and 16 (2026-11-07, revision 5 of 2026-11-10)

- Revision 2 addressed Codex ccloop round 15 (REVISE).
- Revision 3 addressed round 16 (REVISE).
- Revision 4 addressed round 17 (REVISE). The epoch-12 result (`e12/result.json` ebea6f9a…) was computed with r4.
- Revision 5 (2026-11-10, before any epoch-16 output exists) addresses a code review of r4. It hardens input handling
  and makes the terminal-codon check match this document. Details in "Revision 5" below.
- Earlier revisions are kept in `r1/` to `r4/`. The current code identity is SHA256SUMS_r5.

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

## Rule (refine_boundaries.py r5; sha256 in SHA256SUMS_r5)
Each predicted CDS boundary moves to the nearest position within ±k bp where its motif holds:

| Boundary | + strand | − strand |
|---|---|---|
| start | seq[a:a+3] = ATG | seq[b-3:b] = CAT |
| stop (inside the CDS end) | seq[b-3:b] ∈ TAA/TAG/TGA | seq[a:a+3] ∈ TTA/CTA/TCA |
| acceptor | seq[a-2:a] = AG | seq[b:b+2] = CT |
| donor | seq[b:b+2] ∈ GT/GC | seq[a-2:a] ∈ AC/GC |

- Roles come from the first transcript plan that lists the feature. Transcript order is ascending on + and descending
  on −.
- A gene in which any plan has CDS features on both strands is left unchanged and counted as `mixed_strand_genes` (r5).
- A tie goes to the lower coordinate. With no candidate, the boundary is unchanged.
- After snapping, all CDS features of the gene revert to the original if either of these holds:
  - any transcript plan would have an empty, reversed or overlapping CDS chain;
  - a terminal codon would not lie wholly inside its CDS. A start or stop feature must be ≥ 3 bp, and a single
    feature that is both start and stop must be ≥ 6 bp. This is checked against the roles the feature has in every
    plan that lists it, not only the first (r5; r4 checked first-plan roles only).
- Known limitations, reported rather than handled:
  - Roles are order-dependent when a shared CDS has different roles in different plans. These are counted as
    `role_conflicts`.
  - UTRs are not moved, so a refined CDS can overlap a UTR of its gene. `utr_overlap_genes` counts genes whose returned CDS overlaps a UTR of the
    same gene, using the refined coordinates or, after a revert, the original ones. The count can therefore include
    overlaps already present in the model output: at epoch 8 valid with k = 0 it is 1/25.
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

## Evaluation (eval_refine.py r5; sha256 in SHA256SUMS_r5)
- The input contract is enforced, and the run exits 3 with INCOMPLETE otherwise:
  - VERDICT.json and records.jsonl are readable, and the verdict is PARITY_OK;
  - VERDICT.json is an object, and every record has typed fields (`schema`):
    - locus_id, set and species are str;
    - rn is int (null allowed only in the pilot and empty sets, as in the audit contract);
    - parity.status is one of empty / non-empty-valid / invalid;
    - gsf_normalized is a non-empty normalized GSF str for non-empty-valid that parses (r5: every feature has ≥ 4
      fields, ASCII-integer start and end, strand + or −, and a name unique within its gene), and str or null
      otherwise;
  - rows have int rn, str split / species, a str gff that parses by the same rule, and a non-empty str sequence
    (`artifact`); every reference coordinate lies in [0, window length] (`artifact`);
  - every train/valid non-empty-valid prediction has every coordinate in [0, window length] (`schema`, r5);
  - locus_ids are unique;
  - the set counts equal the registered cohort exactly (train 24, valid 12, pilot 12, empty 12, no other set), and
    len == VERDICT.n;
  - the rows file is readable and parseable (`artifact`), has sha256 e6841e76…, and has unique rn;
  - the train/valid record rn sets equal the rows' rn sets per split, one-to-one (`rows_coverage`);
  - every row matches its record's species (the split is already fixed by the coverage check).
- Every k must be ≥ 0; a negative k is rejected before anything runs (exit 2).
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
- Development values under r2, r3 and r4 (`dev_e08_r2/3/4.json`, identical): the boundary counts are unchanged from
  r1. Epoch-8 train boundary
  matched by k:

  | k | 0 | 3 | 5 | 10 | 15 | 20 | 30 | 50 |
  |---|---|---|---|---|---|---|---|---|
  | matched (of 668) | 1 | 8 | 10 | 10 | 11 | 11 | 11 | 11 |

  - The selection stays k = 15.
  - At k = 15, utr_overlap_genes is 17/25 on train and 11/25 on valid (valid k = 0: 1/25).
  - At k = 15, the train median distance is 99.5 against 97.0 at k = 0, and the valid median is 122 against 119.
- Every result is reported whatever the outcome. k is not re-tuned on epoch 12 or 16.

## Revision 5 (2026-11-10)
- Trigger: a code review of r4 (10 findings). No epoch-16 output exists; the k = 15 selection and the criterion are
  unchanged.
- Changes:
  - Malformed GSF (non-integer or non-ASCII coordinate, strand other than + or −, fewer than 4 fields, duplicate
    feature name in a gene, or a coordinate too long for int conversion) raises `GSFError` in refine_boundaries and gives INCOMPLETE (`schema` for records,
    `artifact` for rows) in eval_refine. r4 crashed with a traceback, or silently dropped or overwrote features. The
    `<empty>` sentinel is no gene and passes through unchanged, as in r4.
  - Mixed-strand genes are left unchanged and counted, and their UTR overlap and role conflicts are still reported. r4 assigned roles from
    the first CDS's strand.
  - Terminal-codon containment uses every plan's roles. r4 used first-plan roles only, so a CDS that is internal in
    plan 1 but terminal in plan 2 could shrink below 3 bp without a revert.
  - `--k` rejects negative values. r4 ran them as no-ops and reported them as `k-15`.
  - Null rn is accepted only for the pilot and empty sets. The split comparison in the association check was removed
    because the coverage check already implies it. GSF parsing is in one function (`parse_gene`), used by both
    scripts. `ref_motif_check.py` is a finished reference analysis and was not changed.
- Real-data equivalence (pgl-gpu `work_r5/eq/`): on the epoch-8 records (k 3–50) and the epoch-12 records (k 15), the r5
  output equals the r4 output exactly after removing the new `mixed_strand_genes` key, which is 0 everywhere. A fresh
  r4 run reproduces `dev_e08_r4.json` (3751ddc7…) and `e12/result.json` (ebea6f9a…) byte for byte. In the real data,
  55 predictions and 36 references parse cleanly, and the one gene with a role conflict (valid_rn132152) satisfies the
  every-plan containment check. The registered epoch-12 result therefore stands unchanged.

## Tests
- r5: 69/69 pass.
- Codex review round 3 (2026-11-12): REVISE, 2 findings. A mixed-strand gene skipped role-conflict reporting, and
  deeply nested JSON in records or rows escaped as a RecursionError traceback. Fixed, with 3 tests that failed first on
  the round-3 code (3 failed, 66 passed). Round-3 files are kept in `r5c/`.
- Codex review round 2 (2026-11-12): REVISE, 2 findings. A huge coordinate (10^400) passed parsing and overflowed in the
  median with a traceback, and a mixed-strand gene skipped UTR-overlap reporting. Fixed with a window-bound rule for
  predictions and references (no real coordinate is outside its window: 0 of 984 prediction features at epochs 8/12,
  0 reference features) and overlap reporting on the unchanged gene. 5 tests added that failed first on the round-2 code
  (4 failed: the edge-inclusion control passed as intended). Round-2 files are kept in `r5b/`.
- Codex review round 1 of r5 (2026-11-12): REVISE, 2 findings. A coordinate longer than Python's int string limit
  escaped as a plain ValueError traceback, and the `<empty>` sentinel was rejected although r4 passed it through. Both
  fixed; 4 tests added that failed first on the round-1 code (4 failed, 57 passed). The round-1 files are kept in `r5a/`.
  The real-data equivalence with r4 was rerun after the fix and still holds.
- The 15 first r5 additions failed first against r4 (15 failed, 42 passed). They cover:
  - five malformed-GSF forms raising `GSFError`;
  - a mixed-strand gene left unchanged and counted;
  - a CDS internal in plan 1 and terminal in plan 2 (r4 returned a 2 bp CDS holding a stop; r5 reverts);
  - four malformed predictions and one malformed reference giving INCOMPLETE;
  - a negative k rejected;
  - null rn rejected outside the pilot and empty sets.
- r4: 42/42 pass. The r4 additions failed first against r3: 4 failed, 37 passed. They cover:
  - a non-object verdict;
  - an unhashable locus_id;
  - a non-empty-valid record with a null prediction;
  - a bad row field type;
  - a positive control with a real prediction (1/1/1 interval).
- The first r4 run on the real epoch-8 records returned INCOMPLETE (schema), because pilot rn is null in the audit
  contract. Null is now allowed for pilot/empty only, with a test.
- Field types of the epoch-12 records were checked without running the evaluator:
  - train/valid/empty rn int, pilot rn null;
  - all gsf_normalized str.
- r3 history: `test_refine.py` (18) and `test_eval.py` (18), 36/36.
- The r3 additions failed first against the r2 code: 7 failed, 28 passed. They cover:
  - UTR overlap counted on a reverted original;
  - a duplicate record rn (`rows_coverage`);
  - an unregistered split;
  - a missing rows file;
  - malformed rows JSON;
  - a missing record key;
  - a record removed from the pilot/empty sets.
- The split-mismatch test now expects `rows_coverage`, and a species-mismatch test expects `rows_association`.
- The r2 tests failed first against the r1 code: 17 failed, 12 passed. They cover:
  - terminal containment on + and −;
  - first-plan precedence and the role-conflict count;
  - gene-wide reversion when a different plan fails;
  - sequence edges;
  - minus-strand tie with a GC donor;
  - UTR-overlap reporting;
  - evaluator counts, omitted distances, undefined metrics, the unrounded tolerance, and CLI INCOMPLETE on a missing
    record, a duplicate record, a rows sha256 mismatch, a split mismatch, a duplicate rn and a non-PARITY_OK audit.
