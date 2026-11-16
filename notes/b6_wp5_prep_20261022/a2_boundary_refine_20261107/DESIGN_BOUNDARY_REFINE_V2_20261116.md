# Boundary refinement v2 and v2s: design for review BEFORE implementation (2026-11-16, draft 3)

**Status.** Design only. Nothing here is implemented except an exploratory prototype of the ORF search
(`a2/boundary_refine_v2_dev_20261116/proto_v2.py` on pgl-gpu, 1e817772…). Exploratory, NON-SCORING: no rule changes the
frozen A2 endpoint, P stays primary, and v1 (`PREREG_BOUNDARY_REFINE_V1_20261107.md` rev 5, code r5) stays registered
and unchanged. v2 and v2s are separately labelled rule families. Draft 1 was reviewed by Codex (REVISE, 10 findings);
draft 2 addressed them (round 2: all 10 resolved, 3 new findings on v2s); this draft addresses those.

**Author decision (2026-11-16).** Build v2 (ORF constraint + UTR fix); build v2s (v2 plus splice-site scoring) in
parallel with a separate agent; Codex reviews the design before anything is built.

## Prior exposure (disclosure)
- Known before this design: every epoch-8 and epoch-12 result; epoch-16 unrefined and v1 (k = 15) results for train and
  valid (boundary/interval/bp metrics, UTR-overlap counts, offset and last-digit distributions, teacher-forced digit
  accuracy); the published-model test. The motivation therefore uses epoch-16 and valid-split aggregates.
- Not yet computed: any v2 or v2s output on epoch 16 or on any valid-split record; anything on epoch 20.
- Prototype on dev data (epoch-12 train, 31 genes; fallback there was v1 at the same K): an ORF chain exists for 0
  genes at ±15, 1 at ±30, 13 at ±50; at ±50 boundary precision 0.232 → 0.293, within the 13 ORF genes 0.302 → 0.462.

## Data roles (fixed now)
- **Dev:** P outputs of epochs 8 and 12, TRAIN split only (24 windows). Parameters are selected on these only.
- **Evaluation:** epoch 16 = **retrospective** (aggregates already seen, above); epoch 20 = **prospective** (not
  trained yet). Both reuse the same loci: checkpoint persistence, not independent confirmation.
- **Both families are frozen (code, parameters, sha256, one registration file) before either is run on any evaluation
  data.** Neither is evaluated while the other is still under development.

## v2 rule
Input and frame as v1: normalized GSF; window sequence upper-cased, length L; 0-based half-open [a, b). Per gene:

1. **Unchanged cases** as r5: `<empty>`, no plan, a plan with CDS on both strands (`mixed_strand`). Malformed GSF raises
   GSFError.
2. **Orientation per plan.** A plan's strand is the strand of its CDS features (homogeneous by step 1; different plans
   may be on different strands). For a − plan the search runs on the reverse complement with [a, b) → [L − b, L − a);
   results are mapped back once. Roles per plan as v1: in 5'→3' order the first CDS start is `start`, the last CDS end
   is `stop`, all others `acceptor` / `donor`.
3. **Candidates** for a boundary with predicted coordinate x and role r: all p with max(0, x − K) ≤ p ≤ min(L, x + K)
   where the v1 motif of r holds. If there is none, the candidate set is {x} (no-hit fallback).
4. **ORF chain of a plan.** A choice of one candidate per boundary such that: every CDS has a < b; CDS are in order
   and do not overlap; the first CDS is ≥ 3 bp and the last CDS is ≥ 3 bp (≥ 6 bp when the plan has one CDS), so the
   start and stop codons lie wholly inside them (r5 containment); the concatenated oriented CDS sequence, translated
   from offset 0 (stored phase fields are ignored), has length % 3 = 0, first codon ATG, last codon TAA/TAG/TGA and no
   other in-frame stop, including codons spanning exon joins. A codon with a non-ACGT base is not a stop.
5. **Choice among ORF chains:** minimal total |displacement|; tie → the smallest tuple of **genomic (window-frame)**
   coordinates (a₁, b₁, a₂, b₂, …) with the plan's CDS listed in ascending genomic order.
6. **Several plans.** Plans are processed in listed order (greedy, not jointly optimal — stated limitation). A CDS
   feature already fixed by an earlier plan is locked: its candidate set for each boundary in the later plan is {fixed
   coordinate} if that coordinate is in the later plan's candidate set for its role there (step 3, relative to the
   ORIGINAL predicted coordinate), else empty. A plan with an empty candidate set or no ORF chain fails.
7. **Fallback.** If any plan of the gene fails, the whole gene takes the registered v1 output (r5, k = 15; its own
   tie and revert rules) — counted `v1_fallback`, and separately `lock_fail` when the failing plan had a locked feature.
8. **UTR rule** (ORF and fallback genes). Correspondence is by original transcript membership: for every plan, every
   UTR feature U and CDS feature C listed in that plan on the same strand, U.b = C.a (original) links U's b-end to C's
   a-end, and U.a = C.b links U's a-end to C's b-end. Each linked UTR end moves to the new coordinate of its CDS end.
   All links of all plans are collected first; if one UTR end has two different targets the gene reverts to its
   original text (`utr_ambiguous`). Updates are applied simultaneously. Afterwards, if any UTR has a ≥ b, or a UTR
   overlaps a CDS listed in the same plan where the original gene had no such overlap for that pair, the gene reverts
   to its original text (`utr_revert`).
   Guarantee: no NEW within-plan CDS/UTR overlap is introduced. Pre-existing overlaps stay and are counted.
9. **Phase fields** are left unchanged. Reported: genes where a CDS's stored phase letter differs from the phase
   implied by the returned chain in its first listing plan (`phase_mismatch_genes`), for the original and the returned
   gene. No claim of annotation validity is made.
10. **K = 50**, selected from {15, 30, 50} on epoch-12 train (prototype numbers above). Frozen at registration.

Counters per split: genes, orf, v1_fallback, lock_fail, unchanged (mixed strand / no plan), utr_ambiguous, utr_revert,
role conflicts (as r5), CDS/UTR overlap genes original and returned (within-plan and cross-plan separately),
phase_mismatch_genes original and returned.

## v2s rule (built by a separate agent)
v2 with a splice-site score. Steps 1–4 and 6–10 of v2 are unchanged; only the choice among ORF chains (step 5) and,
optionally, the fallback differ.

- **Training material.** Reference annotations of the corpus `train` split (pronghorn `corpus/b5_full_b6_v1.db`,
  geneList). Excluded: every row whose (species, chromosome, [start, fin)) overlaps any of the 60 cohort windows
  (train, valid, pilot, empty controls), found by genomic coordinates, not by row id; all valid/test rows. Junctions
  are deduplicated by (species, chromosome, genomic position, strand, type) across tiles, reverse-complement rows and
  transcripts. Background base frequencies come from the same permitted rows' window sequences. The extraction query,
  the excluded and retained row ids and the junction table are stored with sha256.
- **Model.** Two position weight matrices, pooled over species: donor = 9 positions (3 exonic + 6 intronic), acceptor
  = 23 positions (20 intronic + 3 exonic), read in transcript orientation (− strand sites from the reverse
  complement); log2 odds against the background; pseudocount 1 per base and position. Start and stop boundaries score
  0. **Missing bases:** a position that falls outside the window sequence or holds a non-ACGT base is omitted from the
  training counts of that matrix position, and contributes 0 to a score.
- **Objective for a chain:** S = Σ PWM score of its donor/acceptor boundaries − λ · Σ |displacement| (bp). Choose the
  ORF chain with maximal S; ties → minimal total displacement → the genomic tuple rule of v2 step 5.
- **Grid (complete):** λ ∈ {0, 0.05, 0.1, 0.2, 0.5}; fallback ∈ {v1 (as v2), pwm}. K stays 50. No other parameter
  is varied.
- **`pwm` fallback** = r5 with only the boundary ranking replaced: roles from the first plan listing the feature (as
  r5); candidates = motif positions within ±15 of the predicted coordinate, or {predicted coordinate} if none; choose
  the candidate with maximal (score − λ·|displacement|), ties → smaller |displacement| → lower genomic coordinate
  (start/stop boundaries have score 0, so they reduce to r5's nearest-motif rule); then r5's chain and containment
  revert, the mixed-strand rule, and the v2 UTR rule.
- **Selection on dev.** Eligible grid points: boundary recall, CDS bp precision and CDS bp recall on epoch-12 train
  all defined, and bp precision and bp recall each not lower than v2's by more than 0.01 (exact fractions). Among
  eligible points: highest boundary recall on epoch-12 train; ties → higher boundary recall on epoch-8 train → larger
  λ → fallback v1. If no point is eligible, v2s is recorded as "selection unsuccessful" and v2s = v2 unchanged; the
  tolerance is not relaxed and the grid is not extended. The selected point, the whole grid table and the PWMs are
  frozen with sha256.
- Deliverables: scorer + tests (failing-first where it changes behaviour), the grid table, a parameter file.

## Evaluation (both families; fixed now)
- Four arms, each computed from the same raw P records: **identity** (unrefined), **v1** (pristine frozen_r5 at
  k = 15), **v2**, **v2s**. The evaluator calls each arm directly; it does not obtain the unrefined arm by running a
  rule at radius 0.
- Metrics as r5 `eval_refine.py` (boundary sets, interval sets, strand-aware CDS bp P/R, dist_median), train and valid
  separately, never pooled, plus the counters above.
- **"Better than v1"** for v2 or v2s in a split: boundary recall strictly higher than v1's AND CDS bp precision and
  recall each not lower than v1's by more than 0.01 absolute (exact fractions). Any undefined value → false. A rule is
  reported as better at an epoch only if this holds in both train and valid.
- All results are reported whatever the outcome; no parameter is retuned after evaluation data are scored. Adoption of
  any rule for output is the author's decision.

## Process
- Failing-first tests, full suite kept, independent Codex review of each implementation, a real-data check that the
  v1 arm is byte-identical to frozen_r5 output, then freeze by sha256 and one registration file for both families
  before any evaluation run.
- Compute: CPU only (pgl-gpu / workstation); the corpus DB is read on pronghorn (read-only, documented container).

## Amendment 1 (2026-11-16, before any v2s dev scoring; draft 3 text above is unchanged, sha256 3e736d83…)
- **Junction definition for the PWMs.** The reference GSF has CDS and UTR features only, so a junction is a gap > 0
  between consecutive features of one transcript plan. Only introns flanked by CDS on both sides in at least one
  transcript plan of the retained rows are used (the population the donor/acceptor roles are applied to). UTR–UTR and
  UTR–CDS introns are not used for fitting, scoring or comparison.
- **Sampling of train rows:** rows whose md5(geneModel without the "-rc" suffix) starts with a two-hex-digit value
  < '10' (1/16 of tiles; forward and reverse-complement rows kept together).
- Noted by the extraction: the cohort files' `rn` equals the corpus DB `rn` − 1; all matching is by genomic coordinates.
  281 of 196,774 train rows overlap cohort windows and are excluded (158 train-tile, 64 pilot, 59 empty-control).

## Amendment 2 (2026-11-16, after the Codex review of the v2 implementation; before freeze and before any evaluation)
- A transcript plan that lists no CDS feature is non-coding and is exempt from the ORF requirement of steps 4–7 (it
  is skipped by the search; its UTR features still take part in the UTR rule). A gene none of whose plans lists a CDS
  is unchanged.
- A plan that lists the same CDS feature more than once has no ORF chain (→ fallback).
- The overlap prohibition of step 8 covers every UTR/CDS pair listed in the same plan, whatever their strands; only
  the linking of UTR ends requires the same strand.
- Counters: the `<empty>` sentinel is not a gene; a gene without a plan counts as a gene and as unchanged. (r5's v1
  counter `genes` counts genes with a plan only; the two are reported under their own arms.)
