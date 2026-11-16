# A2 probe spec — addendum for the B6 continuation, epochs 5–8 (DRAFT, not adopted)

Status: draft written 2026-10-28, **after observing the epoch 3 and epoch 4 probe results** of B6 (PROGRESS 2026-10-28:
progress rule false at both; decode endpoint false at both; CDS overlap at epoch 3/4 recorded as exploratory). Written
before any epoch 5–8 checkpoint exists (continuation job DeltaAI 3480041, STOP 16,398, submitted 2026-10-28 18:40 CDT,
PENDING at writing). Adoption is the author's decision.
- Adopted: `<date/time CDT, by the author — blank until adopted>`.
- Base spec: `notes/b6_wp5_prep_20261022/A2_PROBE_SPEC_20261025.md`. Everything not changed here stays as written.

## Checkpoints
B6 de novo view, the continuation link's epoch checkpoints and their step companions:

| epoch | update | pending_micro | role |
|---|---|---|---|
| 5 | 10,248 | 18 | monitoring only |
| 6 | 12,298 | 12 | monitoring only |
| 7 | 14,348 | 6 | monitoring only |
| 8 | 16,398 | 0 | **terminal assessment** (stage stop) |

Updates from 49,194 per-rank micro-batches per epoch and per-rank accumulation 24 (real B6 metas 2,049 / 4,099 /
6,149 / 8,199 with pending 18 / 12 / 6 / 0; Codex-confirmed against the trainer loop). Each is hash-recorded before
probing (`fetch_a2_ckpts.sh` HASHES.tsv). No best-checkpoint selection: epochs 5–7 are monitoring only and no
conclusion is drawn from the best of them. If the link ends before 16,398 (time limit), no terminal assessment is
made from an earlier epoch.

## Primary rules (thresholds unchanged; the two rules are reported separately)
1. **Progress rule** (probability cohort: 24 train gene tiles + 12 empty controls; frozen `probe_b6ck.py`
   2b77b2c9…, unrounded statistics `analyze_unrounded.py` d2768c94…): gap 95 % CI lower bound > 0 AND AUC ≥ 0.90.
2. **Decode endpoint** (decode cohort: 48 gene windows = 36 corpus tiles + pilot ranks 13–24, + 12 empty controls;
   wrapper 9ea32c6): (i) ≥ 16/48 non-empty valid, (ii) ≥ 2 signatures, (iii) ≤ 4/12 empty-control positives.
   txnum-v1 primary; frozen run in parallel and labelled separately.

The probability cohort and the decode cohort are distinct and are never pooled.

## Paired changes (descriptive)
Against B6 step 4,099 (pilot baseline) and epoch 4 (8,199), for every epoch 5–8 checkpoint:
- probability: per-tile gap change (mean, paired bootstrap 95 % CI over the 24 tiles, 2,000 resamples, seed 20261024,
  count of tiles improving) and AUC change (stratified bootstrap, gene and empty tiles resampled separately, same
  seed);
- decode: per-window status transitions (empty / non-empty-valid / invalid) by set, per grammar (4,099 has a txnum-v1
  run only; a missing reference run is recorded as such).

## Secondary diagnostics (exploratory; no localisation success threshold)
Computed by `a2_secondary.py` on the 36 corpus gene tiles that have a reference label (pilot windows have no
reference in `diag_rows.jsonl`; excluded and counted):
- coordinate domain: tile positions [0, L), L = len(sequence) = 30,720 (checked per tile; reverse-complement rows
  refused); GSF intervals read as half-open [start, end) for prediction and reference; out-of-domain predicted bases
  clipped and counted;
- strand policy: strand-aware primary (hit = reference CDS base at that position on the same strand);
  strand-agnostic reported alongside;
- whole cohort, unioned CDS base precision and recall: empty and invalid decodes predict nothing and their reference
  bases count as missed; sensitivity variant adds the parseable CDS of invalid decodes;
- conditional on a non-empty valid decode, separately; split breakdown train / valid;
- null: structure-preserving location randomisation — each predicted structure (all genes, segment lengths, strands
  unchanged) shifted by one uniform integer offset that keeps it inside [0, L); 1,000 replicates,
  random.Random(20261028), tiles in row order; null mean, 2.5/97.5 percentiles and one-sided empirical p for pooled
  strand-aware precision and recall. This replaces the earlier "reference CDS bp / 30,720" chance ratio.

## Decision consequences
- Epoch 8 (16,398) is the terminal assessment of this continuation. If it fails either primary rule, there is **no
  automatic extension**; any further training needs a new author decision with its own GPU budget.
- Epochs 5–7 never stop, extend or select anything.
