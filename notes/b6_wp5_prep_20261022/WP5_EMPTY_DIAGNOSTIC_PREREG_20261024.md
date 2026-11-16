# WP5 empty-decode diagnostic — pre-registration (2026-10-24, written before any diagnostic GPU run)

Status: DIAGNOSTIC, NOT WP5 EVIDENCE. Nothing here changes PROTOCOL_B1, the panels, the checkpoints, G1/G2/G3 or the
production decode outputs. Diagnostic outputs live under `/home/pgl/scratch1/wyim/wp5_decode/diag_20261024/` and are never
scored. Author authorized the diagnostic step on 2026-10-24 ("진행해") after Codex + Kimi consultation (ccloop round 8 +
direct Codex task).

## Known results at registration time
- C2 step_04099 (production decode 93c2307): 300/300 pilot windows `<empty>`.
- B6 step_04099, de novo arm: 300/300 `<empty>`. Start argmax `<s>` in all windows for both.
- Earlier parity probe (C2, 8 valid-split corpus tiles, ungrammared `</s><s>` start, greedy and beam 2): all `<empty>`,
  including tiles whose label has genes.
- Corpus label-empty rate (b5_full_b6_v1.db, measured job 6211986): train 30,720-nt tier 16,292/98,016 (16.6 %),
  all train tiers 22,696/196,774 (11.5 %).
- Correction recorded: A. thaliana is a training species; pilot loci are locus-disjoint, in-domain (B1 rule 10/16).

## Hypotheses
- H1 model prefers `<empty>` everywhere (undertraining / empty-mode collapse at 4,099 updates).
- H2 model produces genes on training tiles but not on unseen loci (memorization; poor locus generalization).
- H3 search/decoding bias (beam/length/EOS/grammar) hides non-empty hypotheses the model scores higher.
- H4 inference-path defect (cached vs uncached or decode vs teacher-forced divergence).

## Fixed diagnostic set
- 36 corpus tiles: 30,720 nt, forward strand, non-empty label; train 12 A. thaliana + 12 other species; valid 6 + 6
  (`diag_rows.jsonl`, seeded order `hash(rowid||'wp5diag20261024')`, job 6211986).
- First 12 pilot-panel windows in panel order (no reference scoring of pilot loci).
- Checkpoints: C2 step_04099 and B6 step_04099 (de novo view), both hash-verified.

## Measurements
- D1 first decision after `</s> <s>`: p(`<empty>`), summed p(digits), top-5 (raw, before grammar).
- D2 teacher-forced sum and mean log-prob of the reference label vs of `<s> <empty> </s>` (corpus tiles only).
- D3 grammar replay: every reference-label token must be in `allowed_next` of its prefix (corpus tiles).
- D4 generation: production (beam 2) vs greedy vs beam 2 with `<empty>` banned at the first decision; corpus subset
  and 4 pilot windows; record token count and grammar validity.
- D5 parity: greedy cached vs uncached tokens; teacher-forced masked argmax along the greedy path equals the greedy
  tokens.

## Interpretation rules (fixed now)
- H1 supported if p(`<empty>`) > 0.5 on most (≥ 2/3) train tiles AND log-prob(`<empty>`) > log-prob(reference) on
  most train tiles.
- H2 supported if train tiles mostly get non-empty production decodes while valid/pilot tiles get `<empty>`.
- H3 supported if log-prob(reference) > log-prob(`<empty>`) on most tiles yet production decodes are `<empty>`, or if
  a search variant (greedy) yields non-empty output where production does not.
- H4 supported by any D5 token mismatch, or by any D3 rejection of a reference label (a grammar defect).
- Forced non-empty decodes show conditional capability only; they are never scored and never a pilot result.
- Whatever the outcome, G1/G2 are still reported exactly per the frozen protocol; any change to the pilot criterion,
  a longer pilot or a direct WP6 route requires an author amendment that discloses it was written after observing
  the 300/300 `<empty>` result, plus separate GPU-budget approval.
- Any defect found in the decode path is fixed under the normal rule (failing test first, Codex review) before any
  gate number is computed from a modified decode path.
