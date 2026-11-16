# A2 Stage 1 — prospective probe and decode definitions (2026-10-25, fixed before any A2 checkpoint exists)

Status: monitoring definitions for the A2 continuation (amendment draft rule 3.3). Exploratory, non-scoring. Written
after the WP5 300/300 `<empty>` observation and after the exploratory B5/B6/C2 probes in
`WP6_CONTINUATION_DECISION_PACKAGE_20261024.md`; nothing below has been run on an A2 checkpoint. The pilot panel's
scored evaluation and the final panel are untouched.

## Checkpoints probed
Per arm (B6 de novo view, C2): the epoch checkpoints written by the A2 runs at global steps 6,149 (epoch 3) and 8,199
(epoch 4), plus the archived pilot step_04099 as baseline (already measured). Each is hash-recorded before probing.
No other checkpoint is selected post hoc.

## Fixed sets (copied verbatim; sha256)
- Gene tiles `diag_rows.jsonl` (e6841e7617cc68f9…; job 6211986): rows 0–23 = train split (12 A. thaliana + 12 other
  species), rows 24–35 = valid split (6 + 6). 30,720 nt, forward strand, non-empty labels.
- Empty controls `diag_empty_rows.jsonl` (d89bb1f43b6f160e…; job 6212085): 12 train tiles with label `<empty>`.
- Pilot windows: pilot panel order ranks 13–24 (WP5 decoded the whole pilot panel, all `<empty>`; these windows were not
  probed or inspected individually). Reuse of already-decoded windows is disclosed here.
- Scripts frozen as copies in `probe_scripts/` (probe_b6ck.py 2b77b2c9…, analyze_probe.py 613c33ea…).

## Probability metrics (raw model softmax, no grammar, no evidence for C2; B6 in de novo view)
- **Teacher-forced reference log-probability** per tile: decoder input `</s>` + label[:-1], target = full label token
  sequence from `gff_label_tokenizer("v3")`; `lp_ref_mean` = mean over ALL label tokens (structure and digits together,
  not decomposed) of log p(target token).
- **Conditioning gap** per train gene tile j: `lp_ref_mean(real DNA_j) − lp_ref_mean(DNA of tile perm[j])`, perm = Python
  `random.Random(20261024).shuffle` over rows 0–23. Report mean, paired bootstrap 95 % CI (2,000 resamples of tiles,
  seed 20261024, percentile), and count of tiles with gap > 0.
- **First-decision p(`<empty>`)**: softmax at the position after decoder prefix `[</s>, <s>]`. Report median and range on
  train gene tiles (real DNA) and on empty controls.
- **AUC**: P(p_empty(empty control) > p_empty(train gene tile)), ties counted 0.5 (12 × 24 pairs).

## Decode endpoint (production path)
- Decode: production `wp5_decode.py` settings (beam 2, grammar-constrained, cached generation, same logits processor
  and validity checks), source `src_1f0790f`, run twice: `--grammar frozen` (the protocol default) and
  `--grammar txnum-v1` (primary from rule 3.5; the frozen run is a separate generation, not a revalidation of txnum
  outputs).
  Pilot windows: `wp5_decode.py --loci 24`, endpoint counted on ranks 13–24 (ranks 1–12 reported separately).
  Corpus tiles (36 gene tiles, 12 empty controls): `wp5_decode.py` takes only panel loci, so a thin wrapper that imports
  its decode and validation functions unchanged is needed; it gets a failing-first test (wrapper output = `wp5_decode.py`
  output on a pilot locus) and a Codex review before first use.
- Per window record: empty / non-empty-valid / invalid (`invalid_gff`, `cap_error`, other failure) and the GSF string.
- **Meaningful-progress endpoint (all three, per arm, per grammar; txnum-v1 is the primary grammar, frozen reported
  alongside and labelled separately — see amendment draft rule 3.5)**:
  (i) ≥ 1/3 of gene windows give a non-empty valid decode: ≥ 16 of the 48 gene windows (36 corpus tiles + pilot ranks
  13–24), also reported split train / valid / pilot. The pooled endpoint can pass on training tiles alone, so it does not
  by itself establish held-out progress; the valid and pilot counts are always reported next to it.
  (ii) not one template (minimal diversity check): signature = the decoded token sequence with every maximal run of digit
  tokens replaced by one `N` token; the non-empty valid decodes must have ≥ 2 distinct signatures. The dominant
  signature's share of non-empty valid decodes is reported; this check alone does not exclude near-collapse.
  (iii) empty-control false positives: a control counts as positive if the decode emitted any token other than
  `<s> <empty> </s>` (non-empty, regardless of grammar validity or later failure). A control whose decode fails before an
  interpretable token sequence exists counts as positive (conservative). Denominator stays 12; pass if ≤ 4 positives.
- Known limit: under `--grammar frozen` the correct annotation of 31/36 gene tiles cannot be emitted as a valid decode
  (executed check `probe_scripts/frozen_canon_check.py`: 57/111 gene blocks need renaming, 0/57 pass the canonical check),
  so the frozen-grammar endpoint understates model ability.

## Progress rule (exploratory continuation gate, thresholds calibrated only on B5)
Per arm: gap 95 % CI lower bound > 0 AND AUC ≥ 0.90, decided on unrounded statistics (rounding is for display
only; the unrounded values and each criterion's boolean are stored with the results). Gap/AUC alone never establishes meaningful progress; that requires
the decode endpoint. Repeated checkpoint testing is descriptive; no multiplicity-adjusted claim. Stage 1 ends at 8,199
regardless of results; results go to the author, who decides Stage 2.
