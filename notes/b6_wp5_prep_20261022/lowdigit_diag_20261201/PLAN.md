# Low-digit diagnostics on B6 epoch 22 (2026-12-01): plan and readings stated before any output

Exploratory, NON-SCORING, no training, pgl-gpu only. Purpose: decide whether a low-digit training arm is worth GPU-h
(`../B6_LOWDIGIT_ARM_DESIGN_20261201.md` sections 6–7). Checkpoint: `a2/ckpt_e22/B6/epoch_22` (model da780969…), de novo
input, the 36 train/valid windows of COHORT_E12 (24 / 12; used many times before; nothing here is confirmation).
Known before writing: every epoch-22 result, including the post hoc re-analysis (last-digit −ln p ≈ ln 10, predictions
0 or 9 in 56–59 %), and Codex's motif-rule figure (≈ 52 %).

## D1. Does the decoder's last-digit output depend on base-level DNA position? (`dna_dep.py`)
Teacher forcing with the unchanged reference labels (as `tf_digits.py`), under input conditions:
- `orig`: the window DNA. Check: last-digit p(true) must equal `e22.records.jsonl` (max abs difference ≤ 1e-6), else stop.
- `shift+s`, s = 1…5: DNA moved right by s bases (`"N"*s + seq[:-s]`), so every feature lies at x + s while the label
  still says x. `shift-s`, s = 1…3: moved left (`seq[s:] + "N"*s`).
- `shuffle`: the window's bases in a seeded random order (all sequence information destroyed).
For each **novel** coordinate (first occurrence of the number in its window) the 10-way last-digit distribution is kept.
- Primary statistic, direction-specific (s = 1, 2, 3; coordinates with 0 ≤ d − s and d + s ≤ 9, d = true last digit):
  Dir(s) = ½·{[p₊ₛ(d+s) − p₊ₛ(d−s)] − [p₋ₛ(d+s) − p₋ₛ(d−s)]}. It is 0 for any response that does not depend on the
  direction of the shift (a constant 0/9 guess, or a distribution that merely flattens when the input is disturbed) and
  +1 for perfect tracking. Pooled over s = 1…3.
- Reported separately: the first coordinate of each window (every earlier token is non-coordinate, so the teacher-forced
  prefix does not contradict the shifted DNA; n = one per window) and later coordinates (the prefix contains unshifted
  coordinates, which can suppress tracking: "response under conflicting context").
- Descriptive only: one-sided T(s) = mean[p_shift(d+s) − p_orig(d+s)] for s = ±1…, total-variation distance between
  `orig` and shifted distributions, drop of p(true); mean ln p(true) and accuracy for digits 1–3 from the end under
  `orig` and `shuffle`.
- Uncertainty: 95 % percentile interval from 2,000 bootstrap resamples of loci (windows), per split.
- Reading, fixed now (pooled Dir over all novel coordinates): "directional response to base-level shifts" only if the
  interval is above 0 in both splits; "negligible" only if both upper bounds are below 0.02; intervals that contain 0
  with a larger upper bound are "not detected, not shown negligible"; otherwise "mixed".

## D2. Does the encoder memory hold base-level information? (`probe.py`)
The decoder's cross-attention memory (output of `downsample_states`, one 1,536-vector per 6 bases) is captured for
`orig` by a hook and saved.
- P-a, nucleotide identity: for up to 2,000 random bins j per window, linear softmax probes from memory[j] to the base
  at 6j + o, for each o = −3…8 (12 probes, 4 classes). Fit on the 24 train-split windows, tested on the 12 valid-split
  windows. Composition control: one probe whose target is the base at a random in-bin offset (0…5) of the same bin; a
  memory that keeps only the bin's base composition scores the same there as on an aligned target. The most frequent
  base is also reported.
- P-b, boundary offset: for each unique reference coordinate x (starts and ends separately), features = memory at bins
  x//6 − 1, x//6, x//6 + 1 reduced to 64 principal components (PCA fitted on the P-a training bins), 6-class probe on
  x mod 6. Because codon phase alone can give x mod 3, the tested quantity is **r versus r + 3 given the true phase**
  (chance 0.5). Control: the same probe trained with r / r + 3 swapped at random inside each phase class. Majority
  baselines (6-way and within-phase) are reported. Intervals: bootstrap over test loci, paired for the difference.
- Readings, fixed now: P-a "position-specific base identity linearly decodable" if test accuracy exceeds the
  composition control by ≥ 0.10 for at least 6 consecutive offsets. P-b "boundary offset within codon phase linearly
  decodable" if the paired interval of (probe − control) is above 0 and the probe's interval is above both 0.5 and
  the within-phase majority baseline.
- What the results can and cannot say (no decision is taken here):
  - A failed linear probe limits only what a linear probe recovers; it does not show the information is absent.
  - A successful nucleotide probe shows that base identity by position reaches the decoder's memory; it does not show
    that boundaries are localised or that the decoder can use it.
  - D1 "not detected" is not "absent" unless the negligible margin above is met.
  - The author decides what follows; the combinations are discussed in the report with these limits.
Limits: 36 windows; teacher forcing only; linear probes give a lower bound on what is recoverable.
Codex review of the scripts and this plan (12-01): REVISE, 8 findings (one-sided tracking positive without tracking;
prefix conflict; composition-only pass of P-a; codon-phase pass of P-b; unpaired control comparison; order-dependent
equality check; analyses not gated on the check; conclusions beyond the measurements) — all addressed above before any run.
