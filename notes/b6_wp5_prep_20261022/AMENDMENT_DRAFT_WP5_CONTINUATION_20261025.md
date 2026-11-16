# Draft amendment (candidate A47 / v1.37) — WP5 pilot readout and staged continuation of B6 and C2

Status: DRAFT for author approval. Not entered into `revision/protocols/PROTOCOL_B1_frozen_v1.md`. Earlier frozen
rules remain in force; G1, G2 and G3 (rule 13) are not changed.

## Disclosure
This amendment is written on 2026-10-25, **after** the WP5 pilot decodes were observed: B6 (de novo view) and C2 at
their step-4,099 pilot-final checkpoints decode `<empty>` on 300/300 pilot-panel windows (production decode 93c2307,
Codex-approved). The diagnostics and comparisons below were run after that observation. Only diagnostics D1–D5 were
registered before their first run (`WP5_EMPTY_DIAGNOSTIC_PREREG_20261024.md`, sha256 bb9c5ab3…); the shuffled-DNA
conditioning gaps, the empty-tile AUC, the step-2,049 comparison and the archived B5 checkpoint comparison are
subsequent exploratory analyses. The final panel has not been decoded or scored by any arm.
The pilot budget is N_pilot = 4,099 optimizer updates, the value fixed by author decision 18 (numeric amendment of A46
rule 11: floor(196,774 repaired-corpus train rows × 2 / 96)), replacing the freeze-checklist 4,142 on 198,828 rows
(`src/transgenic/training/b6_runtime.py` N_PILOT and the corpus freeze `n_pilot` record). The matched-budget controls
C3/C4/C6 use the same 4,099. One epoch is 49,194 micro-batches per rank (≈ 2,049.75 updates at 24 micro-batches per
update; leftover micro-batches carry across epochs), so epochs end at global steps 2,049, 4,099, 6,149 and 8,199
(epoch_01 metadata: update 2,049, 18 pending). An earlier draft's 8,196 (= 4 × 2,049) was an arithmetic error.

## 1. WP5 readout (rule 13 gates read on the pilot panel at N_pilot = 4,099)
- G1 (de novo): B6 − C2 transcript F1 = 0 − 0; lower bound 0 ≥ −1.0 pp: formally met, uninformative (both arms predict
  no transcripts).
- G2 (evidence): not evaluated at the time of writing (evidence-mode decode and C5 baseline pending); with zero de novo
  predictions it cannot establish an evidence-mode claim by itself.
- G3 (de novo mode): B6 transcript recall is 0. Same-panel B5 recall has not been computed; G3 fails whenever that B5
  recall is positive. Evidence-mode G3 is pending with G2.
- WP5 is therefore **not a "go"** under the work plan (WP5 → WP6 dependency). It is reported as degenerate at the
  4,099-update budget.

## 2. Findings that motivate continuation (diagnostic, non-scoring)
- Decode parity verified (cached = uncached; teacher-forced masked argmax = greedy).
- Between steps 2,049 and 4,099 the B6 model acquired gene-presence sensitivity (AUC of first-decision p(`<empty>`)
  between empty and gene training tiles 0.50 → 0.80; C2 at 4,099: 0.83), but sequence conditioning of the annotation
  tokens is not yet measurable (real − shuffled DNA log-probability gap ≈ 0.003–0.004 nats/token, CI includes 0).
- Under the same loss recipe, archived B5 seed 123 checkpoints show the same state at epoch 2 and clear conditioning
  at epochs 4 (gap 0.024, CI 0.014–0.034; AUC 0.94) and 8 (gap 0.126; AUC 0.97; gene-tile p(`<empty>`) median 0.32).
  B5 differs in architecture inputs and corpus mask; this shows learnability under the recipe only.
- The per-sample token-mean weighted CE gives the empty decision weight 1/7 for empty labels versus ~1/W for gene
  labels, consistent with the observed early empty preference.
- A separate decode-side defect was found: the frozen A24 grammar rejects valid transcription-order feature numbering
  (31/36 sampled corpus labels). Combined with the decoders' canonical-form check, the correct annotation of 31/36 sampled
  windows (57/111 gene blocks) cannot be emitted as a valid decode (executed check, `probe_scripts/frozen_canon_check.py`).
  A selectable grammar version txnum-v1 was implemented and independently approved; see rule 3.5.

## 3. Rule (proposed)
3.1 B6 and C2 continue from their pilot runs' last full training state (global step 4,000, optimizer, scheduler and RNG
state) under `configs/b6_400m_win_v3.json` (the full-run recipe; the pilot config differs only in its pilot block),
through a reviewed resume bridge that records the pilot→full transition and changes nothing else (seed, aug_seed, data
order, schedule, world size, bindings). Before continuing, (a) the restored training history must be verified
complete: optimizer and scheduler state, per-rank RNG states, sampler/data-order position, gradient-accumulation state,
stop-rule state (best validation value, best epoch, patience counter) and the shared initialization and corpus identity;
and (b) replaying steps 4,000→4,099 must reproduce the archived step-4,099 checkpoint bitwise (every tensor equal).
Full-history verification must pass before replay begins. Replay validation may run inline in each arm's first
continuation job: at step 4,099, before any update beyond that step, every replayed model tensor must equal its archived
counterpart bitwise (`torch.equal`, no tolerance); this obligation persists across any resume of that job's run. Missing
evidence, comparison error or mismatch aborts the job and returns to the author; it does not authorize a fresh run.
B6 runs first; C2 is submitted only after B6's replay passes, and C2 must independently pass the same gate before
advancing beyond 4,099.

3.2 This is an explicit, author-authorized exception to the work plan's "WP5 go" prerequisite for WP6. Stage 1 ends at
the end of epoch 4 (global step 8,199) for both arms. Budget cap for bridge validation plus Stage 1:
200 GPU-h total, including retries; a job that would exceed it is not submitted. Within it, bridge validation is capped
at 12 GPU-h for both arms together, counted from each continuation job's start to its recorded replay pass at 4,099
(including failed or retried attempts). Stage 2 (further epochs under the frozen stop rule: minimum de novo validation L_GSF, patience 3,
ceiling 22) requires a separate author authorization with its own cap.

3.3 Monitoring endpoints, fixed now (descriptive; the pilot and final panels are not scored; full definitions in
`A2_PROBE_SPEC_20261025.md`):
- exploratory progress: per arm, conditioning gap 95 % CI lower bound > 0 and AUC ≥ 0.90 on the fixed probe set
  (24 train gene tiles, 12 train empty tiles; files and hashes in `WP6_CONTINUATION_DECISION_PACKAGE_20261024.md`);
- meaningful-progress endpoint: ≥ 1/3 of the fixed gene decode windows (≥ 16 of 48) give a non-empty grammar-valid production
  decode, outputs are not a single template, and ≤ 1/3 of empty-control tiles give a non-empty decode.

3.4 Stage 1 does not complete WP6: C2 "full duration" and the B6 full run are complete only when the frozen stop rule
ends them. A run stopped for lack of Stage-2 authorization is an incomplete run, and the frozen final evaluation is
contingent on completing the prescribed stopping process. The WP6 full-run evaluation remains as frozen: best-validation checkpoints, the final panel used once, G1/G2/G3
unchanged, and the decision-1 fallback (B5 seed 123 headline) applies if G1 fails at the final evaluation.

3.5 Decode grammar for scored decodes (decided 2026-10-25 by Codex under the author's explicit delegation, "codex에게
물어보고 결정해", before any final-panel decode and before any arm produced a non-empty scored output): the primary
constrained decode for all applicable neural arms (B6 both modes, C2, C3/C4/C6, and B5 incl. the decision-1 fallback
headline) uses `gsf-grammar-txnum-v1` with `gsf-txnum-normalize-v1` (source 1f0790f). It makes two corrections to the A24
grammar: any unused feature number may be emitted (renumbered content-preservingly to the first-use canonical form
before the unchanged cap, canonical-form and structural-filter checks), and the erroneous `transcript count ≤ feature
count` planning bound is removed. Decodes that would change content on renumbering (duplicate, undefined or unused
features, duplicate isoforms) are refused. Frozen-grammar decodes are generated separately from the same checkpoints and
panels and reported alongside; A24's unconstrained parity control is kept where required. One implementation and fixed
generation settings are used for every arm; B5 integration is verified before any B5 scoring. Panels, metrics,
denominators, G1/G2/G3, checkpoint selection and stopping rules are unchanged, and the better grammar is not chosen
afterwards. Raw tokens, decoded GSF, normalized GSF, failures and provenance are retained.

## 4. What this amendment does not do
It does not change any gate, threshold, panel, metric, denominator, loss, recipe value or decode setting other than the rule 3.5 grammar; it does not
declare WP5 a "go"; it does not authorize Stage 2.
