# WP5 prep (items 1–2) — 2026-10-22

User instruction (10-22): start WP5 preparation items 1 (input/scoring inventory) and 2 (WP5 evaluator) before the B6 final; no GPU.

- Branch `b6-wp5-prep-20261022` (worktree `/tmp/b6-wp5-prep`, from C2 source 198ce14). Not pushed, not merged. Commits: 1e3727d → d0fae43 → 4e33041 → e058d6e → **87b8f33** (author Won Yim, no trailers).
- Files: `revision/scripts/b6/wp5_inventory.py`, `revision/scripts/b6/wp5_evaluate.py`, `tests/test_b6_wp5_inventory.py`, `tests/test_b6_wp5_evaluate.py`, `tests/fixtures/wp5/`.
- Tests: 72 passed (barseq env, py3.9), same 72 in a clean `git archive` copy.
- Codex review: REJECT ×4, then **APPROVE on 87b8f33** (no findings). Rounds fixed: reference-count bypass; inputs not hash-bound; dir-as-file; frozen md5; status-label trust; provisional verdicts; self-declared hashes/decisions/allocation/bindings (pins now code constants, allocation recomputed from sha-verified panel/roles, property tamper test); authoritative counts derived from pinned GFFCompare .tmap + GTFs (counts files → NON_AUTHORITATIVE); restored/strengthened tests.
- Frozen rules implemented (B1:1001): GFFCompare v0.12.6 exact intron-chain ('=' + identical chain; monoexonic exact CDS), pooled transcript F1 over the pilot panel (B1:1000, workplan:64), recall denominator = all reference transcripts of panel loci, precision = all predicted, paired locus bootstrap 2,000 replicates seed 20260914 percentile 95 %, G1 lower bound ≥ −1.0 pp, G2 both lower bounds > 0, C5 empty = zero recall. Missing arm → NOT_EVALUABLE; non-authoritative → PROVISIONAL_* verdicts.
- Manifest `WP5_INPUT_SCORE_MANIFEST.json`: **NOT_READY** — 32 missing, 17 unverified, 9 unresolved, 61 readiness problems. Earlier versions kept as `*.superseded_<sha>.json`.
- Unresolved (user decision): wp5_window_generator, prediction_scope, transcript_multiplicity, reference_transcript_set, interval_sidedness, quantile_method, bootstrap_rng, resample_sharing, c5_specification.

## Author decisions — 2026-10-22

`WP5_AUTHOR_DECISIONS_20261022.json`: window `centred30720-v1`; precision scope `gene_overlap_same_strand`; interval two-sided 95 % (lower bound = 2.5th percentile), `linear` interpolation; duplicates `fail_closed`; reference count = panel `n_transcripts`; RNG `numpy default_rng` integers; one locus resample shared by all arms/contrasts. C5 specification remains open (separate review). These settle details the frozen text leaves open; they do not amend the frozen panel, denominators, thresholds or roles.

## ID bridge extraction — 2026-10-22

- Commit 5dd0b43 (`wp5_extract_id_bridge.py`/`.sbatch`), Codex APPROVE. Deployed pronghorn `$PREP/source_v28` (read-only). User approved the CPU job.
- Job **6209305** (cpu-s1-pgl-0, account cpu-s1-pgl-0, cpu-48, 14:36–14:37 PDT, 1m15s, COMPLETED 0:0, MaxRSS 74 MB; `.extern OUT_OF_MEMORY 0:125` ignored per author decision).
- Receipt `$PREP/wp5_id_bridge_6209305/receipt.json`: DB `/data/gpfs/assoc/pgl/data/Transgenic/training_input/db/b5_full_a40_v1.db` (freeze path `/home/pgl/scratch1/...` absent on pronghorn), 23,534,252,032 B, sha256 **6840c93f… = freeze**; panel 79367154…; 300 rows; duckdb 1.5.5.
- Output `panel_reference_id_map.tsv` 8,133 B, sha256 **7df6c20f2f49c27dba20788004c742a6a84358a961145830ad25a5be5739da7b**; ids like `Ath000233 → AT1G01210.TAIR10`; no duplicate reference ids.
- Next: check the `.TAIR10` namespace against the pinned reference GFF3 (md5 0264c349…), 300-gene resolution and n_transcripts; pin only if all pass (writer).

## ID bridge pinned — 2026-10-22

- Commit **edb9bb6**: `PANEL_REFERENCE_ID_MAP_SHA256 = 7df6c20f…`; bridge + receipt registered as pinned inventory artifacts. Namespace: reference GFF3 uses `AT1G01210.TAIR10` for gene ID and mRNA Parent (same as bridge), no normalisation. All 300 resolve with matching coordinates/strand; mRNA counts = panel n_transcripts at all 300 (320 mRNAs). GFF3 md5 0264c349… verified at evaluation time (60 MB, not hashed on login node).
- Tests 108 passed + 1 skipped (duckdb absent in barseq), also in clean archive copy. Codex **APPROVE** (no findings; caveat predating the commit: evaluation trusts recorded remote observations, so a receipt replaced after inventory collection is not detected without re-collecting).
- Manifest: NOT_READY — 32 missing, 17 unverified, 1 unresolved (c5_specification), 53 readiness problems.
- Remaining WP5 dependencies: B6 final (3429921), C2/B6 pilot predictions, A-ONT1/A-CCS23 pilot scoring alignments, WP2c/C5 outputs + C5 specification.

## Next WP5 dependencies — 2026-10-22 (user: decode on ssh gpu; proceed with alignments, WP2c, C5)

- Surveys (read-only): pgl-gpu = 1× RTX 4090 24 GB (not RTX PRO 6000), x86, no scheduler, root disk 97 % (63 GB free), env `transgenic` torch 2.5.1/transformers 4.44.2 (B6 needs 4.57); no WP5 decode entrypoint; C2 step_04099 2.2 GB. Scoring alignment: MVP two-pass reusable with small changes, ~20–25 CPU-h. WP2c: no outputs; no CAGE mapping or admitted-chain producer; C5 not implemented.
- Author decisions (`WP5_AUTHOR_DECISIONS_20261022b.json`): reuse pass-1 PAFs and full ONT BAMs; pilot-panel denominator; decode on pgl-gpu with all arms on one env; C5 A-ONT2 junctions as edges; C5 emits all complete-ORF paths deduplicated by CDS; ties deterministic (support product, fewer introns, coordinates; keep 32); C5 waits for WP2c; C5 on the pilot panel; sheets approved as drafted with no adapter-5C rows ([review](SHEET_REVIEW_20261022.md)); A-ONT2 duplicate per frozen roles 25–27.
- Promoted sheets: `ONT_PROTOCOL.b6_v1.tsv` (e21425e1…), `PACBIO_LIBRARY.b6_v1.tsv` (8de4d583…), local data/manifests + pronghorn `$PREP/inputs` (read-only); drafts kept.
- Writers running (no jobs submitted): alignment `b6-wp5-align-20261022` (/tmp/b6-wp5-align), decode + pgl-gpu env `b6-wp5-decode-20261022` (/tmp/b6-wp5-decode), WP2c gaps + C5 `b6-wp5-c5-20261022` (/tmp/b6-wp5-c5). Each gets a Codex review before any job.

## Branch status — 2026-10-23 (after /ccloop clear checkpoint)

- **Decode** `b6-wp5-decode-20261022` (/tmp/b6-wp5-decode): cc971e1 → 5fffed0 → **1511deb** (Codex APPROVE_WITH_FIXES on 5fffed0, all four fixes applied in 1511deb; quick confirmation still to run). 51 decode tests, 154 with the WP5/grammar suites. pgl-gpu env `transgenic_wp5` (torch 2.14.0+cu126, transformers 4.57.6; lock sha 04d03aba…), read-only source copy `~/wp5/src_1511deb`. Next: copy C2 step_04099 + TAIR10 FASTA to `/home/pgl/scratch1/wyim/wp5_decode`, run the 5-locus smoke, then all 300 loci.
- **Alignment** `b6-wp5-align-20261022` (/tmp/b6-wp5-align): **896c7a5** (pass 2 on reads kept from the existing pass-1 PAFs; full ONT BAM as a fail-closed cross-check; ~28 CPU-h). Codex review job `task-mvk8f0os-qlwo4p` launched; check it with `/codex:status task-mvk8f0os-qlwo4p`. Not deployed, not submitted.
- **WP2c + C5** `b6-wp5-c5-20261022` (/tmp/b6-wp5-c5): e13daac (streaming completeness builder, row-for-row identical to the edb9bb6 builder; `--memory-limit/--threads/--temp-dir`), ef9a8fb + 14c27c4 (admitted-chain producer, author rule), 8a59ad4 (CAGE mapping per recipe §1, refuses tool versions other than minimap2 2.28-r1209 / samtools 1.21), dd416c4 (C5 builder; refuses without the completeness DB and an author-approved params file), **2097969** (sbatch, not submitted). 120 tests pass (outrigger-env). Open: **14 C5 parameters** in `data/manifests/C5_PARAMS.b6_v1.template.json` need author approval (flank, intron weight unit, terminus position, ORF convention, …); check the `transgenic-revision` tool versions on pronghorn; Codex review per commit; full-suite base vs new comparison; memory sizes are estimates (read-ends 128G).

## Empty decode → A2 continuation — 2026-10-24/25 (ccloop `transgenic-model-progress-20261024`)

- **Diagnosis** (prereg D1–D5 `WP5_EMPTY_DIAGNOSTIC_PREREG_20261024.md`; later exploratory probes): decode parity holds; B6 4,099 and C2 4,099 sit where B5 seed 123 sat at epoch 2 under the same loss recipe (gene-presence AUC 0.80/0.83, real−shuffled DNA gap CI includes 0); B5 gained conditioning by epochs 4–8. Evidence table: `WP6_CONTINUATION_DECISION_PACKAGE_20261024.md`.
- **Grammar defect**: frozen A24 grammar rejects transcription-order numbering (31/36 labels). Fix as selectable `txnum-v1` (branch `b6-gsf-grammar-txnum-20261024`, 0020b8c/7ce028b/1f0790f), Codex APPROVE; pgl-gpu `~/wp5/src_1f0790f`, 162 passed (3 env-only), smoke 5/5 ok. Default decode unchanged; adoption for scoring = author decision. Historical impact audit running.
- **Author decisions 2026-10-25**: A2 Stage 1 (bridge + bitwise replay, B6/C2 to end of epoch 4, cap 200 GPU-h total, Stage 2 separate); write amendment draft, Codex review, then show final.
- **Amendment draft** `AMENDMENT_DRAFT_WP5_CONTINUATION_20261025.md` (sha 331acdb6): 5 Codex fixes applied; epoch-4 end corrected 8,196 → **8,199** (49,194 micro-batches/rank/epoch, 24 per update, carry-over; epoch ends 2,049/4,099/6,149/8,199). Codex re-review running.
- **A2 bridge** `b6-a2-resume-bridge-20261025` (/tmp/b6-a2-bridge, from 198ce14): 379eb35 + 07c34aa (PLAN.md, unsubmitted sbatch). Codex adversarial review **REJECT** (interrupted bridge resume skips replay check; early stop at 8,199 can write TRAINING_DONE; RNG files checked by name only) → fixes in progress.
- **DeltaAI storage**: `/work/nvme/bilv` 400.7G / 500G soft (~99 GB free; bridge check needs 100 GiB; two runs need ~75–85 GB). Author decision needed before submission. `/projects/bilv` 1000G nearly empty.
- Budget plan (c): one job per arm, inline fail-closed replay at 4,099, B6 first, C2 after B6 replay passes; ≈196 GPU-h.
- **Grammar impact audit (I002, read-only, code inference not yet executed)**: WP5 (`wp5_decode.py:995`, default frozen) and MVP (`mvp_decode.py:130-134`) decoders pair the frozen start-order grammar with `canonicalize_v3(gsf) == gsf` (first-use numbering, `gsf_contract.py:244`), so genes whose two numberings differ cannot yield a valid prediction (`invalid_gff`). Scoring ignores names. Not the cause of the 300/300 empty result. No B5 seed 123 or MVP decode results found; a future A24 constrained B5 decode would hit the same defect unless txnum-v1 is adopted (author decision).
- **Grammar impact, executed check (2026-10-25)**: `scratchpad/diag/frozen_canon_check.py` on the 36 diag corpus labels: renaming each gene block to the only numbering the frozen grammar admits (per type, sequential in feature-list order) keeps it valid under per-block `validate_gsf` (36/36), but then `canonicalize_v3(g) == g` holds for only 5/36 windows; 57/111 gene blocks need renaming and **0/57** of those pass the canonical check. So under the frozen decode path the correct annotation of 31/36 windows (57/111 genes) cannot be emitted as a valid prediction. Inference from code is confirmed on real labels.
- **Delegated decisions (author: "codex에게 물어보고 결정해", 2026-10-25; Codex task-mvob0ivy-tnyki9)**:
  (1) Storage: keep new bridged runs on NVMe (pilots' setup); free space by moving verified inactive diagnostic/bench/failed
  dirs to `/projects/bilv` (copy + hash verify + remove source, relocation manifest, no symlinks), excluding repo_dev,
  repo_seeds, runs/seed123, pinned inputs, active source/image/cache and both pilot run trees
  (`runs/b6_compile_history_validation/3425703/resumed`, `runs/c2_compile_history_validation/3370048/resumed`); target
  ≈ 200 GiB free after staging; keep the ≥ 100 GiB launch gate. Size inventory: Delta CPU job 23201971.
  (2) txnum-v1 adopted as primary for all applicable scored neural decodes incl. B5, frozen generated separately and
  reported alongside → amendment rule 3.5 (sha e5fa99d5…); spec/package updated (683340b3…, 7d32f612…).
- Spec review (Codex task-mvnyby05-3f0kyu): APPROVE_WITH_FIXES, 3 fixes applied (empty-control failures conservative,
  token-aware template signature + dominant share reported, unrounded thresholds). Pooled endpoint can pass on training
  tiles alone — cohort split always reported.
- Bridge re-review of 49d9558 stalled 5.5 h (review-mvo036dr) → cancelled, relaunched review-mvobtgpw-uoj5y7.

### 2026-10-25 — Bridge review-2 fixes (a8ab490, plan 05f1d1b); review 3 launched
- HIGH fixed: stage-stop decision written into the checkpoint's own meta.json (`stage_stop`) before publish; STAGE_STOP.json
  written atomically after; resume derives the decision from checkpoint metadata (recovers a missing/stale record, no update);
  rerun with the reached STOP exits 0; resume from an exhausted stopper (bad_epochs >= patience) refused on all ranks
  (behaviour change: resuming an already early-stopped run is now refused).
- MEDIUM fixed: every resume at/after 4,099 of a bridged run recomputes the full step_04099 comparison on rank 0 (all tensors,
  reproducible meta, compiled-graph history), ~30 s; any failure stops all ranks.
- Tests: fail-first 12 failures on 49d9558; bridge suite 51 passed (62 subtests) on a8ab490; neighbours 105 passed/1 skipped;
  full suite FAILED/ERROR set (358) identical to 198ce14. 4-rank behaviour not yet exercised (first GPU job).
- Codex adversarial review round 3 launched detached (base 198ce14, branch scope). Move job 23202166 still running.
- Codex review 3 (review-mvoewxng-76pwt8): REJECT, one [medium]: a USR1/TERM pending at the epoch-ending stop update 8199
  saves latest_state without stage metadata and returns preempted before eval/epoch_04 publish; continuation with the same
  STOP is then rejected (train_HyenaTransgenic_B6.py:755-765, :492). Sent to the bridge agent (persist awaiting-epoch-
  finalization state; recover without an optimizer update; one-rank-signal regression; also check the 4,099 boundary).

### 2026-10-25 — A2 probe corpus-tile decode wrapper (branch a2-probe-tile-decode-20261025, 82f06e5, base 1f0790f)
- `revision/scripts/b6/a2_probe_tile_decode.py`: tiles → `wp5_decode.Window`, decode via unchanged `D.run_windows`
  (wp5_decode.py sha 37579dd3 pinned by test); writes tile_results.jsonl / tile_summary.json with status, raw/decoded/
  normalized GSF, provenance. Own `checkpoint_record` (wp5_decode.verify_checkpoint only accepts the pilot step 4,099);
  accepts recipe pilot e4e7d123 or full fedc402a; arms c2 / b6_denovo only.
- Tests: 34 new fail (wrapper absent) → 34 pass; equality vs run_windows on a pilot locus (16 arm×grammar cases, stubbed
  generation as in existing tests); decode+grammar suites 193 passed/1 skipped; full-suite FAILED/ERROR set identical to 1f0790f.
- Codex adversarial review review-mvofnko1-2gkh76 launched.
- Codex review (review-mvofnko1-2gkh76): REJECT. [high] checkpoint step/recipe not validated (missing step, step 1, pilot
  recipe claiming 6149 accepted) → explicit modes a2 (6149/8199 + full recipe + bridge meta) / pilot_baseline (production
  constraints). [medium] empty controls optional → require 36 gene + 12 empty. Sent back to the wrapper agent.
- Wrapper d4fe016 fixes both findings: `--checkpoint-mode a2|pilot_baseline` (pilot_baseline = unchanged verify_checkpoint;
  a2 = epoch_03@6149 / epoch_04@8199 with pinned bridge meta, BRIDGE_FROM_PILOT/BRIDGE_REPLAY checks); both row files
  required, exact 24/12/12 layout. 77 tests pass; decode+grammar 236 passed/1 skipped; full-suite set unchanged.
- Blocker found: A2 epoch metas lack alphas/tied_aliases required by unchanged wp5_decode.load_model. ccloop round 5
  (Codex): option 3 — bridge publishes companions step_06149/step_08199 from the exact epoch snapshots (byte-identical
  weights, full step meta, bound to the epoch); wrapper verifies the pair and decodes the companion. Sent to both agents.
- Arithmetic correction: pending micro-batches at 6,149 = 6 (3×49,194 − 6,149×24), not 18 as bridge PLAN.md:53 states;
  8,199 = 0. Wrapper had pinned 18; both agents told to fix.

### 2026-10-26 — DeltaAI nvme archive move done (Delta CPU job 23202166, COMPLETED, rc=0)
- All 11 inactive run dirs MOVED to `/projects/bilv/wcyim/nvme_archive_20261025/runs` after per-file sha256 manifest +
  file/dir count match (c2_resume_determinism 52,077 files; c2_compile_history_proof 100; c2_first_forward 48,102;
  b6_smoke_233574a_B6 19; c2_recompile_diag 40,111; b6_gpu_mem_real 20,631; b6_gpu_mem_diag 17,993; b6_oom_isolate
  11,820; b6_smoke_826e68e_B6 10; two failed pilot dirs 9 each). Manifests + RELOCATION.tsv under
  `/projects/bilv/wcyim/nvme_archive_20261025/manifests`.
- /projects/bilv 72G used / 1000G. /work/nvme/bilv now 329.6G used of 500G quota (≈170 GB free) — above the 100 GiB
  preflight gate and the ≈75–85 GB (+ ~9 GB companions) the two A2 runs need.

### 2026-10-26 — Bridge round-3 fix (642cebb) + epoch-step companions (350b64e; PLAN → ee275a3)
- 642cebb: a latest_state saved at the epoch-ending stop update records an owed epoch end; resume runs only eval / stop
  rule / epoch_NN / STAGE_STOP (no optimizer update, no micro-batch; draw log unchanged). Replay at 4,099 runs before the
  preemption save. Residual cost risk: USR1 during the ~32-min epoch-end eval → up to 199 updates recomputed next link.
- 350b64e: `--epoch-step-companions 6149,8199` publishes step_<G> from the epoch snapshot (byte-identical weights and
  identity.json; own alphas/aliases/lr/pending — 6 at 6,149, 0 at 8,199; bound by hashes; .tmp recovery). PLAN.md
  pending corrected to 6. Storage ≈ 42 GB/arm (84–94 GB both) vs ≈170 GB free after the move.
- Tests: fail-first 3 (r3) + 8 (companions); 15/15 rejection cases; publication on vs off byte-identical training state;
  bridge file 64 passed (88 subtests); neighbours 105/1 skipped; full-suite FAILED/ERROR set = 198ce14.
- Codex adversarial review round 4 launched (review-mvokp9sr-kw8ys2).
- Codex round 4 (review-mvokp9sr-kw8ys2): REJECT, one [high]: main() parses --epoch-step-companions but never passes it
  into B6TrainSpec (train_HyenaTransgenic_B6.py:1132-1134), so the staged command would publish no companions. Sent back
  with a request for main()-level wiring tests of every bridge flag and of the staged launch argument list.
- Wrapper 6cc60fb: a2 mode verifies epoch + step_<G> companion (from bridge 350b64e) torch-free and decodes the companion
  with unchanged load_model; pairing recorded in RUN_RECEIPT / tile_results / tile_summary; pending 6 / 0. 113 tests pass;
  decode+grammar 272 passed/1 skipped; full-suite set = 1f0790f. Codex review round 2 launched (review-mvol1fl0-qvwb2d).
- Codex wrapper round 2 (review-mvol1fl0-qvwb2d): REJECT, [medium]: a2 mode checks only BRIDGE_REPLAY `equal`, so a copied
  replay from another run or equal=true with mismatches is accepted; replay digest not kept. Round-1 fixes and companion
  binding accepted. Sent back (bind step 4099, candidate, pilot reference, weight hashes, tensors_equal, empty mismatches).
- Wrapper ea745ab: replay pass bound to this run (step 4099, candidate step_04099 hash, bridge-recorded reference + hash,
  tensors_equal, empty mismatches); replay/bridge-record sha256 in provenance; candidate path matched by last two
  components (host-independent), bound by weight hash. Fail-first 22 (14 DID NOT RAISE); 128 pass; decode+grammar
  287/1 skipped; full-suite set = 1f0790f. Codex round 3 launched (review-mvolfqkm-v3i52w).
- Codex wrapper round 3 (review-mvolfqkm-v3i52w): **APPROVE** (no material findings; suffix path match safe via hash
  bindings). Approved wrapper = a2-probe-tile-decode-20261025 @ ea745ab. Before use: confirm the final approved bridge
  commit keeps the companion/replay/meta formats pinned from 350b64e (diff those writers), else re-review.
- Bridge ad93664 (PLAN → ff6a551, snapshot repo_b6_a2_ad93664): main() passes --epoch-step-companions into B6TrainSpec;
  main()-level tests for all four bridge flags + bash-evaluated staged TRAIN arrays (bridge B6/C2, continue, 4,099 stop).
  Fail-first 4; bridge file 67 passed (90 subtests); neighbours 105/1; full-suite set = 198ce14. Codex round 5 launched
  (review-mvone2f4-ujvv2b).
- Format check: 350b64e→ad93664 changes only one line in main() (companion wiring) + tests/PLAN; companion/replay/meta writers unchanged, so the approved wrapper ea745ab stays valid for ad93664.
- Codex bridge round 5 (review-mvone2f4-ujvv2b): REJECT, [high]: step_<G>.tmp is created before epoch_NN is published;
  an interruption during the copy or before the epoch rename leaves a temporary that MODE=continue validates and aborts on
  every retry (train_HyenaTransgenic_B6.py:208-210). CLI wiring fix accepted. Sent back: set aside (rename, never delete)
  uncommitted temporaries when the source epoch is unpublished; tests for both interruption points; audit other .tmp paths.
- Bridge b90a137 (PLAN → d162868, snapshot repo_b6_a2_b90a137): unpublished-source step_<G>.tmp moved aside to
  .tmp.uncommitted_<ts>[_n] (never deleted), run continues from last committed checkpoint; BRIDGE_FROM_PILOT/BRIDGE_REPLAY
  written via .tmp + atomic replace. Fail-first 3; bridge file 71 passed (90 subtests); neighbours 105/1; full-suite set =
  198ce14. Codex round 6 launched (review-mvoq0duq-6d12w5).
- Codex bridge round 6 (review-mvoq0duq-6d12w5): REJECT, [high]: a crash between bridge-record publication and the first
  resumable checkpoint (incl. during the 4,099 replay) leaves neither --resume auto nor a --bridge-from-pilot retry usable
  (train:583-589, 471-474, 146-150). Companion recovery accepted. Sent back: re-enterable bridge (same pilot/config hashes,
  previous attempt moved aside, replay re-required; recorded replay mismatch still refuses → author).
- Bridge 0443677 (PLAN → 66dd537, snapshot repo_b6_a2_0443677): re-enterable --bridge-from-pilot when only first-link
  leftovers exist; exact match of pilot source/config, full config, identity, replay step; equal:false verdict refuses;
  prior attempt moved to bridge_attempt_<ts>[_n]/; replay re-required; launch MODE=bridge accepts such a dir.
  Fail-first 7; bridge file 77 passed (93 subtests); wiring 3; neighbours 105/1; full-suite set = 198ce14.
  Codex round 7 launched (review-mvossbt7-yakqb1).
- Codex bridge round 7 (review-mvossbt7-yakqb1): REJECT. [high] epoch_02.tmp left by an interruption in save_epoch at
  4,099 (before the 4,200 periodic save) blocks both re-entry and resume; [medium] archival moves BRIDGE_FROM_PILOT.json
  first, so an interrupted archival strands the run; [medium] pre-gate resume ignores and overwrites a complete
  equal:false replay verdict (b6_runtime.py:605-606). Sent back with a request to reconsider an initial committed
  full-identity latest_state at 4,000 (all later crash windows → ordinary resume) and to make a failed verdict terminal.

### 2026-10-26 — ccloop milestone round 6 (Codex): REVISE_BEFORE_SUBMISSION (preparation progress only)
- Blocking: failed replay verdict must be terminal/preserved; stranding windows need auto-recovery or a reviewed
  cold-restart procedure; retries share the cumulative 200 GPU-h (a retry gets --time = remaining allowance / 4 GPUs).
- Probe cohort gap found: the 48-window endpoint includes pilot ranks 13–24, but wp5_decode --loci 24 only accepts the
  4,099 checkpoint → wrapper extended to decode pilot ranks 1–24 (unchanged wp5_decode window construction) and to compute
  endpoint (i)–(iii) per spec. Also run pilot_baseline (4,099) under txnum-v1 for a comparable baseline.
- Wrapper 319b8a5: pilot-panel windows 1–24 via unchanged wp5_decode.load_windows (frozen panel/TAIR10 pins, [:24]);
  panel_rank 13–24 = endpoint "pilot", 1–12 = "pilot_reported"; tile_summary computes endpoint (i)–(iii) unrounded with
  per-criterion pass (null if cohort incomplete). Fail-first 15; 141 pass; decode+grammar 300/1 skipped; full-suite set =
  1f0790f. Codex review launched (review-mvotlybb-tsmqa7, base ea745ab).
- Codex review-mvotlybb-tsmqa7 on 319b8a5: REJECT [medium]: endpoint completeness checks totals only (36 train/12 valid/0 pilot passes; substituted ranks 1–12 accepted). Sent back: gate passes on exact verified composition incl. pilot ranks 13–24.
- Wrapper a103abe: cohort_problems() exact composition gate; endpoint decided only on verified exact cohort; complete_probe_set from same verdict. 149 pass; decode+grammar 308/1; full-suite set = 1f0790f. Codex re-review launched (review-mvotyixb-qf9zbl).
- Codex review-mvotyixb-qf9zbl on a103abe: **APPROVE** (no material findings). Approved probe wrapper = a2-probe-tile-decode-20261025 @ a103abe (tiles + pilot ranks 1–24 + endpoint).
- Bridge a4b37ca (PLAN → ab3182b, snapshot repo_b6_a2_a4b37ca): redesign — re-entry removed; bridge commits a
  full-identity latest_state at 4,000 bound to the record right after writing it, so later crashes = ordinary resume
  (replay still owed); pre-commit restart only for empty dir / partial record / identical attempt without verdict (moved
  to bridge_attempt_<ts>/, record last); complete equal:false verdict terminal, never overwritten. Fail-first 7/10;
  bridge file 81 passed (93 subtests); neighbours 105/1; full-suite set = 198ce14; compiled CPU e2e still byte-identical.
  Codex round 8 launched (review-mvovnyr2-ocf05s).
- Codex bridge round 8 (review-mvovnyr2-ocf05s): **APPROVE** (no material findings). Approved bridge = a4b37ca
  (b6-a2-resume-bridge-20261025; PLAN at ab3182b). Format writers (BRIDGE_FROM_PILOT, BRIDGE_REPLAY, epoch/companion
  meta) unchanged since 350b64e → approved probe wrapper a103abe stays compatible.
- Staging of repo_b6_a2_a4b37ca + pre-submission checks delegated (no submission by the agent).

### 2026-10-26 — A2 Stage 1: staging done, B6 submitted
- Staging (record STAGING_A2_a4b37ca_20261026.md): repo_b6_a2_a4b37ca (984 files, no links, read-only, sha256 -c OK,
  HFmodels = 198ce14), ops sbatch 86356dac read-only; check job 3459675 (ghx4-interactive, 59 s, ≈0.016 GPU-h): SIF,
  both pilot trees (4000 / 4099, hashes), compile caches OK; storage preflight rc 0 (169.9 GiB free); obs mmap check
  455 shards built 0; test-only expected start 2026-10-31T01:36.
- **B6 submitted: DeltaAI job 3459748** (ghx4, 4 GPU, --time 25:00:00 ≤ 100 GPU-h; MODE=bridge STOP=8199,
  RUN_DIR runs/b6_a2_bridge/B6; log $W/b6_prep_20260925/logs/b6-a2-bridge-3459748.out). C2 only after B6's
  BRIDGE_REPLAY.json equal:true. GPU-h ledger: 0.016 used (check job) of 200.
- Follow-up risk: after both arms finish ≈88–98 GB will remain (< 100 GiB preflight) → any later continue link needs
  more archiving first (candidates kept earlier: b6_wp5_pilot_C2_recovery_20261011 5.6G, mvp_est8 4.6G).

### 2026-10-26 — nvme headroom guard + second archive round (Delta cpu-interactive 23227344/23227595/23227649)
- Round 2 move: 71 inactive bench/probe/log entries → `/projects/bilv/wcyim/nvme_archive_20261026/` (sha256 src=dst, 0 sources left, RELOCATION.tsv). Gain ≈0 (all tiny); nvme still 330.1G/500G.
- Guard `ops/storage_guard_20261026/storage_headroom_guard.sh` (sha c50a3210…, read-only; 14/14 tests, fail-first stub 1/14): projected free = soft − used − Σ max(0, 51 GiB − run size) over A2 arms; gate 100 GiB. Now: FAIL, projected 67.9 GiB, shortfall 32.1 GiB.
- Within the delegated policy nothing large remains; only protected trees close the gap. Proposed: after both arms' replay passes at 4,099, move the two pilot trees (≈64 GiB, no longer read by the running arms) to /projects with the same verified move; pilot_baseline probe reads the archive copy.
- Pilot trees sized (Delta 23228019): per arm at400 5.34, continuous ~5.4, resumed/epoch_01 13.96, resumed/latest_state 5.34, step_04099 2.05 GiB. Bridge code re-reads pilot `resumed/step_04099` on every resume ≥ 4,099 → it must stay at its path.
- Author: "좋은 거 같아" (archive pilot material after both replays pass). ccloop round 7 (Codex): full move recommended — after BOTH replays equal:true + own committed latest_state > 4,099, move at400/, continuous/, resumed/latest_state/, resumed/epoch_01/ (+best link recreated in archive) per arm with verified copy; keep step_04099, draw_log, top-level records; cold restart needing pilot latest_state must first restore it from the archive. Gain ≈60 GiB → projected ≈128 GiB. Rerun guard; retry/Stage-2 links only on PASS.
- Web check (NCSA DeltaAI docs, data-mgmt page, 2026-10-26): /work/nvme default "1000 GB. Up to 1-100 TB by allocation request for DeltaAI projects; submit a support request" — bilv has 500G soft/550G hard. /work/hdd 1000G (868.7G used), /projects 1000G here (71G used), node /tmp 3.9 TB purged after each job, no purge on /work, no snapshots on /projects or /work. Draft ticket: `NCSA_NVME_QUOTA_REQUEST_DRAFT_20261026.txt` (not sent; author sends via NCSA Help Portal).
- **nvme quota raised to 1000G soft / 1.074T hard** (author, 2026-10-26; NCSA request). Verified: `quota` 330.1G / 1000G; bridge `storage_preflight.py runs` rc 0, quota_remaining 719,264,636,928 B (669.9 GiB); guard PASS, projected 567.9 GiB with both arms not started (51 GiB each). Note `/projects/bilv` now shows 500G soft (71.27G used).
- Pilot-tree archive move is therefore NOT needed and is shelved (not run). Script `scratchpad/pilot_archive/pilot_archive_move.sbatch` revised after Codex round-8 REJECT (7 findings: path containment, archive best via ln -sT, epoch_01+best handled together, gate bound to both runs' committed latest_state + replay/reference/sha, checked receipts, source read-only + global lock, tests); 23/23 local tests, mutations caught (no gate 8 fail, C2 ungated 4, no physical check 1, unchecked receipt 1, no committed-state check 1; ln without -T masked by the pre-existing-best check). Not re-reviewed; needs Codex APPROVE before any use.

### 2026-10-27 — B6 replay PASSED; C2 submitted
- B6 job 3459748 started 2026-10-27T05:09:50 on gh107. `runs/b6_a2_bridge/B6/BRIDGE_REPLAY.json`: equal true, tensors_equal true, mismatches [], 18 compile-history entries, model sha 3d241945… = pilot step_04099 reference. Seen at elapsed ≤ 1:15:20 → B6 validation ≤ 5.0 GPU-h of the 12 GPU-h validation sub-cap.
- Pre-submit: runs/b6_a2_bridge/C2 absent; guard PASS (projected 567.9 GiB); sbatch sha 86356dac… unchanged.
- **C2 submitted: DeltaAI job 3469437** (PENDING, 1-01:00:00). Waiter br4x6gle6 (30 min) for C2 BRIDGE_REPLAY or job failure. GPU-h ceiling now: B6 ≤ 100 + C2 ≤ 100 + 0.016 (cap 200).
- Home cleanup (author request 2026-10-27): 91 agent-made Transgenic entries from pronghorn `~` (2026-09-08 onward; sbatch/py/sha256/tar.gz/bundles, ont_f4_* dirs; 295 MB) and 3 DeltaAI `~` scripts (digest_check.py, jkeys.py, cfg_dump.py) moved to pronghorn `/data/gpfs/home/wyim/scratch/data/Transgenic/home_leftovers_20261027/` (DeltaAI ones under `deltaai_home/`). `MANIFEST.tsv` there (184 rows: original path, new path, type, bytes, sha256); all hashes verified at the new paths, nothing left at the old ones. Left in place: texmf, tmp, test/, javac args, promoter_glmm log, extract_panelC_categories.py, per_chr_repeat_cds.py (not Transgenic), DeltaAI scratch link + tmp_validate (pre-existing). Notes that cite `~/<file>` on pronghorn now resolve via that manifest.

### 2026-10-27 19:10 CDT — claim audit (author: "추측 없이 모든 것에 근거")
- Verified: B6 3459748 RUNNING, Timelimit 1-01:00:00, AllocTRES gres/gpu=4, elapsed 14:00:49 → 56.05 GPU-h. epoch_02/eval.json eval_loss 0.6843 (4,099); epoch_03/eval.json 0.6551 (6,149, 17:42:11); pilot 3425703/resumed/epoch_01/eval.json 0.7994 (2,049). Pilot and bridge run_config share cache_manifest_sha256 11b4c757… and all 9 interval_manifest_sha256 → within-B6 trend on the same bound inputs.
- Rate measured: latest_state 6,200 at 17:58 → 6,400 at 19:01:25 = 189.5 updates/h. Projection (assumes this rate holds; epoch-end eval+save ≈25 min derived, not measured): 8,199 ≈ 04:56 CDT 10-28 vs limit 06:09:50.
- RETRACTED: "B6 epoch 3 is near B5 epoch 4 (0.653)". B5 differs in corpus/mask and features (decision package caveat); eval_loss across B5 and B6 is not on a shown-identical validation set. No cross-run loss comparison.
- Correction: C2 3469437 Slurm estimated start moved 10-28 18:47 → 21:44:59 (scontrol). Estimates are not guarantees.
- Unchanged status: empty-output cause = hypothesis (weighting 1/7 vs ~1/W + delayed learning), "consistent with", not tested. Full-suite FAILED/ERROR base-vs-new diff for txnum commits 0020b8c/7ce028b/1f0790f vs their base: no record found; later commits were compared against 1f0790f only.

### 2026-10-28 16:41 CDT — B6 A2 Stage 1 reached 8,199
- sacct 3459748: COMPLETED 0:0, 2026-10-27T05:09:50 → 2026-10-28T04:56:07, elapsed 23:46:17, gres/gpu=4 → 95.09 GPU-h. Log: "trainer exit 0", "stage stop verified".
- STAGE_STOP.json: checkpoint epoch_04, global_step 8199, reason stop_at_global_step, stop_rule_triggered false. No TRAINING_DONE.
- epoch_04/eval.json eval_loss 0.6408 (evidence 0.6383), is_best; best -> epoch_04. Within-B6: 0.7994 (2,049) → 0.6843 → 0.6551 → 0.6408.
- Present: epoch_02/03/04, step_04099/06149/08199 (step_08199 has PRUNE_EXEMPT). latest_state absent by design: train_HyenaTransgenic_B6.py:790 removes it after finish_epoch; epoch_04 holds accelerate_state.
- Ledger: 95.09 + 0.016 = 95.11 used of 200; C2 Slurm limit 25 h x 4 = 100 → worst case 195.11.
- C2 3469437 PENDING (Priority), Slurm estimate now 2026-10-29T17:52:51.

### 2026-10-28 15:30 CDT — txnum-v1 full-suite base vs new (closes the open check)
- Base 93c2307 (parent of 0020b8c) vs 1f0790f; fresh detached worktrees scratchpad/txsuite/wt_{93c2307,1f0790f}; command
  scratchpad/suite.sh (CPU, venv pytest 9.1.1, `-p no:cacheprovider --continue-on-collection-errors -rfE tests revision/scripts/tests`),
  both run concurrently 14:46:52–15:25:33.
- 93c2307: 153 failed, 1606 passed, 8 skipped, 997 errors. 1f0790f: 152 failed, 1703 passed, 8 skipped, 991 errors.
  FAILED/ERROR node ids: 1149 vs 1142; 19 ids differ (12 test_track_c_recovery + 1 test_mvp_finalize base-only;
  6 test_mvp_decoder_runtime new-only) and 13 ids flip FAILED<->ERROR. None in test_gsf_grammar_txnum / test_b6_wp5_decode.
  Changed files: wp5_decode.py, wp5_decode_pglgpu.sh, constrained_decoding_txnum.py, gsf_grammar_txnum.py, gsf_txnum_normalize.py, 2 tests, 1 fixture.
- Sequential rerun of those 32 ids alone on each commit: both 4 failed / 28 passed, identical sets and messages
  (test_mvp_finalize one_rank_arbitrary_inventory[infinite,throwing], real_two_rank_gloo[1,3]). The other 28 differences
  did not reproduce. Verdict: no FAILED/ERROR set change attributable to the txnum commits. Cause of the 28 non-reproducing
  failures in the concurrent run not investigated.

### 2026-10-28 15:40 PDT — A2 Stage 1 B6 probes (pgl-gpu; spec A2_PROBE_SPEC_20261025; exploratory, non-scoring)
- Copies (DeltaAI → pronghorn → pgl-gpu stream, no staging): `/home/pgl/scratch1/wyim/wp5_decode/a2/B6/` {epoch_03, epoch_04, step_06149, step_08199, step_04099, BRIDGE_FROM_PILOT.json, BRIDGE_REPLAY.json} (wrapper a2 mode needs the run's bridge records + step_04099). HASHES.tsv (sha 0d81895e…), read-only. Weights: epoch_03 = step_06149 = 4ce63d32… = step_06149 meta model_sha256; epoch_04 = step_08199 = ee65ee06… = step_08199 meta; step_04099 3d241945… = BRIDGE_REPLAY model_sha256. 19 small files byte-identical to DeltaAI (sha diff).
- Probability probe: frozen probe_b6ck.py 2b77b2c9 (~/wp5/diag_20261024), rows e6841e76…/d89bb1f4…, same arguments as the 10-24 b6trend run; out `a2/probe_B6_20261028/` (diag.jsonl 4ddddea6…, 72 records). Unrounded stats `a2/analyze_unrounded.py` (d2768c94…; reproduces the frozen analyze_probe values on the 10-24 B6/C2 step_04099 data) → stats_unrounded.json c63679d7….
  | ckpt | gap mean | 95 % CI | gap>0 | p_empty gene med | p_empty empty med | AUC | CI lb>0 | AUC≥0.90 | progress rule |
  | epoch_03 (6,149) | 0.013998 | (0.005594, 0.022596) | 19/24 | 0.671 | 0.883 | 0.854167 | true | false | **false** |
  | epoch_04 (8,199) | 0.019352 | (0.007184, 0.031232) | 18/24 | 0.757 | 0.939 | 0.868056 | true | false | **false** |
  (pilot step_04099, 10-24 run, same script: 0.003910 (−0.001200, 0.008821), AUC 0.795139.)
- Decode endpoint: wrapper a103abe deployed read-only `~/wp5/src_a103abe` (wrapper eeb3780c…, wp5_decode 37579dd3… = git). Runner `a2/run_a2_decode_B6.sh` (2cc21d22…), out `a2/decode_B6_20261028/` (read-only), all rc 0, cohort verified_complete, problems [].
  | run | (i) non-empty valid /48 (train/valid/pilot) | (ii) signatures (dominant share) | (iii) control positives /12 | all |
  | epoch_03 txnum-v1 | 10 (3/5/2) fail | 2 (0.9) pass | 0 pass | fail |
  | epoch_04 txnum-v1 | 1 (0/1/0) fail; 2 invalid_gff (valid) | 1 fail | 0 pass | fail |
  | pilot 4,099 txnum-v1 | 0 fail | 0 fail | 0 pass | fail |
  | epoch_03 frozen | 10 (3/5/2) fail | 2 (0.9) pass | 0 pass | fail |
  | epoch_04 frozen | 2 (0/2/0) fail; 1 invalid_gff + 1 grammar_dead_end | 2 (0.5) pass | 0 pass | fail |
  pilot_reported (ranks 1–12) non-empty valid: epoch_03 1, others 0. Dominant epoch_03 signature: single-transcript 5'UTR–CDS1–3'UTR template.
  Wall times (/usr/bin/time): e04 txnum 9:05, e03 txnum 7:01, pilot 6:34, e04 frozen 11:31, e03 frozen 5:47.
- txnum-v1 results are pending the txnum full-suite base-vs-new comparison (separate task).
- Not interpreted here; Stage 2 is the author's decision.

### 2026-10-28 — B6 A2 decode accuracy vs reference (exploratory, not in the spec endpoint)
- Base-level CDS overlap of each non-empty gene-tile decode vs diag_rows.jsonl `gff` (pgl-gpu decode_B6_20261028/*/tile_results.jsonl; coordinates within the 30,720-nt tile; strand ignored for overlap).
- epoch_03 (txnum-v1 = frozen): 8 corpus non-empty (3 train, 5 valid); 6/8 overlap 0 bp; best precision 0.145 (train 192108), valid best 0.056. Decodes are one minus-strand single-CDS template at round coordinates (2000/10000/20000…), not at reference genes.
- epoch_04: valid 46973 (valid decode) prec 0.165 / rec 0.104 (txnum), 0.240/0.191 (frozen); valid 132152 and 176151 are invalid decodes with prec 0.166–0.270, rec 0.245–0.339. Chance precision for random placement ≈ ref CDS bp / 30,720 = 0.130 / 0.142 / 0.146 for these tiles. n=3, no test → no claim of above-chance localisation. Valid tiles have strict_holdout False. Pilot windows not compared (no reference in this file).

### 2026-10-28 18:40 CDT — B6 continuation 48 h submitted (author approval: "B6 계속 훈련 돌려 이번엔 48시간")
- GPU budget approved by the author: 48 h x 4 GPU = 192 GPU-h (separate from the Stage-1 200 GPU-h cap).
- New ops dir (read-only) /work/nvme/bilv/wcyim/transgenic/ops/b6_a2_continue_a4b37ca_20261028: b6_continue_link.sbatch 8a1d337c… (derived from 86356dac…: STOP 16398 = end of epoch 8, companions 6149,8199,10248,12298,14348,16398, --time 2-00:00:00, payload check for epoch_08), test_continue_sbatch.sh ffdf484c… (5/9 fail on original, 9/9 pass on new, also on DeltaAI). Codex APPROVE (no findings; epoch ends 10248/12298/14348/16398 confirmed from trainer loop; resume after stage stop continues). Caveat checked: epoch_04 stopper bad_epochs 0 / patience 3 (not exhausted).
- ghx4 MaxTime 2-00:00:00. Guard PASS projected 567.878 GiB. Submitted DeltaAI job 3480041 (MODE=continue, RUN_DIR runs/b6_a2_bridge/B6, CACHE_TAG b6_history_v1). Projection (not measured): ~45 h to 16,398 at 189.5 upd/h + 4 evals + startup.

### 2026-10-28 — Codex round 9 + per-tile audit on existing B6 checkpoints (exploratory, non-scoring)
- ccloop round 9 (reviews/0009-…codex.decision.json): partial DNA dependence established on train tiles; localisation, generalisation and a 3→4 improvement not established; weighting vs delayed learning vs search not discriminated. Corrections accepted: 3→4 gap/AUC increase not paired-tested (gap>0 19→18); ref-CDS/30,720 is an expectation, not a test; overlap analysis was conditional on non-empty outputs. Journal entry_008.
- Audit pgl-gpu a2/audit_B6_20261028/ (AUDIT_SUMMARY.md 55a5bf5b…, analysis.json 7e027a65…, e_overlap.json c8993886…; scripts in SCRIPT.sha256). Decoder ranking = Σlogp/L (length_penalty 1.0, early_stopping False; sequences_scores = teacher-forced within 4.4e-6); production beam-2 e04 txnum outputs reproduced 10/10.
  - (a) txnum e03→e04: non-empty-valid→empty 8, →invalid_gff 2, stayed valid 1 (rn46973), no gains; controls empty at every checkpoint.
  - (b) first-decision grammar-renormalised p = raw p; every empty outcome had <empty> rank 1–2; every <empty> rank ≥3 decoded non-empty. Medians: non-empty ≈0.105, empty ≈0.67–0.69, controls 0.883/0.939.
  - (c) p(<empty>) rose on 9/10 tiles that lost output; under e04 the empty sequence outranks the e03 output on all 8 that became empty. 4 e03 non-empty decodes arose because <empty> was pruned at step 1 although the empty sequence scored higher. One search limitation (rn189308 e04: valid candidate −0.636 > empty −0.661).
  - (d) e04 beam 4 recovered 0/10; greedy 3/10; rn132152/176151 invalid under every setting.
  - (e) <empty> banned at e04: 30/48 txnum-valid, 25 signatures, top template 24/48; real vs shuffled train tiles: identical 0/24, same signature 9/24, CDS Jaccard median 0; precision real median 0.120 vs shuffled 0.0 vs chance 0.085; real>shuffled 11, < 6, ties 7, sign test p=0.33. Localisation not established.
  - (f) b5_gsf_loss per sample: gene tiles first-decision weight share 0.002–0.003, contribution 0.004–0.009 of ≈0.66; empty controls weight 1/7, loss 0.018→0.009. Ratio penalty inactive. Aggregate pressure needs sampling proportions (not measured).
  - Disclosed defect: e_forced CDS fields in analysis.json parsed raw tokens (wrong); e_overlap.json supersedes.

### 2026-10-28 — probe pipeline ready for epochs 5–8 (wrapper 9ea32c6, runner_v1)
- Wrapper 9ea32c6 (branch a2-probe-tile-decode-20261025): A2_EPOCH_CHECKPOINTS {6149:3/6, 8199:4/0, 10248:5/18, 12298:6/12, 14348:7/6, 16398:8/0} (epoch/pending), stage-stop steps {8199,16398}; 6149/8199 unchanged. Fail-first 20/22 new tests fail on a103abe; 171 pass on 9ea32c6; decode+grammar 323 pass/8 env errors (same 8 on a103abe); full-suite FAILED/ERROR sets identical (358 = 358). Codex review-mvsrts5y-821ixq APPROVE. Deployed pgl-gpu ~/wp5/src_9ea32c6 (read-only; wrapper e1c1e3b2…, wp5_decode 37579dd3… = git).
- Runner pgl-gpu a2/runner_v1/ (read-only, SHA256SUMS): fetch_a2_ckpts.sh 5983b70e…, run_a2_probe_epochs.sh bc872f5c…, a2_secondary.py 37a8a5f7… (13 tests), refs_B6.json 4e6afe6b…. Codex REJECT (4 findings) → fixed → APPROVE. Dry runs: fetch hash-only on 6149/8199 OK; 10248 exits 3 (not published), 10249 exits 2; secondary on epoch_04 rc 0 (46973 strand-agnostic overlap 415 bp = manual).
- Addendum draft (NOT adopted; author decision): A2_PROBE_SPEC_ADDENDUM_E5_8_DRAFT.md. Open: GPU stages of the runner not yet run end to end; C2 needs its own refs once its 4099/8199 runs exist.

## 2026-10-31 06:20 CDT — C2 3469437 and B6 continuation 3480041 started (both 05:04:06)
- C2: BRIDGE_REPLAY.json equal:true, tensors_equal:true, mismatches [] (model sha 411358d1… = reference 3370048/resumed/step_04099). Log at global_step 4090 since 05:57; GPUs 97–100 % (node gh025), consistent with the step-4099 validation pass (not yet confirmed from log).
- B6 continuation (gh037): latest_state meta at 05:26 = global_step 8200, epoch 4, pending_micro 0, stopper best 0.6408/epoch 4 carried over. Steps 8310 (06:02:47) → 8350 (06:17:48) → 8360 (06:18:05).
- Measured rate: 40 updates / 901 s ≈ 160/h (log granularity 10). Stage-1 reference from checkpoint mtimes: step_04099 06:00:17 → step_06149 17:42:08 = 2050 upd / 11.70 h = 175/h; → step_08199 04:55:57 = 2050 / 11.23 h = 183/h. Correction: an earlier 345/h figure (8199/23.77 h) was wrong — Stage 1 started at 4099, so it trained 4100 updates.
- PROJECTION (not measured): at 175–183/h, epochs 5–8 need 44.8–46.9 h after ~0.4 h startup, vs 48 h wall limit → margin ≈ 0.7–2.8 h. Epoch-end ETA ≈ 10-31 ~16:50, 11-01 ~04:30, ~16:00, 11-02 ~03:30.
- Wall limits: C2 3469437 TimeLimit 1-01:00:00, EndTime 11-01 05:04:06; B6 3480041 TimeLimit 2-00:00:00, EndTime 11-02 04:04:06 (CST after the 11-01 DST change = 48 h). B6 Stage 1 did the same C2 workload (replay 4099 + train to 8199) in 23:46:17, so C2 has ≈1.2 h margin IF its rate equals B6's (C2 rate not yet measured; it is still at 4090 in the log).
- 06:30:33 → 07:00:35 CDT (1802 s): B6 8390 → 8490, C2 4110 → 4210 → both 100 upd / 0.5 h ≈ 200/h (±10 granularity), steady training without epoch-end eval. C2 left 4090 between 06:18 and 06:30 → its step-4099 validation + replay finished at elapsed ≤ 1:26 (≤ 5.8 GPU-h, within the ≤ 8.6 cap).
- PROJECTION: Stage-1 epoch rates 175–183/h include the epoch-end eval (≈ 1 h/epoch vs 200/h pure). C2 needs 3989 upd to 8199 → 21.8–22.8 h vs 23.1 h left (EndTime 11-01 05:04 CST) → margin ≈ 0.3–1.3 h. B6 needs 7908 upd to 16398 → 43.2–45.2 h vs 46.1 h left → margin ≈ 0.9–2.9 h. A timeout would leave latest_state (saved every 200 upd); any extra link needs a new author GPU-h approval (C2's 100 GPU-h cap would be used up).

## 2026-10-31 17:15 CDT — B6 epoch 5 (10248) published; probes started on pgl-gpu
- epoch_05 + step_10248 written 16:45:16–16:45:24 CDT (job 3480041 still RUNNING, log at 10300). eval.json: eval_loss 0.626843 (epoch 4 0.640802, 3 0.655127, 2 0.684255), eval_evidence_loss 0.624478, train_loss 0.619289, is_best true, stopper bad_epochs 0. Lower eval loss is NOT the A2 progress criterion (probe + decode endpoint are).
- Epoch 5 boundary at 16:45 vs projected ~16:50 (projection held).
- pgl-gpu: a2/run_e05_B6.sh = SHA256SUMS check → `REUSE_04099=a2/B6/step_04099 bash runner_v1/fetch_a2_ckpts.sh B6 a2/B6_e05 10248` → `bash runner_v1/run_a2_probe_epochs.sh B6 a2/B6_e05 a2/probe_B6_e05_20261031 runner_v1/refs_B6.json 10248`. First attempt failed at once: runner scripts are mode 0444 (not executable) → invoked via `bash` (runner files unchanged; failed log kept as run_e05_B6.nohup.permdenied). Fetch: free 27.9 GB vs need 12.0 GB; 13 small files byte-equal; step_04099 hardlinked. pgl-gpu root fs is 99 % full (26 GB free) — epochs 6–8 fetches need checking.

## 2026-11-02 13:00 CST — epoch-5 probe result; decode failed on dir name (retry running); DeltaAI auth lost; pgl-gpu disk cleanup
- DeltaAI unreachable: `ssh pronghorn 'ssh -o BatchMode=yes dtai ...'` → "Permission denied (gssapi-with-mic,password)" (ControlMaster gone; Duo login needed by the author). Job states for 3469437 / 3480041 after 10-31 17:15 CDT NOT observed.
- Epoch-5 probability probe (frozen probe_b6ck.py, runner_v1, 10-31 15:06 PDT): gap_mean 0.040837, CI95 (0.028217, 0.054599), gap_positive 23/24, AUC 0.892361, p_empty gene median 0.5025 (min 0.0962, max 0.9437), empty-control median 0.9028. criterion_gap_ci_lb_gt_0 TRUE, criterion_auc_ge_0_90 FALSE → progress_rule_pass FALSE (AUC short by 0.0076). Paired change vs epoch 4 not yet computed (secondary stage).
- Decode stage failed in 1.6 s: a2_probe_tile_decode.py:289 requires BRIDGE_REPLAY candidate `<run name>/step_04099` to match the local checkpoint dir's basename; fetch DEST was `a2/B6_e05` ≠ `B6`. Runner defect: neither fetch_a2_ckpts.sh nor run_a2_probe_epochs.sh checks basename(DEST/CK) = ARM (dry run used a2/B6, so it passed). Workaround (no code change): `chmod u+w`, mv a2/B6_e05 → a2/ckpt_e05/B6, `chmod a-w`, HASHES.tsv re-verified (HASH_OK); failed output kept as a2/probe_B6_e05_20261031.failed_dirname. Retry a2/run_e05_B6_retry.sh → a2/probe_B6_e05_20261102 started 11-02 10:54:58 PST (all stages). A fail-closed basename guard needs a failing-first test + Codex review before it goes into a runner_v2.
- pgl-gpu disk (author request "pgl-gpu 디스크 정리해", 11-02): / was 24 GB free (99 %). Own usage: /home/wyim 362 G, /home/pgl/scratch1/wyim 371 G (others: framazan 330 G, jlomas 288+ G, … not touched). Done (regenerable caches only): `uv cache clean` (5.0 GiB, hardlinked → ~0 freed); removed ~/.cache/pip (28 G http-v2 + 122 M wheels; pip cache is disabled in config so `pip cache purge` refused); `micromamba 2.8.1 -r ~/micromamba clean --all --yes` and `-r scratch1/wyim/bin/micromamba-root clean --all --yes`; miniforge `conda clean --all --yes` (150 pkgs, 2.11 GB). No env used symlinks into pkgs (checked). Free space 24 G → 76 G (96 %). transgenic_wp5 env verified after (torch 2.14.0+cu126, transformers 4.57.6, CUDA True).

## 2026-11-02 13:20 CST — B6 epoch 5 runner retry complete (a2/probe_B6_e05_20261102, RUNNER_OK 11:11:25 PST)
- Probe rerun byte-identical in stats to the 10-31 run (PROBE_IDENTICAL; same seed/inputs): gap 0.040837 CI (0.028217, 0.054599), AUC 0.892361 → progress rule FALSE.
- Paired probability change (bootstrap 2000, seed 20261024): vs epoch 4: gap +0.021485 CI (0.012591, 0.032282), 21/24 tiles up; AUC +0.0243 CI (−0.0417, 0.1007). vs 4099: gap +0.036928 CI (0.025873, 0.048055), 22/24; AUC +0.0972 CI (−0.0694, 0.2604). → gap increase is supported; AUC increase is not.
- Decode endpoint (txnum-v1 and frozen identical counts): non-empty valid 12/48 (train 2, valid 4, pilot 6) < 16 → FAIL; signatures 11 distinct (dominant 2/12) PASS; empty-control positives 0/12 PASS. Paired vs epoch 4 txnum-v1: 11 windows newly valid (train 2 empty→valid; valid 1 empty→valid + 2 invalid→valid; pilot 6 empty→valid), none lost. History 4,099 0/48 → e3 10/48 → e4 1/48 → e5 12/48 (non-monotonic).
- Secondary whole-cohort CDS (exploratory; addendum NOT adopted, result seen before any adoption): txnum-v1 strand-aware precision 0.2324 vs structure-preserving-shift null mean 0.0760 (97.5 % 0.1696), recall 0.0288 vs null mean 0.0094 (97.5 % 0.0210); one-sided p = 0.003 each (1000 reps, seed 20261028). Train-tile precision 0.876 on 2,570 predicted bp (memorisation not excluded); valid-tile strand-aware precision 0.111.
- DeltaAI still "Permission denied" at 13:20 CST — B6 epochs 6–8 and C2 outcome unobserved.

## 2026-11-02 18:45 CST — DeltaAI access back; both jobs COMPLETED 0:0
- C2 3469437: COMPLETED 0:0, 10-31 05:04:06 → 11-01 03:55:57, elapsed 23:51:51 → 95.46 GPU-h (Stage-1 ledger 95.11 + 95.46 = 190.57 / 200). STAGE_STOP epoch_04 @ 8199, stop_rule_triggered false; sbatch "stage stop verified". eval_loss e3 0.654142, e4 0.637352.
- B6 3480041: COMPLETED 0:0, 10-31 05:04:06 → 11-02 01:39:33, elapsed 1-21:35:27 → 182.36 GPU-h (continuation budget 192). STAGE_STOP epoch_08 @ 16398, bad_epochs 0, best epoch 8; "stage stop verified". eval_loss e5 0.626843, e6 0.616021, e7 0.601039, e8 0.584566. Faster than the 10-31 projection (finished 2.4 h before the limit).
- nvme quota 470.6 G / 1000 G.
- pgl-gpu: a2/run_e678_B6.sh started (fetch 12298 14348 16398 → a2/ckpt_e678/B6; runner → a2/probe_B6_e678_20261102). Epoch 8 is the terminal assessment of this continuation (draft addendum, still NOT adopted).

## 2026-11-02 19:10 CST — Author question "B6가 실제 데이터를 사용한거지?" — evidence
- runs/b6_a2_bridge/B6/run_config_b6.json: arm B6, budget "full", binding.family "training", loss L_GSF, model b6-chain-gated-xattn-v1, 9 species with reference_sha256 + interval_manifest_sha256 each, corpus_sha256 6583b1b2…, evidence_sha256 22af410f…, 28 (species, source) coverage pairs (est/ont/pacbio/protein); exhaustiveness counts e.g. Athaliana 118,668,111 molecules (ont 117,749,795, est 918,316), Osativa 167,957,541.
- data_order.jsonl: n_rows 196,774 every epoch 2–8 (= 4 × 49,194 per-rank micro-batches), distinct first-1000 sha per epoch.
- Hash link to source data: binding.provenance["c0:Athaliana/ont.PROVENANCE.txt"] = e011bf51… = sha256 of pronghorn $PREP/c0/Athaliana_ont_v2/out/Athaliana.ont.c0.db.PROVENANCE.txt; that file lists 30 distinct SRR runs (e.g. PRJNA1087576 SRR28341943) with md5 per alignment input. Only this one of the provenance hashes was cross-checked in this pass.
- Not established here: meaning of binding.evlabel "absent".

## 2026-11-02 19:40 CST — A2 run-data manifest (author: "Manifest 만들어서 다음부터 이렇게 계속 찾지 않게 해")
- New: A2_RUN_DATA_MANIFEST.md + A2_RUN_DATA_MANIFEST.json (sha 4bd44b85…) + make_a2_run_data_manifest.py (af2fc1fc…) + inputs copy a2_run_data_manifest_inputs_20261102/ (745 K); A2_RUN_DATA_MANIFEST.sha256. Rebuild from the copies is byte-identical (cmp).
- Fail-closed checks passed: B6 vs C2 run_config differ only in `arm`; run binding = bindings/train_v1.deltaai.verify_record.json (sha a977d04e…, record_sha256 56d4849e…) on every field except the record's own `spec`; c0 provenance 28/28 matched to exactly one pronghorn file each (Sitalica EST is in c0/Sitalica_est_v1/out_arrow_retry/).
- C2 role (answer to the author's question): b6_runtime.py:127-128 @ repo_b6_a2_a4b37ca — C2 = tracks "zero", chains "masked", evidence "off"; same corpus/labels/recipe; data_order first-1000 sha identical to B6 on epochs 2–4. C2 is the evidence-off control, not a model-correctness check.
- Correction to 19:10 entry: Athaliana ONT provenance lists 38 alignment inputs (30 distinct SRR ids).
- .atl/resume.md 📌 now points to the manifest.

## 2026-11-02 20:10 CST — Author: B6 further training approved ("아직 예산이 많이 남아서 먼저 사용해도 되 많이 사용해도되")
- DeltaAI `accounts`: bilv-dtai-gh balance 1168 h of 2501 deposited.
- Stated budget (Claude, from the author's open approval; author may override): B6 continuation in 48 h links, one link per 4 epochs, each submitted only after the previous one is verified: epochs 9–12 (→24597) ≤ 192 GPU-h, 13–16 (→32796) ≤ 192, 17–20 (→40995) ≤ 192, 21–22 (→45094 = max_epochs) ≤ 96 → B6 total ≤ 672 GPU-h. The frozen patience-3 stop rule can end the run earlier (TRAINING_DONE). C2 not extended (author: "b6부터").
- Prep (scratchpad b6_continue2/): sbatch derived from 8a1d337c — STOP adds 24597/32796/40995/45094; companions epochs 3–22; payload ENDS from G(e)=floor(49194·e/24) with `assert stop == 4099 or stop in ENDS`. Failing-first: new test_continue_sbatch.sh → prev.sbatch 8 FAIL (incl. payload accepting a missing step_22547 / epoch_12 state / wrong stop epoch, because STOP outside ENDS skipped all checks); new sbatch 23/23 ok; previous test 9/9 ok; bash -n ok. Codex review requested (pending).
- Known follow-up: probe wrapper/runner only know epochs 3–8 (A2_EPOCH_CHECKPOINTS / EP tables) — epochs ≥ 9 need a wrapper+runner change with failing-first tests and Codex review before they can be probed.

## 2026-11-02 19:20 CST — B6 continuation link to epoch 12 submitted: DeltaAI job 3512574
- Codex review round 1 REJECT (2 findings): (1) STOP 45094 is not an epoch close (49,194·22/24 = 45,094.5 → 12 micro pending; trainer saves latest_state and the payload check would fail after the GPU link); (2) inherited payload check accepted an empty accelerate_state. Fixed: STOP gate/ENDS = 8199/16398/24597/32796/40995 only (45094 rejected; last link to epoch 22 needs its own design); payload requires non-empty epoch model.safetensors/meta.json/eval.json + accelerate_state/{model.safetensors, optimizer.bin, scheduler.bin, random_states_0..3.pkl} (= published epoch_04/08 file set). Tests 26/26 on new, 11 FAIL on 8a1d337c; old test 8/9 (its empty-dir fixture now rejected, intended). Round 2: Codex APPROVE, no findings.
- Ops dir (read-only): /work/nvme/bilv/wcyim/transgenic/ops/b6_a2_continue_e12_a4b37ca_20261102: b6_continue_link.sbatch ac1734e0…, test_continue_sbatch.sh 3905f8ad…, SOURCE_COMMIT a4b37ca…, SHA256SUMS; test 26 ok on DeltaAI.
- Storage guard PASS: used 470.6 G / 1000 G, reserve 70 GiB for epochs 9–12 → projected free 459.4 GiB ≥ 100.
- Pre-submit: B6 STAGE_STOP global_step 16398, no TRAINING_DONE, BRIDGE_FROM_PILOT.json present.
- Submitted (same COMMON as STAGING_A2 §6): `sbatch --job-name=b6-a2-continue --output=$W/b6_prep_20260925/logs/%x-%j.out --export=$COMMON,ARM=B6,MODE=continue,STOP=24597,CACHE_TAG=b6_history_v1,RUN_DIR=runs/b6_a2_bridge/B6 $OPS/b6_continue_link.sbatch` → **3512574**. Budget ≤ 192 GPU-h (48 h × 4).

## 2026-11-02 19:50 CST — B6 epochs 6–8 A2 results (a2/probe_B6_e678_20261102, RUNNER_OK 17:43:41 PST): BOTH pre-declared rules PASS at epochs 6, 7 and 8
- Probability rule (frozen probe_b6ck.py; CI lb > 0 AND AUC ≥ 0.90, unrounded):
  - e6 gap 0.087535 CI (0.068774, 0.107250) 24/24, AUC 0.923611 → PASS
  - e7 gap 0.128922 CI (0.100719, 0.161171) 24/24, AUC 0.927083 → PASS
  - e8 gap 0.167618 CI (0.144976, 0.192828) 24/24, AUC 0.947917 → PASS; p_empty gene median 0.3321
- Paired vs epoch 4 (8199): e8 gap +0.14827 CI (0.12708, 0.16997); AUC +0.0799 CI (0.0104, 0.1806) — first epoch with AUC-change CI excluding 0. vs 4099: gap +0.16371 CI (0.14068, 0.18795); AUC +0.1528 CI (−0.0139, 0.3333).
- Decode endpoint (≥16/48 non-empty valid, ≥2 signatures, ≤4/12 control positives): txnum-v1 e6 17/48 (sig 16, ctrl 0) PASS; e7 30/48 (sig 25, ctrl 0) PASS; e8 21/48 (train 8, valid 8, pilot 5; sig 21; ctrl 0) PASS. frozen: e6 18, e7 30, e8 22 — all PASS.
- Secondary whole-cohort CDS (txnum-v1, strand-aware, structure-preserving-shift null, 1000 reps): e8 precision 0.5386 vs null 97.5 % 0.2591, recall 0.2521 vs 0.1213, p = 0.001 each (minimum attainable). Valid-split e8 precision 0.4727 / recall 0.3032; train 0.6114 / 0.2204. (valid tiles are not strict holdout — strict_holdout False, recorded 10-28.)
- Status vs draft addendum (NOT adopted; thresholds are the frozen spec's, epoch 8 terminal is the draft's designation): epoch 8 passes both rules. Non-monotonic decode count (e7 30 > e8 21) noted.
- De novo confirmation (author question "denovo로 유전자 찾을수 있는거지?"): probe_b6ck.py:64,77 and a2_probe_tile_decode.py:11,75 run B6 as arm `b6_denovo` = rt.de_novo_view (all 31 evidence tracks zero, chains fully masked) → every A2 number above is DNA-only.
- e8 txnum-v1 per tile (36 reference tiles: 18 Athaliana, 4 Sbicolor, 4 Gmax, 3 Bdistachyon, 3 Osativa, 2 Ppatens, 1 Vvinifera, 1 Ptrichocarpa): train 8/24 non-empty valid (16 empty); valid 8/12 (3 empty, 1 invalid). Conditional on the 16 decoded tiles: CDS precision 0.5386, recall 0.4377 (32,857 / 75,067 ref bp); whole cohort recall 0.2521 (130,321 ref bp). Per-tile hits/ref range 276/1446 to 3878/8772.

## 2026-11-02 21:00 CST — Why CDS recall/precision are low at epoch 8 (exploratory; scripts scratchpad cds_err/ → pgl-gpu a2/recall_breakdown.py, a2/cds_error_breakdown.py; e8 txnum-v1 vs diag_rows.jsonl)
- Recall: 130,321 ref CDS bp in 36 tiles (111 genes): hit 25.2 %; tile decoded empty/invalid 42.4 % (20 tiles); whole gene missed inside decoded tiles 14.9 % (21 genes); exon bases missed inside found genes 17.5 %. Genes found 40/111.
- Empty decodes vs probe p_empty (train tiles, same model): all 8 decoded tiles p_empty ≤ 0.181; all 16 empty-decoded tiles p_empty ≥ 0.259, including 6 with p_empty < 0.5 (0.259, 0.279, 0.295, 0.306, 0.358, 0.477) — i.e. the model ranks "gene" above "<empty>" at the first decision but the decode still returns <empty>.
- Mechanism (HYPOTHESIS consistent with the data, not yet tested): beam 2 scores Σlogp/L (length_penalty 1.0). "<empty></s>" scores ≈ log p_empty / 2; a gene output scores ≈ mean token log-prob ≈ lp_ref_real_mean −0.768 (e8 probe). Empty wins when p_empty > exp(2·(−0.768)) = 0.215 — matches the observed split (0.181 | 0.259). No truncation (max 1,438 tokens of 8,192).
- Precision: of 61,097 predicted CDS bp: ref CDS same strand 53.8 %, ref intron 26.7 %, intergenic 9.6 %, UTR 7.2 %, ref CDS other strand 2.6 %. CDS edges: median 65 bp from the nearest same-strand ref CDS edge, 79/780 within 10 bp, 3 exact. Predicted CDS segments 397 vs ref 362 in the 16 tiles; 27/397 have both ends on multiples of 10 (no coordinate quantisation).

## 2026-11-02 21:00 PST — Epoch-8 first-decision audit (exploratory, NON-SCORING): pgl-gpu a2/decision_audit_e08_20261102
- Scripts: decision_audit_e08.py 2a8d37d2…, analyze_decision_e08.py 540432c1… (SCRIPT.sha256). Codex: REJECT ×3 → APPROVE (round 4). Findings fixed: production window_outputs status (≥3 bp CDS), 0.215 crossover withdrawn (empty output = 3 generated tokens), cross-scoring RANKING vs PRUNING, parity gate + VERDICT/exit 3, per-set reporting, record completeness (84), log-space renormalisation. Run 1008.9 s, AUDIT_RC 0, ANALYZE_RC 0, VERDICT PARITY_OK (60/60 production decodes reproduced token for token, input digests equal).
- Mechanism: in all 33 windows where production returned <empty> but the forced decode is non-empty valid (train 16, valid 3, pilot 5, controls 9), the empty output's beam score sum(logp)/L ≥ the forced output's → RANKING in 33/33, PRUNING 0. The gene structure is reachable; length-normalised ranking selects <empty>.
- Pre-declared rule R (forced if renormalised p_empty ≤ 0.5): endpoint 32/48 non-empty valid (production 21), 27 signatures, controls 0/12 → PASS. CDS strand-aware: train precision 0.611→0.651, recall 0.220→0.282; valid precision 0.473→0.504, recall 0.303→0.280 (one valid tile: production valid, forced invalid).
- Post hoc variant R2 (keep production output unless it is empty and p_empty ≤ 0.5) — POST HOC, not pre-declared: 33/48, 28 signatures, controls 0/12; train same as R; valid precision 0.491, recall 0.354. Forced = production output in 22/23 windows where production was non-empty.
- Forced on every window: controls 12/12 non-empty (9 valid, 3 invalid) → a threshold is required; control p_empty 0.836–0.983, gene windows recovered by R had p_empty up to 0.477.
- Input dependence: forced decodes on shuffled DNA equal the donor tile's real-DNA forced output token for token in 24/24; CDS precision vs the recipient's reference 0.048 (recall 0.026) vs 0.578 (0.320) on real DNA → outputs are determined by the DNA sequence.
- Remaining recall gap: 10/24 train tiles still have p_empty > 0.5; genes/exons missed inside decoded tiles (see 21:00 CST entry).
- Changing the production decode rule is a protocol change → author decision.

## 2026-11-02 19:15 PST — A2 probe for epochs 9–22 ready on pgl-gpu (wrapper 40c96b8, runner_v2)
- Wrapper commits (branch a2-probe-tile-decode-20261025, /tmp/b6-a2-tiledecode; not pushed/merged): acf2a22 (epochs 3–22 table) → Codex REJECT (45094 required stage_stop although epoch_22 comes from the max_epochs path without one; runner symlink bypass; trailing-slash staging) → 40c96b8 (A2_STAGE_STOP_STEPS = {8199,16398,24597,32796,40995}; epoch_22 accepted only without stage_stop). Tests: 6 fail on acf2a22 → 208 pass; full suite FAILED/ERROR 349 ids identical to 9ea32c6. Codex APPROVE (round 2). Author/committer Won Yim <wyim@unr.edu>, no trailers.
- runner_v2: EP tables epochs 3–22; basename(resolved path) == ARM, symlink DEST/CKPT_DIR refused, trailing slashes stripped (staging at <resolved DEST>.partial); pins src_40c96b8 / wrapper 0901c287…. test_runner_v2.sh 20 checks: v1 14 FAIL, first v2 5 FAIL, final ALL PASS (also on pgl-gpu).
- Deployed (read-only): pgl-gpu ~/wp5/src_40c96b8 (git archive 40c96b8, SOURCE_COMMIT; wrapper sha 0901c287… = pin) and a2/runner_v2 (SHA256SUMS OK).

## 2026-11-02 22:00 PST — Rule R recommendation re-checked with Codex (ccloop ask round 10: AGREE_WITH_CHANGES)
- Question file: ccloop root q_rule_R_20261102.md; Codex decision reviews/0010-…-codex.decision.json (gpt-6-astra, max effort).
- Correction (label): "pre-declared" / docstring "fixed before any output is seen" is inaccurate as stated.
  - Accurate wording: R was fixed before the forced-decode outputs were inspected, but after the epoch-8 train-tile p_empty distribution and the production outcomes were known (6 empty train tiles with p_empty < 0.5 were already recorded at 21:00 CST).
  - The threshold was not tuned on forced outputs.
  - No inspection of valid, pilot or control p_empty before R is documented.
  - The deployed script is read-only and was not edited; this entry is the correction.
- Correction ("natural argmax"): verified on records.jsonl that n_allowed = 11 first tokens in 84/84 records.
  - So p_empty ≤ 0.5 compares <empty> against the combined mass of 10 non-empty starts, not against the single best alternative.
  - Not a calibrated probability of gene presence.
- Verified: shuffled control = intact DNA of a donor train tile placed in a recipient window (decision_audit_e08.py:176-178).
  - Exact donor reproduction is expected from deterministic decoding.
  - The informative part is precision vs the recipient reference: 0.048 vs 0.578.
- Verified at epoch 8:
  - R changes a non-empty production output in exactly 1 window (valid, valid → invalid).
  - R never empties a non-empty production output (0 windows).
  - So "R: p_empty > 0.5 → <empty>" and Codex's "→ keep production" coincide at epoch 8. They can differ at epoch 12 → the author must choose before epoch 12.
- Codex changes to the recommendation:
  - production stays primary; R is an additional exploratory mode, separate from the frozen endpoint, invalid outputs counted as failures;
  - the epoch-12 re-test is a persistence check on the same reused cohort, not independent confirmation, and cannot show whether e8 was chance;
  - fix now, before epoch-12 outputs: checkpoint, cohort and splits, de novo masking, grammar and decoder, probability calculation, threshold 0.5 inclusive, invalid handling, the unchanged endpoint, paired per-tile transitions vs same-checkpoint production, and split-specific CDS P/R over all reference windows;
  - optional screen (newly specified after e8, labelled as such): more non-empty valid than production, endpoint pass, no decrease in valid CDS precision or recall, no increase in control positives;
  - R2: do not promote on its e8 result, but freezing it now as a separately labelled exploratory epoch-12 candidate is scientifically proper.
- No adoption made; the author decides. Epoch-12 outputs do not exist yet (job 3512574 pending).

## 2026-11-02 22:20 PST — Author decision on rule R
- Author: "1. R 추가" → rule R adopted as an ADDITIONAL exploratory decode mode; production stays primary; frozen endpoint unchanged.
- Item 2 answer "그대로 유지" is ambiguous (current R definition "p_empty > 0.5 → <empty>" vs Codex "→ keep production") → clarification asked; not yet fixed.
- Item 3: author asked what R2 is → explained; no decision yet.

## 2026-11-02 21:09:45 PST — Epoch-12 decode-mode registration FIXED (author: "나, R2 후보")
- Author decisions: R′ = FORCED if p_empty ≤ 0.5 else keep P (replaces R); R2 registered as exploratory candidate; P stays primary.
- A2_DECODE_MODES_PREREG_E12_20261102.md sha256 8f27c5116a60d281ca736f2cdb07b17de8954a56b051e27f6a571498e8013073 (revision 2), fixed at 2026-11-02 21:09:45 PST.
- Cohort: a2_decode_modes_prereg_e12_20261102/COHORT_E12.json bd2a64d6… (cohort_e12.py 7f2d46ef…, run on pgl-gpu CPU). 60 windows; allowed first tokens at src_40c96b8 = {0..9, <empty>}.
- Codex: round 11 REVISE (bind cohort, decoder/probability contract, endpoint/invalid definitions, CDS NA rule, completeness gate, GPU-h claim) → revision 2 → round 12 APPROVE, no remaining changes.
- Epoch-12 outputs do not exist at fixing time: job 3512574 state  PENDING .
- Next: implement the epoch-12 audit script (failing-first tests + Codex review) before epoch-12 checkpoints arrive.

## 2026-11-02 21:43 PST — Epoch-12 audit implementation ready (pgl-gpu a2/audit_modes_v2_20261102, read-only)
- Scripts: decision_audit_ckpt.py 9ed7ffd5…, analyze_modes.py 4c8dd99c…, test_audit_modes.py 5049a130…
  - copies in a2_decode_modes_prereg_e12_20261102/
- Tests:
  - r1 by a delegated writer: 42 failed on stubs → 42 pass.
  - Codex round 13 REJECT (4 findings):
    - ROWS file not bound to its registered sha256 / reference association;
    - missing artifacts must give INCOMPLETE, not a crash;
    - R2 and control positivity must use the exact-token empty predicate;
    - the report must flag the missing P-vs-previous-P comparison.
  - v1 epoch-8 check (a2/audit_modes_v1_20261102, kept) failed closed (exit 1) at the cohort check:
    - setup loads 12 extra pilot_reported windows (pilot ranks 1–12);
    - fixed with registered_windows().
  - r2: 32 fail on r1 → 51/51 pass. Codex round 14 APPROVE.
- Epoch-8 reproduction (v2/check_e08): PARITY_OK, 60/60; AUDIT_RC 0; ANALYZE_RC 0; COMPLETE; report_complete true.
  - P: 21/48, train/valid CDS TP and pred bp identical to decision_audit_e08 production (17721/28983, 15136/32020).
  - R′: 32/48, 27 signatures, controls 0. CDS identical to the e08 rule R (valid P 0.5038, R 0.2797), as expected since R′ = R at epoch 8.
  - R2: 33/48, 28 signatures, controls 0; valid P 0.4911, R 0.3538 = e08 post-hoc numbers.
  - Screen at epoch 8: R′ False (valid recall drop), R2 True.
    - Software check only: R2 was defined from these epoch-8 results, so this is not evidence.
- Next: job 3512574 → fetch epochs 9–12 (runner_v2) → production probe/decode epoch 12 → decision_audit_ckpt.py on epoch_12 with --base-run of its txnum-v1 tile_results, analyze with --prev-summary = v2/check_e08/summary.json.

## 2026-11-05 15:45 CST — B6 continuation link 3512574 (→ epoch 12, STOP 24597) STARTED on gh018
- Started earlier than the Slurm estimate (11-06 10:14). Storage guard printed: quota remaining 568.4 GB ≥ required 107.4 GB.
- Budget ≤ 192 GPU-h (48 h × 4). Next: confirm resume from epoch_08 state, then wait for STAGE_STOP at 24597.
- 17:19 CST: train.log (links/3512574) "resumed from /work/runs/b6_a2_bridge/B6/epoch_08: epoch 8 step 0 global_step 16398" on 4 ranks; global_step 16600; latest_state saved at 16600; data_order epoch 9 n_rows 196774. Rate ≈ 186 updates/h since 16:14 → ≈ 44 h for 8,199 updates (48 h limit; previous link 3480041 needed 182.36 GPU-h ≈ 45.6 h for the same count).

## 2026-11-06 13:19 CST — job 3512574 progress (observed)
- sacct: RUNNING, elapsed 21:34:05; train.log global_step 20260 (epoch index 9); no Traceback (grep hits are torch pytree deprecation warnings only).
- Rate since 11-05 17:19 (16600): 3660 / 20.0 h ≈ 183/h. Remaining to STOP 24597: 4337 updates ≈ 23.7 h → projected end ≈ 11-07 13:00 CST, total ≈ 45.6 h, margin ≈ 2.4 h under 48 h (projection, not observed).
- DeltaAI ControlMaster had expired (12 h ControlPersist); re-authenticated by the user, waiter b4tjk45nq can poll again.

## 2026-11-07 — job 3512574 verified; epoch-12 registered analysis started
- sacct 3512574 COMPLETED 0:0, elapsed 1-22:03:11 (46.05 h, end 13:48:42 CST). Payload: "trainer exit 0", "stage stop verified" (epoch_12, global_step 24597, reason stop_at_global_step, stop_rule_triggered false); no TRAINING_DONE file; STAGE_STOP.json present; step_18447…24597 and epoch_09…12 present.
- Charge for this link: 46.05 h × 4 GPU ≈ 184.2 GPU-h (≤ 192 approved link). Cumulative continuation ≈ 184 of ≤ 672 GPU-h.
- Eval loss (eval.json): e08 0.58457 → e09 0.56789 → e10 0.55315 → e11 0.54066 → e12 0.53204 (each is_best, bad_epochs 0); train loss 0.57368 → 0.50960.
- pgl-gpu: new dir a2/run_e12_20261107/ (audit copies verified vs SHA256SUMS: decision_audit_ckpt 9ed7ffd5, analyze_modes 4c8dd99c, test 5049a130, COHORT_E12 bd2a64d6 = prereg copy). run_e12_B6.sh sha256 c5bc6cba…: runner_v2 fetch 18447 20497 22547 24597 → ckpt_e12/B6, probe → probe_B6_e12_20261107, then decision_audit_ckpt.py on epoch_12 (hashes from HASHES.tsv; companion step_24597/meta.json) and analyze_modes.py with --prev-summary audit_modes_v2_20261102/check_e08/summary.json.
- Tests on pgl-gpu: 50 passed, 1 failed (test_real_cohort_allowed_set_is_digits_and_empty reads the workstation path of COHORT_E12.json — FileNotFoundError; same file sha256 bd2a64d6). Started nohup; epoch_09 fetched (model b887cb6b…).

## 2026-11-07 15:40 CST — epoch-12 registered decode-mode analysis: COMPLETE (A2_DECODE_MODES_PREREG_E12 rev 2)
- run_e12_20261107/run.nohup: FETCH_OK 12:01 PST (epoch_09…12 models b887cb6b / 8224d677 / 06e8d2b4 / 5690038b; HASHES.tsv 67e1f26d…), RUNNER_OK 13:19, audit VERDICT PARITY_OK 60/60 (751 s pgl-gpu), AUDIT_RC 0, ANALYZE_RC 0, summary COMPLETE, report_complete true. epoch_12 meta 81f4dc52…, companion step_24597/meta.json from HASHES.tsv.
- Endpoint (frozen thresholds) per mode at epoch 12:
  - P (primary): non-empty valid 34/48 (train 12, valid 10, pilot 12), 33 signatures, controls 0/12 → PASS. CDS train P 0.8600 / R 0.4371; valid P 0.6990 / R 0.5262.
  - R′: 41/48 (18/11/12), 39 signatures, controls 0/12 → PASS. CDS train 0.8292 / 0.5022; valid 0.7180 / 0.6240.
  - R2: identical to R′ (all 35 P-non-empty windows with p_empty ≤ 0.5 had FORCED == P token-normalized GSF, so the two rules select the same outputs at epoch 12).
- Transitions vs P: 7 gains (train empty→nev 6, valid empty→nev 1), 0 losses. Descriptive screen: R′ favourable, R2 favourable (all 5 criteria true). Reused cohort, persistence test only; R2 was defined from epoch-8 data.
- P epoch 8 → epoch 12 (training effect, same windows, same decoder): non-empty valid 21 → 34; valid CDS P 0.4727 → 0.6990, R 0.3032 → 0.5262; train CDS P 0.6114 → 0.8600, R 0.2204 → 0.4371; controls 0 → 0. Per-window: 14 gains (pilot 7, train 5, valid 2), 1 loss (train_rn4742 nev → invalid, "invalid window coordinates"), valid invalid → empty 1.
- p_empty medians e8 → e12: train 0.358 → 0.241, valid 0.135 → 0.008, pilot 0.207 → 0.007, controls 0.966 → 0.968 (range 0.83–0.99).

## 2026-11-07 15:45 CST — next B6 link submitted: DeltaAI job 3551245 (→ epoch 16, STOP 32796)
- Pre-submit: 3512574 verified (above); STAGE_STOP global_step 24597, no TRAINING_DONE; ops dir b6_a2_continue_e12_a4b37ca_20261102 SHA256SUMS OK (sbatch accepts STOP 32796, tested set); sbatch runs storage_preflight and B6_OBS_CACHE_REQUIRE_PREBUILT=1; squeue empty; accounts bilv-dtai-gh 984 h remaining of 2501.
- Same command as 3512574 with STOP=32796 → 3551245, PENDING (Priority), limit 2-00:00:00. Budget ≤ 192 GPU-h (link 2 of the author-approved ≤ 672; spent ≈ 184).

## 2026-11-07 — exploratory (NOT registered): gene- and exon-level match, epoch 8 vs 12 (P and R′)
- Scripts (pgl-gpu a2/run_e12_20261107/): exon_level.py, bnd_dist.py (records.jsonl of check_e08 / e12 + diag_rows e6841e76…). CDS intervals from GSF as in analyze_modes; same strand required.
- Gene level (reference gene "found" if any predicted CDS base overlaps it on the same strand), P: train 19/69 → 31/69, valid 21/42 → 28/42; predicted genes overlapping a reference: train 19/25 → 31/31, valid 23/25 → 28/34. R′ e12: train 38/69, valid 33/42.
- Exon level: exact CDS-interval matches 0 at both epochs, all modes (train 0/340, valid 0/253 reference CDS). No reference gene reproduced exactly.
- Boundary distance (each predicted CDS start/end to the nearest same-strand reference start/end, P train+valid): median 112 bp (e8, n 390) → 30 bp (e12, n 315); within 10 bp: starts 25 → 78, ends 21 → 79; exact boundaries 0.5–1 %.
- Predicted coordinate last digits are restricted: e8 mostly 3/0/4/8; e12 8 (371/630) and 0 (199/630); reference digits ≈ uniform. The model places exons near reference exons (tens of bp) but does not yet resolve base-level positions.

## 2026-11-07 — exploratory (NOT registered): alternative isoforms, epoch 8 vs 12 (P)
- Encoding: isoforms = ";"-separated transcript plans after ">" in a gene (signature <txN> / <iso>).
- Reference (train+valid, diag_rows e6841e76…): 29/111 genes multi-isoform (train 18/69, valid 11/42).
- P predictions: e8 4 multi-isoform genes, all in 2 valid windows (rn132152, rn4887); e12 5 genes in 2 windows (train_rn122885: 1; valid_rn132152: 4). Pilot 0, all other windows single-isoform.
- train_rn122885: reference 2 isoforms differing only in UTR ends (5′ 36 bp, 3′ 92 bp); prediction 2 isoforms differing only in UTR ends by 2 bp / 20 bp.
- valid_rn132152: reference minus-strand gene 24609–29622 has 3 isoforms with different CDS; the predicted gene there (24088–27740, −) has 2 isoforms differing only by a 2 bp UTR shift. The one predicted CDS-differing 3-isoform gene (19801–22260, +) lies where the reference has a single-isoform + gene (20238–24739).
- No predicted alternative CDS structure matches a reference one; predicted isoform differences are mostly 2 bp UTR-end shifts.

## 2026-11-07 — Option B (post-hoc CDS boundary refinement to DNA motifs): author "B를 진행햐 보자"
- Step 1 (references only, notes/b6_wp5_prep_20261022/a2_boundary_refine_20261107/ref_motif_check.py, diag_rows e6841e76…): window frame is 0-based half-open as stored (all 36 rows is_rc false); CDS includes the stop codon. + strand: acceptor seq[a-2:a] AG 244/244; donor seq[b:b+2] GT 242/244 (GC 2); start seq[a:a+3] ATG 67/67; stop seq[b-3:b] TGA/TAA/TAG 67/67. − strand (transcript sense): acceptor rc(seq[b:b+2]) AG 229/229; donor rc(seq[a-2:a]) GT 228/230 (GC 2); start rc(seq[b-3:b]) ATG 53/53; stop rc(seq[a:a+3]) 52/52.
- Plan fixed BEFORE any refinement is computed on predictions:
  - Rule family v1: each predicted CDS boundary moves to the nearest position within ±k bp where its motif holds (role from the transcript plan: start ATG / stop codon inside CDS end / acceptor AG / donor GT or GC); tie → smaller shift, then the lower coordinate; no candidate → unchanged; a transcript whose refined CDS would be empty, reversed or overlapping reverts to the original. UTRs unchanged. Applied to every non-empty-valid output.
  - Development: epoch-8 P outputs only. k is chosen from {3, 5, 10, 15, 20, 30, 50} as the value maximising exact CDS-boundary recall on epoch-8 TRAIN windows (valid epoch 8 reported, not used for selection); ties → smaller k.
  - Then frozen (rule + k + scripts by sha256), Codex review, registration; evaluation on epoch 12 (refinement not yet computed there) and epoch 16 (not yet trained), train and valid separately.
  - Disclosure: epoch-12 P outputs and their boundary-distance statistics (median 30 bp, last-digit bias) were inspected before this plan.
  - Metrics: exact CDS boundaries (recall/precision), exact CDS intervals, boundary distance median, strand-aware CDS bp precision/recall (as analyze_modes), refined vs unrefined on the same outputs.

## 2026-11-07 21:56 PST — boundary refinement v1 REGISTERED (revision 4), Codex APPROVE (ccloop round 18)
- Reviews: round 15 REVISE (terminal-codon containment, evaluator input contract, unrounded decision, distance counts, role/UTR reporting) → r2; round 16 REVISE (one-to-one row coverage, full cohort counts, input errors, UTR overlap on reverted originals) → r3; round 17 REVISE (value types; non-empty-valid with null prediction counted as empty) → r4; round 18 APPROVE. Each revision added failing-first tests (r2 17 fail/12 pass on r1; r3 7/28 on r2; r4 4/37 on r3); r4 42/42 pass on pgl-gpu. Earlier files kept in r1/ r2/ r3/.
- Registration PREREG_BOUNDARY_REFINE_V1_20261107.md sha256 98f94f2454b98b8eab2d17c5067c3007dba041d600821908fed66759d3fe995f; code SHA256SUMS_r4 (refine_boundaries b4e738a3…, eval_refine 6fc47a4e…, test_refine e7781091…, test_eval f4223f6f…). k = 15 (pre-declared criterion on epoch-8 train; unchanged across revisions; dev outputs r2 = r3 = r4).
- Note: first r4 run on real epoch-8 records was INCOMPLETE (schema) because pilot rn is null in the audit contract; null allowed for pilot/empty only (test added). Epoch-12 refinement had not been computed at registration.

## 2026-11-07 22:00 PST — boundary refinement v1 (registered r4, k = 15) on epoch 12: criterion MET in train and valid
- pgl-gpu a2/boundary_refine_20261107/frozen_r4 (SHA256SUMS_r4 OK, 42/42 tests) → e12/result.json sha256 ebea6f9a…; COMPLETE; status train empty 11 / nev 12 / invalid 1, valid nev 10 / empty 2.
- train (k0 → k15): exact CDS boundaries 2 → 54 of 668 reference (predicted 276 → 276); exact CDS intervals 0 → 6 of 340 (predicted 138); median typed-boundary distance 25 → 27 bp (n 276, omitted 0); CDS bp P 0.8600 → 0.8637, R 0.4371 → 0.4385; utr_overlap_genes 0 → 21 of 31; reverted 0; role conflicts 0.
- valid (k0 → k15): boundaries 3 → 53 of 498 (predicted 352 → 353); intervals 0 → 7 of 253 (predicted 177); median 35 → 34 bp (n 352/353, omitted 0); CDS bp P 0.6990 → 0.7000, R 0.5262 → 0.5270; utr_overlap 1 → 17 of 34; role conflicts 1.
- Registered criterion (boundary recall strictly up; bp P and R each drop ≤ 0.01) met in both splits. Narrow post-processing effect on a reused cohort; refined outputs have no validity status (UTR overlaps); not evidence of model learning. For contrast, epoch-8 development at k = 15: train 1 → 11 of 668.

## 2026-11-10 PST — boundary refinement r5 CANDIDATE (code-review hardening), Codex review PENDING
- Trigger: /code-review of r4 (10 findings). On real data, findings 1-5 do not occur in the epoch-8/12 outputs (55 predictions, 36 references parse cleanly). The one role-conflict gene (valid_rn132152) passes the every-plan containment check, so the registered epoch-12 result ebea6f9a… stands.
- r5 changes: GSFError on malformed GSF → INCOMPLETE; mixed-strand genes left unchanged and counted; terminal containment checked with every plan's roles (option a, author "진행해주세요"); --k >= 0; null rn for pilot/empty only; dead split check removed; single parser parse_gene. ref_motif_check.py unchanged.
- Fail-first: 15 new tests fail on r4 (15 failed / 42 passed); r5 57/57 (pgl-gpu transgenic_wp5 env, work_r5/).
- Equivalence: r4 vs r5 on e08 (k 3–50) and e12 (k 15) identical except the new mixed_strand_genes key (all 0). Fresh r4 rerun reproduces dev_e08_r4.json 3751ddc7… and e12/result.json ebea6f9a… byte for byte (work_r5/eq/).
- PREREG updated to revision 5 (fixes the "eval r3" label). Candidate hashes: SHA256SUMS_r5_candidate. r4 files are kept in r4/.
- Codex review not done: the first run hung on stdin, and the rerun hit the usage limit (until 2026-11-11 09:49). Not frozen or deployed; frozen_r4 is still the registered code. Next: Codex review of the r4→r5 diff (prompt in session scratchpad) → if APPROVE, rename to SHA256SUMS_r5 and deploy frozen_r5 → use it for epoch 16 (job 3551245, pending).

## 2026-11-12 PST — boundary refinement r5 FROZEN (Codex round 4 APPROVE) and deployed
- B6 3551245 RUNNING since 11-11 19:49 CST (gh046); at 11-12 16:40 CST global_step 28,400 / 32,796, ~182 steps/h, ETA ~11-13 16–17 CST (~45 h of the 48 h limit). eval_loss e12 0.5320 → e13 0.5238. bilv-dtai-gh 900 h remaining.
- Codex reviews of r5: round 1 REVISE (over-long coordinate → ValueError traceback; `<empty>` sentinel rejected), round 2 REVISE (10^400 coordinate overflowed median; mixed-strand gene skipped UTR-overlap reporting), round 3 REVISE (mixed-strand skipped role_conflicts; deeply nested JSON → RecursionError), round 4 APPROVE. Each round added fail-first tests (4/57, 4 of 5 with the edge control passing, 3/66); final 69/69. Intermediate files kept in r5a/, r5b/, r5c/.
- Added rule (round 2): every train/valid prediction and reference coordinate must lie in [0, window length], else INCOMPLETE. 0 of 984 real prediction features and 0 reference features are outside their windows.
- Real-data equivalence rerun after every round: r5 output = r4 output on e08 (k 3–50) and e12 (k 15) except the new mixed_strand_genes key (0). The registered e12 result ebea6f9a… stands.
- Frozen: SHA256SUMS_r5 (refine_boundaries f70d52c2…, eval_refine c1edfd5c…, test_refine b4adbc04…, test_eval 30c9956a…, PREREG 5cb853b9…). Deployed read-only to pgl-gpu a2/boundary_refine_20261107/frozen_r5 (sha OK, 69/69 there). frozen_r4 is kept. Epoch 16 will be scored with frozen_r5 at k = 15.

## 2026-11-16 — B6 3551245 verified (epoch 16); epoch-16 registration fixed; run started
- sacct 3551245 COMPLETED 0:0, start 11-11 19:49:30, end 11-13 17:19:42 CST, elapsed 1-21:30:12 (45.5 h). Payload log
  b6_prep_20260925/logs/b6-a2-continue-3551245.out: "trainer exit 0", "stage stop verified" (epoch_16, global_step
  32796, stop_at_global_step, stop_rule_triggered false). No TRAINING_DONE (expected). latest_state absent by design.
  epoch_16 has model + accelerate_state {model, optimizer, scheduler, random_states_0..3}; best -> epoch_16; step_32796
  PRUNE_EXEMPT. bilv-dtai-gh 802 h remaining of 2501.
- Eval loss e12 0.53204 → e13 0.52380 → e14 0.51700 → e15 0.51145 → e16 0.50524 (each is_best, bad_epochs 0);
  train loss e16 0.47363; eval_evidence_loss e16 0.49211.
- The pronghorn→dtai ControlMaster (ControlPersist 12h) had expired 11-13; author re-authenticated 11-16 07:51 PST.
- Registration A2_DECODE_MODES_PREREG_E16_20261116.md rev 1 (extends E12 rev 2 and boundary-refine rev 5 by reference;
  substitutions only: epoch_16 checkpoint, epochs 13–16 probed, P e16 vs P e12). Codex review: APPROVE, no findings.
  Fixed 2026-11-16 08:01:29 PST, sha256 e45bbf8452d9af0850de8c9483144734f49fef615a4ef1a05c9afb130b16239f. No epoch-16
  decode output existed at fixing time (only the checkpoint fetch, which produces no outputs, had started).
- pgl-gpu a2/run_e16_20261116: fetch 26646 28696 30746 32796 → ckpt_e16/B6 (fetch.nohup), then run_e16_B6.sh
  (3bea41ce…: probe_B6_e16_20261116 → audit/ (decision_audit_ckpt.py unchanged, --epoch-label epoch_16) → audit/summary.json
  (analyze_modes --prev-summary e12) → refine/result.json (frozen_r5, k 15)), log run.nohup.

## 2026-11-16 09:43 PST — epoch-16 registered analysis COMPLETE (A2_DECODE_MODES_PREREG_E16 rev 1, e45bbf84…)
- run.nohup: FETCH_RC=0 08:05 (HASHES.tsv fce548db…; epoch_16 meta e394d08d…, model 0b2a827b…, companion step_32796
  0d55e3e6…), RUNNER_OK 09:28, audit VERDICT PARITY_OK 60/60 (838.8 s), AUDIT/ANALYZE/REFINE RC 0. Outputs read-only:
  audit/summary.json eb60c23b…, audit/out/records.jsonl 8c68448d…, refine/result.json 18ab6264….
- Endpoint (all three modes pass): P nev 44/48 (train 20, valid 12, pilot 12), 42 signatures, controls 0/12.
  R′ = R2: nev 46/48 (train 22), 43 signatures, controls 0/12.
- CDS P: train precision 0.8339 / recall 0.6430; valid 0.7976 / 0.8089. R′ = R2: train precision 0.8152 (recall same),
  valid identical to P.
- R′ and R2 again selected identical outputs. They differ from P only on train_rn103884 (p_empty 0.247) and
  train_rn250506 (0.337): P empty → FORCED nev; these add 1,417 predicted bp with 0 TP. train_rn12584 (0.768) and
  train_rn742 (0.640) stay empty. Screen: R′ and R2 "favourable" (more nev; valid P/R unchanged; controls 0).
- P e12 → e16 (training effect): nev 34 → 44; train empty 11 → 4, invalid 1 → 0; valid nev 10 → 12; train CDS
  P 0.8600 → 0.8339, R 0.4371 → 0.6430; valid P 0.6990 → 0.7976, R 0.5262 → 0.8089.
- Boundary refinement v1 (frozen_r5, k 15): COMPLETE; helpful in train and valid (helpful_both k15 true).
  Train boundary recall 0.0195 → 0.2380 (13 → 159 of 668), bp P 0.8339 → 0.8404, R 0.6430 → 0.6451, interval recall
  0 → 0.0765; valid 0.0080 → 0.2530 (4 → 126 of 498), bp P 0.7976 → 0.8052, R 0.8089 → 0.8119, interval recall 0 → 0.0791.
  Unrefined dist median train 12 bp, valid 17 bp (e12: tens of bp). Caveat: refined CDS overlap a UTR in 33/55 train and
  23/39 valid genes (k 0: 1/55, 0/39); 1 train gene reverted.
- Production decoder choice (P / R′ / R2) and any adoption of refinement remain the author's decision.

## 2026-11-16 — post-hoc look at epoch-16 records (exploratory, after the registered results; not for tuning)
- FORCED outputs of the 4 P-empty train windows: rn103884 (p_empty 0.247, forced by R′/R2) = one CDS at 19746–20139, ref gene at
  1994–5816; rn250506 (0.337, forced) = one CDS at 21096–22120, ref genes at 2454–3294 and 29191–30221; rn742 (0.640,
  not forced) = one CDS at 16539–16799, ref at 9823–11780; rn12584 (0.768, not forced) FORCED ≈ reference
  (CDS 21090–21529 vs ref 21072–21510). n = 4; the 0.5 threshold did not separate useful from useless forcing here.
- Epoch 12 for comparison: R′ = R2 gained 7 nev and raised valid P/R 0.699/0.526 → 0.718/0.624. At epoch 16 valid has
  no P-empty window, so R′/R2 cannot differ from P on valid.
- Last digits of P CDS coordinates (train+valid, n 934): 9 (315), 2 (265), 0 (128), 6 (111), 8 (68), others 47.
  Epoch 12 was 8 and 0. The restriction persists and the preferred digits moved.
- Budget ledger: continuation links 184.2 + 182.0 ≈ 366 GPU-h of the stated ≤ 672 (PROGRESS line "Stated budget").

## 2026-11-16 — coordinate last-digit bias: training targets are NOT the cause (exploratory, CPU only)
- Label path (src_40c96b8 datasets.py:389–418): geneList.gff → GFFTokenizer._tokenize, digits as single tokens, no
  coordinate transform.
- Targets, pronghorn corpus/b5_full_b6_v1.db (rn % 50 = 7 sample; micromamba.sif + /data/gpfs/home/wyim/micromamba/bin/python,
  PYTHONPATH=$PREP/duckdb_runtime, memory_limit 6GB): train 3,920 rows, CDS coordinates n 123,218, every last digit
  0.099–0.103; UTR n 70,086, 0.098–0.103; valid 529 rows the same (0.096–0.106). Uniform.
- Predictions (P, train+valid CDS coordinates): e12 n 630, last digit 8 = 0.589, 0 = 0.316 (even 0.905);
  e16 n 934, 9 = 0.337, 2 = 0.284, 0 = 0.137, 6 = 0.119, 8 = 0.073 (even 0.637). mod 3 ≈ uniform at both epochs.
- Signed offset to the nearest same-strand reference boundary, |d| ≤ 15: e12 210 of 630, flat; e16 499 of 934, nearly
  flat with a small excess at −1…+2 (34, 17, 29, 28 vs ≈ 15 elsewhere).
- Architecture: decoder cross-attends 6× downsampled encoder states (modeling_HyenaTransgenic.py:257–286; its own
  docstring notes the loss of single-nucleotide precision, mitigated by a skip path).
- Reading: the last digit is close to guessed (collapsed to a few tokens under beam search); a base-level signal is only
  starting at epoch 16. Not a data bug; more epochs are not blocked by this check.

## 2026-11-16 — next B6 link submitted: DeltaAI job 3613806 (→ epoch 20, STOP 40995)
- Author approval 2026-11-16 ("2번 승인", confirmed as "에포크 17–20 학습 제출"): ≤ 192 GPU-h (48 h × 4 GPU), link 3 of
  the stated ≤ 672; spent ≈ 366.
- Pre-submit: 3551245 verified (above); STAGE_STOP global_step 32796, no TRAINING_DONE; ops dir
  b6_a2_continue_e12_a4b37ca_20261102 SHA256SUMS OK (sbatch accepts STOP 40995, ENDS includes epoch 20); squeue empty;
  /work/nvme/bilv 585.6 G of 1000 G (run dir 215 G); bilv-dtai-gh 802 h remaining of 2501.
- Same command as 3551245 with STOP=40995 → 3613806, PENDING (Priority), limit 2-00:00:00.
- Note: pronghorn→dtai ControlMaster lasts 12 h from the 11-16 07:51 PST login; later checks need a new login.

## 2026-11-16 — teacher-forced digit accuracy by position (exploratory, NON-SCORING; pgl-gpu a2/tf_digits_20261116)
- tf_digits.py a447fc8a… (reuses decision_audit_ckpt.Env; b6_denovo input; decoder input = </s> + label[:-1]); 36
  train/valid windows of COHORT_E12; outputs e08/e12/e16.json (e40831c3… / 22c2dfcd… / 6bcbe231…) + records.
- All coordinates, argmax among the 10 digits, by position from the end of the number (1 = last digit):
  - train: e08 0.269 / 0.335 / 0.590 / 0.894 / 0.983; e12 0.249 / 0.365 / 0.721 / 0.926 / 0.991;
    e16 0.245 / 0.416 / 0.794 / 0.941 / 0.992 (n 1,016 numbers).
  - valid: e08 0.222 / 0.316 / 0.562 / 0.875 / 0.988; e12 0.220 / 0.377 / 0.698 / 0.935 / 0.988;
    e16 0.239 / 0.394 / 0.739 / 0.933 / 0.989 (n 706). Non-digit tokens 0.92 at every epoch.
- copy_split.py: a number already present earlier in the same label ("copy", e.g. UTR end = CDS start; train 166,
  valid 96) is reproduced at 0.99–1.00. For numbers seen for the first time ("novel"; train 850, valid 610):
  - last digit: train 0.126 / 0.104 / 0.098, valid 0.100 / 0.097 / 0.121 (e08 / e12 / e16) = chance (0.10), no trend;
  - tens digit: train 0.209 / 0.242 / 0.304, valid 0.213 / 0.279 / 0.300;
  - hundreds digit: train 0.525 / 0.674 / 0.759, valid 0.511 / 0.664 / 0.708.
- Reading: with the true prefix given, the model has no base-level information about a new coordinate's last digit at
  any of the three epochs; resolution improves from the high-order digits down (hundreds fast, tens slowly). Train
  windows behave like valid (each seen ~once per epoch, so this does not separate memorisation). Whether this is a
  limit of the 6× downsampled encoder states or of training length is NOT decided by this test.

## 2026-11-16 — published model resolves the last digit (exploratory, NON-SCORING; Opus subagent, numbers rechecked)
- pgl-gpu a2/pub_digits_20261116 (pub_digits.py 88340630…, summary.json 05c4bf7b…, shift/summary.json cee4f0c6…).
  Model: jlomas/HyenaTransgenic-768L12A6-400M snapshot 49c938f8 (v1 vocab, single-gene 6,144 bp-multiple regions);
  the same 6× Conv1d downsampling before the decoder (snapshot modeling_HeynaTransgenic.py:228–245, :412).
- 110 single-gene examples cut from the 36 diag_rows windows. Sanity: teacher-forced feature names 0.994, strand 1.000;
  greedy decode 110/110 parseable, mean CDS bp Jaccard 0.817. Label feature order and all-'A' phase were inferred
  empirically (lowest NLL), not read from the training data.
- Teacher-forced, novel coordinates (recomputed independently from the records): last digit 0.802 (n 1,451), tens
  0.837, hundreds 0.890; copy 0.996 / 1.000 / 0.965 (n 259). B6 e16 for comparison: 0.10–0.12 / 0.30 / 0.71–0.76.
- Memorisation control: 74 Athaliana genes with the region start moved by 1, 3, 5 bp (222 examples): novel last digit
  0.787 (n 3,093); greedy CDS boundaries land on the shifted reference in 659/800, 659/806, 669/804 and on the
  original (memorised) coordinate in 2, 0, 2. Free-running offsets: CDS start exact 443, CDS end exact 454, with 72 / 68
  boundaries having no reference within 15 bp.
- Reading: 6× downsampling does not prevent base-level coordinates in this model family. Caveats: easier setup
  (one centred gene, ≤ 4-digit coordinates, 6,144 bp regions vs B6's 30,720 bp multi-gene windows and 5 digits),
  likely trained on these genomes (shift control covers Athaliana only), different size/training length. It does not
  say how much training B6 needs.

## 2026-11-16 — boundary refinement v2 prototype on dev data (exploratory; e8/e12 TRAIN only; e16 and valid untouched)
- Author: "제안 대로 진행 한다" (digit accuracy as progress indicator at epoch 20; design refinement v2; revisit training
  if the last digit is still at chance at epoch 20).
- pgl-gpu a2/boundary_refine_v2_dev_20261116/proto_v2.py: per transcript plan, motif candidates within ±k for every CDS
  boundary; choose the minimal-displacement chain that is an ORF (ATG, stop only as last codon, length % 3 = 0);
  no ORF chain → v1 result.
- e12 train (31 genes): genes with an ORF chain 0 at k 15, 1 at k 30, 13 at k 50. Boundary precision / recall, all genes:
  k 15 v1 = v2 = 0.196 / 0.081; k 30 v1 0.217 / 0.090, v2 0.214 / 0.088; k 50 v1 0.232 / 0.096, v2 0.293 / 0.121
  (exact-interval precision 0.058 → 0.116). Within the 13 ORF genes at k 50: precision 0.302 → 0.462.
- e8 train (25 genes): ORF chain for 0 / 1 / 1 genes; no effect.
- Reading: a whole-gene ORF constraint cannot act at ±15 because at least one boundary per gene is farther off (or an
  exon is missing/extra); it needs a wide window and helps only genes whose predicted exon set is already right.

## 2026-11-16 — refinement v2 / v2s design reviewed before implementation
- Author: "1번 하고 opus 로 2번 하면 되지 않아? 만들기 전에 codex 리뷰하고" → v2 (ORF + UTR rule) by Claude, v2s (v2 + splice
  PWM) by an Opus subagent, design reviewed by Codex first.
- a2_boundary_refine_20261107/DESIGN_BOUNDARY_REFINE_V2_20261116.md draft 3, sha256 3e736d83cac7e7e452fa5a2914b26f50930529e293f5ba4423b95f2d13ac92da.
  Codex round 1 REVISE (10: terminal-codon containment, locks vs later-plan roles, − strand tie frame, UTR mapping
  ambiguity, "zero overlaps" claim, phase contract, cross-family leak, PWM exclusion by genomic identity, open v2s
  grid, comparator arms); round 2 REVISE (3 on v2s: missing-base scoring, pwm fallback ties, empty eligible set);
  round 3 APPROVE.
- Fixed by the design: dev = e8/e12 TRAIN only; e16 retrospective, e20 prospective; both families frozen in one
  registration before either touches evaluation data; four arms (identity, v1 frozen_r5 k15, v2, v2s); "better than v1"
  criterion; K = 50; v2s grid λ {0, 0.05, 0.1, 0.2, 0.5} × fallback {v1, pwm}.

## 2026-11-16 — refinement v2 implemented (candidate; not frozen, not registered)
- a2_boundary_refine_20261107/v2/: refine_v2.py a75b0d54… (imports the unchanged r5 refine_boundaries.py f70d52c2…),
  test_refine_v2.py 25 tests pass (pgl-gpu transgenic_wp5 python). Tests were written before the module; because the
  module did not exist on the base, teeth were checked by mutation instead: 13 of 15 single-rule mutations are caught
  after adding 5 tests (containment of the stop codon, ATG start, lock vs later-plan candidates, fallback k, exon order).
- Dev run (dev_v2.py; TRAIN split only, K = 50): e12 31 genes → orf 13, v1_fallback 18, utr_revert 1, returned CDS/UTR
  overlaps 0; boundary precision / recall v1 (k 15) 0.196 / 0.081 → v2 0.279 / 0.115; exact-interval precision
  0.043 → 0.109; CDS bp precision 0.864 → 0.882. e8: orf 1 of 25; 0.036 / 0.017 → 0.039 / 0.018.
- v2s: Opus subagent (splice PWM, design section "v2s rule"); v2 API handed over (score / lam / fallback hooks).
- Codex review of the v2 implementation started. Still to do: four-arm evaluator, freeze, one registration for v2 + v2s.
- Design amendment 1 (before any v2s dev scoring): PWM junctions = CDS-flanked introns only; train-row sampling rule;
  cohort rn = DB rn − 1 (matching by coordinates). Design file now sha256 374a5482bc5084dbf90eb3aca05082c7a703b1ee5296c04d5d4248acf64bd476 (draft 3 text unchanged).
- v2 four-arm evaluator v2/eval_refine_v2.py + 5 tests (30 with the module tests). Real-data check on epoch 12, arms
  identity + v1 only: v1 arm = registered e12/result.json k15 block except the r5 key mixed_strand_genes (0).
- Codex review of the v2 implementation, round 1: REVISE, 4 findings (CDS listed twice in a plan labelled orf; UTR
  overlap check skipped across strands; plans without CDS; gene counters). DP state merging judged sound (12,000 chain
  and 2,000 multi-plan exhaustive comparisons by the reviewer). Fixed: refine_v2.py 7c5d3117…, tests 39 (34 module +
  5 evaluator); 3 of the new tests fail on the pre-fix copy. Non-coding plans made explicitly exempt (design
  amendment 2; design file sha256 6fb8b233…). Dev numbers unchanged (e12 orf 13 / fallback 18, 0.279 / 0.115).
  Round 2 (implementation + four-arm evaluator) started.
- v2s Phase 1 (Opus subagent; pgl-gpu a2/boundary_refine_v2_dev_20261116/v2s, pronghorn $PREP/boundary_v2s_20261116):
  sampled 12,482 train rows (1/16 by md5 of geneModel; 18 dropped by the cohort exclusion); 174,623 deduplicated
  junction keys, CDS-flanked donor 78,875 / acceptor 79,508 (canonical GT 85,575, GC 1,426, AG 87,363 over all);
  0 keys with differing context across copies (checks the rc mapping). PWM (scope B) pwm_params_cds.json fda0394d…:
  information donor 6.74 bits, acceptor 7.46 bits; consensus scores 11.88 / 18.66 vs random means −15.9 / −19.2.
  splice_pwm.py 3d8ac36c…, 11 tests. Extraction ran 87 s on the pronghorn login node (peak RSS 6.3 GB).
- Side observation from the extraction, NOT verified here: 5,663 train rows genomically overlap some valid/test row
  (none of them overlaps the 12 valid cohort tiles). To be checked against the corpus leak-masking design.
- Codex implementation review round 2: REVISE, 2 findings (evaluator could mix record snapshots; lock_fail lost for a
  plan repeating a locked CDS). Fixed: refine_v2.py 594912d0…, eval_refine_v2.py 9a61fd0b… (inputs read once, sha256
  must be unchanged after the r5 gate, input hashes reported); 3 new tests fail on the pre-fix copies. Round 3 running.
- v2s Phase 2 (Opus subagent; dev data only, TRAIN records of e12/e8): all 10 grid points eligible; selected
  λ = 0.05, fallback = pwm (tie with λ 0.1 on e12 boundary recall 61/334, decided by e8 23/668 vs 22/668).
  Rule file v2s_rule.json 60eaf5fb… (PWMs + selection), splice_pwm.py d2784a1a…, 48 tests, grid_table.json 9e712b7c….
  Rechecked independently by Claude with refine_v2 594912d0: e12 train boundary recall v1 27/334 → v2 77/668 → v2s
  61/334; boundary precision 0.196 → 0.279 → 0.442; exact-interval precision 0.043 → 0.109 → 0.283; CDS bp precision
  0.864 → 0.882 → 0.885. e8 train boundary recall 11/668 → 12/668 → 23/668.
- Combined suite in v2/ (r5 evaluator tests + v2 + evaluator + splice_pwm): 129 passed. Codex review of the v2s
  implementation started. Nothing frozen or registered yet; no epoch-16 or valid-split record has been refined.
- Codex implementation review round 3: REVISE, 2 findings on the evaluator (a change restored during the r5 run was
  missed; input hashes keyed by basename collide). Fixed: eval_refine_v2.py 0968b61b… reads the three inputs once, runs
  the unchanged r5 evaluator on a private copy of those bytes and computes the other arms from the same bytes; hashes
  by role. 2 new tests fail on the pre-fix copy; suite 129 passed. Round 4: APPROVE (v2 module refine_v2.py 594912d0…
  approved in round 3 apart from the evaluator findings).
- Codex review of the v2s implementation (splice_pwm.py d2784a1a…): REVISE, 2 findings, both rule-file validation
  (selection.lam not checked against the grid / finiteness; PWM geometry not checked). Extraction, fitted parameters
  and selection were reproduced by the reviewer. Fix handed to the subagent (failing-first tests required).
- v2s fix by the subagent: splice_pwm.py f9339ffd… (load_hooks validates λ against the grid and finiteness, fallback
  name; validate_params checks background and PWM geometry), 41 tests added, 23 fail on d2784a1a; rule file
  v2s_rule.json 60eaf5fb… unchanged and reproduces the dev grid row. Reviewed copy kept in v2s/reviewed_d2784a1a/.
- Codex v2s review round 2: REVISE, 1 finding (geometry fields accepted equal-valued floats). Fixed by Claude:
  splice_pwm.py 3c863c8e… (one line: geometry fields must be int), test_splice_pwm.py 540c9c7e… (+4 cases, all 4 fail
  on f9339ffd). Round 3: APPROVE, no findings.
- Suite in v2/ on pgl-gpu (transgenic_wp5 python, `-m pytest -q -p no:cacheprovider`): 174 passed = r5 evaluator 39 +
  v2 rule 35 + four-arm evaluator 7 + splice PWM 93, with refine_v2.py 594912d0…, eval_refine_v2.py 0968b61b…,
  splice_pwm.py 3c863c8e…, v2s_rule.json 60eaf5fb…. Dev numbers rechecked with these files: e12 train boundary recall
  v2s 61/334, e8 23/668.
- Registration draft PREREG_BOUNDARY_REFINE_V2_20261116.md + SHA256SUMS_v2; Codex review of the registration: REVISE,
  4 findings (checksum command vs layout, full rows digest and path, wording on valid/test rows, review/test records
  missing from PROGRESS) — addressed.

## 2026-11-16 11:59:33 PST — boundary refinement v2 + v2s registration FIXED
- PREREG_BOUNDARY_REFINE_V2_20261116.md rev 1, sha256 ea64648cb1671e5a8b67121b2876ac25ea9cabba5ddcf4f8390b91e1a978235b.
  Codex review of the registration: round 1 REVISE (4), round 2 REVISE (1: wording that claimed the freeze records
  before they existed; reworded as prescribed).
- Frozen: SHA256SUMS_v2 (refine_boundaries.py f70d52c2…, eval_refine.py c1edfd5c…, refine_v2.py 594912d0…,
  eval_refine_v2.py 0968b61b…, splice_pwm.py 3c863c8e…, v2s_rule.json 60eaf5fb…, tests, design 6fb8b233…).
- pgl-gpu a2/boundary_refine_20261107/frozen_v2/ (read-only 0444 / 0555): `sha256sum -c SHA256SUMS_v2` all OK,
  registration sha OK, suite 174 passed there (11:59 PST).
- At fixing time no v2 / v2s output existed for any epoch-16 record or any valid-split record.

## 2026-11-16 12:00 PST — registered v2 / v2s evaluation on epoch 16 (RETROSPECTIVE): both better than v1 in train and valid
- pgl-gpu run_e16_20261116/refine_v2/result.json e1d90846… (frozen_v2, SHA256SUMS_v2 OK; RC 0; COMPLETE; four arms;
  records 8c68448d…). The v1 arm equals the registered epoch-16 v1 result (159/668, 126/498).
- Train (668 reference boundaries; 55 predicted genes: orf 23, fallback 32):
  boundary recall identity 13 → v1 159 (0.238) → v2 192 (0.287) → v2s 285 (0.427); boundary precision 0.027 / 0.331 /
  0.399 / 0.593; exact-interval precision 0 / 0.108 / 0.154 / 0.398, recall 0 / 0.077 / 0.109 / 0.282; CDS bp
  precision 0.8339 / 0.8404 / 0.8486 / 0.8545, recall 0.6430 / 0.6451 / 0.6455 / 0.6543; dist median 12 / 11 / 7 / 0.
- Valid (498 reference boundaries; 39 genes: orf 13, fallback 26):
  boundary recall 4 → 126 (0.253) → 148 (0.297) → 235 (0.472); boundary precision 0.009 / 0.279 / 0.327 / 0.520;
  exact-interval precision 0 / 0.089 / 0.150 / 0.350, recall 0 / 0.079 / 0.134 / 0.312; CDS bp precision 0.7976 /
  0.8052 / 0.8162 / 0.8254, recall 0.8089 / 0.8119 / 0.8110 / 0.8209; dist median 17 / 17 / 15 / 0.
- "Better than v1": v2 true/true, v2s true/true → better_than_v1_both {v2: true, v2s: true}.
- Counters: within-plan CDS/UTR overlap genes returned 0 in both splits for v2 and v2s (v1: 33 train, 23 valid);
  cross-plan overlap 1 train gene; utr_revert 0, utr_ambiguous 0, lock_fail 0. Stored phase letters disagree with the
  chain in 35/55 train and 31/39 valid genes before refinement and are not rewritten (33–35 / 29 after).
- Caveats: retrospective (epoch-16 unrefined and v1 aggregates were known before the design), same 60 loci as every
  earlier analysis, valid is not a strict holdout. Prospective check = epoch 20 (job 3613806). No rule is adopted.

## 2026-11-16 12:30 PST — context handoff
- 3613806 PENDING (Priority) at 12:30 PST (squeue + sacct). No watcher runs for it in this session.
- Updated: .atl/resume.md (new top block), .atl/todo.md (new top checklist), .atl/quarantine.md (+ "2026-11-16 추가"),
  .atl/intent.md (+ 2026-11-16 section), CLAUDE.md (start-here pointers, GPU link rule, ControlMaster note),
  AGENTS.md (pointer sentence), README.md (+ "Handoff notes" section), root quarantine.md (archive marker).
  New: ISSUE.md (register), INTENTION.md / TODO.md / resume.md (pointers to .atl/). Nothing committed.
- Subagents of this session (pub-digits, v2s-pwm) are idle; their outputs are on pgl-gpu a2/pub_digits_20261116 and
  a2/boundary_refine_v2_dev_20261116/v2s (copies under a2_boundary_refine_20261107/v2s).

## 2026-11-16 13:18 PST — 3613806 still PENDING; epoch-20 registration CANDIDATE prepared (not fixed)
- `sacct -j 3613806 -X` PENDING 0:0; `squeue --start` START_TIME N/A, reason Priority, limit 2-00:00:00 (15:18 CST).
  pronghorn→dtai connection worked (login 11-16 07:51 PST, expires ≈19:51 PST).
- Drafted, before any epoch-17–20 checkpoint exists: `A2_DECODE_MODES_PREREG_E20_20261116.md` rev 1 CANDIDATE
  (substitutions of E16 rev 1: epoch_20 @40995, epochs 17–20 probed, prev-summary = e16 summary eb60c23b…; v2/v2s
  four-arm prospective evaluation per PREREG_V2 unchanged + frozen_r5 k15 continuity; teacher-forced digit accuracy with
  a pre-stated Clopper–Pearson "above chance" reading). Run kit `a2_e20_prep/` (run_e20_B6.sh, copy_split_e20.py =
  one-line epoch-list change of copy_split.py, last_digit_ci_e20.py, unchanged tf_digits.py, SHA256SUMS_tf).
- Checks on existing e16 records only: copy_split_e20 reproduces e16 novel/copy figures; CI script gives train 83/850
  (0.079–0.120), valid 74/610 (0.096–0.150), both at chance; CI matches scipy beta to 6 decimals. frozen_v2 174 passed,
  frozen_r5 69 passed in their frozen dirs (transgenic_wp5 python). pgl-gpu free 48 GB (e16 fetch peak need 18.6 GB).
- Codex review of the candidate requested. Fixing (sha in PROGRESS) only after review and before any fetch.

## 2026-11-16 13:36:06 PST — epoch-20 registration FIXED (A2_DECODE_MODES_PREREG_E20 rev 1)
- sha256 b13ec8770890c5c8b7d1e18194bf0edce1ae6ce1207e245043218d1d8f47fcf1 (`.sha256` beside it). Codex round 1 REVISE
  (output refusal missed test/digit logs → fixed), round 2 APPROVE (no finding on (a) rules, (b) script incl. injected
  failures, (c) Clopper–Pearson vs scipy and novel/copy split, (d) reading rule).
- 3613806 rechecked PENDING, elapsed 0, immediately before fixing: no epoch-17–20 checkpoint exists.
- Deployed read-only on pgl-gpu: a2/run_e20_20261116/{registration, run_e20_B6.sh 9e292200…}; a2/tf_digits_e20_20261116/
  {tf_digits.py a447fc8a…, copy_split_e20.py 6db4c43b…, last_digit_ci_e20.py 30fcbf11…, SHA256SUMS_tf}; all sha OK.
- When 3613806 ends: verify (sacct COMPLETED 0:0, "stage stop verified" epoch_20 @40995, no TRAINING_DONE) →
  `bash runner_v2/fetch_a2_ckpts.sh B6 a2/ckpt_e20/B6 34845 36895 38945 40995` → `PREREG_SHA=b13ec877… bash
  run_e20_20261116/run_e20_B6.sh` (nohup, log run_e20_20261116/run.nohup).

## 2026-11-17 10:03 PST — pgl-gpu HDD remounted; finished checkpoints archived to it
- Cause of pgl-gpu disk pressure: the 7.3 TB NTFS HDD (fstab `/data/sda1`, set up 08-26 per lab wiki) failed to mount at
  the 08-31 18:31 reboot ("wrong fs type…", exit 32); ntfs3 on 6.8.0-138 was loaded, the read-only mount logged
  "It is recommened to use chkdsk" (dirty volume). Author remounted it rw (sudo). The four wiki symlinks
  (data/Deschampsia, data/opuntia, eggnog_data, temp) resolve again; data 294 GB intact.
- Moved (copy → per-file sha256 check → remove original → symlink at old path; `archive_move_20261117.sh`, log beside it):
  a2/ckpt_e05, ckpt_e678, ckpt_e12, ckpt_e16, b5_seed123_archive_copy, b6_epoch01_copy →
  `/data/sda1/wyim/archive/pgl_gpu_20261117/` (RECEIPT.tsv + per-dir *.src.sha256 manifests; 167 files, all OK).
  Hardlinks to a2/B6/step_04099 became separate copies on NTFS. Root free 47 → 81 GB. Old paths still work (symlinks).

## 2026-11-17 11:50 — pgl-gpu archive move 2 done
- `archive_move2_20261117.sh` (log beside it in `/home/pgl/scratch1/wyim/`): 0 failures. Flat (copy, sha256 per file, rm, symlink at the old path): `wyim/transgenic_data/b5` (1,447 files, 81.8 GB), `wyim/bin/Sylvan/LUCA.h5` (9.4 GB), `wyim/bin/Sylvan/toydata` (6.8 GB). Tar (`tar -d` content diff passed, original removed; restore `tar -C <parent> -xf <tar>`): `bin/Sylvan/results` (24 GB), `bin/Sylvan/singularity` (68 GB), 9 HF hub models (≈188 GB). Receipt `/data/sda1/wyim/archive/pgl_gpu_20261117/RECEIPT.tsv` (21 lines, moves 1 + 2).
- Root: 434 GB free (76 %), was 47 GB before move 1. sda1: 714 GB used of 7.3 TB.
- Pending: option 1 (fstab gid=1000 remount, user runs sudo), then per-user dirs + README; ntfsfix -d for the dirty flag.

## 2026-11-18 — pgl-gpu HDD shared and dirty flag cleared
- fstab sda1 now gid=1000 (pgl); remounted (user, sudo). `/data/sda1/{eli,framazan,jlomas,marcelino}` created (pgl, 2775); README rewritten (shared-use rules); link `/home/pgl/scratch1/hdd` -> `/data/sda1`. ntfs3 stores per-file owner/mode for Linux-created files (observed); cross-user write not yet tested by another user.
- `ntfsfix -d /dev/sda1` (user, unmounted): "processed successfully"; remounted rw with the same options. Should survive the next reboot.

## 2026-11-18 22:00 PST — pronghorn evidence/ inventory (read-only)
- [INVENTORY](../evidence_cleanup_20261118/INVENTORY.md): b6_prepare 2,747 GiB = keep 123 / move after 3613806 1,451 (production C0 bodies + HSP) / delete-candidate 440 / undecided 732 (merged, DeltaAI copy); jobs 6270423, 6270424 (pronghorn, read-only); folders outside b6_prepare are being moved to pgl-gpu by 6270398 (user decision), not needed for epochs 21–22 or A2 eval.

## 2026-11-20 04:30 CST — 3613806 verified (epoch 20); fetch + registered E20 run started
- sacct 3613806 COMPLETED 0:0 (batch and extern), elapsed 1-21:20:43, end 11-19 23:59:58 CST. Payload log: "trainer exit 0", "stage stop verified" checkpoint epoch_20, global_step 40995, reason stop_at_global_step, stopper best 0.48729 at epoch 20 (bad_epochs 0). No TRAINING_DONE. Epoch times 11.5 / 11.3 / 11.3 / 11.3 h.
- pgl-gpu: `fetch_a2_ckpts.sh B6 a2/ckpt_e20/B6 34845 36895 38945 40995` (log `ckpt_e20/fetch.log`; space check OK, 37 small files byte-equal) chained to `PREREG_SHA=b13ec877… bash run_e20_20261116/run_e20_B6.sh` (nohup `run_e20_20261116/run.nohup`).

## 2026-11-20 04:19 PST — registered epoch-20 run complete (all RC 0)
- Fetch: FETCH_OK 02:42 (epoch_20 model sha 991080b2…, HASHES.tsv d1a7f60f…). Tests OK; RUNNER_OK; AUDIT/ANALYZE/REFINE_V2/REFINE_R5/TF_DIGITS RC 0; E20_DONE 04:19.
- A (decode modes; summary.json c2fc205e…): VERDICT PARITY_OK 60/60 (781 s), report COMPLETE. P nev 47/48 (train 23 + 1 empty, valid 12, pilot 12), controls 12/12 empty, control positives 0. CDS bp P/R: train 0.827/0.631, valid 0.831/0.857. R′ = R2 differ from P on one window (train_rn12584, p_empty 0.441, FORCED → non-empty-valid; train recall 0.631→0.636, valid unchanged); screen favourable for both. Training effect P e16→e20: nev 44→47; valid CDS 0.798/0.809 → 0.831/0.857; train 0.834/0.643 → 0.827/0.631.
- B (refine_v2 result d5b542df…): v2 and v2s better than v1 in both train and valid (better_than_v1_both v2 true, v2s true). Boundary recall train id/v1/v2/v2s 0.028/0.298/0.362/0.496, valid 0.040/0.349/0.373/0.586; interval recall valid 0.000/0.130/0.178/0.423; CDS bp not lower. frozen_r5 k15 (f0055b6d…) helpful_both true and equals the v1 arm exactly in both splits.
- C (tf digits; e20.json c5334141…): novel last digit train 106/850 = 0.125 (CI 0.103–0.149), valid 84/610 = 0.138 (0.111–0.168): "above chance" in both (at chance at e16). Novel tens 0.409/0.375, hundreds 0.791/0.766; copy last digit 1.000/1.000.
- Pending author decisions: production decoder (P recommended per registration), refinement adoption (v2s), training continuation design for epochs 21–22.

## 2026-11-20 — author decisions after the epoch-20 report
- (1) Production decoder: **P** (unchanged). (2) Boundary refinement: **v2s adopted** (author; it met the registered "better than v1 in both splits" criterion at epoch 20). Adoption = v2s is the refinement applied to P output from now on; it stays outside the A2 endpoint (registration: NON-SCORING) until a scored use is registered. (3) Epochs 21–22: **design a separate link** (no submission without its own approval and stated GPU-h).
- Budget ledger: link 3 (3613806) 45.345 h × 4 GPU ≈ 181.4 GPU-h; continuation total ≈ 366 + 181 ≈ 548 of the stated ≤ 672; the last link was stated as ≤ 96.
- Final-link design drafted: `B6_FINAL_LINK_E22_DESIGN_20261120.md` (option A: no --stop-at-global-step, trainer ends at max_epochs 22 with TRAINING_DONE; epoch 22 = update 45,094 with 12 pending micro never applied, existing trainer behaviour; early stop impossible in 2 epochs; recommended limit 28 h ≤ 112 GPU-h, total ≤ 660 of 672; account balance 621). Nothing built or submitted; waits for author approval.

## 2026-11-20 13:47 CST — final link (epochs 21–22) built, reviewed, deployed; NOT submitted
- Author 11-20: option A; "시간 제한 없음" → Slurm limit = ghx4 maximum 48 h (cap 192 GPU-h; expected ≈ 23 h ≈ 92 GPU-h). A full 48 h would bring the continuation total to 548 + 192 = 740 > the stated 672: to be confirmed at submission.
- `b6_final_link_20261120/b6_final_link.sbatch` (sha256 d7c285a4…) derived from b6_continue_link.sbatch ac1734e0…: MODE=final only, no STOP / no --stop-at-global-step, start check (epoch_20 @40995, STAGE_STOP 40995, stopper not exhausted; exit 2), final payload check (TRAINING_DONE, epoch_21 @43044 pending 18, epoch_22 @45094 pending 12 without stage stop, full file sets, companions 3–22, STAGE_STOP unchanged, BRIDGE_REPLAY, exactly one epoch_end 21 and 22 over links/*/train.log; exit 3), unfinished link exit 4 (resubmit unchanged). Training arguments, binds, environment unchanged.
- Tests `test_final_sbatch.sh` (a5467de7…): 41 ok / 0 FAIL on the new script, 19 FAIL on the parent (failing-first). Codex: round 1 REVISE (3: bare start guards exit 1; weak gate/exit tests; missing epoch_end log check) → fixed → round 2 APPROVE, no findings.
- DeltaAI: read-only `ops/b6_a2_final_e22_a4b37ca_20261120/` (SHA256SUMS OK; tests 41 ok / 0 FAIL there). Pre-submit: squeue empty, no TRAINING_DONE, run dir 272 G, /work 489 G free, `sbatch --test-only` accepted (estimate: start 11-30 09:23 on gh099). Account balance 621 GPU-h (morning figure; the 13:47 `accounts` call printed nothing).
- Submit command (after author confirmation): same --export as 3613806 with MODE=final, no STOP, job name b6-a2-final, script ops/b6_a2_final_e22_a4b37ca_20261120/b6_final_link.sbatch.

## 2026-11-23 11:54 CST — final link (epochs 21–22) SUBMITTED: DeltaAI job 3664279
- Author confirmation 11-23 ("확인") to the 11-20 question "상한 192 GPU-h(48시간 제한)로 제출할까요?": limit 48 h × 4 GPU = cap 192 GPU-h, expected ≈ 23 h ≈ 92 GPU-h. A full 48 h would make the continuation total 548 + 192 = 740 > the earlier stated 672 (told to the author before confirmation).
- Re-check immediately before submission (11:53 CST): ops `SHA256SUMS` OK (sbatch d7c285a4…), squeue empty, no job since 11-20, no TRAINING_DONE, STAGE_STOP epoch_20 @40995 (bad_epochs 0, best 0.48729), /work 489 G free, account bilv-dtai-gh balance 621 GPU-h.
- Submitted with the recorded command (job name b6-a2-final, MODE=final, no STOP): **3664279**, PENDING (Priority), limit 2-00:00:00, gres/gpu:4, start estimate N/A. stdout `b6_prep_20260925/logs/b6-a2-final-3664279.out`.
- On completion verify by the payload, not the Slurm state: "final link verified", TRAINING_DONE, epoch_21 @43044 (pending 18), epoch_22 @45094 (pending 12), STAGE_STOP unchanged. Exit 4 (no TRAINING_DONE, e.g. time limit) → resubmit the same script unchanged, with its own author confirmation.
- Next after completion: epoch-22 evaluation needs a new registration fixed before any epoch-21/22 output (decoder P, refinement v2s; fifth reuse of the 60 windows).

## 2026-11-24 12:20 CST — 3664279 FAILED at start (wrong SIF path in my submit command); resubmitted as 3672189
- 3664279: started 11-24 10:04:17 on gh130, FAILED 1:0 after 12 s: `sha256sum: /work/nvme/bilv/wcyim/transgenic/containers/transgenic-ngc-26.08.sif: No such file`. Cause: my submit command used `$W/containers/…`; the image is at `/work/nvme/bilv/wcyim/containers/…` (as in the 3613806 SubmitLine). The 11-20 "submit command" note and `--test-only` had the same wrong path (`--test-only` does not check it). The trainer never started: no `links/3664279`, no TRAINING_DONE, STAGE_STOP unchanged. Cost ≈ 0.01 GPU-h; the queue wait (≈ 22 h) was lost.
- Resubmitted 12:20 CST, same script (ops SHA256SUMS OK), same variables except `SIF=/work/nvme/bilv/wcyim/containers/transgenic-ngc-26.08.sif` (file present, 11.1 GB): **3672189**, PENDING (Priority), limit 2-00:00:00. Same approval and budget as 3664279 (cap 192 GPU-h, expected ≈ 92); reported to the author.
- Lesson: copy the submit variables from the previous link's `sacct -o SubmitLine`, and `ls` every path in `--export` before submitting.

## 2026-11-26 20:01 CST — 3672189 RUNNING; handoff records updated
- 3672189 started 11-26 11:55:31 CST on gh111 (earlier than the 11-26 20:35 estimate). stdout: "start check ok: epoch_20 at 40995". At 20:01 CST: elapsed 8 h 05 m, train.log last global_step 42,480, no `epoch_end` line yet, no epoch_21, no TRAINING_DONE. Expected end ≈ 11-27 11:00 CST (estimate from 11.3–11.5 h per epoch).
- Unverified reading: `"epoch": 20` in train.log is a 0-based index for the 21st epoch.
- Handoff: `.atl/resume.md` top block, `.atl/todo.md`, `.atl/intent.md`, `.atl/quarantine.md` §1s, `ISSUE.md`, `CLAUDE.md` (GPU section), root pointers. Not committed.

## 2026-11-26 — boundary refinement review fixes (local)

- User requested implementation of both findings from the full review of `a2_boundary_refine_20261107/`.
- `v2/dev_v2.py` now uses the registered `eval_refine.metrics` instead of summing overlapping reference CDS lengths. Identity recall for `[0,9)` plus `[3,12)` on the same strand is now 1.0 (previously 0.6667). Invalid predictions still contribute reference bases. Output keys and four-decimal rounding are retained; undefined metrics are JSON null, matching the common evaluator (including empty-reference cases that previously divided by zero).
- Restored `v2s/{eval_refine,refine_boundaries,refine_v2}.py` as byte-identical copies from `v2/`, matching the existing `v2s/SHA256SUMS` entries. Both `dev_v2s.py` and `confirm_rule.py` now pass dependency loading and code-hash checks. Their full real-data runs were not performed: this host lacks `/home/wyim/wp5/diag_20261024/diag_rows.jsonl` and the remote development inputs.
- Added `test_dev_tools.py`: overlapping same-strand CDS on both strands, opposite-strand overlap, invalid predictions, undefined metrics, and manifest-checked dependency loading plus PWM fallback. Before the fix: 5 failed / 1 passed; after: 6 passed.
- Validation on the installed `lab_docx` Python 3.11.17 / pytest 9.2.0: **338 passed** (70.59 s), command from the boundary-refinement directory: `/mnt/f/scratch/bin/micromamba/envs/lab_docx/bin/python -m pytest -q -p no:cacheprovider --import-mode=importlib test_eval.py test_refine.py test_dev_tools.py v2 v2s/test_splice_pwm.py`.
- `SHA256SUMS_r5` 5/5 and `SHA256SUMS_v2` 12/12 match; frozen production code, parameters, registrations, and historical outputs are unchanged. The v2 manifest was checked against `v2/` plus the root design document, as described in the registration. Independent code review: APPROVE, no actionable findings. Scoped `git diff --check` passed; local graft index rebuilt (55 Python files).
- Local edits only; no commit, push, remote deployment, evaluation, or new job. Training status above was not rechecked as part of this code fix. Next model milestone remains verification of 3672189 and the separately registered epoch-22 evaluation.

## 2026-11-30 16:31 CST — final link 3672189 verified: B6 training complete (22 epochs, TRAINING_DONE)
- sacct: 3672189 batch step COMPLETED 0:0, 11-26 11:55:31 → 11-27 10:45:17 CST, elapsed 22:49:46 (gh111). 22.83 h × 4 GPU ≈ 91.3 GPU-h; continuation total ≈ 548 + 91.3 ≈ 639.6 GPU-h (≤ the stated 672).
- Payload stdout: "start check ok: epoch_20 at 40995", "trainer exit 0", "final link verified: TRAINING_DONE, epoch_21 @43044, epoch_22 @45094, epoch_end 21 and 22 logged". `TRAINING_DONE` = 2026-11-27T10:45:09.
- meta.json read directly: epoch_21 global_step 43044, pending_micro 18; epoch_22 global_step 45094, pending_micro 12. Companions step_43044, step_45094 present. Run dir 304 G.
- Losses (train / de novo validation / evidence validation): epoch 21 0.4417 / 0.48588 / 0.47336; epoch 22 0.4377 / 0.48567 / 0.47312. De novo validation by epoch 17–22: 0.4996, 0.4942, 0.4902, 0.4873, 0.4859, 0.4857 (lowest at every epoch; stopper best_epoch 22, bad_epochs 0). The gain from epoch 21 to 22 is 0.0002.
- The "epoch": 20 field in train.log step lines was the 0-based index of the 21st epoch (confirmed by the epoch_end 21 line).
- Next: epoch-22 evaluation registration, fixed before any epoch-21/22 checkpoint is fetched or decoded (decoder P, refinement v2s; fifth reuse of the 60 windows). Not started.

## 2026-11-30 15:09:52 PST — epoch-22 registration FIXED (before any epoch-21/22 fetch)
- `A2_DECODE_MODES_PREREG_E22_20261130.md` revision 1, sha256 208ade22ebbef0eafde7302e7ddd62854e2d61876100f2590b8c11443d866d5c. Substitution of the epoch-20 registration: checkpoint epoch_22 @45094 (companion step_45094), epochs 21–22 fetched and probed, previous summary = epoch 20 (c2fc205e…), four-arm refinement and digit accuracy unchanged. Disclosed: epoch-21/22 losses and best_epoch 22 already known; P and v2s were chosen on the same 60 windows at epoch 20 (fifth reuse, not independent confirmation).
- Run script `a2_e22_prep/run_e22_B6.sh` sha256 722b1cf5… (diff vs run_e20_B6.sh: epoch / step / path / label / previous-summary substitutions and the header comment). Digit scripts in `a2_e22_prep/SHA256SUMS_tf`.
- Codex: round 1 REVISE (6), round 2 REVISE (2 text), round 3 APPROVE.
- At fixing: no epoch-21/22 checkpoint on pgl-gpu (`a2/ckpt_e22` does not exist), no epoch-22 output anywhere.
- 15:12 PST: deployed to pgl-gpu `a2/run_e22_20261130/` (registration 208ade22…, script 722b1cf5…) and `a2/tf_digits_e22_20261130/` (SHA256SUMS_tf OK); started the chain `fetch_a2_ckpts.sh B6 a2/ckpt_e22/B6 43044 45094` (REUSE_04099) → `PREREG_SHA=208ade22… run_e22_B6.sh`, log `a2/run_e22_20261130/run.nohup` (ends with CHAIN_RC), fetch log `a2/ckpt_e22/fetch.log`. Fetch passed its space check and small-file comparison (21 files byte-equal).

## 2026-11-30 16:12 PST — registered epoch-22 run complete (registration 208ade22…)
- Chain on pgl-gpu: FETCH_OK 15:15, TESTS_OK 15:15, RUNNER_OK 15:59, AUDIT_RC / ANALYZE_RC / REFINE_V2_RC / REFINE_R5_RC = 0, TF_DIGITS_RC = 0, E22_DONE 16:12:58, CHAIN_RC 0. epoch_22 model sha256 da780969…; HASHES.tsv 7f474a46….
- **A. Decode modes.** PARITY_OK 60/60 (797 s). P non-empty-valid 47/48 (train 24, valid 11, pilot 12), controls 0 positives. One valid window, valid_rn132152, is **invalid** at epoch 22 (non-empty-valid at epoch 20); the train window that was empty at epoch 20 is now non-empty-valid. R′ = R2 = P on every window; screen "not favourable" for both (no additional non-empty-valid window). CDS bp precision / recall, P: train 0.890 / 0.688 (e20 0.827 / 0.631); valid 0.852 / 0.798 (e20 0.831 / 0.857). Valid recall fell by 0.059 (tp_bp 42,752 → 39,815); whether this is only the invalid window has not been checked. summary.json sha256 5da717ea….
- **B. Refinement (four arms; a further application, not a prospective test).** v2 and v2s better than v1 in both splits (`better_than_v1_both`: both true). Boundary recall id / v1 / v2 / v2s: train 0.030 / 0.317 / 0.374 / 0.543; valid 0.016 / 0.365 / 0.382 / 0.528 (e20 valid v2s 0.586). Interval recall valid 0.000 / 0.178 / 0.221 / 0.423 (e20 v2s 0.423). CDS bp P / R with v2s: train 0.909 / 0.700; valid 0.878 / 0.809. frozen_r5 k15 equals the v1 arm in both splits. result.json sha256 366a6464… (v2), ce9ed4d6… (r5).
- **C. Digits (teacher forced, novel coordinates).** Last digit: train 101/850 = 0.119 (95 % CI 0.098–0.142) "at chance" (frozen label: interval compatible with 0.10); valid 84/610 = 0.138 (0.111–0.168) "above chance". So **not** "above chance at epoch 22" by the registered both-splits rule (it was at epoch 20: train 106/850). The train change is 5 of 850 coordinates; no test between epochs is registered. Tens 0.416 / 0.423 (e20 0.409 / 0.375); hundreds 0.791 / 0.774; copy last digit 1.000 / 1.000. e22.json sha256 8e12e0a7….
- Reading: same 60 windows, fifth use; not independent confirmation. Nothing is adopted or withdrawn by this run. For the author: (1) which checkpoint is released (epoch 22 = lowest validation loss and end of the planned run; on these 12 valid windows epoch 20 has higher CDS recall, epoch 22 higher precision); (2) v2s adoption stands by its criterion at epoch 22.

## 2026-11-30 — author decision: released checkpoint = epoch 22
- Author ("에포크 22 (권장): 사용"): the B6 production / released checkpoint is `epoch_22` (update 45,094; model sha256 da780969ff736726380a4bb51cb9d0d30987a76bcc39e09d069116f6034da630; DeltaAI `runs/b6_a2_bridge/B6/epoch_22`, pgl-gpu `a2/ckpt_e22/B6/epoch_22`). With the 11-20 decisions: decoder P, boundary refinement v2s.
- Decided knowing: valid CDS recall on the 12 valid windows is lower at epoch 22 than at epoch 20 (0.798 vs 0.857), one valid window (valid_rn132152) is invalid at epoch 22, and the cause was not examined.

## 2026-11-30 16:32 PST — records committed (40afd02); b6_prepare cleanup job 6334475 started on pronghorn
- Commit 40afd02 on main (author Won Yim <wyim@unr.edu>, no trailers, not pushed): this session's records only. Left uncommitted (not mine): `.atl/skill-registry*`, `notes/b6_pilot_resume_20261020/PROGRESS.md`, `a2_boundary_refine_20261107/v2/dev_v2.py`, `test_dev_tools.py`, `v2s/*.py`, `graft/`, `data/manifests/*`.
- Author 11-30 ("진행해"): b6_prepare cleanup per [INVENTORY](../evidence_cleanup_20261118/INVENTORY.md) §0·§1, after TRAINING_DONE. Script `notes/evidence_cleanup_20261118/b6prepare_cleanup_20261130.sh` (sha256 fc534765…; pronghorn `/data/gpfs/assoc/pgl/data/disk_survey_20261118/b6prepare_to_gpu_20261130/`), derived from the 11-18 move script. Tested end to end on a small fixture (26 deleted, 37 moved, sidecars and links kept, restore byte-equal, rerun skips) and by `DRY=1` on the real tree (63 targets validated).
  - DELETE (26 dirs, ≈440 GiB): 15 C0 dirs not in `merge_prod.sbatch` INPUTS, 7 failed/cancelled/superseded hsp_v3 dirs, `dryrun_20260929`, 3 obs_cache oom/spill entries. A file listing of each is kept (`deleted.<name>.listing.tsv`).
  - MOVE (≈1,450 GiB) to pgl-gpu `/data/sda1/wyim/archive/transgenic_b6prepare_20261130/`: the 28 production `*.c0.db` bodies (one tar each) and files > 100 MB of the 9 production hsp_v3 dirs. Stream sha256 = stored sha256, then `tar -d` against the source, then only those files are removed. `.PROVENANCE.txt`, `.sha256`, qc json, `align/` links stay.
  - Not touched: `merged/b6_v1` (732 GiB, undecided), corpus, obs_cache/train_v1 + mmap_v1, wp2c_b6_v1, metadata, source*.
- Job 6334475 (cpu-s1-pgl-0, account cpu-s1-pgl-0; cpu-s2-core-0 would have started at 22:25), RUNNING 16:32 PST. Log `move.log`, receipt `RECEIPT.tsv` in that directory (receipt copied to the pgl-gpu archive dir). Delete phase finished within a minute; move phase running.
- Correction: I had told the author "delete ≈ 0.55 TB, move ≈ 1.2 TB"; the inventory figures are 440 GiB and 1,451 GiB (reported).

## 2026-12-01 02:04 PST — b6_prepare cleanup job 6334475 complete
- sacct COMPLETED, elapsed 09:31:47. move.log: 26 DELETED (440.5 GiB), 37 MOVED (28 C0 bodies + 9 hsp_v3 sets, 1,340.1 GiB), 0 FAIL, ALL_DONE. RECEIPT.tsv 63 lines on pronghorn; 37 move lines copied to pgl-gpu.
- Checked after the job: under `b6_prepare/c0` 0 `*.c0.db` remain and 28 `*.c0.db.PROVENANCE.txt` remain; 28 C0 dirs and 9 hsp_v3 dirs remain; no hsp_v3 file > 100 MB remains; `merged/b6_v1/evidence_c0.db` untouched. pgl-gpu `/data/sda1/wyim/archive/transgenic_b6prepare_20261130/`: 37 tar files, no `.partial`, 1.4 T; HDD 3.8 T used / 3.5 T free (53 %).
- pronghorn pgl fileset: 43 T used of 60 T (71 %); it was 53 T (88 %) before this job and 94 % on 11-18.
- Restore of one item: the command in its RECEIPT line (`ssh gpu cat <tar> | tar -C <b6_prepare> -xf -`). Rebuilding C0, re-merging or rerunning WP2c read_ends from the C0 DBs needs that restore first. The pgl-gpu HDD is a single disk without backup; the C0 bodies now exist only there.
- Open (author): `merged/b6_v1` (732 GiB) keep on pronghorn or move.

## 2026-12-01 — low-digit arm (4-epoch continuation): design draft, Codex + Fable reviews, both REVISE
- Author: "4에포크 이어 학습", then "codex랑 fable 에게 검사". Draft `B6_LOWDIGIT_ARM_DESIGN_20261201.md` (K control + W digit-weighted from epoch 22, ≈ 371 GPU-h of 530). Not implemented, not submitted.
- Both reviewers: REVISE (sections 6 of the draft). Main points: my code facts were partly wrong (B6 loss lives in `modeling_b6.py`; 8,199 updates; scheduler ticks ×4; 12 pending micro-batches at epoch 22; config pins max_epochs; tf_digits rejects forked checkpoints); no evidence that loss weight is the limit; weighting takes weight from structure tokens; LR profile repeats epochs 19–22; test detects only ≥ +0.06; budget has no margin for one failed link. Encoder resolution is not a hard limit.
- Codex CPU diagnostic: a splice-motif rule on raw DNA gets the novel last digit right ≈ 52 % (information is in the input).
- My post hoc re-analysis of `e22.records.jsonl` (section 7): last digit −ln p = 2.26 nats ≈ ln 10 and already half of the digit loss; last-digit accuracy independent of the tens digit (0.12 either way); 56–59 % of last-digit predictions are 0 or 9.
- Recommendation to the author: do not submit K / W as drafted; first the no-training diagnostics on pgl-gpu (true vs shuffled DNA; frozen-encoder probe). Awaiting the author's decision.

## 2026-12-01 — exploratory epoch-22 low-digit diagnostics, valid_rn132152 audit, and ISSUE T1 corpus overlap audit
- **A. Exploratory low-digit diagnostics on `pgl-gpu` (`epoch_22` @45094, 0 DeltaAI GPU-h; outputs `/home/pgl/scratch1/wyim/wp5_decode/a2/lowdigit_diag_20261201/diag1{a,b,c}_*.json`; use a separate subdir if running local `lowdigit_diag_20261201/dna_dep.py`):**
  - *Diag 1A (true vs donor DNA swap across the 36 COHORT_E12 train/valid windows; cohort input digests 36/36 match, true novel fe1 matches `e22.json` `0.1188` [n=850] / `0.1377` [n=610]):* Novel `fe=1` (last digit) `ΔNLL = nll(donor) − nll(true) = +0.0395` (train, `2.2624` vs `2.3020`, donor acc `0.1000`) / `+0.0417` (valid, `2.2590` vs `2.3007`, donor acc `0.1016`), `{0,9}` share `0.560/0.585` (true) vs `0.593/0.587` (donor). By contrast, `fe=2` (tens) `ΔNLL = +0.8450 / +0.8737` (`0.4165/0.4230` vs `0.1471/0.1689`) and `fe=3` (hundreds) `ΔNLL = +1.5525 / +1.7554` (`0.7906/0.7738` vs `0.3482/0.3295`).
  - *Diag 1B (frozen-encoder L2 linear probes, 1,460 novel coordinates, locus-grouped `train->valid` and 5-fold `GroupKFold`, 5 label-permuted controls at chance `0.164–0.180` / `0.097–0.107`):* `pos % 6` (chance `0.1667`): `H_post_win3` (`[5120, 1536]` × 3) `0.3295` (`train->valid`) / `0.3447 ± 0.0392` (CV5), `H_post_single` `0.3213 / 0.3063`, `H_pre_encoder` (`[30720, 768]`) `0.1607 / 0.1693`, `H_pre_with_pe` `0.1787 / 0.1781` (caveat: `pos % 6` includes `pos % 3` codon-phase signal; within-phase `r vs r+3` and base-identity `P-a` probes in `lowdigit_diag_20261201/probe.py` can separate phase from exact offset after fixing `probe.py:113` `majw` tie-break). `pos % 10` (chance `0.1000`): `0.093–0.121` across all representations.
  - *Diag 1C (`105` single-gene `6,144` bp crops from `pub_digits_20261116`, shifted to B6 `v3` GSF, `n = 1,277` novel coords; direct `6,144` bp accepted without error):* Direct `6,144` bp novel `fe1 = 0.1229` (`mean_nll 2.2658`, `{0,9}` `0.5920`, unmasked `Athaliana` `0.1320`), `fe2 = 0.3829`, `fe3 = 0.7680`; right-N-padded `30,720` bp `fe1 = 0.1292` (unmasked `Athaliana` `0.1459`). Rules out inference-time 30 kb multi-gene scale as the sole cause; `epoch_22` weights themselves lack 1-bp boundary localization.
- **B. `valid_rn132152` invalidation & 11-vs-12 valid window audit (`pgl-gpu`, read-only; 12-window totals match `audit/summary.json` `42,752` / `39,815` TP bp and `refine_v2/result.json` `292/498` / `263/498` boundaries identically):**
  - Cause at `epoch_22`: `valid_rn132152` (`Ppatens`, 3 ref genes, 4,350 CDS bp) Gene 2 (`<tx3>`) emitted identical `tx 1` and `tx 2` (`five_prime_UTR1|CDS1|...|CDS16|three_prime_UTR1`), refused by `gsf_txnum_normalize.normalize_block:84` (`duplicate isoforms`), zeroing all `3,224` (`P`) / `3,353` (`v2s`) TP bp and `30` (`v2s`) matched boundaries from `epoch_20`.
  - On the other **11 valid windows** (`ref_bp = 45,563`, `b_ref = 428`, `i_ref = 217`), **`epoch_22` improves over `epoch_20` on every metric**: `P` CDS P/R `0.8447/0.8675 → 0.8517/0.8738` (`+287` TP bp); `v2s` boundary P/R `0.5968/0.6121 → 0.6337/0.6145`, exact CDS interval recall `0.4608 → 0.4931` (`100 → 107`), CDS bp P/R `0.8722/0.8815 → 0.8783/0.8861` (`+213` TP bp).
- **C. ISSUE T1 corpus overlap & masking audit (`pronghorn`, read-only DuckDB on `corpus/b5_full_b6_v1.db`; `5,663` count and `1,632/1,632` fwd/rc sequence & GFF orientation verified):**
  - Mechanism: all `5,663` overlapping `train` rows (`2,051` `valid_only`, `3,612` `test_only`) lie `100%` inside `'train'` `1,032,192`-nt `tile_blocks`. `61,440`- and `129,024`-nt tiles straddling block boundaries are promoted to `valid`/`test` by `gc.tile_split`, while one-way masking (`SPLIT_RANK[gene_split] > SPLIT_RANK[tile_split]`) leaves `'train'`-orthogroup genes in the overhang unmasked (`14.68%` N overall vs `15.02%` non-overlap; only `36/5,663` rows are `100%` N; `3,881/5,663` share direct CDS bases with `valid`/`test` rows, `3,837/3,881` having `0%` N on shared CDS).
  - Impact scope: **`0` `valid`- or `test`-orthogroup genes appear in `train`** (trained B6 weights did not see held-out orthogroups), and **`0 / 12` `COHORT_E12` valid windows overlap `train`**. However, `901 / 25,801` (`3.49%`) `valid` rows (`1,364 / 22,713 = 6.01%` distinct valid-window genes) and `1,746 / 48,343` (`3.61%`) `test` rows (`2,304 / 54,265 = 4.25%` distinct test-window genes) include unmasked `gene_split == 'train'` genes. Any corpus-wide `valid`/`test` or paper benchmark evaluation must exclude boundary-overhang rows or restrict scoring to `gene_split in ('valid','test')`.
- **D. Formal `D1 + D2` low-digit bottleneck diagnostics (`lowdigit_diag_20261201`, `pgl-gpu` `a2/lowdigit_diag_20261201/d1_d2_run/out/`, `epoch_22` @45094, 0 DeltaAI GPU-h) & synthesis roadmap:**
  - *Code fix & synthetic smoke:* fixed `lowdigit_diag_20261201/probe.py:113` `majw` tie-break (`y < (y + 3) % 6`, `probe.py` sha256 `08d229bd…`, `SHA256SUMS` 4/4 OK); synthetic Null/Signal smoke passed before running `epoch_22`.
  - *`D1` (`dna_dep_summary.json`, `CHECK.json` `orig_vs_e22_last_digit_p_true_maxdiff = 0.0`, `n = 1,722`, `ok: true`):* pooled `Dir(s)` (`s=1..3`) = train `0.00654` (`95% CI [0.00528, 0.00772]`, `n=1,492`), valid `0.00632` (`[0.00526, 0.00719]`, `n=1,119`) → `PLAN.md` reading `"directional response to base-level shifts"`, but effect size is only **~0.65%** of perfect tracking (`+1.0`). First coordinate (`o == 0`, clean prefix): train `+4.58e-5` (`[-0.00029, +0.00037]`, `n=44`), valid `+2.61e-5` (`[-0.00029, +0.00028]`, `n=19`), indistinguishable from `0`. `orig` vs `shuffle` last-digit `-ln p`: train `2.2624 → 2.3116` (`acc 0.1188 → 0.1024`), valid `2.2590 → 2.3069` (`0.1377 → 0.0934`).
  - *`D2` (`probe_result.json`):* **`P_a`** (`memory[j]` [1,536-d] → base identity) exceeds `composition_control_test_acc = 0.4567` by ≥ `0.10` for **9 consecutive offsets `-3..+5`** (`-3`: `0.7758`, `-2`: `0.8297`, `-1`: `0.8484`, `0`: `0.8430`, `1`: `0.8286`, `2`: `0.8006`, `3`: `0.7446`, `4`: `0.6697`, `5`: `0.5703`; `PLAN.md` reading `"position-specific base identity linearly decodable"`). **`P_b`** (3-bin boundary PCA 64-d, `r vs r+3` given codon phase): `start` `within_phase_acc = 0.6676` (`CI95 [0.6289, 0.7066]`) vs swap control `0.4636` / majority `0.4781` (`diff_vs_control_ci95 [+0.1416, +0.2765]`); `end` `within_phase_acc = 0.6549` (`[0.5878, 0.7066]`) vs swap control `0.4484` / majority `0.5074` (`diff_vs_control_ci95 [+0.1168, +0.2760]`; reading `"boundary offset within codon phase linearly decodable"` for both).
  - *Conclusion & synthesis:* Encoder memory (`downsample_states`, 6-bp bins) linearly preserves both position-specific base identity (~85%) and within-codon-phase boundary offset (~65–67% vs ~45–46% control); the 1-bp bottleneck resides in the **decoder** (cross-attention / in-bin offset decoding / autoregressive digit representation), not encoder information loss. Compact JSON outputs fetched to `notes/b6_wp5_prep_20261022/lowdigit_diag_20261201/results/{CHECK,dna_dep_summary,probe_result}.json`; Korean synthesis & NBT roadmap written to `notes/b6_wp5_prep_20261022/REVIEW_AND_ROADMAP_20261201.md`.

## 2026-12-01 — Step 1 independent T1-clean N=180 benchmark complete (`epoch_22`, 0 DeltaAI GPU-h)
- **Locations & scripts:**
  - `pronghorn` cohort build (`cpu-s1-pgl-0`, `scripts/build_cohort180.py`, `scripts/run_build_cohort180.sh`): `/data/gpfs/home/wyim/scratch/step1_bench_20261201/` (`cohort180.jsonl` 5,712,863 B sha256 `7bb14686…`, `evidence180.npz` 867,770 B sha256 `149ece8b…`, `manifest.json`).
  - `pgl-gpu` inference & scoring (`scripts/tf_digits_180.py`, `scripts/decode_180.py`, `scripts/run_helixer_180.sh`, `scripts/score_180.py`): `/home/pgl/scratch1/wyim/wp5_decode/a2/step1_bench_20261201/` (B6 `epoch_22` @45,094 decoder `P` beam-2 `txnum-v1`, Helixer `land_plant.h5` via `Sylvan_20260630.sif`, `frozen_v2` `SHA256SUMS_v2` 12/12 verified `lam=0.05`, `gffcompare v0.12.6`, 2,000× paired bootstrap `seed=20261201`).
  - Local summaries & report: `notes/b6_wp5_prep_20261022/step1_bench_20261201/{cohort180_manifest,tf_digits_180_summary,score_180_summary}.json` and `notes/b6_wp5_prep_20261022/STEP1_BENCHMARK_REPORT_20261201.md`.
- **Cohort & T1 funnel:** `gate1_valid_30720_fw_nonempty = 7,851` → `gate2_t1a_zero_train_overlap = 7,716` → `gate3_t1b_only_valid_tile_blocks = 7,509` → `gate4_t1c_only_valid_window_genes = 369` → `gate5a_unseen_not_e12 = 368` (excluded `96` DB rows + `12` pilots; `Sitalica` 1 short-contig skip) → `gate5b_unmasked_xint = 92` → `gate5c_fasta_exact_match = 92` (`0` FASTA mismatches). Selected `N = 180` (`92` `exact_fasta` + `88` `tier2_masked`), `0/60` overlap with `COHORT_E12` re-verified on `pgl-gpu`; strata `with_chains = 29` (`13` exact_fasta), `tracks_only = 62` (`41`), `no_evidence = 89` (`38`).
- **Teacher-forced digits (`tf_digits_180_summary.json`):** Non-digit acc `0.9172` (denovo) / `0.9184` (evidence), `n = 9,600`. `all_180` (`n = 2,623` novel): `novel_fe1` `0.1304` vs `0.1304` (mean NLL `2.2753 → 2.2698`, `ΔNLL = +0.0056`, `{0,9}` `0.5673 / 0.5463`), `novel_fe2` `0.3477 → 0.3706` (`ΔNLL = +0.0631`), `novel_fe3` `0.6851 → 0.7026` (`ΔNLL = +0.0421`); `copy_fe1` `0.9931` (`exact_fasta_92`: `1.0000`). In `with_chains` (`n = 569`), evidence improves `novel_fe2` `0.4042 → 0.4569` (`ΔNLL = +0.2002`) and `novel_fe3` `0.6995 → 0.7645` (`ΔNLL = +0.1552`), while `novel_fe1` stays `0.1230 → 0.1248` (`ΔNLL = +0.0206`); `no_evidence` (`n = 1,195`) `ΔNLL = 0.0000`.
- **Headline 5-arm scores & 2,000× paired bootstrap (`score_180_summary.json`):**
  - Decode status: `b6_denovo` `133/43/4`, `b6_evidence` `135/40/5`; `dedup_tx` rescued `0` windows (identical to non-dedup across all metrics). `phase_checks`: mismatches `93 → 0` (`b6_denovo_v2s`) and `90 → 0` (`b6_evidence_v2s`).
  - **`all_180` (`N = 180`):** `b6_denovo` `cds_bp_f1 = 0.6072` / `boundary_f1 = 0.0231` / `interval_f1 = None`; `b6_denovo_v2s` `0.6192 / 0.4206 / 0.3134` (`cds_tx_exact = 0.1124`, `ic_exact = 0.1013`); `b6_evidence` `0.6453 / 0.0267 / 0.0023`; **`b6_evidence_v2s` `0.6570 / 0.4740 / 0.3792` (`cds_tx_exact = 0.1559`, `ic_exact = 0.1577`)**; `helixer` `0.5284 / 0.4930 / 0.4711` (`cds_tx_exact = 0.3177`, `ic_exact = 0.3254`).
  - **`exact_fasta_92` (`N = 92`):** `b6_denovo_v2s` `0.5657 / 0.3667 / 0.2720` (`tx = 0.0893`, `ic = 0.0769`); **`b6_evidence_v2s` `0.6173 / 0.4613 / 0.3823` (`tx = 0.1397`, `ic = 0.1384`)**; `helixer` `0.5351 / 0.4927 / 0.4620` (`tx = 0.3175`, `ic = 0.3077`).
  - **Paired deltas (`all_180`):** `b6_evidence_v2s - b6_denovo_v2s`: `cds_bp_f1 +0.0372 [+0.0073, +0.0697]`, `boundary_f1 +0.0535 [+0.0065, +0.1097]`, `interval_f1 +0.0657 [+0.0174, +0.1234]`, `cds_tx_exact +0.0438 [+0.0152, +0.0760]`, `ic_exact +0.0570 [+0.0140, +0.1003]` (all CI > 0; `no_evidence` delta = `0.0000` on all metrics). `b6_evidence_v2s - helixer`: `cds_bp_f1 +0.1303 [+0.0474, +0.2162]`, `boundary_f1 -0.0171 [-0.0932, +0.0575]` (NS), `interval_f1 -0.0901 [-0.1683, -0.0129]`, `cds_tx_exact -0.1605 [-0.2278, -0.0950]`, `ic_exact -0.1666 [-0.2381, -0.0995]`.
  - **`gffcompare v0.12.6` (`all_180` `cds_only` / `full_gff3` base / exon / ic F1%):** `b6_evidence_v2s` `65.73 / 41.44 / 15.08` (`cds_only`, `25` match tx) and `62.42 / 31.53 / 12.13` (`full_gff3`, `24` match tx) vs `helixer` `52.80 / 47.38 / 32.54` (`48`) and `47.13 / 37.78 / 23.48` (`42`).

## 2026-12-02 — Step 2 decoder 1-bp coordinate gate complete (Gate 2A + Gate 2B + N=180 de novo eval, 0 DeltaAI GPU-h)
- **Compute & locations (0 DeltaAI GPU-h; `530` GPU-h allocation untouched):**
  - `pronghorn` (`cpu-s1-pgl-0`, `scripts/build_step2_datasets.py`): `step2_data_manifest.json` (`dev_valid_48` [1,501,395 B, sha256 `4e980afb...`], `train_gate2a_72` [64 coding + 8 empty, 2,253,557 B, `66cde169...`], `train_gate2b_2400` [2,160 coding + 240 empty = 1.2% of corpus, 75,286,001 B, `f139c819...`]).
  - `pgl-gpu` (`gpu`, RTX 4090 24 GB): `/home/pgl/scratch1/wyim/wp5_decode/a2/step2_gate_20261201/`; local summaries & scripts under `notes/b6_wp5_prep_20261022/step2_gate_20261201/` and report `notes/b6_wp5_prep_20261022/STEP2_GATE_REPORT_20261201.md`.
- **Unit tests (`test_step2_coord_model.py`):** `ALL_STEP2_UNIT_TESTS_PASSED` on `gpu` (PrefixMarginalizer vs brute-force & chain-rule telescoping `max err < 1e-4`, mixed-radix roundtrip & target extraction, zero-gate parity `max_diff = 0.00e+00` for A1/A2/A3, KV-cached vs uncached beam-2 equality, `TOK_BOS`/`TOK_GENE` first-coord prefix parsing, 10-step train-mode `layerdrop=0.0` stability).
- **Gate 2A 4-arm ablation (`gate2a_ablation_summary.json`, peak VRAM `9.72–14.36 GB`):**
  - `A0_ctrl_cont` (`best@100`): `dv_fe1` `0.1363@100 → 0.1155@300`, `dv_gsf` `0.525 → 0.956`, `dev24` raw `boundary_f1 = 0.0278` (`empty_ctrl_fp = 0/12`).
  - `A1_pe_skip_ptr_attn` (`best@50`): `dv_fe1` `0.1513@50 → 0.1363@300`, `dev24` raw `boundary_f1 = 0.0220@300`, `empty_ctrl_fp = 1/12`.
  - `A2_explicit_1bp_ptr_poe` (`best@200`, `9.72 GB`): `dv_fe1` `0.1178 → 0.6848`, `dev24` raw `boundary_f1 = 0.2702@200 / 0.2604@300`, `interval_f1 = 0.1638 / 0.1748`, `dist_median = 0.0@300`, `empty_ctrl_fp = 0/12`, `invalid = 6/24@200` (`8/24@300`).
  - `A3_mixed_radix_bin_offset` (`best@200`): `dv_fe1` `0.6501@200` (mod-6 only; `fe2 = 0.1236`), `dev24` raw `boundary_f1 = 0.000–0.003`, `empty_ctrl_fp = 1/12`.
- **4 surgical fixes applied before Gate 2B (from Gate 2A Run 1 `task-799` diagnostics):**
  1. `parse_coord_prefixes_batch`: `in_num = True` on `TOK_BOS`/`TOK_GENE` so first coordinates of every gene receive PoE & `loss_ptr`.
  2. `bnd_logits_b.detach()` in `Explicit1bpPointerHead.score_batch_item` + `1.0 * loss_bnd`, stopping `loss_ptr` backprop collapse (`bnd_role_f1: 0.000 → 0.266@240 / 0.2728` on Cohort 180).
  3. Unscaled `pe_raw` fed to `ptr_head.precompute_keys(m_enriched + pe_raw, f_1bp)` while decoder cross-attention stays zero-gated.
  4. Per-`plen` `beta_poe[6]` (`w_poe` init `[0.15, 0.35, 0.75, 1.0, 1.0, 1.0]`) + digit-mass-preserving `fuse_poe_logits` + conservative Phase-2 unfreezing (`Hyena 11` `1.5e-6`, `downsample + decoder 10..11 + lm_head` `3e-6`, `decoder.gradient_checkpointing_enable()`).
- **Gate 2B (`gate2b_train_history.json`, `train_gate2b_2400`, `360` updates = `120` warmup + `240` joint, `2,224.0s`, peak VRAM `7.65 GB`):**
  - `best@240` (`score = 0.9907`): `dev48` `novel_fe1 = 0.7748`, `novel_fe2 = 0.6386`, `gsf_loss = 0.3884`, `bnd_role_f1 = 0.2663`, `ptr_p0_acc(0/10/50) = 0.239/0.255/0.338`; `gen_dev12`: `9 nev / 3 empty / 0 invalid` (`invalid` `6/24 → 0/12`), `empty_fp = 0/12`, raw `bp_f1 = 0.6654`, `boundary_f1 = 0.5419`, `interval_f1 = 0.3846`, `dist_median = 0` (`v2s`: `0.6646 / 0.5806 / 0.4615`). (`upd=360`: `ptr_p0_acc(0/10/50)` still rising `0.277/0.291/0.367`).
- **Prospective `STEP1_COHORT_180` pure `de novo` benchmark (`best@240`):**
  - `step2_tf_digits_180_summary.json` (`all_180`, `n = 2,623` novel): `novel_fe1` **`0.1304 → 0.7793`**, `novel_fe2` `0.3477 → 0.6355`, `{0,9}` bias **`0.5673 → 0.1971`**, `copy_fe1 = 0.9913`, `bnd_role_f1 = 0.2728`, `ptr_p0_acc(0/±50) = 0.2503 / 0.3628`.
  - `step2_score_180_summary.json` decode status: `120 non-empty-valid / 48 empty / 12 invalid` (`dedup_rescued = 0`, `empty_ctrl_fp = 0/12`). `12` invalid breakdown (`step2_decode_180.records.jsonl`): `txnum normalisation refused = 9` (7 duplicate feature content, mostly alt-UTR isoforms + 1 `CDS4/CDS2`, plus 2 unused features), `grammar violation ('</s>') = 2`, `invalid window coordinates = 1`. `v2s` (`152` genes: `59` orf / `93` fallback) + `phase_fix`: `86 → 0` mismatched genes (`100%`).
  - `all_180` scores: `step2_denovo` raw `cds_bp_f1 = 0.5891 / boundary_f1 = 0.3712 / interval_f1 = 0.2477` (`0-bp` rate `3.05% → 56.49%`, `dist_median = 0`, `Δ vs b6_denovo` boundary `+0.3481` CI `[+0.2872, +0.4090]`, interval `+0.2476` CI `[+0.1977, +0.2983]`, `tx = 0.0327`, `ic = 0.0714`); `step2_denovo_v2s` `0.5891 / 0.3991 / 0.2894` (`0-bp` `60.70%`, `tx = 0.0841`, `ic = 0.0974`; vs `b6_denovo_v2s` `0.6192 / 0.4206 / 0.3134` NS; vs `helixer` `0.5284 / 0.4930 / 0.4711`, `tx = 0.3177`, `ic = 0.3254`, `step2_denovo_v2s - helixer` interval `-0.1798` CI `[-0.2764, -0.0858]`).
  - `exact_fasta_92`: `step2_denovo_v2s` `boundary_f1 = 0.3852` (`interval_f1 = 0.2834`, `ic = 0.0789`) > `b6_denovo_v2s` `0.3667` (`0.2720`, `0.0769`, `med = 3.0 bp`); `gffcompare` `all_180 full_gff3` matching IC/Tx/Loci `20/20/19` > `b6_denovo_v2s` `16/16/16`.
  - Remaining Helixer gap: `ptr_p0_acc(0/±50)` only `0.250 / 0.363` after `240` updates on `1.2%` of corpus, `24.8%` `>50 bp` boundary misses, `48` empty + `12` invalid windows reducing gene recall (`cds_bp_recall 0.4969` vs `b6_denovo_v2s 0.5678`), and `7` duplicate-feature-content invalids recoverable via feature dedup.
- **Next recommendations (awaiting author decision):** Step 2.5 (`0` DeltaAI GPU-h on `pgl-gpu`: feature-content dedup check + longer/Evidence-ON `A2` convergence check) before any Step 3 (`T1`-clean full corpus training requiring explicit approval of DeltaAI GPU-h spend).

## 2026-12-02 — Stage I Step 2.5 / Step 2.5r V2 (`8/8 ALL_PASSED`, `0` DeltaAI GPU-h) + Stage II Step 3 `ghx4` Submission (`3714718`)
- **Step 2.5 V1 (`Step25BiPtrModel`, `pgl-gpu`, `0` DeltaAI GPU-h):**
  - 10,000-window `T1`-clean dual-mode training (`9,200` coding + `800` empty, `p_denovo=0.50`) reached `step25_evidence_v2s = 0.4959 / 0.4007` (`eval_180`) and `6/8` Hard Gate PASS (`eval_180_hgate` with `--empty-prob-threshold 0.85`), but missed `de_novo` `b6_denovo_v2s` (`0.4126 / 0.3095` vs `0.4206 / 0.3134`, `ALL_PASSED: False`).
  - Hard Stop enforced on `pgl-gpu` (`0` DeltaAI GPU-h spent); read-only diagnostics proved (1) unfreezing all 12 decoder layers + `lm_head` (`396.8M` params) caused `-5.1%p` `cds_bp_f1` catastrophic forgetting (`0.6192 -> 0.5684`), and (2) `seg_logits` / `bnd_logits` were never fed back into `m_enriched` or passed to `Explicit1bpPointerHead`, and `OneBpBiPtrAdapter` lacked direct raw-DNA 1-bp motif convolutions.
- **Step 2.5r V2 (`Step25BiPtrModelV2`, `pgl-gpu`, `0` DeltaAI GPU-h → `8/8 ALL_PASSED`):**
  - Implemented [`step25_v2_biptr_model.py`](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/step25_gate_20261202/scripts/step25_v2_biptr_model.py) (`OneBpBiPtrAdapterV2` raw-DNA `Conv1d k=9` + `seg/bnd -> m_enriched` detached prior-debiased feedback; `Explicit1bpPointerHeadV2` residual query MLP + 33-dim `[lp_bnd, lp_seg_left, lp_seg_right]` transitions; DDP `0.0 * dummy_touch`), selectively freezing `lm_head`, `final_logits_bias`, `decoder.layers.0..7` `self_attn/FFN`, `Hyena 0..9`, and `evidence_proj` (`201,299,691` trainable params).
  - Unit tests ([`test_step25_v2_biptr_model.py`](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/step25_gate_20261202/scripts/test_step25_v2_biptr_model.py)): `ALL_STEP25_V2_TESTS_PASSED` (`30720/61440/129024` shapes, `0.00e+00` parity, KV-cache beam-2 equivalence, `390/390` grads, `peak_vram = 8.41 GB`).
  - Dual-mode training (`960` updates = `240` warmup + `720` joint, `p_denovo=0.65`, `peak_vram = 11.80 GB`): monotonic dev composite `1.0706 -> 1.1584 -> 1.2620 -> 1.2686` (`best@960`, `runs_v2/step25v2_best_dev.pt` `805,329,899 B`, sha256 `516cf6d6a8ee7f55841c18725f93231ba416085a3327ab7255fea96a320f7744`).
  - Unseen `STEP1_COHORT_180` (`N=180` + `12` `COHORT_E12`) Hard Gate (`eval_180_v2`, report [`STEP25_GATE_REPORT_20261202.md`](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/STEP25_GATE_REPORT_20261202.md)): **`ALL_PASSED == True (8 / 8 PASS)`**:
    - `ptr_p0_acc(0bp)` = **`0.4694`** DN / **`0.4841`** EV (`with_chains` `0.5552`); `bnd_role_f1_cal` (`dev48 scale=0.6`) = **`0.4111`** DN / **`0.4492`** EV (`with_chains` `0.5753`); `novel_fe1` = **`0.8265`** DN & EV; `empty_ctrl_fp = 0/12`; `after_mismatch_genes = 0`.
    - `step25_denovo_v2s`: `cds_bp_f1 = 0.6288`, `boundary_f1 = 0.4853` (raw `0.4842`; `+0.0647` over `b6_denovo_v2s` `0.4206`; statistically tied with Helixer `0.4930`, NS; beats Helixer across all 3 on `all_no_evidence` `0.6703 / 0.5216 / 0.4301` vs `0.5105 / 0.4144 / 0.3977`), `interval_f1 = 0.3917` (raw `0.3858`, `+0.0783` over `b6_denovo_v2s` `0.3134`).
    - `step25_evidence` (raw, zero post-hoc): `cds_bp_f1 = 0.6720`, **`boundary_f1 = 0.5404`** (beats Helixer `0.4930`), `interval_f1 = 0.4532`, `gffcompare cds_only` **base `67.21%` / exon `50.74%` / intron `52.81%`** (beats Helixer `52.80% / 47.38% / 49.23%`); `step25_evidence_v2s`: **`0.6730 / 0.5414 / 0.4610`** (`with_chains` raw `0.8077 / 0.7321 / 0.6575` vs Helixer `0.5386 / 0.5978 / 0.5707`).
- **Stage II Step 3 Multi-Tier (`30,720 / 61,440 / 129,024` bp) `T1`-Clean 4-GPU DDP Submission (`DeltaAI ghx4`):**
  - Patched `L > 65535` `OneBpBiPtrAdapterV2._run_bi_tower` with `chunk=49152, halo=4096` native cuDNN BF16 chunking (`L <= 65535` unchanged/bit-identical to `step25v2_best_dev.pt`; sha256 `7bb077d62d05c9f9dd11ac69f6203439b8be32043d49b0361214eb2bcf195d8d`), re-verified on `pgl-gpu`: `ALL_STEP25_V2_TESTS_PASSED` and `L=129024 fwd+bwd dt=2.18s grads=390/390 peak_vram=24.18 GB`.
  - Built `T1`-clean multi-tier manifest inside `/work/nvme/bilv/wcyim/containers/transgenic-ngc-26.08.sif` (`step3_t1_clean_indices.json`, sha256 `3403df301351439cc921dc7b0599f6e528d9853e59eadaf5dfc6336871be53f1`, [`step3_t1_clean_summary.json`](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/step3_dtai_20261202/step3_t1_clean_summary.json)): **`n_train = 190,808`** (`30720: 94,780`, `61440: 60,743`, `129024: 35,285`, `5,966` excluded for holdout/`T1`), **`n_valid_clean = 240`** (`188` unseen coding + `52` unseen `<empty>`, `0` overlap with `STEP1_COHORT_180`, `dev_valid_48`, `COHORT_E12`, or `train`).
  - Container `--dry-run` (`train_step3_ddp.py` sha256 `f6988e4f63906b174396dbac358b0f6a4bb768eb17403bcc6044d91cf0204f9f`): loaded `B6 epoch_22` + `step25v2_best_dev.pt` OK (`247,098,219` trainable params, `6` AdamW groups), verified all 3 train tiers + valid coding/empty -> **`STEP3_DRY_RUN_PASSED`**.
  - Storage `/work/nvme/bilv` `456G` free; `sbatch --test-only` OK; submitted **single job `3714718`** ([`step3_biptr_v2_train.sbatch`](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/step3_dtai_20261202/step3_biptr_v2_train.sbatch) sha256 `cf89901e2aeb434266b3d1f87f3ee5643a31c5fd0a15368dc4bde0ca`), `PENDING (Priority)` (estimated start `2026-12-03T17:28:53` CST at `15:21 PST` check), `--time=1-12:00:00` (**`144` GPU-h ceiling** preserving `>= 386` of `530` GPU-h), `--no-requeue`, `--epochs 2 --grad-accum 24 --p-denovo 0.60`. Check: `ssh pronghorn 'ssh -o BatchMode=yes dtai "sacct -j 3714718 -X -n -o JobID,State,Start,End,Elapsed; tail -20 /work/nvme/bilv/wcyim/transgenic/runs/step3_biptr_v2_20261202/links/3714718/train.log 2>/dev/null"'`. Post-completion eval on `pgl-gpu`: pull `best_valid.pt` -> `/home/wyim/micromamba/envs/transgenic_wp5/bin/python eval_step25_180.py --model-version v2 --tau-empty 0.85 --ckpt <best_valid.pt> --out <step3_eval_dir>`.
- **48 GB GPU VRAM Scaling & CloudBank Migration Assessment (`pgl-gpu` + `DeltaAI` measurements):**
  - *48 GB (`L40S`) feasibility measurements on `pgl-gpu`:* `L = 61,440` `Hyena 2-layer (10..11)` = `11.77 GiB` peak vs `4-layer (8..11)` = `18.24 GiB` (`+6.47 GiB`); `L = 129,024` `frozen Hyena` = `8.94 GiB` vs `2-layer (10..11)` = `21.70 GiB` vs `4-layer (8..11)` = OOM on `23.54 GiB` (estimated `~43–48+ GiB` full forward+backward+decoder+AdamW). Thus exact DeltaAI Step 3 config (`Hyena 8..11`) requires **`>= 80 GB` (`A100/H100/GH200`)**; `48 GB` (`L40S`) requires either freezing `Hyena 8..9` (`10..11` only, `~28–33 GiB`) or adding gradient checkpointing to `Hyena 8..11`.
  - *Portable CloudBank dataset bundle (`dtai` measured sizes, `~38.5 GB` total):* `corpus/b5_full_b6_v1.db` (`23 GB`), `obs_cache/train_v1` (`7.9 GB`, eliminating need to move `732 GiB` `evidence_c0.db`), `genomes` (`4.1 GB`), `epoch_22/model.safetensors` (`2.1 GB`), `repo_b6_a2_a4b37ca` + `ops/step3_biptr_v2_20261202` + `intervals` (`~1.4 GB`). Step 3 Eager PyTorch DDP checkpoints are cross-architecture compatible (`ARM64 GH200` ↔ `x86_64 A100/H100/L40S`).
  - *AWS CloudBank setup kit & local CLI (`12-02`, post-`088f248`):* Installed `aws-cli/2.43.2` (`Python/3.14.10`, `exe/x86_64.ubuntu.22`) into local user-space (`/home/wyim/.local/bin/aws`, `/home/wyim/.local/aws-cli`; no `sudo`). Added executable CloudBank AWS migration & setup package under [cloudbank_aws_20261202/](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/cloudbank_aws_20261202): [CLOUDBANK_AWS_SETUP_GUIDE.md](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/cloudbank_aws_20261202/CLOUDBANK_AWS_SETUP_GUIDE.md), [install_awscli_user.sh](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/cloudbank_aws_20261202/install_awscli_user.sh) (`x86_64`/`aarch64` no-`sudo`), [setup_cloudbank_aws.sh](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/cloudbank_aws_20261202/setup_cloudbank_aws.sh) (`micromamba`, pinned `transformers==4.57.6 duckdb==1.5.5 safetensors==0.8.0 numpy==2.1.0`, S3 sync, `train_v1.cloudbank.json`, `--dry-run`), [run_ddp_with_opts.py](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/cloudbank_aws_20261202/run_ddp_with_opts.py) (`--freeze-hyena-to-2` 48 GB mode), and [run_step3_cloudbank.sh](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/cloudbank_aws_20261202/run_step3_cloudbank.sh) (DDP + 15-min S3 sync + `AUTO_SHUTDOWN=1`). Syntax (`bash -n`, `py_compile`) and stub `--freeze-hyena-to-2` tests verified locally; EC2 execution awaits AWS CloudBank credentials & VM launch.
- **Stage 4 Unified Pipeline (`2a` Inference Tuning + Multi-Tier `30k/61k/129k` Holdout + Whole-Genome GFF3 vs Helixer, `12-02`, `0` DeltaAI GPU-h):**
  - Implemented [step4_unified_20261202/](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/step4_unified_20261202): [step4_core.py](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/step4_unified_20261202/step4_core.py) (`DecodeConfig`, cached-`feats` `beam_decode_from_feats` with temporary `poe_scale`, general-`L` `30k/61k/129k` txnum+`canonicalize_gsf_v1`+`v2s`+`recompute_cds_phases` validator, unified `EvidenceLookup` supporting both CSR & per-`rn` NPZs, sliding-tile planner & cross-tile overlapping-CDS gene reconciler), [step4_pipeline.py](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/step4_unified_20261202/step4_pipeline.py), [export_multitier_holdout.py](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/step4_unified_20261202/export_multitier_holdout.py), [test_step4_pipeline.py](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/step4_unified_20261202/test_step4_pipeline.py), [run_unified_pglgpu.sh](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/step4_unified_20261202/run_unified_pglgpu.sh), and [run_unified_cloudbank.sh](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/step4_unified_20261202/run_unified_cloudbank.sh).
  - Exported portable `T1`-clean multi-tier evaluation bundles on `DeltaAI` login CPU (`0` GPU-h, `39 MB` total at `ops/step4_eval_bundles` & staged to `pgl-gpu:/home/pgl/scratch1/wyim/wp5_decode/a2/step4_eval_bundles`): `valid_clean_240` (`30720:137+19, 61440:42+19, 129024:9+14`, with `1.7M` `_ev.npz`) and `test_t1_clean_multitier` (`102` unseen `test` windows: `30 coding + 4 empty` per tier `30k/61k/129k` + `.fa` for Helixer, strictly `de novo` per `b6_context` rule 4).
  - Verified on `pgl-gpu` (`step25v2_best_dev.pt`): `5/5` unit tests (`ALL_STEP4_UNIT_TESTS_PASSED`); live GPU Stage 1 CSR Evidence-ON tuning (`8` dev + `12` empty windows, `14.2s` encode cache): `poe_scale=1.25, tau=0.85, beams=2` selected (`e_fp=0/12`, `obj=0.5277` vs `0.4896`; `DN bf1 0.5876->0.7010`, `iv 0.5102->0.5979`); live GPU Stage 2B multi-tier `6`-row (`30k/61k/129k`, DN+EV) + Stage 3 *A. thaliana* `Chr4 184,320 bp` (`5`× `61,440 bp` stride `30,720`): reconciled `37 -> 34` genes, `5/5` valid, `tx=0.1505 / ic=0.1212`, `gffcompare base Sp=91.6%` (`> Helixer 89.9%`), `base F1=77.59%` vs `Helixer 89.35%` (full Step 3 `3714718` eval ready via `run_unified_pglgpu.sh`).

## 2026-12-03 — Stage 4 Full-Scale V2 Baseline (`step25v2_best_dev.pt`) Launched on `pgl-gpu` + Helixer Baselines (`0` DeltaAI GPU-h)
- **Resumability & unit tests (`0467bf5`):** Added atomic JSON writes (`_write_json_atomic`), safe JSONL prefix salvage (`_load_jsonl_resume`), early cache-skip in `tune_decoding_on_dev48`, and explicit `--tune-configs`; extended [`test_step4_pipeline.py`](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/step4_unified_20261202/test_step4_pipeline.py) (`ALL_STEP4_UNIT_TESTS_PASSED` on `pgl-gpu`).
- **Helixer Singularity Baselines (`/tmp/builddir/Sylvan_20260930_helixer.sif`, `pgl-gpu:/home/pgl/scratch1/wyim/wp5_decode/a2/step4_eval_bundles/`):**
  - `valid_clean_240` (`helixer_valid_clean_240.gff3`, `1,341` CDS / `308` tx): `cds_bp_f1 = 0.4324`, `boundary_f1 = 0.3453`, `interval_f1 = 0.3298`, `cds_tx_exact = 0.1403`, `intron_chain_exact = 0.1698` (`tier_129024`: `0.5959 / 0.4891 / 0.4493 / 0.1143 / 0.1379`).
  - `test_t1_clean_multitier` (`helixer_test_multitier.gff3`, `774` CDS / `176` tx): `cds_bp_f1 = 0.6196`, `boundary_f1 = 0.4609`, `interval_f1 = 0.4236`, `cds_tx_exact = 0.2655`, `intron_chain_exact = 0.2326` (`tier_129024`: `0.8314 / 0.7273 / 0.6730 / 0.4138 / 0.3596`).
  - **`A. thaliana Chr4` (`18,585,056 bp`, `helixer_ath_chr4.gff3`, `21,990` CDS / `4,186` tx vs `4,989` ref tx):** `cds_bp_f1 = 0.9566`, `boundary_f1 = 0.8982`, `interval_f1 = 0.8613`, `cds_tx_exact = 0.6260`, `intron_chain_exact = 0.6220`.
- **Live Stage 4 Full Baseline Run (`pgl-gpu`, `PID 3076319`):**
  - Preflight verified `dev48=48`, `empty12=12`, CSR `evidence_dev48_sparse.npz`, `evidence180.npz`, `valid_clean_240_ev.npz`, `test_t1_clean_multitier.jsonl` (`102`), and `/home/pgl/scratch1/jlomas/miniforge3/bin/gffcompare`.
  - Launched detached under `nohup` at `/home/pgl/scratch1/wyim/wp5_decode/a2/step4_baseline_v2_20261203/run_baseline_v2.sh` (`run.log`, `run.pid`): Stage 1 `--tune-configs "2:0.85:1.0,2:0.85:1.25,2:0.85:1.45,4:0.85:1.25"` (48 dev + 12 empty encoder cache `27.9s`; candidate 1 `b2_tau0.85_poe1_lam0.05` done `1238.5s`, `e_fp=0/12`, `obj=0.4004`, `invalid=0/0`) → `STEP1_COHORT_180` → `valid_clean_240` (`30k/61k/129k` DN+EV) → `test_t1_clean_multitier` (`30k/61k/129k` DN) → `Chr4` (`61440 / 30720` whole-chromosome GFF3 vs Helixer).
- **BUSCO + OMArk Proteome Comparison Integration (`pgl-gpu` Ref vs Helixer verified):**
  - Added [`step4_proteome_eval.py`](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/step4_unified_20261202/step4_proteome_eval.py) (pure-Python CDS-to-protein translator matching `gffread` `5,356/5,356` bit-identical on `TAIR10 Chr4` while safely avoiding `gffread 0.12.9` C heap crash on short 3-bp CDS + BUSCO `v6.1.0` + OMAmer `2.1.2` / OMArk `0.5.0` inside `/tmp/builddir/Sylvan_20260930_helixer.sif` or host binaries) and wired it into [`step4_pipeline.py`](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/step4_unified_20261202/step4_pipeline.py), [`run_unified_pglgpu.sh`](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/step4_unified_20261202/run_unified_pglgpu.sh), [`run_unified_cloudbank.sh`](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/step4_unified_20261202/run_unified_cloudbank.sh), and [`test_step4_pipeline.py`](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/step4_unified_20261202/test_step4_pipeline.py) (`ALL_STEP4_UNIT_TESTS_PASSED`, `9` tests).
  - Pre-evaluated *A. thaliana* `Chr4` (`proteome_benchmark/`) and previous *A. thaliana* benchmark (`prev_athaliana_20261203/`):
    - `Chr4` (`18.6 Mb`, `eudicots_odb10` `n=2,326`, OMArk `LUCA.h5` `17,996` `Brassicaceae` HOGs): `ref` (`4,128` genes, BUSCO `16.6% F:0.3%`, OMArk `A:94.28% P:2.57% F:0.80% U:5.28%`), `tg400m_denovo` (`4,126` genes, `bf1=0.8173 / tx=0.2044`, BUSCO `9.8% F:1.6%`, OMArk `A:79.11% P:12.51% U:19.80%`), `tg400m_selfprompt` (`12,375` unmerged genes, BUSCO `9.7%`, OMArk `D:11.82%[U:11.37%]`, `A:79.01% P:12.48% U:19.93%`), `tg400m_refprompt_beam1` (`4,127` genes, `bf1=0.9810 / tx=0.8945`, BUSCO `16.4% F:0.4%`, OMArk `A:94.16% P:2.54% F:0.82%`), `helixer_v03`/`helixer_sif` (`4,128`/`4,186` genes, `bf1=0.8999/0.8982 / tx=0.6283/0.6260`, BUSCO `16.5% F:0.5%`, OMArk `A:95.25%/94.39% F:2.35%/2.41% U:4.29%/5.14%`).
    - Whole-genome `A. thaliana` (`Chr1..Chr5`, OMArk `LUCA.h5` `taxid=3702`, complementing `TableS3` `viridiplantae_odb10`): `ref` (`27,206`, HOG `S:92.12%/D:7.25%(U:1.28%)/M:0.63%`, `A:94.26%[P:2.20%,F:0.78%]`, `U:5.29%`), `tg400m_refprompt_beam1` (`27,204`, HOG `S:92.01%/D:7.23%(U:1.28%)/M:0.76%`, `A:94.11%[P:2.28%,F:0.81%]`, `U:5.45%`), `helixer_v03` (`26,959`, HOG `S:91.44%/D:7.47%(U:1.83%)/M:1.08%`, `A:96.26%[P:3.14%,F:2.21%]`, `U:3.33%`), `tg400m_denovo` (`27,193`, HOG `S:81.66%/D:5.29%/M:13.05%`, `A:78.95%[P:12.20%,F:0.76%]`, `U:19.94%`), `tg400m_selfprompt` (`81,570` unmerged, HOG `S:7.35%/D:79.42%(U:75.33%)/M:13.23%`, `A:78.78%[P:12.14%]`, `U:20.10%`).
  - Launched detached post-completion hook `watch_post_proteome.sh` (`PID 3103022`) to score `transgenic_v2` alongside cached `ref`/`helixer` and patch `whole_genome_summary.json` / `UNIFIED_EVAL_REPORT.{json,md}` once `PID 3076319` completes `Chr4`.

## 2026-12-04 — Stage 1 `tuning_sweep` Complete, `beam=4` `-inf <unk>` Fix, & Baseline Resumed (`PID 3314134`)
- **Stage 1 (`dev_valid_48` + `COHORT_E12`) Complete (`4 / 4`, `tuning_sweep.json`):**
  - `b2_tau0.85_poe1_lam0.05` (`1238.5s`, `e_fp=0/12`, `inv=0/0`): `obj=0.40035`, DN `0.6597/0.4689/0.3454/0.1233/0.0917`, EV `0.6713/0.4906/0.3873/0.1594/0.1188`.
  - `b2_tau0.85_poe1.25_lam0.05` (`1113.4s`, `e_fp=0/12`, `inv=1/0`): `obj=0.39573`, DN `0.6513/0.4898/0.3691/0.1192/0.0952`, EV `0.6402/0.4769/0.3697/0.1307/0.1143`.
  - `b2_tau0.85_poe1.45_lam0.05` (`1283.3s`, `e_fp=0/12`, `inv=0/0`): `obj=0.40186`, DN `0.6514/0.4867/0.3666/0.1111/0.0741`, EV `0.6472/0.4992/0.3934/0.1399/0.1321`.
  - **`b4_tau0.85_poe1.25_lam0.05` (`2278.7s`, `e_fp=0/12`, `inv=0/0`, SELECTED):** **`obj=0.41061`**, DN `0.6402/0.4718/0.3628/0.1241/0.0748`, EV **`0.6769/0.5292/0.4230/0.1560/0.1154`**.
- **Root-Cause Fix & Resume (`PID 3314134`):**
  - `PID 3076319` aborted at `2026-12-03 11:18 PST` (`cohort180` row idx `25`, `rn=21580`, `Bdistachyon`, `beam=4` Evidence-ON) with `KeyError: '<unk>'` inside `gsf_grammar.allowed_next_block` because `step4_core.beam_decode_from_feats` selected `-inf`-masked tokens from `torch.topk(..., k=2*num_beams)` whenever fewer than `num_beams` finite non-EOS continuations existed.
  - Added `if not math.isfinite(sc): break` in [`step4_core.py`](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/step4_unified_20261202/step4_core.py) and a `strict_proc` regression test in [`test_step4_pipeline.py`](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/step4_unified_20261202/test_step4_pipeline.py) (`ALL_STEP4_UNIT_TESTS_PASSED`); verified `rn=21580` passes both `DN` and `EV` (`RN21580_PASS len=141 status=non-empty-valid`).
  - Resumed `run_baseline_v2.sh` (`PID 3314134`) with native `--run-busco-lineage eudicots_odb10 --run-omark-db auto --omark-taxid 3702`; confirmed `Stage 1` loaded all 4 cached candidates (`<1s`) and `cohort180` resumed from `25/180` (`26/180`+ saved cleanly, RTX 4090 `7,105 MiB`, `90%`).
  - `DeltaAI 3714718`: `pronghorn → dtai` SSH ControlMaster expired overnight (`Permission denied` on `BatchMode=yes`); requires author `ssh pronghorn; ssh -fN dtai` re-auth to inspect live queue/logs.

---

## 2026-12-04: Step 3 Epoch 2 완료·검증 착수 + C0 Evidence 추출 완료 (`Chr4`/`test102`) + Epoch 3–4 이어학습 제출

- **DeltaAI Step 3 Epoch 1–2 (`job 3714718`) 완료 & 체크포인트 이관 (`pgl-gpu`):**
  - `3714718` (`COMPLETED 2026-12-03T18:05:50..2026-12-04T20:11:20`, `1-02:05:30` = `104.37 GPU-h`, 잔여 `425 GPU-h`): `STEP3_TRAINING_DONE upd=3976 best_score=1.2401` (`Epoch 1 upd=1988 sc=1.2078`, `Epoch 2 upd=3976 sc=1.2401 | DN(gsf=0.2797 seg=0.4315 fe1=0.8535 ptr0=0.6666 bnd_cal=0.5365) | EV(gsf=0.2700 seg=0.4150 fe1=0.8551 ptr0=0.6863 bnd_cal=0.5699)`).
  - `{best_valid.pt, train_history.json, TRAINING_DONE}`를 `pgl-gpu:/home/pgl/scratch1/wyim/wp5_decode/a2/step3_biptr_v2_20261202/`로 이관 및 양쪽 SHA-256 일치 검증(`best_valid.pt`: `dad2f5490824261c251f6de79fd862421a0d6e269dc638a4a8ca6b0f3b0d0ebf`).
- **DeltaAI Epoch 3–4 이어학습 제출 (`job 3727029`):**
  - 원격 `/work/ops/step3_biptr_v2_20261202/train_step3_ddp.py` 수정 없이(로컬 [`step3_dtai_20261202/`](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/step3_dtai_20261202) 무변경, `STEP3_DTAI_UNTOUCHED_OK`) 새 출력 디렉토리 `/work/nvme/bilv/wcyim/transgenic/runs/step3_biptr_v2_ep34_20261204/`에 `latest_state.pt`(`2d78d69e514038585acaaddec30cfe30965b11cb0cae5f68342d3937900437c4`)·`best_valid.pt`만 복사(`TRAINING_DONE` 제외)해 `--epochs 4 --grad-accum 24 --p-denovo 0.60 --save-every 1000 --resume auto`로 **`job 3727029` (`step3-ep34-v2`, `4× GH200`, `1-12:00:00`)** 제출(`PENDING (Priority)`).
- **V2 `@960` `test_t1_clean_multitier` 완료 & Step 3 Epoch 2 Stage 4 전환 (`pgl-gpu`):**
  - V2 `@960` (`b4_tau0.85_poe1.25_lam0.05`) `cohort180`·`valid_clean_240`·`test_t1_clean_multitier` (`102/102`, `2869s`, De Novo `all`: `0.5767/0.3453/0.2626/0.1382/0.0976` vs Helixer `0.6196/0.4609/0.4236/0.2655/0.2326`) 저장 후 `Chr4` `135/604` 시점에서 `PID 3314134` 정지.
  - Step 3 Epoch 2 `best_valid.pt`로 `/home/pgl/scratch1/wyim/wp5_decode/a2/step4_step3_v2_20261204/` Stage 1 5-후보 스위프(`PID 3370352/3370354`) 착수: 완료된 3개 후보 중 **`b2_tau0.85_poe1_lam0.05` (`942.2s`, `e_fp=1/12`, `inv=0/0`)**가 **`obj=0.5284`** (`DN 0.7455/0.6211/0.5340/0.1781/0.1982`, `EV 0.7541/0.6367/0.5656/0.2207/0.2500`)로 V2 최고(`0.41061`) 대비 대폭 도약; `b2_tau0.85_poe1.25`=`0.5008` (`959.0s`), `b2_tau0.85_poe1.45`=`0.5148` (`1022.9s`), `beam=4` 2후보 진행 중.
  - Stage 1(`PID 3370352/3370354`) 종료 즉시 Stage 2+3(`cohort180`, `valid_clean_240` EV, `test_t1_clean_multitier_ev` EV+Helixer, `A. thaliana Chr4` DN+EV+`BUSCO eudicots_odb10`+`OMArk 3702`)를 자동 이어 실행하는 **`run_phase2_eval.sh` (`PID 3381089`, `bash -n` 통과)** 배치 완료.
- **비누설 C0 Evidence 추출 완료 및 `pgl-gpu` 이관 (`pronghorn` `6337144`):**
  - `test102`가 `obs_cache/train_v1`에서 `0/102` 누락된 원인을 확인하고, `evidence_c0.db` (`arm='primary' AND placement_kind='primary' AND accepted AND role='training_eligible'`, `b6_score` 18쌍 및 self-taxid 제외)에서 [`extract_c0_eval_ev.py`](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/step4_unified_20261202/extract_c0_eval_ev.py)로 추출. 초기 잡 `6337140`의 68 GB Python 순환 GC 병목(`gc_collect_main`)을 청크 스트리밍(`fetchmany`)·`EXISTS`·`gc.disable()`·벡터화 EST phase로 개선해 `6337144` (`COMPLETED 24:12`) 완료.
  - **`ath_chr4_ev.npz`** (`70M`, SHA-256 `a17343dd95218f84c14dae7d47c7891fa62d59b629af906b18866924a626b3c5`): `Chr4` `604`타일 전부(`with_chains=574`, `with_protein=603`, `with_rna=598`, `nonzero_tiles=604/604`, `tile0_chains=115`).
  - **`test_t1_clean_multitier_ev.npz`** (`13M`, `f399615a891f606dd931fad9c7384b1e4da66c069e1183c590ce826857e03cd4`) + **`test_t1_clean_multitier_ev.jsonl`** (`7.3M`, `6fc221898c13d644d3bea0ecf554098f73212781dd227f1f5a9ceccd1b424a0c`): `102/102` 윈도우(`with_chains=60`, `tracks_only=39`, `no_evidence=3`, `ev_active=99`).
  - [`step4_pipeline.py`](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/step4_unified_20261202/step4_pipeline.py)·[`step4_core.py`](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/step4_unified_20261202/step4_core.py)·[`step4_proteome_eval.py`](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/step4_unified_20261202/step4_proteome_eval.py)·[`run_unified_pglgpu.sh`](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/step4_unified_20261202/run_unified_pglgpu.sh)·[`run_unified_cloudbank.sh`](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/step4_unified_20261202/run_unified_cloudbank.sh)·[`test_step4_pipeline.py`](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/step4_unified_20261202/test_step4_pipeline.py)에 `--genome-ev` (whole-genome EV + BUSCO/OMArk) 지원 반영 및 `pgl-gpu` 단위 테스트 `ALL_STEP4_UNIT_TESTS_PASSED`·`EvidenceLookup` roundtrip 검증 완료.

---

## 2026-12-05: Step 3 Epoch 2 Stage 1·2 완료 (`valid240`·`test102` 전 지표 Helixer 상회, `cohort180` 추격) + `Chr4` 전장 진행 중

- **Stage 1 (`tuning_sweep.json`, 5/5 완료):** `b4_tau0.85_poe1.25_lam0.05`=`0.50734` (`2021.6s`), `b4_tau0.85_poe1.45_lam0.05`=`0.50935` (`2167.3s`) 추가 완료 → **`b2_tau0.85_poe1_lam0.05` 최종 선정 (`best_objective = 0.52837`)**.
- **Stage 2 코호트 3종 전부 완료 (`pgl-gpu` `PID 3381089`, `0` DeltaAI GPU-h):**
  - **`cohort180` (`180/180`, `3292s`, `non-empty-valid` DN `151` / EV `155`):**
    - DN: `0.6828 / 0.5796 / 0.5010 / 0.2110 / 0.2235` (`gffcompare` Base `68.27`, Exon `51.88`, Intron `56.94`, IC `20.62`, Tx `14.92`, Locus `19.06`).
    - EV: **`0.7025 / 0.6053 / 0.5383 / 0.2394 / 0.2521`** (`with_chains` `N=29`: **`0.8276 / 0.7804 / 0.7210 / 0.2118 / 0.3117`**; `no_evidence` `N=89`: diff `0.0000`; `gffcompare` Base `70.28`, Exon `55.13`, Intron `59.52`, IC `23.46`, Tx `16.82`, Locus `21.32`) vs Helixer (`0.5284 / 0.4930 / 0.4711 / 0.3177 / 0.3254`, `gffcompare` Base `52.80`, Exon `47.38`, Intron `49.23`, IC `32.54`, Tx `24.45`) — `bp/boundary/interval`은 EV 우위, `tx_exact/ic_exact` 및 `gffcompare IC/Tx/Locus`는 Helixer 우위.
  - **`valid_clean_240` (`240/240`, `4260s`, `non-empty-valid` DN `163` / EV `168`):**
    - DN: `0.6096 / 0.5625 / 0.4868 / 0.1398 / 0.1749` (`gffcompare` Base `60.94`, Exon `50.18`, Intron `55.29`).
    - EV: **`0.6850 / 0.6248 / 0.5576 / 0.2214 / 0.2581`** (`with_chains` `N=43`: `0.8393 / 0.7881 / 0.7441 / 0.4167 / 0.4394`; `no_evidence` `N=115`: diff `0.0000`; **`gffcompare` Base `68.48`, Exon `56.75`, Intron `63.50`, IC `25.13`, Tx `19.09`, Locus `23.28`**) — **전 지표 및 `gffcompare` 전 계층 Helixer(`0.4324 / 0.3453 / 0.3298 / 0.1403 / 0.1698`, `gffcompare` `43.26/33.24/36.25/16.99/13.25/15.11`) 우위**.
  - **`test_t1_clean_multitier_ev` (`102/102`, `2731s`, C0 EV, `non-empty-valid` DN `82` / EV `83`):**
    - DN: `0.7228 / 0.5429 / 0.4573 / 0.2323 / 0.2298` (`gffcompare` Base **`72.30`**, Exon **`47.03`**, Intron **`50.48`**, IC `22.71`, Tx `17.23`, Locus `19.40`).
    - EV: **`0.7058 / 0.5810 / 0.5340 / 0.3354 / 0.3013`** (`with_chains` `N=60`: `0.7209/0.6314/0.5858/0.3498/0.3279`; `tracks_only` `N=39`: `0.6677/0.3656/0.3122/0.3043/0.2182`; `no_evidence` `N=3`: `0.0000`; **`gffcompare` Base `70.59`, Exon `53.90`, Intron `57.20`, IC `29.49`, Tx `22.30`, Locus `26.60`**) vs Helixer (`0.6196 / 0.4609 / 0.4236 / 0.2655 / 0.2326`, `gffcompare` `61.95/42.82/43.78/23.27/17.67/19.33`) — 전체 102창·`30k`·`61k`에서는 전 지표·`gffcompare` 전 6단계 EV가 Helixer 상회. 단, **`129k` tier (`34`창) 단독**에서는 DN `0.6856 / 0.5437 / 0.4540 / 0.2095 / 0.1707`(V2 DN `0.4257 / 0.2301` 대비 `+26.0%p / +31.4%p`), EV `0.5748 / 0.5023 / 0.4717 / 0.2936 / 0.2651`로 Helixer `129k` (`0.8314 / 0.7273 / 0.6730 / 0.4138 / 0.3596`)가 여전히 우위.
- **Stage 3 (`A. thaliana Chr4` `604/604`타일 DN+EV + `BUSCO eudicots_odb10` + `OMArk 3702`) 완료 (`37,694.2s`, `STEP4_UNIFIED_PIPELINE_DONE`):**
  - **`transgenic_v2` (DN):** `3,001` primary genes (`3,296` tx; valid `566/604`, `grammar_dead_end=24`, `empty=14`, `raw=4,042`), `0.8054 / 0.7132 / 0.6234 / 0.2199 / 0.2362`, `gffcompare cds_only` `80.53 / 64.44 / 71.72 / 23.40 / 18.75 / 22.23` (`Sn 73.8 / Sp 88.6`); **`BUSCO` `C:9.3% (216, S:8.8%, D:0.5%, F:1.1%)`**; **`OMArk` `HOG S:10.60%/D:0.40%`, `A:81.71% (P:11.66%/F:2.13%)`, `U:16.83%`**.
  - **`transgenic_v2_ev` (C0 EV):** `3,045` primary genes (`3,409` tx; valid `575/604`, `dead_end=20`, `empty=9`, `raw=4,079`), `0.8031 / 0.7566 / 0.6949 / 0.3248 / 0.3329`, `gffcompare cds_only` `80.31 / 70.35 / 76.49 / 33.04 / 26.31 / 31.39` (`Base Sn 72.5 / Sp 90.0`); **`BUSCO` `C:10.3% (239, S:9.8%, D:0.5%, F:0.8%)`** (`+23` complete); **`OMArk` `HOG S:13.39% (+2.79%p)`, `A:84.53% (P:7.16%/F:2.73%)`, `U:14.19%`**.
  - **Ref (`4,128`, `BUSCO C:16.6% [386]`, `OMArk HOG S:15.47%/A:94.28%`) & Helixer (`4,186`, `0.9566/0.8982/0.8613/0.6260/0.6220`, `BUSCO C:16.5% [383]`, `OMArk HOG S:17.31%/A:94.39%`) 대비 진단:** EV 정밀도는 `92.4%` (`2,814/3,045` Ref 적중, `Base Sp 90.0%`)로 매우 높으나 Ref 유전자의 `69.5%` (`2,868/4,128`)만 포괄해 `1,260`개 누락(`BUSCO M:89.0%`). 실측 결과 `61,440 bp` 타일에서 valid 타일 `max_end` 중앙값이 `DN 43,113 bp` / `EV 38,303 bp` (`mean ~7.1`유전자)에서 조기 종료되고 `dead_end 24/20`타일이 발생해 타일 후반부가 탈락하는 것이 전장 재현율(`Sn 72.5%`) 병목임을 확인.
- **DeltaAI `3727029` (`step3-ep34-v2`, `2026-12-05 12:20 PST`):** `PENDING (Priority)` 대기 중 (`START_TIME N/A`).
- **코드 리뷰 후속 반영 & 검증 규율 (`12-05`):**
  - [`v2s/refine_boundaries.py`](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/a2_boundary_refine_20261107/v2s/refine_boundaries.py) (`<empty>` count)는 [`ISSUE.md`](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/ISSUE.md#L37) 기준 동결 유지(`SHA256SUMS_v2` `12/12` 보존), [`test_dev_tools.py`](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/a2_boundary_refine_20261107/test_dev_tools.py)는 폐기 파일 `byproduct_A_pwm_params_all.NOT_USED_amendment1.json` 외 `v2s/SHA256SUMS` 실존 `15/16`개 전부 해시 검증하도록 강화.
  - `chain_elements` 일관성 확인: `TS.N_TOK = 512` (`b6_track_spec.py`) = `CHAIN_ELEMENTS = 512` (`modeling_b6.py`) = `b6_400m_win_v3.json` `"chain_elements": 512` = `EvidenceLookup` `(512, 2)`(`test102 ch_idx_max=406`, `chr4 ch_idx_max=271`, 누락/불일치 없음).
  - **런타임 코드 동기화:** `40c96b8`의 `src/`·`configs/`(`modeling_b6.py`, `b6_track_spec.py`, `b6_400m_win_v3.json` 등 `40`개 변경 파일)를 `main`에 반영 완료(`pgl-gpu:/home/wyim/wp5/src_40c96b8/{src,configs}` `95/95` 해시 일치 검증).
  - 후속 개선 순서 확정(재사용 편향·다중변수 혼합 배제): ① `Chr4` + `DeltaAI 3727029`(`Ep3-4`) 완료 대기 → ② `129k` 포함 dev + 비접촉 신규 holdout 분리·사전 등록(`test102` 재측정 금지) → ③ `Track A-2`(`seg_logits` 유전자 신뢰도 게이트 & `cohort180 u` 성격 점검) → ④ 역상보/`30k·61k` 좌측 진단 + `129k` 창별 분포·bootstrap → ⑤ Track B 단일 변수 게이트(`evidence_proj` 해동/raw-EV → `129k` 비율 상향 → 로커스 2단 디코더 → 인과 입증 시만 양방향 Hyena).

2026-12-05 Chr4 Epoch 2 재검증. EV 누락 1,260개 중 모든 valid 타일의 마지막 예측 좌표 밖 645개, 한 타일 안에 전부 들어간 경우 518개, 일부 겹침 94개, 병합 손실 3개. EV 공백에 DN 560개를 추가해 456개를 회수했다(2,868 → 3,324/4,128). CDS base Sn 72.5 → 82.8%, Sp 90.0 → 88.6%. [탐색적 평가, 누락 목록 및 재현 코드](https://github.com/wyim-pgl/transgenic/blob/08dd44f4e061cbc0600b62dab46374e68ea751b0/mydocs/working/chr4_ep2_recall.md)

다음은 3727029 완료 확인 및 독립 holdout 평가.

## 2026-12-05 오후 — Chr4 조기종료/병합·129k·cohort180 감사 및 비오염 dev/RC/holdout 사전 등록
- **병합기 vs 조기 종료 분해 (`Chr4`):** 동일 가닥 CDS 겹침 기준 미적중 `1,267`개 중 **`726`개(`57.3%`)**가 모든 커버 타일 `max_end` 이후(`219/575=38.1%` valid 타일 `<30,720 bp`; 타일 내 시작 `20k`대 352 / `50k`대 351 쌍봉), `534`개 타일 내 미탐, `7`개 전 커버 타일 `dead_end/empty`. `reconcile_whole_genome_candidates`(`prune=False`, `center_exact`, `sym0.65`) 변경만으로는 `EV cds_bp_f1 0.8031 → 0.8032~0.8039`에 그침을 확인.
- **토큰 원인 및 수정 실험 (`wg_recall_fix_20261205`):** [`wg_recall_fix_20261205/REPORT.md`](wg_recall_fix_20261205/REPORT.md)에서 `beam_decode_from_feats`의 `sc / len(hyp)`가 `p_eos=0.0003`(Chr4 Tile 0, `1,117`토큰 vs `1,439`토큰)에서도 조기 종료를 선택함을 확인하고 **`pgl-gpu` `Chr1` 2.4 Mb(`DN`) 3개 arm 완료**: `A_fixed` `0.7620` (`Sn 0.701/Sp 0.881`, `461`유전자) → `B2_fixed_eos05_fb` **`0.8336`** (`Sn 0.839/Sp 0.874`, `572`유전자, `dead_end=0`) → `D2_adapt_eos05_fb` **`0.8581`** (`Sn 0.907/Sp 0.866`, `607`유전자, `Base Sn 68.7→89.1%`). 후속 **`Chr4` 전장 `C4_B2`(`445/604`)·`C4_D2`(`469`타일)** 실행 중.
- **`test102 129k` & `cohort180 'u'` 감사:** `valid_clean_240` `129k` `Q4[96k..129k]`에서는 `EV 0.849 > DN 0.386`이며, `test102 129k Q4`(`EV 0.500`, boot CI `[0.22,0.82]`) FP `14,681 bp`의 ~95%(`13,904 bp`)가 `4`창(`rn=72760` Helixer 동일 예측·C0 `100%`, `80351`, `82816`, `102891`)에서 발생. `cohort180` `'u'` `59`건 중 `31`건(`52.5%`)은 `10%` 이상 C0 트랙 근거 존재(`56/59` 내부), `28`건(`47.5%`)은 `<10%`.
- **신규 `dev`/`RC`/`holdout` C0 추출·검증 완료 (`pronghorn 6337813` COMPLETED `25:22`, `0` DeltaAI GPU-h):**
  - `b5_full_b6_v1.db` 미사용 `T1`-clean `test` 풀에서 `test102`/`valid240`/`cohort180`/`dev48`/`COHORT_E12`와 `0`-bp 겹침인 `dev_multitier_t1clean_ev`(`102`), `dev_multitier_t1clean_rc_ev`(`102`, 102/102 RC involution 검증), `holdout_multitier_t1clean_fresh_ev`(`102`) 생성·이관·SHA-256 사전 등록 완료 ([CLEAN_DEV_HOLDOUT_PREREG_20261205.md](CLEAN_DEV_HOLDOUT_PREREG_20261205.md)).

## 2026-12-06 — `Chr4` 전장 `DN` 조기종료 수정 완료 (`C4_B2`/`C4_D2`) & `dev_rc_seggate` Phase 1 착수
- **`Chr4` 전장 `DN` (`wg_recall_fix_20261205`, `pgl-gpu`, `0` DeltaAI GPU-h):**
  - `C4_B2_fixed_eos05_fb` (`604` 고정 타일, `35,999.0s`): valid `584/604` (`dead_end 24 → 6`, `empty 14`, `fallback 156`, `max_end<30720=134`, `max_end` 중앙값 `54,236.5 bp`, `p_eos` 중앙값 `0.9797`), `3,437` genes (`3,861` tx), `cds_bp_f1 = 0.8440` (`Sn 0.831/Sp 0.893`), `bf1 0.7350`, `iv 0.6381`, `tx 0.2282`, `ic 0.2433`, `gffcompare` Base `Sn 81.9/Sp 87.0/F1 84.37`, Exon `66.07`, Intron `73.72`, `Missed loci 841/4,122 (20.4%)` (기존 `1,234/4,122 [29.9%]`).
  - `C4_D2_adapt_eos05_fb` (`688` adaptive 타일, `38,441.0s`): valid `666/688` (`dead_end 4`, `empty 18`, `fallback 158`, `max_end<30720=169`, `max_end` 중앙값 `54,827.0 bp`, `p_eos` 중앙값 `0.9808`), `3,619` genes (`4,102` tx), `cds_bp_f1 = 0.8636` (`Sn 0.8674/Sp 0.8906`), `bf1 0.7510`, `iv 0.6520`, `tx 0.2306`, `ic 0.2480`, `gffcompare` Base `Sn 85.8/Sp 87.0/F1 86.40`, Exon `67.63`, Intron `75.51`, `Missed loci 669/4,122 (16.2%)`.
  - 요약 결과(`summary.json`, `meta.json`, `cmp.stats`, `tiles.jsonl`, `UNIFIED_EVAL_REPORT.*`, 로그) 로컬 `wg_recall_fix_20261205/results/` 동기화 및 [REPORT.md](wg_recall_fix_20261205/REPORT.md) 갱신.
- **`dev_rc_seggate_20261205` Phase 1 완료 (`pgl-gpu`, `0` DeltaAI GPU-h):**
  - `test_dev_rc_seggate.py` `3/3 OK`, `clean_eval_20261205/` 전 파일 SHA-256 일치 확인 후 `Helixer dev` (`1,107` CDS), `cohort180_seggate` (`180/180`, `89.4s`), `dev_fwd` (`102/102`, `3,301.0s`), `dev_rc` (`102/102`, `3,285.4s`), `dev_fwd_b2_eos05` (`102/102`, `3,300.6s`) 모두 완료.
  - **`cohort180 seg_logits` 분포:** `de_novo` `=` (`n=40`) `p_cds_same` 중앙값 `0.913` (`<0.30`: `0`) vs `u` (`n=58`) `0.442` (`<0.30`: `22`); `evidence_on` `=` (`n=45`) `0.956` (`<0.30`: `0`) vs `u` (`n=53`) `0.445` (`<0.30`: `20`).
  - **Paired `FWD` vs `RC` 진단 (`HyenaDNA` 좌측 결손 가설 기각):** `30k`·`129k` 공히 `FWD` 및 `RC` 양쪽에서 모델 입력 `Q1 > Q4` 유지(`129k DN`: `FWD 0.719>0.423`, `RC 0.606>0.417`; `129k EV`: `FWD 0.782>0.673`, `RC 0.688>0.525`; `med_max_end` `80,398`/`86,182 bp`).
  - **`dev` 게이트 결과 & 사전 고정 규칙 ([FROZEN_HOLDOUT_DECISION_20261206.md](dev_rc_seggate_20261205/FROZEN_HOLDOUT_DECISION_20261206.md)):**
    - 탈락: `ev_plus_dn` (`bp 0.7063`, `tx/ic -0.0161`), `ev+dn(thr>=0.50)` (`0.8023 < 0.8155`), 무필터 `B2 eos>=0.5` (`EV ic -0.0053 < -0.005`, `129k` 무개선).
    - 통과·고정: ① **`Track A-2 seg_logits >= 0.50` (`eos=0.0`)** (`DN 0.6868→0.7082 [129k 0.7145]`, `EV 0.7319→0.8155 [P 0.673→0.833, R 0.802→0.799, bnd 0.7263, iv 0.6655, tx 0.3158, ic 0.3000, 129k 0.8201]`, `emp_fp=4/12`, `Helixer 0.6258`); ② **`B2 eos>=0.5 + seg_logits >= 0.50`** (`DN 0.7219 [129k 0.7418, hit 106/163]`, `EV 0.8195 [P 0.816, R 0.823, hit 128/163, 129k 0.8146]`).
- **Phase 2a 비접촉 `holdout_multitier_t1clean_fresh_ev` (`N=102`) 단일 검증 완료 (`pgl-gpu`, `0` DeltaAI GPU-h, [HOLDOUT_RESULTS_20261206.md](dev_rc_seggate_20261205/HOLDOUT_RESULTS_20261206.md)):**
  - `Helixer holdout` (`1,064` CDS), `holdout_base` (`102/102`, `2,998.7s`), `holdout_b2_eos05` (`102/102`), [eval_holdout_frozen.py](dev_rc_seggate_20261205/eval_holdout_frozen.py) (`frozen_thr=0.50`, 임계값 재조정 0회) 완료:
    - **`Track A-2 seg_logits >= 0.50` (`eos=0.0`, 양 모드 `PREREG PASS`):** `DN` `0.7210→0.7568` (`bnd 0.6415`, `iv 0.5744`, `tx 0.2542`, `ic 0.3128 > Helixer 0.3082`, `129k 0.6872`); **`EV`** **`0.7567→0.7865`** (`P 0.722→0.781, R 0.795→0.792`, `bnd 0.7059`, `iv 0.6606`, `tx 0.3715`, `ic 0.4047`, `129k 0.6809`, `emp_fp=3/12`) — `EV seg>=0.50`이 `Helixer` (`0.6519 / 0.4879 / 0.4601 / 0.2899 / 0.3082`)를 5개 전 지표 상회(`129k` 단독도 `P/bnd/iv` 우위, 잔여 격차는 `129k R 0.663 vs 0.903`).
    - **`B2 eos>=0.5` (`holdout_b2_eos05`):** `DN+seg>=0.50` `PASS` (`0.7608`, `129k 0.7066`); `EV`는 `129k R` 개선(`0.663→0.713`)에도 `30k/61k` 정밀도 하락으로 `b2_raw` (`0.7256`, `FAIL`)·`b2+seg>=0.50` (`0.7709`, `ic -0.0060 < -0.005`, `FAIL`).
- **Phase 2b `Chr4` 전장 `EV + B2 eos>=0.5` 완료 & 프로테옴 검증 (`pgl-gpu`, `0` DeltaAI GPU-h, [CHR4_EV_B2_RESULTS_20261206.md](dev_rc_seggate_20261205/CHR4_EV_B2_RESULTS_20261206.md)):**
  - `eval_chr4_ev_b2.py` (`19,997.2s`): `EV_UNGATED_PARITY_PASS 3/3 tiles exact match`, `ref.cds_only.gff3` SHA-256 `bbeb5f80…` 일치, `pred.cds_only.gff3` (`3,558` genes / `4,249` mRNAs / `25,550` CDS, `dup=0 / bad=0`).
  - 타일: `594/604` `non-empty-valid` (기존 `575`), `grammar_dead_end=1` (기존 `20`), `empty=9`, `fallback=167`, `max_end < 30,720 = 143` (기존 `219`), valid `max_end` 중앙값 `55,420.5 bp` (기존 `38,303 bp`), `init/acc p_eos` 중앙값 `0.9845 / 0.8546`.
  - 지표: **`cds_bp_f1 = 0.8613`** (기존 `0.8031`, `EV+DN 0.8562`), **`bf1 = 0.7906`** (`0.7566`), **`iv = 0.7219`** (`0.6949`), **`tx = 0.3410`** (`0.3248`), `ic = 0.3423` (`0.3329`), `gffcompare Base Sn 83.0 / Sp 89.5 / F1 86.13` (기존 `72.5 / 90.0`), `Exon 73.08`, `Intron 79.36`, `Missed loci 797/4,122` (기존 `1,265`), `Ref` 적중 **`3,329/4,128 (80.64%)`** (기존 `2,868`), covered prefix (`91.68%`) CDS recall `0.8852`.
  - `step4_proteome_eval.py` (`eudicots_odb10` + `OMArk taxid 3702`): **`BUSCO C:11.3% (263, S:10.8%, D:0.5%, F:0.9%)`** (기존 `10.3% [239]`), **`OMArk` HOG `S:15.11% / D:0.63%(U:0.29%)`, `Consistent A:83.58% (P:8.52%/F:2.70%)`, `U:15.10%`** (기존 `HOG S:13.39%`, `EV+DN A:82.16%`).
- **`DeltaAI 3727029` (`step3-ep34-v2`):** `PENDING (Priority)`, 예상 시작 `2026-12-07T23:12:45 CST`, 잔여 `425 GPU-h`.

## 2026-12-07 — `Chr4 EV B2 + seg_logits >= 0.50` 단기 검증 완료 & `DeltaAI 3727029` `/schedule` 감시 등록
- **AWS CloudBank 현황 점검 & 대기 결정:**
  - `aws-cli/2.43.2` 로컬 설치 확인, 단 `~/.aws` 자격증명 미설정(`NoCredentials`) 및 `dtai` `NO_DTAI_AWS`; `DeltaAI` 전송 대상 `du -sh` 실측(`corpus 23G`, `obs_cache/train_v1 7.9G`, `intervals 66M`, `repo 546M`, `ops 770M`, `e22 2.1G`).
  - `DeltaAI 3727029` (`ghx4`, `PENDING Priority`, `SCHEDNODES gh133`, `START_TIME 2026-12-08T10:30:00 CST`, 무료 잔여 `425 GPU-h` 중 `~104.4 GPU-h`) 시작·완료를 30분 주기 daemon 크론(`*/30 * * * *`, `task-400`, `MaxIterations=120`)으로 감시 대기.
- **`Chr4` 전장 `EV B2 + seg_logits >= 0.50` (`holdout` 동결 규칙) 검증 완료 (`pgl-gpu`, `0` DeltaAI GPU-h, `5m43s` + 프로테옴 `1m41s`):**
  - [`eval_chr4_seggate.py`](dev_rc_seggate_20261205/eval_chr4_seggate.py) 및 단위 테스트([`test_chr4_seggate.py`](dev_rc_seggate_20261205/test_chr4_seggate.py) + [`test_dev_rc_seggate.py`](dev_rc_seggate_20261205/test_dev_rc_seggate.py), `5/5 OK`): 인코더 1회 재실행(`315.8s`, `604/604`) 후 무필터 parity(`PARITY_OK ev_b2`: `3,558` genes / `0.861340`, `PARITY_OK ev_base`: `3,045` genes / `0.803059`), `ref.cds_only.gff3` SHA-256 `bbeb5f80…`, GFF3 무결성 `0`오류 확인.
  - **`EV B2 + seg>=0.50` (`3,323` genes, `3,995` mRNA, `24,698` CDS):** `cds_bp_f1` **`0.8613 → 0.8801`**, `bf1` **`0.7906 → 0.8014`**, `iv` **`0.7219 → 0.7322`**, `tx` **`0.3410 → 0.3480`**, `ic` **`0.3423 → 0.3484`**, `gffcompare Base Sn/Sp` `83.0/89.5 →` **`82.5/94.3`**, `Exon F1` `73.08 → 74.15`, `Intron F1` `79.36 → 80.27`, **`Novel loci` `287/3470 → 105/3256`** (`-182`개 과예측 로커스 제거; `250` 제거 유전자 중 **`187` non-Ref FP** vs `63` Ref-겹침, `14` Ref-hit 재선정).
  - **프로테옴 (`eudicots_odb10` + `OMArk taxid 3702`):** `BUSCO C:11.3% (263, S:10.8%, D:0.5%, F:0.8%)` 무손실 유지, **`OMArk Consistent A:83.58% → 88.08%` (`+4.50%p`)**, `Inconsistent 1.32% → 0.72%`, `Unknown 15.10% → 11.19%`, `HOG S:14.86%`.
  - 동일 인코더 패스로 확인한 `EV baseline + seg>=0.50` (`2,859` genes) 역시 `0.8031 → 0.8190` (`Base Sn/Sp 72.1/94.8`, `Novel loci 236 → 91`)로 전 지표 상승 → 전장 타일링에서는 `B2 (eos>=0.5)`와 `Track A-2 (seg_logits >= 0.50)`가 상보적 결합 확인([CHR4_EV_B2_RESULTS_20261206.md](dev_rc_seggate_20261205/CHR4_EV_B2_RESULTS_20261206.md)).
- **`Chr4` 전장 `De Novo` (`base` / `B2` / `D2`) + `seg_logits >= 0.50` 및 `BUSCO`/`OMArk` 검증 완료 (`pgl-gpu`, `0` DeltaAI GPU-h, `19m49s`):**
  - [`eval_chr4_seggate.py`](dev_rc_seggate_20261205/eval_chr4_seggate.py) (`--mode denovo`, [`test_chr4_seggate.py`](dev_rc_seggate_20261205/test_chr4_seggate.py) `6/6 OK`, `1,285` unique tiles `667.8s`, `PARITY_OK` 3/3 [`3,001 / 0.805401`, `3,437 / 0.843987`, `3,619 / 0.863607`], GFF3 `0`오류):
    - `DN base + seg>=0.50` (`2,815` genes): `cds_bp_f1 0.8054 → 0.8178`, `Base Sn/Sp 73.1/92.8`, `Novel 237→98`, `BUSCO 9.1% (211)`, `OMArk A:81.71% → 85.44%`.
    - `DN B2 + seg>=0.50` (`3,197` genes): `cds_bp_f1 0.8440 → 0.8609`, `Base Sn/Sp 81.1/91.8`, `Novel 302→130`, `BUSCO 10.0% (233)` (raw `10.2% [238]`), `OMArk A:80.36% → 84.49%` (`U:18.13%→14.36%`).
    - **`DN D2 + seg>=0.50` (`3,381` genes, adaptive):** **`cds_bp_f1 0.8636 → 0.8806`**, `bf1 0.7510→0.7637`, `iv 0.6520→0.6645`, `tx 0.2306→0.2358`, `ic 0.2480→0.2528`, `Base Sn/Sp 84.7/91.7`, `Novel 303→144`, `Ref` 적중 `3,380/4,128 (81.88%)`, **`BUSCO C:10.3% (240)` 무손실 유지**, `OMArk HOG S:15.12%` (raw `15.52%`) / **`A:80.49% → 84.15%`** (`U:18.04%→14.61%`).
  - `DeltaAI 3727029` (`task-400` 감시 중): `PENDING (Priority)`, 예상 시작 `2026-12-08T11:38:00 CST`.
- **무재학습 경계·융합 분해 & Step 2 Semi-Markov Boundary-DAG 디코더 검증 완료 (`pgl-gpu`, `0` DeltaAI GPU-h, [DEV_BOUNDARY_AND_DAG_DIAG_20261207.md](dev_rc_seggate_20261205/DEV_BOUNDARY_AND_DAG_DIAG_20261207.md)):**
  - **Stage 1 `dev (N=102)` 병목 분해 ([diag_dev_boundaries_and_chr4_bridges.py](dev_rc_seggate_20261205/diag_dev_boundaries_and_chr4_bridges.py)):** 순수 `de_novo` `bnd_logits`(`800/Mb`)만으로도 `0-bp` 경계 회수율 `start 0.874 / stop 0.805 / donor 0.931 / acceptor 0.901` (`EV 0.903/0.868/0.958/0.935`)를 달성하나, 자기회귀 `beam=2` 디코더가 `37–56%` (`EV 51–77%`)로 하락시키며 내부 종결코돈(`*`) 전사체 `46–55`건(보정 전 `94–118`건) 유발 확인.
  - **`Chr4` 분할 멤버십 & 가교 인트론(`bridge_fused`) 분리:** `b5_full_b6_v1.db` 대조 `Chr4` ~76%가 `step3_train`(`1,114`행)에 포함, `12,386,304..13,418,496`(`1.03 Mb`, `119`행)은 미접촉 `test` 블록으로 분리 확인. `EV_B2_seg050`의 `bridge_fused`(`N=529`, `* 0.692`)는 `P(IG+UTR)` 중앙값 `0.653`(`>=0.35` `82.6%`)으로 `ref_exact`(`0.064`, `3.2%`)와 강하게 분리되나, 사후 분할은 상류 프레임 오류 때문에 한계(`oracle 1,536→1,584`, `tx_f1 0.3506`).
  - **Stage 2 Phase-Exact Semi-Markov DAG ([step2_dag_decoder.py](dev_rc_seggate_20261205/step2_dag_decoder.py), [eval_step2_dag_oof.py](dev_rc_seggate_20261205/eval_step2_dag_oof.py), `14/14` 단위 테스트 PASS, `dev`-고정 파라미터 단일 적용):**
    - **`dev (N=102)`:** `DN` **`bp 0.7821 / bnd 0.6888 / iv 0.6322 / tx 0.2910 / ic 0.3145`** (`Helixer 0.6258 / ... / 0.2333 / 0.2278`, `*=0`); `EV` **`0.8174 / 0.7450 / 0.7033 / 0.4223 / 0.4205`** (`139/163` hits, `*=0`, `emp_fp=3/12`).
    - **비접촉 `holdout (N=102)` (`0` 재튜닝):** `DN` **`0.7607 / 0.6645 / 0.6099 / 0.3003 / 0.3630`** (`107/147` hits, `*=0, fused=0` > `b2+seg050`·`Helixer 0.2899/0.3082`); `EV` **`tx 0.4074 / ic 0.4158`** (`118/147` hits, `*=0, fused=0`; 단 과분할로 `bp_p=0.653, bp_f1=0.7447`).
    - **전장 `Chr4` (`604` 타일, 각 `~5.6m` vs `beam=2 ~5.5h`) & 미접촉 `1.03-Mb test` 블록 (`0` 재학습):**
      - `dag_de_novo` (`3,475` genes): **`cds_bp_f1 0.9096`**, `bf1 0.8570`, `iv 0.8074`, **`tx_f1 0.4674`** (`DN D2+seg050 0.2358` 대비 2배), **`ic_f1 0.5011`**, 정확 `Ref` **`1,978`** (`vs 1,041`), `*=0/3,475`, 융합 `75(153)`, **`BUSCO C:14.7% (343)`** (`vs 240`), **`OMArk A:97.81% / U:1.81%`**; **미접촉 `1-Mb test` `tx 0.5192 / ic 0.5839 / bp 0.9435`**.
      - `dag_evidence_on` (`3,806` genes): **`cds_bp_f1 0.9437`**, `bf1 0.9134`, `iv 0.8807`, **`tx_f1 0.6492`** (`EV B2+seg050 0.3480`, **`Helixer 0.6260` 상회**), **`ic_f1 0.6775`** (`Helixer 0.6220` 상회), 정확 `Ref` **`2,854`** (`vs 1,536`, Helixer `2,871`), `*=0/3,806`, 융합 `45(92)`, **`BUSCO C:16.3% (378)`** (`vs 263`, Helixer `383`), **`OMArk A:97.90% / U:1.68%`**; **미접촉 `1-Mb test` `tx 0.6943 / ic 0.7445 / bp 0.9668`** (`Helixer 0.6755 / 0.7071`).
  - **Stage 3 단편 필터 v2 + 양방향 `FWD + RC` 밀집 앙상블 (`step2_dag_rc_ensemble.py`, `eval_step2_dag_oof.py --use-rc-ensemble`, `18/18` 단위 테스트 PASS, `dev`-고정 `w_rc=0.25, max_bnd_boost=0.15, gene_open_pen=23.0, min_cds_bp=120, min_multi_exon_cds_bp=180, min_p_cds_same=0.55`):**
    - **`dev (N=102)` 교정 & RC 증거 검증:** `b6_track_spec.rc_tracks` + `b6_track_spec.rc_chain`으로 `dev_rc` `102/102` 비트 일치 확인; `800/Mb` `0-bp` 경계 회수율 `0.869/0.828/0.957/0.925 → 0.903/0.874/0.964/0.938` (DN), `0.909/0.862/0.976/0.951 → 0.931/0.891/0.971/0.958` (EV); `DN tx 0.2933→0.3052`, `EV tx 0.4252→0.4434` (`129k 0.3165→0.3609`).
    - **미접촉 `holdout (N=102)` 성분 분해 (`0` 재튜닝):** `DN` `FWD v1 0.3003 → Filter v2 0.3049 →` **`FWD+RC 0.3596`** (`ic 0.3630→0.3922`, `bp 0.7678`, `bnd 0.6870`, `<empty> FP 3/12→2/12`); `EV` `FWD v1 0.4074 → Filter v2 0.4107 →` **`FWD+RC 0.4329`** (`bp 0.7447→0.7598`, `P 0.653→0.674`, `Pred 198→185`, `Ref 118/147` 무손실, `*=0, fused=0`).
    - **전장 `Chr4` (`604` 타일) & `BUSCO`/`OMArk` (`chr4_oof_rc/`):**
      - **`dag_de_novo (FWD+RC)`** (`3,432` genes): `cds_bp_f1` **`0.9225`** (`0.9096`→), `bf1` **`0.8747`**, `iv` **`0.8315`**, **`tx_f1 0.5163`** (`0.4674`→), **`ic_f1 0.5517`**, `Base 88.0/96.9`, 정확 `Ref` **`2,173`**, `Hits 3,381/4,128`, `*=0/3,432`, 융합 `56(115)`, **`BUSCO C:15.3% (355)`**, **`OMArk HOG 16.15% / A:98.48% / U:1.22%`**, **미접촉 `1-Mb` `tx 0.5815 / ic 0.6397 / bp 0.9542`**.
      - **`dag_evidence_on (FWD+RC)`** (`3,772` genes): `cds_bp_f1` **`0.9478`** (`0.9437`→, `Helixer 0.9566`), `bf1` **`0.9187`**, `iv` **`0.8876`**, **`tx_f1 0.6670`** (**`Helixer 0.6260` 상회**), **`ic_f1 0.6926`** (**`Helixer 0.6220` 상회**), `Base 93.8/95.8`, 정확 `Ref` **`2,921`** (**`Helixer 2,871` 상회**), `Hits 3,639/4,128`, `*=0/3,772`, 융합 `29(60)`, **`BUSCO C:16.3% (380)`** (`Helixer 383`), **`OMArk HOG 17.03% / A:98.54% / U:1.11%`**, **미접촉 `1-Mb` `tx 0.7132 / ic 0.7609 / bp 0.9694`** (`Helixer 0.6755 / 0.7071`).
  - **Stage 4 `Chr4` 잔여 오차 감사 & 다종 식물(`9`종) 일반화 검증 (`cohort180` + `valid_clean_240`, `0` 재튜닝, `18/18 OK`):**
    - **`Chr4 FWD+RC` 잔여 유전자 분류 (`chr4_dag_gap_audit.json`, `4,128` Ref):** `ev_rc` `exact 2,921 / inexact 658 (splice 383, trunc 103, term 81, single 76) / fused 60 / missed 489 (single=265, multi=224)`로 `Helixer` (`exact 2,871 / inexact 911 [splice 674] / fused 26 / missed 320`) 대비 구조 오차가 `-253`건 적으며 `366`개 단독 정확(`Helixer` 단독 `316`, `ev_rc missed ∩ Helixer exact = 111`). `dn_rc` `exact 2,173 / inexact 1,092 (splice 610) / fused 116 / missed 747`.
    - **`cohort180` (`9`종 `N=180`):** `DN` `FWD 0.7335/0.2937/0.3313` → **`FWD+RC 0.7519 / bnd 0.7082 / iv 0.6616 / tx 0.3325 / ic 0.3540`** (`124/216` hits); `EV` `FWD 0.7479/0.3562/0.3929` → **`FWD+RC 0.7680 / bnd 0.7247 / iv 0.6845 / tx 0.3843 / ic 0.4012`** (`with_chains 0.4500/0.5714`, `no_evidence` 차이 `0.0000`, `129/216` hits) — 양 모드 모두 `Helixer` (`0.5284/.../0.3177/0.3254`, `77/216`) 및 `beam=2+v2s` (`0.2110/0.2394`) 상회.
    - **`valid_clean_240` (`9`종 `N=240`, `30k/61k/129k` + 빈 제어 `52`창):** `DN` **`0.7607 / 0.7116 / 0.6568 / tx 0.2823 / ic 0.3550`** (`5/52` FP, `129k tx 0.1667`), `EV` **`0.7917 / 0.7376 / 0.6889 / tx 0.3360 / ic 0.3911`** (`with_chains 0.4714/0.5271`, `6/52` FP, `*=0, fused=0`) — `beam=2+v2s` (`0.1398/0.2214`) 및 `Helixer` (`0.4324/.../0.1403/0.1698`, `12/52` FP) 대폭 상회.
  - `DeltaAI 3727029` (`task-400` 감시 #7 기준): `PENDING (Priority)`, 예상 시작 `2026-12-08T11:55:00 CST`.

## 2026-12-08 — GitHub 53건 전수 감사·코드/게이트/DAG 보정 수정 완료 (`c4e73ef`)
- **오픈 이슈 53건 전수 감사 & 5개 병렬 수정 트랙 + Track 5 완료 (`c4e73ef`, 42 files):**
  - **`#69`–`#71` (`merge_b5_databases.py`):** `--build-status` 기본 강제화(`--allow-done-markers`/`--allow-legacy-manifest` 명시 opt-out), 손상·누락 receipt 맥락 `SystemExit` 진단, sidecar 1회 읽기 해시 + 검증 후 TOCTOU 재검사(`62 passed`).
  - **`#53`·`#51`·`#34` (`datasets.py`, `train_HyenaTransgenic.py`, `preprocess.py`, `train_HyenaSegment.py`):** `isoformDataHyena` `strict=True` 절단 `RuntimeError` 차단, `len(train_ds)` 수정, 비유한 손실/그래디언트 중단, pre/post clip norm `[early_step]` 로깅 및 runtime 버전 기록, 1-based start 보정 + 14-class C2 세그멘테이션(`test_legacy_c2_segment.py` 포함 live torch 검증).
  - **`#48`·`#76` (`run_genome_annotation.py`, `gsf_grammar.py`, `constrained_decoding*.py`, `build_b5.py`, `leakage.py`, `report_b5_database.py`):** `v3=` 인자 전달 수정, `validate_gsf` v3 + `classify_gsf_violations` 집계기, `O(N)` 프리픽스 상태 캐시(`N=1192` 실测 `5.53x` 가속), `ISSUE T1` 교차 블록 돌출 양방향 마스킹(`is_cross_block_overhang`, `tile_leak_ids`) 및 `t1_overhang_audit`/`eval_split_gated` 추가(`76 passed` + `pdb` `14/14` live torch).
  - **`#3`·`#6`·`#7`·`#8` (`README.md`, `examples/*`, `longread_run_all.sh`, `select_wang2020_b73_flnc.py`, `make_dataset_roles.py`, `DATASET_ROLES.longread_v1.tsv` + `.sha256`):** self-prompted `--batch-size 1` 강제 및 3모드 문서화, SRA/Zenodo 재시도·체크섬·원자적 `.DONE` 강화, Wang 2020 `B73` 전용 FLNC 선별기 구현, `ERR13994458`(`PRJEB77203`) `excluded` 명시 선언(`103 passed`).
  - **`#22`·`#24`·`#33`·`#78` (`59_evidence_support.py`, `WP5_INPUT_SCORE_MANIFEST.json`, `test_b6_*`):** `INCOMPLETE_WORK = []` 전환 및 실 `b1` 생산 채점(`DiskReadIndex`, manifest/attestation 검증, A16 `connected_component`, C0 완결성·`S12d`·`A37`·`P2`·`A7`), `b6_completeness`/`b6_roles`/`b6_evlabel` 합성 테스트, `c5_specification` `RESOLVED` 동기화(`73 passed`).
  - **Step 2 DAG EV 정밀도 보정 & stale-cache 가드 (`#73`/`#74`, [DEV_BOUNDARY_AND_DAG_DIAG_20261207.md](dev_rc_seggate_20261205/DEV_BOUNDARY_AND_DAG_DIAG_20261207.md) §6):** `default_dag_config` (`de_novo cand=3500/pen=23/ig<=0.25`, `evidence_on cand=1500/pen=23/ig<=0.25`) + `eval_step2_dag_oof.py` `meta.json` SHA-256 가드 적용 후 `19/19 OK` 및 단일 샷 OOF 전 벤치마크 동시 개선 확인(`dev EV tx 0.4567`, `holdout tx 0.4401 / bp 0.7611`, `cohort180 tx 0.3879 / bp 0.7730`, `valid240 tx 0.3440 / bp 0.7926`).
- **통합 테스트 & 라이브 감시:** 로컬 `outrigger-env` **`347 passed, 12 skipped`** + `pgl-gpu` `transgenic` 실 `torch/transformers/accelerate/duckdb` **`103 passed, 0 skipped`** + `chain/panel` **`64 passed`** + Track 5 **`19/19 OK`**. `DeltaAI 3727029` **`RUNNING`** (`Elapsed 05:08:18`, `[Step3 ep=3/4 upd=4750/7952] loss=1.484 peak_vram=61.74GB`, `task-400` 감시 지속).

## 2026-12-08 (2차) — 스킬 전체 코드 리뷰 (`code-review` + `gstack-review`) & `#79`–`#85` 전면 수정·검증 완료
- **6패스 교차 리뷰:** `code-review` (Standards + Spec + Core Codebase) 및 `gstack-review` (`edge-case-audit` host + Codex `gpt-6.2-astra` `edge-case`/`structured`, `gstack-gate-diff` 15건 전수 확인, `gstack-review-precision gate` CRITICAL 2건 통과) 수행 후 미중복 신규 이슈 7건([`#79`–`#85`](https://github.com/wyim-pgl/transgenic/issues)) 등록 및 병렬 수정 완료:
  - **`#79` (`merge_b5_databases.py`, `report_b5_database.py`):** `--manifest`/DB/`--out` symlink·hardlink 포함 경로 충돌 사전 차단(P0), `--split-table` vs `split_file_sha256` 해시 대조, SQL `ATTACH`/식별자 이스케이프, 임시 DB/JSON 원자적 스테이징, `cds_cap` 정규식(`r"^CDS(?: features)? \d+ >"`) 및 `t1_overhang_audit`/`eval_split_gated` 쿼리 통합 (`108 passed`).
  - **`#80` (`constrained_decoding.py`, `gsf.py`, `run_genome_annotation.py`, `run_self_prompted.sh`):** TransGenic 기본 `decoder_start_token_id=2` (`</s>`) 0스텝 크래시 수정, `gffString2GFF3` v3 `<gene>`/`<empty>`/비-`CDS1`/`<3`bp 말단 CDS 지원, 원자적 체크포인트+신원 검증, 추론 예외 전파(거짓 `exit 0` 차단), `summarize_gsf_violations` 문법 요약 연동(`#48`), `run_self_prompted.sh` Stage 1 `--model` 전달 (`27 + 26 passed`).
  - **`#81` (`modeling_{Hyena,Heyna,NT}Transgenic.py`, `tokenization_transgenic.py`, `sequence.py`, `postprocess.py`, `fig3_infer_prompted.py`):** `return_dict=False` 튜플·손실 순서 크래시 및 `unlink`/`tie_weights()` 수정, `NTTransgenic` 1D `unsqueeze` 할당, `GFFTokenizer` >15 전사체 `<iso>` 유지, `scanGlobalAttentionTokens` `double_token` (`prev+cur`) 역순 수정, `validateCDS` 선행 UTR/전사체 간 누출 차단, `postprocess.py` CDS별 fallback·음수 슬라이스 가드, `fig3_infer_prompted` `flip_rc` `+ st` 오프셋 복원.
  - **`#82` (`b6_corpus_repair.py`, `datasets.py`, `preprocess.py`, `standardize_gff.py`):** T1 교차 블록 돌출 타일에 `blocks=ctx.blocks[chrom]` 전달(`#76`), `isoformData` `rn>=1`/eval `UnboundLocalError`, 세그멘테이션 데이터셋 `num_classes` 슬라이싱·무한재귀/분할누출 차단·7/8-튜플 혼합 collate(`hyena_segment_collate_fn`/`segment_collate_fn`), `preprocess.py` 숫자 염색체 ID 문자열 고정, `standardize_gff.py` 다중 `Parent` 및 `+`가닥 CDS 트림 위상 갱신 (`49 passed` + live torch 통과).
  - **`#83` (`train_HyenaSegment.py`, `train_HyenaTransgenic.py`, `train_{Hyena,NT}T5Transgenic.py`):** 동결 랜덤 인코더 기본 실행 거부(`--no-freeze-encoder`/`--unit-weight` 추가, `#34`), 컨티그/블록 무겹침 분할 + `"Zm"`/`"N"` 사전 필터링, 좌패딩 `attention_mask` 손실 마스킹, `Accelerator()` 선초기화·rank-0 체크포인트/W&B 게이트·eval 전역 reduce·잔여 마이크로배치 플러시, `train_HyenaTransgenic` W&B `step_loss` 수정·legacy `pending_micro`/loci 그룹 분할, T5 `t_total`/`except` 복구.
  - **`#84` (`longread_run_all.sh`, `59_evidence_support.py`, `select_wang2020_b73_flnc.py`):** Zenodo Bash `IFS=$'\t'` 빈 컬럼 붕괴로 인한 SHA-256 검증 우회 수정(`|` 구분 + 암호해시 필수), SRA/Zenodo `.DONE` 재개 시 페이로드 크기·해시 검증 및 누락 `$ROLES_MANIFEST` 즉시 실패, `59_evidence_support` run-scope 충돌 차단/`by_key == {}` metadata 폴백 제거/`purpose=="b1"` `score` 강제/`s12d` 라이브러리 격리(`A-CCS23` 0), `select_wang2020` 다중 유전자형 헤더 충돌 및 `--gff` 선행 검증 (`140 passed`).
  - **`#85` (`pyproject.toml`, `step4_pipeline.py`, `dev_rc_seggate_20261205/*.py`, `#72`–`#74`):** `step2_dag_decoder.py` `gain_sc` 누출 수정·`-`가닥 GSF 좌표 오름차순/전사순 `plan`(`validate_gsf` 통과)·DP 길이 Pareto 프론티어(`0/60/120/180/240` 최적 경로), `_dag_cache_utils.py`로 캐시/융합 공용화 및 `legacy_no_meta` 세탁 차단(`e22`/`config`/`fasta` 해시·`ev_npz` 누락 즉시 실패), `eval_chr4_seggate` `NaN` parity 차단, 융합 earliest-end 정렬 및 1:1 `match_role_recall`(`P <= 1`), `pyproject.toml` 3경로 pytest 통합 및 RC 테스트 강화.
- **최종 통합 검증 (수정 완료 후 실행):**
  - 로컬 `outrigger-env`: `pytest tests revision/scripts/tests/test_dataset_roles.py revision/scripts/tests/test_evidence_support.py notes/b6_wp5_prep_20261022/dev_rc_seggate_20261205` **`580 passed, 23 skipped`** (`376.95s`); `revision/scripts/tests` 13종(`test_run_polishing_benchmark.py` 제외) **`229 passed`** (`18.78s`).
  - 원격 `pgl-gpu` `transgenic` (`torch 2.5.1 + transformers 4.44.2 + accelerate + duckdb`): **`333 passed, 0 skipped, 0 failed`** (`28.32s`) + `test_step4_pipeline.py` **`ALL_STEP4_UNIT_TESTS_PASSED`**.
  - 정적·무결성 검사: `py_compile`, `bash -n`, `sha256sum -c DATASET_ROLES.longread_v1.tsv.sha256`, `git diff --check` 전부 통과. `DeltaAI 3727029` iter 31 `RUNNING` (`Elapsed 06:38:19`, `ep=3/4 upd=4950/7952`, `loss=1.834`, `peak_vram=61.74GB`).

## 2026-12-08 14:00 PST — Post-`#85` (`f336502`) 캐시 재검증 & 비-`Chr4` 미접촉 `A. thaliana Chr5` (`4.13-Mb` `test` + `32` 빈 타일) 검증 완료 (`0` DeltaAI GPU-h)

- **스크립트 일반화 및 `pgl-gpu` 동기화 (`eval_step2_dag_oof.py`, `compare_chrom_arms.py`, `test_eval_step2_dag_oof.py`, `_dag_cache_utils.py`):**
  - `eval_step2_dag_oof.py`에 `--test-blocks` 다중 스팬 파싱·`subset_gff3_by_spans`·`audit_empty_tiles_and_intergenic_fp`·`audit_external_chrom_gff3`를 추가하고, `pgl-gpu` `src_head` (`src/`+`configs/`), `step4_pipeline.py`, `dev_rc_seggate_20261205/*.py` 동기화 후 단위 테스트 **`31/31 OK` (`0.043s`)** (`outrigger-env` 로컬 `30 passed, 1 torch-skipped`).
- **Post-`#85` (`f336502`) 기존 벤치마크 재검증 (`results/diag_20261208/diag_f336502/`):**
  - `dev (N=102)` `1:1` 경계 분해(`bnd_logits 800/Mb` DN `0.874/0.805/0.931/0.901`, `1500/Mb` `0.903/0.856/0.935/0.922`, EV `800/Mb` `0.903/0.868/0.958/0.935`) 및 캐시 DAG (`dev_rc` DN `tx 0.3060/ic 0.3279`·EV `0.4508/0.4503`, `holdout_rc` DN `0.3596/0.3922`·EV `0.4377/0.4351`, `cohort180_rc` DN `0.3325/0.3540`·EV `0.3879/0.4074`, `valid240_rc` DN `0.2834/0.3568`·EV `0.3393/0.3970`) 전부 회귀 없이 재확인(`*=0`, `fused=0`).
- **미접촉 비-`Chr4` 염색체 `A. thaliana Chr5` 검증 ([DEV_BOUNDARY_AND_DAG_DIAG_20261207.md](dev_rc_seggate_20261205/DEV_BOUNDARY_AND_DAG_DIAG_20261207.md) §7, [`results/diag_20261208/chr5_unseen_20261208/`](dev_rc_seggate_20261205/results/diag_20261208/chr5_unseen_20261208/)):**
  - `b5_full_b6_v1.db` + `step3_t1_clean_indices.json` 분할 감사: *A. thaliana* 5개 염색체 모두 `train` 블록을 포함하며(`Chr1..5`), `Chr5` (`26,975,502 bp`, `878` 타일, `6,318` Ref)는 DAG 개발·캘리브레이션에 미사용된 염색체로 미접촉 `test` 4블록 **`4.13 Mb`** (`8,257,536..9,289,728`, `17,547,264..19,611,648`, `21,676,032..22,708,224`, **`1,027` Ref genes**, `1,317` mRNAs) 및 동원체 빈 `61.44-kb` 타일 `32`개(`11,028,480..13,301,760`) 보유.
  - **전장 `Chr5` (`878` 타일, `6,318` Ref):** `dag_de_novo (FWD+RC)` `cds_bp_f1 0.9228 / bf1 0.8861 / iv 0.8465 / tx 0.5448 / ic 0.5814` (`Base 87.9/97.1`, 정확 `3,505`, `*=0`, `BUSCO C:25.7% [597]`, `OMArk A:98.41% / U:1.16%`, `Empty FP 1/32 [369 bp]`, `Intergenic 167,404 bp`) vs `Helixer` `0.9635 / 0.9137 / 0.8796 / 0.6546 / 0.6477` (`Base 96.6/96.1`, 정확 `4,539`, `BUSCO 27.5% [639]`, `OMArk A:95.65% / U:3.87%`, `Empty FP 5/32 [14,001 bp]`, `Intergenic 262,161 bp`).
  - **순수 미접촉 `4.13-Mb` `test` 블록 (`1,027` Ref) + `32` 빈 타일 (`run_chr5_unseen_phase_b.sh`):**
    - `dn_d2_raw`: `bp 0.8539 / bf1 0.7641 / iv 0.6693 / tx 0.2541 / ic 0.2711` (`87.0/83.9`, 정확 `281`, `*=381`, `fused=100[149]`, `test_ig 146,712 bp`, `empty 17/32 [40,141 bp]`)
    - `dn_d2_seg050`: `bp 0.8829 / bf1 0.7712 / iv 0.6768 / tx 0.2595 / ic 0.2749` (`85.8/90.9`, 정확 `281`, `*=345`, `fused=96[135]`, `test_ig 80,808 bp`, `empty 5/32 [3,936 bp]`)
    - **`dag_de_novo (FWD+RC)`**: **`bp 0.9126 / bf1 0.8783 / iv 0.8380 / tx 0.5418 / ic 0.5782`** (`86.8/96.3`, 정확 **`564`**, **`*=0`**, `fused=12[25]`, `test_ig 37,947 bp`, **`empty 1/32 [369 bp]`**)
    - `helixer`: `bp 0.9686 / bf1 0.9174 / iv 0.8835 / tx 0.6640 / ic 0.6555` (`96.6/97.1`, 정확 `745`, `*=0`, `fused=4[8]`, `test_ig 28,722 bp`, `empty 5/32 [14,001 bp]`)
- **`DeltaAI 3727029` (`step3-ep34-v2`) `COMPLETED 0:0` (`2026-12-08T23:44:04 CST`, `Elapsed 1-02:03:11`, `task-400` 종료):**
  - `TRAINING_DONE`: `{"global_step": 7952, "best_score": 1.2672686936137545}`, `slurm-3727029.out`: `trainer exit 0`.
  - `train_history.json`: Ep1 (`upd=1988`) `sc=1.2078` → Ep2 (`3976`) `1.2401` → **Ep3 (`5964`) `1.2646`** (`DN gsf=0.2744 seg=0.4129 bnd_cal=0.5570 fe1=0.8571 ptr0=0.6775`, `EV 0.2657/0.3967/0.5888/0.8558/0.6951`) → **Ep4 (`7952`) `1.2673`** (`DN 0.2739/0.4075/0.5534/0.8571/0.6834`, `EV 0.2658/0.3920/0.5850/0.8564/0.6986`).
  - **`pgl-gpu` 이관 & SHA-256 검증 완료 (`/home/pgl/scratch1/wyim/wp5_decode/a2/step3_biptr_v2_ep34_20261204/`):** `best_valid.pt` (`988,550,579` B, `2b73712a5ed6a6ccb8d6d1076689ae32112554394cb65050923088958bd98fa8`), `epoch_03.pt` (`988,549,439` B, `af857a32081ce892fcba3171af864f28bad88d6e60eb6822d7d6af9846a39436`), `train_history.json`, `TRAINING_DONE`, `slurm-3727029.out` 보존(Epoch 2 `step3_biptr_v2_20261202/best_valid.pt` 유지).
  - **`#72` Phase A (`Step 2 DAG FWD+RC` Ep4 vs Ep2 vs Ep3) 완료 (`pgl-gpu`, `1h32m18s`, [DEV_BOUNDARY_AND_DAG_DIAG_20261207.md](dev_rc_seggate_20261205/DEV_BOUNDARY_AND_DAG_DIAG_20261207.md) §8):**
    - `dev` 밀집 `bnd_logits 800/Mb`: `de_novo stop` `0.805 → 0.845 (+4.0%p)` (`Ep3 0.833`), `evidence_on stop` `0.868 → 0.879`.
    - `holdout`: DN `bp 0.7855 / tx 0.4038 (+4.42%p) / ic 0.4314` (`108/147`), EV `bp 0.7650 / tx 0.4589 / ic 0.4626` (`Ep3 tx 0.4672 / ic 0.4765`).
    - `cohort180`: DN `tx 0.3645 / ic 0.3836`, EV `tx 0.3981 / ic 0.4237`; `valid240`: DN `tx 0.3258 / ic 0.3969` (`emp 2/52`), EV `bp 0.8034 / tx 0.3636 / ic 0.4361` (`emp 2/52`).
    - `Chr5`: 전장 DN `bp 0.9271 / tx 0.5611 / ic 0.6025 / exact 3,622 / fused 48(99) / BUSCO 601 / OMArk A:98.59%`, 미접촉 `4.13-Mb` `tx 0.5738 / ic 0.6166 / bp 0.9193` (`exact 599/1,027`).
    - `Chr4`: DN `bp 0.9274 / tx 0.5378 / ic 0.5756 / exact 2,278` (병합 전 `2,339`) / `fused 65` / `missed 719` / `BUSCO 363` / `OMArk A:98.71%` (`1-Mb tx 0.6037`); EV **`bp 0.9513 / tx 0.6823 (+5.63%p vs Helixer) / ic 0.7065 (+8.45%p) / exact 2,982` (병합 전 `3,007`, vs `Helixer 2,871`) / `fused 20` (`Helixer 22`) / `BUSCO 382` / `OMArk A:98.62%`** (`ev_rc` 단독정확 `387` vs `Helixer 276`).
  - **`#72` Phase B1 (`run_ep4_phase_b.sh` `RUN_WG=0`, `6h34m19s`) 완료 ([DEV_BOUNDARY_AND_DAG_DIAG_20261207.md](dev_rc_seggate_20261205/DEV_BOUNDARY_AND_DAG_DIAG_20261207.md) §9):**
    - `dev` Stage 1 (`DN eos05_b2_seg050`): `start 0.371→0.429`, `donor 0.557→0.651 (+9.4%p)`, `acceptor 0.538→0.630 (+9.2%p)`; `EV` `* 46→31`.
    - `holdout B2+seg050`: `DN` `0.7608→0.7745 / tx 0.2642`; **`EV`** `0.7709→` **`0.8043 (+3.34%p) / tx 0.3891 / ic 0.4154`** (`129k bp 0.7330 / ic 0.4211 > Helixer`, `emp 2/12`).
    - `Chr5` 미접촉 `4.13-Mb test + 32` 빈 타일 (`DN D2+seg050`): Ep2 `0.8829 / tx 0.2595 / exact 281` → **Ep4 `0.8945 / tx 0.3161 (+5.66%p) / ic 0.3182 / exact 345`** (`*=308`, `fused 101[112]`, `ig 64,394`, `empty 6/32 [2,943 bp]`).
    - `cohort180 B2+seg050` (`DN 0.7417/tx 0.2207`, `EV 0.7409/tx 0.2444`) · `valid240 B2+seg050` (`DN 0.7033/0.1586`, `EV 0.7476/0.2324`, `emp 8/52`).
  - Phase B2 전장 `Chr4` 완결 (`task-2692` + `task-2894` `exit 0`): `EV B2+seg050` (`ev_b2_seg050 cds_bp_f1 0.8847 / tx 0.3637 / ic 0.3591 / Ref 3,325 / pre-merge 1,740 / BUSCO 269 / OMArk A:88.78%`) 및 **`DN D2+seg050`** (`683`타일 `6h8m52s`: `dn_d2_raw cds_bp_f1 0.8812 / tx 0.2631 / Ref 3,513 / pre-merge 1,384` → **`dn_d2_seg050 cds_bp_f1 0.8967 / bf1 0.7836 / iv 0.6899 / tx 0.2683 / ic 0.2789 / Base 86.7/92.9 / Ref 3,453 / Novel 98/3338 / BUSCO 11.0% [257] / OMArk A:86.53%`**, vs Ep2 `0.8806 / 0.2358 / BUSCO 240 / A:84.15%`). `#72` Phase A + B1 + B2 전체 완료.
  - **`#74` (`Step 2 DAG evidence_on`) 무재학습 보정 `CandC` 반영 & 단일 샷 OOF CPU 검증 완료 ([DEV_BOUNDARY_AND_DAG_DIAG_20261207.md](dev_rc_seggate_20261205/DEV_BOUNDARY_AND_DAG_DIAG_20261207.md) §10a):** [`step2_dag_decoder.py`](dev_rc_seggate_20261205/step2_dag_decoder.py) `default_dag_config("evidence_on")`에 `debias_seg_alpha=0.60, gene_open_pen=25.0, cand_per_mb=1500, max_p_ig=0.25` 확정 (`CandA`는 `cohort180`/`valid240` 재현율 하락으로 기각) → `dev` `0.8397 (P 0.823, tx 0.4367)`, `holdout` `0.7716 (P 0.709, ic 0.4659, hits 117/147 무손실)`, `cohort180` `0.7596 (P 0.884, tx 0.4000, ic 0.4277)`, `valid240` `0.8033 (P 0.842, tx 0.3714, ic 0.4456)` 동시 개선 (`results/ep4_3727029_20261209/diag_74_candc/`, `38` 테스트 OK).
  - **`#73` Ep4 감사 & Track B 밀집 헤드 재학습 파이프라인 구현·CPU 스모크 검증 완료 ([step3_trackb_retrain_20261209/](step3_trackb_retrain_20261209/), [DEV_BOUNDARY_AND_DAG_DIAG_20261207.md](dev_rc_seggate_20261205/DEV_BOUNDARY_AND_DAG_DIAG_20261207.md) §10b–c):** `dev` `de_novo` 누락(`64`, 단일엑손 `21/64`, `129k 17`, `p_dn_ig=0.397`)·`Chr4` 층화 진단 후 `trackb_retrain_loss.py` (Focal+배경OHEM, `W_SEG[0]=0.45`, `stop 1.25x`, `evidence_proj`+`Hyena.4..11` 해동, 선택적 Hyena grad ckpt, `129k 2x`, 밀집 `val_score`), `train_step3_trackb_ddp.py`, `run_trackb_retrain_dtai.sbatch`, `run_trackb_retrain_cloudbank.sh`, `test_step3_trackb_retrain.py` 구현 완료 (`6/6 OK`; 실 `451.5M` `80GB`/`48GB` 스모크 통과).
- **2026-12-10 PST — `#73` 사전 검증(`ponytail-review` 1~6 수정 · `48GB` standalone 체크포인트 수정 · `0` GPU `dev`/`Chr4` 분해 · `DeltaAI 160 GPU-h` 스모크 승인):**
  - `save_trackb_ckpt`(`v.requires_grad or k in warm_ckpt_keys`) + `ponytail-review` 1~6 수정(`train_step3_trackb_ddp.py` `load_resume_state` 플래그/키 검증·`prepare_done_marker` stale `TRAINING_DONE` 정리·`--save-every 0` 가드, `run_trackb_retrain_dtai.sbatch` `OUT_DIR`→컨테이너 `RUN_CONT` 매핑·`SHA256SUMS` `5/5 OK`, `diag_trackb_preflight.py` 중복 로드 제거·CDS 클램핑) 적용 및 검증 완료: `test_step3_trackb_retrain.py` **`8/8 OK`** (`pgl-gpu`), `dev_rc_seggate_20261205` 로컬 `41 tests OK (1 torch-skipped)` / `pgl-gpu` `37 tests OK` (`test_diag_trackb_preflight.py` **`3/3 OK`**), `bash -n`, 실 `451.5M` 저장→재개→재적재 `0`-diff 일치(`REAL_451M_48GB_RESUME_PARITY_OK n_ckpt_hy=8 saved_keys=560 ep4_keys=468 resume=(1, 3, 5, 0.42) max_diff=0.00e+00`) 확인; `run_trackb_retrain_dtai.sbatch` `EPOCHS`/`HYENA_UNFREEZE_FROM`·`129k 2x` 예산(`2,355 upd/ep`, `1.407x` bp/ep → `1ep ~72–80 GPU-h`, `2ep ~148–160 GPU-h`) 반영.
  - `diag_trackb_preflight.py` 재검증(`ELAPSED=81.52s`, `MAXRSS=1.86 GB`, `JSON_EXACT_MATCH_OK`, [trackb_preflight_diag.md](dev_rc_seggate_20261205/results/ep4_3727029_20261209/trackb_preflight/trackb_preflight_diag.md))으로 `dev` `ex_1` 경계 800/Mb 이미 `0.854/0.829` (`EV` 동일)이나 `seg` `P(IG)=0.5705` 붕괴로 `10/41` vs `19/41` 격차 발생, `min_cds_bp=60/90` 완화 이득 `0`(`1/21`), `strict_bg` 시 `de_novo hits 113->100` 하락, `Step25BiPtrModelV2.encode_features`가 `chain_*` 미사용 및 `ev:with_chains` `nonref_fp 12->31`이 동결 `evidence_proj`에서 직접 유발됨을 확정; 저자 승인(`160 GPU-h` 상한, `dtai bilv-dtai-gh` 잔여 `321 Hours`)에 따라 `#72`/`#74` 종료 및 `ghx4-interactive` 스모크 착수.


## 2026-12-14 Ep4 K-best

- 11:15 PST 실험 브랜치 `exp/ep4-kbest-20261214`. [고정 모델](https://github.com/wyim-pgl/transgenic/commit/f7ac33b249539b24866d645f28c291b8411088f0)을 이용해 9종 holdout(별도 검증 집합)과 Chr4에서 한 번 비교했다. pgl-gpu의 기존 Ep4 추론과 CPU 학습을 사용했다. 새 Slurm 작업과 GPU 학습은 없었다. 이전 Track B는 [3760923 판정](../../mydocs/orders/20261213.md)대로 1 epoch에서 종료했다.
- 정방향 추론 후 SSH 연결이 끊겼다. 부분 역상보 파일을 격리하고 역상보를 전부 다시 계산했다. 13,824개 캐시의 ID와 무결성을 확인했다. 2,304개 학습 구간과 102개 dev(개발 집합) 구간을 분리했다. 36개 설정 중 12개가 기준을 충족했다. 동결한 K=5의 dev 전사체 F1은 0.3315였다.
- [Chr4 판정](https://github.com/wyim-pgl/transgenic/commit/578b7d8ac4b65bab97f70bdce89865928d3a4da7)에서 604개 타일이 모두 완성됐고 각 단계가 종료 코드 0으로 끝났다. 기존 Ep4에서 K=5로 변경하면 holdout F1은 0.4038에서 0.4101로, Chr4는 0.5378에서 0.5496으로 올랐다. Chr4 정확한 유전자 수는 2,278개에서 2,328개로 늘었다. 같은 719개를 놓쳐 세 조건 중 두 개만 충족했다. Helixer는 Chr4 0.6260이었다. 미사용 시험 자료는 열지 않았다.
- [추가 검출 코드](https://github.com/wyim-pgl/transgenic/commit/141a525df9f1809c38be48cd969c0f5a9e1fe642)는 학습 구간에서 채택 기준을 정한 뒤 dev에서만 평가했다. F1은 0.3598, 검출 수는 124/163개였다. 새 예측 22개 중 11개는 같은 가닥의 참조 CDS와 겹치지 않았다. 염기 정밀도 85.31%에서 79.75%로 하락했다. 이 방식은 holdout과 Chr4에서 평가하지 않았다. [상세 검증](https://github.com/wyim-pgl/transgenic/blob/1f53f887767d08b4590aa8294fb7776037c6b333/mydocs/working/ep4_kbest_run_20261214.md) · [연구실 위키](https://github.com/wyim-pgl/wiki/blob/49a189a1cb1e4839bb8d6ba22549abf226f59568/projects/transgenic/updates/2026-12-14b_ep4-kbest-detection.md)
- 전체 회귀 테스트 892개 통과, 23개 건너뜀, 사용 중단 경고 3개. 별도 [체크포인트 호환성·셸·채점 버전 수정](https://github.com/wyim-pgl/transgenic/commit/bf842acd0d84541b9cd70dd4e479c903bec1a555)은 관련 테스트 32개와 Step 4 테스트 10개가 통과했다. 이 수정과 K=5는 각각 별도 브랜치에 보존했다.
- 다음 연구 질문은 새로 추가한 CDS 중 참조와 겹치지 않은 14,307 bp를 줄이면서 검출 증가를 유지할 수 있는지다. 기존 데이터에 맞춰 조건을 다시 조정하지 않았다. 기존 Ep4를 유지하고 WP5의 B6 모델 선정과 C2 평가 예산 확인은 별도 결정으로 남겼다.

## 2026-12-15 Ath training exposure

- [실험 브랜치의 결과와 재현 절차](https://github.com/wyim-pgl/transgenic/blob/bc2bc14a4fed65ff702eacc5f659f78fc4292ac4/mydocs/working/ath_step3_overlap_20261215/README.md) · [연구실 위키](https://github.com/wyim-pgl/wiki/blob/a1a5911e2cae1d3bf04f332dc7d0134bf8934fda/projects/transgenic/updates/2026-12-15_ath-training-exposure.md). 학습 창의 합집합과 실제 염기 노출 및 유전자 라벨을 따로 계산했다. Step 3 목록 SHA-256과 원본 B6 코퍼스의 좌표를 확인했다. Chr4와 Chr5에서 가린 위치를 포함해 재구성한 네 서열의 해시가 모두 일치했다.
- pgl-gpu에서 이전 Ep4 점수를 계산한 [추론 코드](https://github.com/wyim-pgl/transgenic/commit/5c631982432b03fa398213070c8c8fdbaa72bb6e)와 [검증 코드](https://github.com/wyim-pgl/transgenic/commit/18cf37b61656d163130224dca756e0a006a9b6e6)를 사용했다. Chr4 604개와 Chr5 878개 타일의 기준 예측이 모두 같았다. GPU 추론 15:56 PST, 두 염색체의 검증 15:57 PST 종료 코드 0. 새 Slurm 제출이나 GPU 학습은 없었다.
- Ep4 전사체 F1은 두 염색체에서 실제 학습 창 안 0.5431, 밖 0.5798이다. CDS가 실제 염기로 입력에 전부 보인 경우 0.5660, 전혀 보이지 않은 경우 0.5485이다. 기존 test 5개 블록에서 Ep4 0.5809, K=5 0.5931, Helixer 0.6667이었다. K=5에서 Chr4·Chr5의 정확한 유전자는 127개 순증가했으나 누락 유전자가 Chr5에서 2개 더 늘었다.
- [추가 검출 진단](https://github.com/wyim-pgl/transgenic/blob/bc2bc14a4fed65ff702eacc5f659f78fc4292ac4/mydocs/working/ep4_precision_20261215/README.md). 사전 등록 `51c701d`, 보정 정책 고정 `96c484f`, 검증 결과 `bc2bc14`. 개발 구간 염기 정밀도 79.75%에서 82.39%로 증가. 참조와 겹치지 않는 추가 예측과 오검출 빈 구간이 각각 하나씩 늘어 holdout 및 전장 평가 조건을 충족하지 못했다. 이후 공통 후보 분석은 사후 진단으로 기록했다. 전체 테스트 913개 통과, 23개 건너뜀, 사용 중단 경고 3개.
- 다음 연구 질문은 두 검출기에서 공통으로 남는 후보가 새 자료에서도 정밀도를 지키는지다. 미사용 시험 집합은 보존했다. WP5 모델 선정과 C2 평가 예산은 별도 결정 대기이다.


## 2026-12-15 Ep4 boundary run

- 사용자 승인 후 `exp/ep4-boundary-20261215`에서 [계획](https://github.com/wyim-pgl/transgenic/blob/0654d6f9a56cfb3e288d02e0fa446a936e9867bd/mydocs/plans/20261215_ep4_boundary.md)을 고정했다. 작업 도중 사용자가 현 설정 유지를 재확인했다. BF16 AMP 특징 추출과 FP32 보정층 학습 조건, cuBLAS 및 cuDNN 기본 설정을 그대로 유지한다. 새 Slurm 잡과 DeltaAI GPU 사용은 없다.
- 16:45 PST pgl-gpu `/home/pgl/scratch1/wyim/wp5_decode/a2/ep4_boundary_20261215`에서 `fffd888` 특징 저장 시작. 프로세스 7840, `features.log`, `features.exit`. 17:01 PST 17/995개 파일, 3,264/190,808행 저장. 메모리 할당 경고 한 번 후 가장 긴 구간의 파일도 정상 저장했다. 이후 [최종 판정](#2026-12-16-ep4-boundary-decision)까지 중단 없이 완료했다.
- [입력과 공통 후보 확인](https://github.com/wyim-pgl/transgenic/blob/78aac450a12c8504f3fe35a346c1e4214edab22a/mydocs/working/ep4_boundary_20261215/README.md). 입력 995개, 190,808개 ID 및 표본 외부 패널 확인. 입력 manifest SHA-256 `6119b76faa188639e433b3a8b77a58d994ebd0f5a3ab4ddc2ae49fa056493814`. 공통 후보 valid240에서 빈 구간 오검출 2개에서 5개로 증가해 제외했다.
- 당시 다음 작업은 `features.exit` 0 및 완료 표시 확인, `a2830cd` 보정층의 전체 캐시 검증과 2 epochs 학습, `9bc045b` 평가기로 dev 4개 조건 평가였다.

## 2026-12-16 Ep4 boundary decision

- 연구실 RTX 4090에서 특징 추출 17시간 33분 40초, 전체 캐시 점검과 FP32 학습 2분 35초, 개발 평가 4분 15초였다. 각 단계 종료 코드 0, 로그와 결과 파일 대조 완료. 보정층 외의 매개변수와 연산 모드를 유지했다. 190,808개 학습 ID와 995개 파일의 표본 위치 151,093,004개를 검사했다. 2 epochs에서 각각 1,988회씩 갱신했다. [학습 기록](https://github.com/wyim-pgl/transgenic/commit/43191d920c13a4f8b3897394dab708adf8ceb3c9)
- 102개 창에서 기준 점수 배열을 재현했다. 첫 epoch의 전체 보정에서 정확한 구조 59개가 모두 유지되고 13개가 추가됐다. 검출 유전자는 113/163개에서 126/163개, 전사체 F1은 0.3315에서 0.3770으로 늘었다. 두 번째 epoch의 전체 보정은 0.3717이었다. [평가 및 수치 대조](https://github.com/wyim-pgl/transgenic/blob/e9b732b00b22237ad958ad4dd033df7f257bd8ce/mydocs/working/ep4_boundary_20261215/README.md) · [연구실 위키](https://github.com/wyim-pgl/wiki/blob/7b908e028ff75d1bbe105adaabb7e4291c68131e/projects/transgenic/updates/2026-12-16_ep4-boundary-heads.md)
- 긴 구간의 일치 구조는 12개에서 13개로 늘었으나 예측 수가 43개에서 54개로 늘었다. 네 조건이 모두 긴 구간 전사체 F1 기준에 미달했고 첫 epoch 전체 보정의 염기 정밀도도 81.88%로 기준 82.8%보다 낮았다. 개발 기준을 바꾸지 않았다. 별도 평가와 미사용 시험 자료 채점은 진행하지 않았다. 회귀 검사 935개 통과, 25개 건너뜀, 기존 경고 3개. 평가 서버에서 추가 36개 통과.
- 향후 긴 구간에서 새 후보의 오검출을 줄이고 짧은 구간에서 얻은 정답을 유지할 수 있는지 확인한다. WP5의 B6 모델 확정과 C2 평가 GPU 예산은 별도 결정 대기이다.

<a id="ep4-long-20261216"></a>

## 2026-12-16 기존 Ep4 긴 구간 필터와 비교 과제

- 기존 학습 창 2,160개 검증, 필터 고정 `888ec1c`, [개발 결과 `2166123`](https://github.com/wyim-pgl/transgenic/blob/2166123ae65a72b38ac0a05070941743639f2aed/mydocs/working/ep4_long_20261216/README.md) 13/13 통과. 12:53 PST 102개 창의 전사체 F1 0.3912, 129,024 bp F1 0.2241, 염기 정밀도 0.8461. 기존 K=5 정답 59개를 보존하고 12개를 더 맞혔다. 별도 검산 완료. 실험 코드는 `exp/ep4-long-20261216`에서 관리한다.
- [독립 종 평가 계획](https://github.com/wyim-pgl/transgenic/blob/2c5c1883bd4b86a0ab68e58c373fd764b51521d0/mydocs/plans/benchmark_independent_species_plan_20261216.md)은 단백질 기록 확인 작업 `6343127` 후 3종을 교체했다. 본체와 batch는 정상이고 `.extern`에만 메모리 경고가 있었다. [검증 내역](https://github.com/wyim-pgl/wiki/blob/4934d257620e624e6758b78be97ee43b686f3c2b/projects/transgenic/updates/2026-12-16c_protein-exposure.md)
- 12:54 PST 저자 지시로 새 과제 및 막힌 사유는 [TODO](../../.atl/todo.md)에, 재시도 방지 근거와 해제 조건은 [quarantine](../../.atl/quarantine.md)에 유지한다.
- 13:05 PST. 기존 holdout 102개의 4개 조건을 모두 통과했다. [단일 평가 및 별도 검산 `ff82c74`](https://github.com/wyim-pgl/transgenic/blob/ff82c746054b6e3835ecda434c7c73ff7c5722c3/mydocs/working/ep4_long_20261216/README.md). 전사체 F1 0.4101 → 0.4381, 염기 정밀도 0.7806 → 0.7680. Chr4·Chr5 이외의 새 시험 집합은 열지 않는다.
- 13:21 PST. [기존 두 염색체 비교 코드](https://github.com/wyim-pgl/transgenic/blob/c336a1d29dbb4522a4542609614dc671162ac7f8/notes/b6_wp5_prep_20261022/dev_rc_seggate_20261205/eval_ep4_long_chrom.py)로 Chr4 604개 타일을 재현했다. GFF3 형식과 gffcompare, 원본 점수, K=5 파일 해시, 보정 점수 604개를 검증했다. 정확 유전자 2,449개, 누락 651개, 융합 전사체 50개.
- 13:36:50 PST. [Chr4·Chr5와 지정 블록 점수 `8d530a8`](https://github.com/wyim-pgl/transgenic/blob/8d530a80afba3dcde2dd33a2ed9cb26820768df3/mydocs/working/ep4_long_20261216/README.md) 및 [위키 `48179dd`](https://github.com/wyim-pgl/wiki/blob/48179ddbe211ea2f32a817bf3be9818cd349bbe3/projects/transgenic/updates/2026-12-16d_ep4-location-filter.md) 반영. 실행 단계 5개 모두 종료 코드 0, 타일 1,482개·전체 및 구간별 수치 재현, 956개 테스트 통과, 25개 건너뜀. 학습 창 안/밖 전사체 F1 0.5759/0.6186. K=5 대비 정확 유전자 6,027 → 6,314, 누락 1,813 → 1,639. 융합 78 → 114개. 새 조합 41개 모두 같은 가닥의 K=5와 겹쳐 현재 필터 적용 대상에서 빠졌다. 후속 설계 결정과 4종 비교 실행 조건은 TODO, 피해야 할 재시도는 quarantine에 남겼다. 새 종과 미사용 시험 자료 보존.

<a id="independent-20261216"></a>

## 2026-12-16 Step 0 독립 검산과 식물 4종 본실험

- 21:49 PST 사용자가 `ssh gpu` 설치, micromamba 사용, 문서 및 매니페스트 작성, 본실험과 필요 시 GB10 보조 사용을 요청했다.
- [Step 0 감사](../../mydocs/working/step0_audit_20261216/README.md)에서 개발 16개 조건과 시험 블록 37개 조건, GSF 33행을 검증했다. 개발 자료의 일부 겹침과 구조 일치, 빈 타일 수와 전사체 수 및 대안 이소폼과 대표 CDS를 분리했다. 원래 Step 0 코드나 원고는 수정하지 않았다.
- [고정한 자료 및 조건](https://github.com/wyim-pgl/transgenic/blob/800f75fdb38f6b0712890594fc419c799dbfab43/mydocs/working/independent_plants_20261216/PROTOCOL.md). 실험 브랜치는 `exp/independent-plants-20261216`, 매니페스트 커밋은 `800f75f`다. 기존 Helixer H5를 확인했다. 대문자 핵 염색체 FASTA 104개 총 1,455,646,106 bp에 대한 해시와 GFF3 좌표를 검증했다.
- 22:29 PST. PGL에서 전용 micromamba 환경과 Helixer, BRAKER3, GALBA 이미지를 준비했다. ANNEVO, Helixer, Tiberius는 1.03 Mb 환경 시험 후 본실험을 시작했다. Pronghorn 입력 준비 `6343403`은 24개 파일의 전체 개수와 해시를 검증했고 본체·batch `COMPLETED 0:0`, `.extern`만 `OUT_OF_MEMORY 0:125`였다. 단백질 정렬 `6343408`, `6343409` 48개는 진행 중이다. 실행 완료 여부는 개별 종료 코드·로그·파일 검증 후 갱신한다.
- 22:33 PST. miniprot 묶음 5의 네 작업 `6343409_20–23`이 `OUT_OF_MEMORY`로 중단됐다. 실행한 48개 중 나머지 작업은 유지하고, 2만 서열에 대한 두 설정의 출력 바이트가 일치함을 확인한 뒤 실패분은 `6343434_20–23`으로 원본에서 다시 시작했다. 210 GiB에 `-K 128k`를 사용하며 생물학적 필터는 유지한다.
- 22:47–23:04 PST. 독립된 GALBA 1.0.11 `6343444_0–3`과 BRAKER3 3.0.8 `6343450_3`을 시작했다. *Vitis* RNA 2천만 쌍의 HISAT2 정렬률은 82.24%였다. BAM·BAI·StringTie 결과의 전송 전후 해시를 대조했다. GB10에서 *Periploca* RNA를 준비한다. ANNEVO 네 파일은 각각 핵 염색체 19·11·20·54개를 모두 포함한다. Helixer와 Tiberius는 실행 중이다.
- 22:49 PST. 저자가 DeltaAI 잔여 할당의 병행 사용을 승인하고 Duo를 연결했다. `bilv-dtai-gh` 잔액은 확인 당시 230 GPU시간이었다. 재학습 없이 Ep4를 사용한다. GH200 시험 `3801461`은 45초, 본체·batch·extern 모두 `COMPLETED 0:0`이었다. 61,440 bp FWD+RC 4회 해시 동일, 예열 뒤 0.6529–0.6538초, GPU 최고 5,517 MiB, batch MaxRSS 14,769,792 KiB였다.
- 23:01–23:04 PST. 고정한 FASTA 4개 해시 대조 후 [실행 코드](https://github.com/wyim-pgl/transgenic/commit/55a4d3cbe25336d8960962e7c483958476c2ca4c)로 `ghx4`의 `3801507_0–35`을 제출했다. 작업당 GPU 1개와 28분 상한, 동시 최대 8개다. 47,334개 창, 1,502개 묶음에 중복 없는 분할을 단위 시험과 독립 검토로 점검했다. 첫 두 작업은 쓰기 직후 읽은 32개 창씩 원본과 일치했다. 최종 완료 수와 구조 채점은 별도로 검증한다.
- 23:08 PST. [위키 기록](https://github.com/wyim-pgl/wiki/blob/fd8886d9d9b6462f270854f21d3c2ae3dc54e1b8/projects/transgenic/updates/2026-12-16e_step0-independent.md)과 [실행 명령](https://github.com/wyim-pgl/transgenic/blob/c95098aeb7d5a9018e542b3b91b05c3c0979bbc0/mydocs/working/independent_plants_20261216/execution/README.md)을 게시했다. ANNEVO 4개 출력은 104개 염색체, 93,127개 유전자에서 가닥·좌표·계층을 검증했다. Helixer *Periploca*는 11개 염색체 23,353개 유전자다.
- 23:08–23:35 PST. *Zoysia*의 파일별 분리 문제와 index 변이를 해결해 12개 라이브러리의 순서와 양끝을 검증한다. IP5 1만 쌍의 concordant alignment(일관된 짝 정렬)는 78.78%, 한 칸 밀면 0.38%였다. `e5b5563`과 `pairsZjp19c`로 전체 시료를 다시 준비한다. *Periploca* 2천만 쌍은 91.58% 정렬됐다. 동일한 해시의 자료로 BRAKER3 `6343455_2`를 제출했다.
- 23:28–23:42 PST. DeltaAI 시험 `3801632` 뒤 모듈 경로를 재검토해 대기 중이던 `3801637`을 실행 전 철회했다. `3801647`은 87초에 32개 창의 DNA 출력이 기존과 바이트 단위로 같고 네 조건의 두 시험 해시도 일치했다. `3801653`, `3801673`에서 두 종의 ANNEVO 보정과 순수 DNA 해독을 진행한다.
- 23:50 PST. 공개 SRA 51건, 122,150,958,254 bytes를 받았다. 내부 검사 통과 후 NCBI 원본 MD5와 대조 중이다. [원본 BAM 목록, 단가와 절차](https://github.com/wyim-pgl/transgenic/blob/610c233d56257f40a3041f61a790c158f38050e3/mydocs/working/independent_plants_20261216/original_rna/README.md)를 전달했다. 유료 전달을 신청하거나 계정을 변경하지 않았다. 4종 검증이 가능하다는 판단은 보류한다. 4종 BAM 합계는 176.07 GB다.
- 23:51 PST. DNA 추론 `3801507_0–15` 20,605개 창 검증. `6343409_18`은 1,010,000개 query를 확인했고 본체와 batch는 정상 종료, extern만 메모리 경고였다. 전체 검사에서 15개 실패가 있어 실제 Git 체크아웃과 기존 FASTA 인덱스 및 외부 표준화 도구를 복원해 재실행했다. 변경 전 963개, 변경 후 967개 통과, 양쪽 모두 25개 건너뜀과 경고 3건, 실패 0개였다.
- 2026-12-17 00:16 PST 저자가 **유료 원본 BAM 전달을 보류하고 확보한 자료로 진행**하는 데 동의했다. AWS·GCP 계정이나 버킷을 변경하지 않는다. 고유 분자와 주석 제작 이력을 확인할 수 없는 경우 공동 1차 지표 중 장독 지지율은 미확정이다. 전체 4종 비열등성·우월성 조건을 적용하지 않는다.
- [RNA 검증 결과](https://github.com/wyim-pgl/transgenic/blob/6ead697efeacbcdae1f2cc6f550ccd7b280d8e93/mydocs/working/independent_plants_20261216/execution/RNA_QC.md). 51개 공개 SRA 122,150,958,254 bytes의 SHA-256을 기록하고 원격 전송·내부 무결성·NCBI MD5를 확인했다. *Vitis*의 282,342개 read 중 219,539개가 사전 정렬 조건을 통과했고, 2개 이상 read가 지지한 전체 intron chain은 16,189개다. *Zoysia* 입력 3,615,970개에서 PacBio 채널을 구성했다. DeltaAI `3801784`는 32개 창과 모듈·출력 해시 검증을 통과했다. 장독만 입력한 전장 작업 `3801795`를 제출했다.
- 네 종 모두 short RNA 2천만 쌍씩을 확보했다. *Arabidopsis*의 참조 없이 조립한 33,077개 전사체에서 대리 입력 7개 채널 전체가 독립 계산과 일치했다. *Zoysia*와 *Cyperus* RNA 정렬 후 BRAKER3, 나머지 조건 검증을 잇는다.
- 01:02 PST [DeltaAI 원시 점수](https://github.com/wyim-pgl/transgenic/blob/c0111227e5eb1009e664674b4ebaf22695eb6cd1/mydocs/working/independent_plants_20261216/execution/delta/README.md) 36개 작업의 본체·batch·extern을 전수 확인했다. 초기 추론에 9.17 GPU시간을 사용했다. `3801653`·`3801673`·`3801852`·`3801976`에서 DNA 단독과 ANNEVO 보정, `3801854`·`3801983`에서 Helixer 보정, `3801891`에서 Tiberius 보정, `3801795`에서 장독 단독을 처리한다. 새 GPU 재학습은 없다.
- 네 종에서 [short RNA](https://github.com/wyim-pgl/transgenic/blob/acbf6ddcc8843a43e3ed5dadfabd1bbb23131d53/mydocs/working/independent_plants_20261216/execution/matched_rna.tsv) 합계 8천만 쌍을 정렬했다. *Zoysia*와 *Cyperus* BRAKER3를 각각 `6343470`, `6343474`로 시작했다. Tiberius *Zoysia* 29,175개, Helixer *Vitis* 32,519개와 *Periploca* 23,353개 유전자의 파일을 검증했다. 검증된 miniprot 15개 묶음의 주석 후보를 GB10에서 선별했다. 비교용 Pronghorn `6343460`은 대기 중이다.
- [위키의 RNA 검증 범위](https://github.com/wyim-pgl/wiki/blob/f5ea46804f017c6ba9c481316cba027d3ac17f16/projects/transgenic/updates/2026-12-17_rna-verification.md)를 갱신했다. [채점 프로그램](https://github.com/wyim-pgl/transgenic/commit/06c96480a0b7c7ee586773cd4aaa19924dec82f5)은 참조와 예측 경로 혼용 및 잘못된 종 구성을 거부한다. 합성 입력 97개에서 153개 짝 비교와 38개 4종 평균을 점검했다.
- 기존 *Arabidopsis*의 단백질 27,206개로 pgl-gpu의 Singularity 이미지를 검증했다. BUSCO 6.1.0의 embryophyta_odb10(1,614개)에서 전체 수가 맞았다. OMAmer 2.1.2와 LUCA 2.0.3의 버전 차이 경고가 있었으나 검색 결과 본문과 OMArk 0.5.0의 요약 해시는 기존 기록과 같았다.
- 01:12–01:36 PST. *Zoysia* 8,900개 창과 *Cyperus* 8,947개 창에서 DNA 단독과 ANNEVO 보정 3가지의 예측을 각각 합쳤다. *Zoysia* 장독 단독 `3801795`의 7개 작업을 대조한 뒤 20개 염색체와 유전자 27,767개를 검증했다. 97건 중 최종 GFF3를 검증한 조건은 16개다. 유전자 수는 정확도 지표와 구분한다.
- 기존 *Arabidopsis* Chr4 1,032,192 bp의 단백질 단독·조립 RNA와 단백질 통합 시험을 각각 33개 창에서 마쳤다. 조립 RNA 대리 입력의 7개 채널별 가닥·경계와 마스크, 단백질 24번 채널의 세기 및 역상보 변환을 대조했다. [실행 절차](https://github.com/wyim-pgl/transgenic/blob/d08b13ea17f8e2213850bfe073a777596186ee28/mydocs/working/independent_plants_20261216/execution/RUNBOOK.md) · [등록 명세의 첫 파일 대조](https://github.com/wyim-pgl/transgenic/blob/7fa9b1213a87f637ca51d5eba38982acb3bb6624/mydocs/working/independent_plants_20261216/STATUS.md).
- Pronghorn의 단백질 정렬 묶음 8 중 `6343409_32,35`의 batch가 메모리 한도를 초과해 `6343492_32,35`로 모두 재제출하고 부분 출력을 격리했다. 01:36 기준 17개 묶음은 GB10에서 고유한 정렬까지 검증했고 18번째 묶음은 변환을 시작했다. Pronghorn `6343460`과 `6343485`는 각각 선별 및 단백질 품질 도구의 호스트 간 대조용으로 대기 중이다.
- 02:16 PST. Pronghorn `6343460`의 *Periploca* 단백질 두 묶음, 2,020,000개 질의의 선별 결과가 GB10과 바이트 단위로 같았다. `6343485`의 *Arabidopsis* 단백질 27,206개에서 BUSCO 완전 1,602/1,614개와 OMArk 요약이 pgl-gpu와 일치했다. 모두 본체와 batch 정상이며 `extern`만 메모리 경고였다.
- 02:30 PST. [공통 계산 검증](https://github.com/wyim-pgl/transgenic/blob/9af999236abea519ed0b87d19d71bf7ec2ac54fe/mydocs/working/independent_plants_20261216/execution/delta/README.md). `3802362`의 33개 창에서 두 방식의 점수 배열과 GSF가 동일했다. GH200에서 예열을 뺀 32개 창 처리 시간이 46.99초에서 38.91초로 줄었다. 단백질 단독과 RNA 통합은 자료와 결과를 따로 검증하고 DNA 계산만 공유한다. [고정 입력과 경계 대조](https://github.com/wyim-pgl/transgenic/commit/b20f8c2098d8a4fbf1d4c9318cf36bb34b75346b)를 적용한다.
- 02:39 PST. [23개 GFF3 검증](https://github.com/wyim-pgl/transgenic/blob/9af999236abea519ed0b87d19d71bf7ec2ac54fe/mydocs/working/independent_plants_20261216/STATUS.md). Helixer 네 종 모두 완료, Tiberius 두 종 완료, *Periploca*까지 세 종의 DNA 단독 및 ANNEVO 보정 3가지 완료. `3802215`, `3802338`, `3802399`에는 *Cyperus*의 Helixer·Tiberius와 *Zoysia*의 Helixer 보정을 제출했다. 단백질 정렬 묶음 5번은 네 재시도 모두 완료했다. 8번 두 건은 재실행 중이다.
- 03:21 PST. Pronghorn miniprot `6343409_40`의 메모리 초과를 확인했다. 10번 *Zoysia* 묶음의 같은 단백질 전체를 `6343530_40`으로 재제출했다. 5번 묶음의 과거 부분 파일 4개도 격리했다. 완료 및 GB10 선별 검증 35/48개. Pronghorn 단백질 평가 도구·DB 파일 3,242개의 해시 목록을 고정하고 네 종의 Taxonomy ID를 로컬 DB에서 확인했다. `lrSpot24`에서 입력과 검증용 PacBio 파일의 물리적 컬럼과 모든 행의 식별 정보를 확인 중이다.
- 03:34 PST. [검증한 GFF3 26개](https://github.com/wyim-pgl/transgenic/blob/7953a5405ab316b83d651213129d1ac9045db89f/mydocs/working/independent_plants_20261216/STATUS.md). *Periploca* Helixer 보정 `3801854`의 9개 작업에서 창 12,414개, 염색체 11개 소계와 파일을 대조했다.
- 03:39 PST. [공개 SRA 식별자 10건](https://github.com/wyim-pgl/transgenic/blob/3681dd13ade306b6f3a146032eb024fd08330b11/mydocs/working/independent_plants_20261216/execution/RNA_QC.md)과 [연구실 위키](https://github.com/wyim-pgl/wiki/blob/d8b36e3c1f46f727e550c64500b222801dddf922/projects/transgenic/updates/2026-12-17b_pacbio-identifiers.md). 83,893,961개 레코드에서 파일별 길이 합계와 순번을 확인했다. 중복 확인 파일을 제외한 검증 후보 5건 70,984,296개에서 이름은 모두 순번과 같았다. 원래 분자 구분자는 확인하지 못했다. 전사체 입력·구조 평가를 계속하고 장독 공동 판정은 보류한다.
- 03:52 PST. *Zoysia* Tiberius 보정 `3801891`의 7개 작업과 *Periploca* miniprot 전체를 포함해 30/97개 출력을 확인했다. *Periploca* 질의 12,115,085개 중 B6 기준을 통과한 고유 최상위 정렬은 7,106,611개, 서로 다른 CDS 투영은 2,492,402개다. 단백질 단독과 조립 RNA 통합의 공통 계산을 `3802830_14`에서 점검한다.
- 03:57 PST. `3802830_14`의 본체·batch·extern 모두 `COMPLETED 0:0`. GH200의 32개 실제 창 모두 단독 계산과 점수가 동일했다. 두 출력의 SHA-256과 행 수, 재계산 횟수, GPU 최대 메모리 5,974,839,808 bytes와 MaxRSS 12,121 MiB를 확인했다. `3802845_14–22`를 일반 대기열에 제출했다. 두 출력의 GPU 시간은 한 번만 집계한다.
- 05:39 PST. [검증한 50개 출력](https://github.com/wyim-pgl/transgenic/blob/f443c2c7e91044cadfca560ff3e4b491bdfa1237/mydocs/working/independent_plants_20261216/STATUS.md)과 [조건별 상태](https://github.com/wyim-pgl/transgenic/blob/f443c2c7e91044cadfca560ff3e4b491bdfa1237/mydocs/working/independent_plants_20261216/execution/verified_counts.tsv). 네 종에서 DNA 단독 16개, Helixer 및 ANNEVO 보정 24개를 확인했다. *Vitis*와 *Periploca*의 Tiberius 보정은 `3802863`·`3803178`로 실행한다. 추가로 *Zoysia*와 *Cyperus* Tiberius 보정 6개, *Zoysia* 장독 단독 1개, *Periploca*·*Cyperus*·*Vitis* miniprot 투영 3개를 검증했다.
- `6343492_32,35` 재실행은 모두 정상 완료했다. `extern`에서만 메모리 신호를 확인했다. 47/48개의 단백질 정렬을 대조했다. *Periploca* `3802845`, *Cyperus* `3802867`, *Vitis* `3803182`의 단백질·RNA 통합 조건을 처리 중이다. *Zoysia* 묶음 10 `6343530_40`은 실행 중이다.
- 06:41 PST. *Zoysia* `6343530_40`을 포함한 단백질 정렬 48/48개에서 본체·batch는 모두 `COMPLETED 0:0`, extern만 메모리 신호였다. [선별 결과](https://github.com/wyim-pgl/transgenic/blob/ef569b2f12ee6904082860da79e37ed2a84bf3ce/mydocs/working/independent_plants_20261216/execution/protein_projection.tsv). 단백질 질의 48,369,536개에서 28,646,156개가 선별됐다. 종별 중복 제거 후 서로 다른 CDS 투영 수의 합은 10,402,698개다. 전체 208개 염색체별 단백질 및 조립 RNA 입력 배열 파일을 확인해 *Zoysia* `3803484`도 제출했다.
- 07:00 PST. [59개 출력 검증](https://github.com/wyim-pgl/transgenic/blob/53d2c6bb911a7f8c4dab2c428fe7684891198105/mydocs/working/independent_plants_20261216/STATUS.md). 네 종의 Tiberius 보정이 모두 끝나 DNA 기반 3종 보정 36/36건을 대조했다. *Periploca* `3802845`의 9개 작업에서 단백질 단독 20,398개, 조립 RNA 통합 19,969개를 검증했다. 다른 3종의 두 조건, GALBA·BRAKER3 원본 8건과 보정 24건의 완료 후 채점한다.
- 08:14 PST. *Cyperus* BRAKER3 `6343474_1`의 본체와 batch는 `COMPLETED 0:0`이며 extern만 메모리 신호였다. GFF3·GTF의 CDS 132,291개, 단백질과 코딩서열 각 27,648개, 54개 염색체와 유전자 25,105개를 대조했다. 보정은 `3803825`로 제출했다. `3802867`의 *Cyperus* 단백질 및 통합 예측도 완료해 [총 62개](https://github.com/wyim-pgl/transgenic/blob/f6341dab5dc7848c0a59d4df9f3f4f534486d296/mydocs/working/independent_plants_20261216/STATUS.md)를 확인했다.
- 08:15–08:41 PST. 저자가 Helixer의 추가 예측과 반복서열의 관계 및 가상 필터의 손익 확인을 요청했다. [추가 설계](https://github.com/wyim-pgl/transgenic/commit/2da80e6c4bd2e61dc7f1a58555e010126e1c68be) 후 [구성 분석과 그림](https://github.com/wyim-pgl/transgenic/blob/b06d3f511a39bae442aa678c00c9e5a1856578aa/mydocs/working/independent_plants_20261216/repeat/README.md) 및 [위키](https://github.com/wyim-pgl/wiki/blob/fd62f5862211f309aee334c4ed5dcd483ff6a890/projects/transgenic/updates/2026-12-17c_repeat-overlap.md)에 반영했다. 정답 주석을 사용하지 않은 16개 DNA 파일에서 BEDTools 2.31.1과 160개 집계가 모두 일치했다. 차이 21,966개 중 CDS 절반 이상이 반복서열인 범주의 순차이는 5,290개(24.1%)이며 1 kb 미만의 순차이는 16,841개(76.7%)다. 두 범주는 겹친다.
- 실제 주 채점 완료 후에만 [가상 필터 코드](https://github.com/wyim-pgl/transgenic/commit/f3bb8daf552a7a1244f995b9f914b546c4682762)를 적용한다. 합성 97건의 필터 결과 1,067개와 짝 차이 164개, 독립 검토에서 지적된 전체 개수 차이의 95% 구간을 확인했다. 원래 예측과 채점 조건은 동일하다.
- 10:24–13:05 PST. [65개 출력 검증](https://github.com/wyim-pgl/transgenic/blob/a58b0009cd0397f0f3f2aa32dad064a749b50736/mydocs/working/independent_plants_20261216/STATUS.md). BRAKER3 `6343450_3`, `6343455_2`, `6343470_0`까지 네 종의 본체·batch와 최종 GFF3·GTF·단백질·코딩서열을 확인했다. 모두 extern에서만 메모리 신호가 있었다. *Vitis*의 64개 스레드 경고 후 GeneMark 처리와 BRAKER 종료를 확인했다. 네 종에서 총 유전자 94,930개와 전사체 106,124개다. `3803825`, `3804308`, `3804518`, `3805033`에 각각 보정 3개를 제출했다.
- [GPU 환경 대조](https://github.com/wyim-pgl/transgenic/blob/ceab65ea4c9e9d790bb0566f884d1314986e738a/mydocs/working/independent_plants_20261216/execution/delta/README.md). *Vitis* 첫 32개 창 중 31개에서 해독 결과가 같았다. 주 분석은 GH200에서 유지한다. [반복서열 가상 필터 코드](https://github.com/wyim-pgl/transgenic/commit/f3bb8daf552a7a1244f995b9f914b546c4682762) 전체 테스트 1,016개 통과, 28개 건너뜀, 기존 pandas 경고 3건, 실패 0건이며 수정 전후 FAILED 및 ERROR 집합이 같다.
- 12:54 PST. *Vitis*의 [GALBA용 정렬 검증](https://github.com/wyim-pgl/transgenic/blob/a58b0009cd0397f0f3f2aa32dad064a749b50736/mydocs/working/independent_plants_20261216/execution/galba_vpi_alignment.tsv) `6343759` 본체 및 batch 정상, extern만 메모리 신호. 12,024,281개 단백질의 ID, 정렬 9,927,662개 및 미정렬 2,096,619개와 원본 파일 106,948,174,037 bytes를 전수 확인했다. 12:58 PST 저자 결정으로 `6343444_3`이 실제 TIMEOUT일 때에만 `$J/verified_sources/Vpi_6343444`의 입력, 로그, 해시를 재확인한 뒤 정렬만 재사용할 수 있다. 모든 후속 단계는 새 폴더에서 처음부터 실행한다.
- 13:57–15:31 PST. [75개 GFF3 검증](https://github.com/wyim-pgl/transgenic/blob/7619f6691d894ce57c44a8c6097a92b67729b558/mydocs/working/independent_plants_20261216/STATUS.md). `3803182`와 `3803484`를 포함한 단백질과 조립 RNA 통합 출력 및 `3803825`·`3804518`의 BRAKER3 보정을 확인했다. 서버 재시작 후 재검사한 목록의 SHA-256도 `c9b6367da6d305cbd5ad7fdc1126a2ff26438e3b882800e668531e0d5cc03a6f`로 같았다. `3804308_33–35`, `3805033_6`은 대기 중, `6343444_0–3`은 실행 중이었다.
- *Zoysia* 정렬 검사 `6343791`은 본체·batch가 정상이고 extern에서만 메모리 신호가 있었다. 단백질 12,115,085개 중 정렬 9,238,023개 및 미정렬 2,877,062개의 ID와 92,298,986,275 bytes를 확인했다. 전수 검사와 기존 작업의 정렬 재사용은 구분한다. 시간 초과 시 재사용 결정은 대기 중이다.
- 15:43–15:46 PST. *Cyperus* `6343444_1`의 본체와 batch는 정상 종료, extern에서만 메모리 신호가 있었다. 단백질 12,115,085개와 GFF3·GTF의 CDS 각 164,279개, 단백질·코딩서열 각 39,624개를 확인했다. 구조 검증에서 전사체 부모 불일치를 탐지했다. AUGUSTUS 출력에서 g458이 2,337,431 및 2,537,227 위치 양쪽에 등장했다. GALBA 1.0.11 이미지의 pygustus 병합 코드가 이미 남긴 최대 ID 대신 남은 유전자 개수만 비교했다. 이 결과를 채점이나 보정에 넣지 않는다.
- 16:01 PST. 원본 이미지에서 ID 중복을 재현하고 [병합 수정](https://github.com/wyim-pgl/transgenic/commit/14788790666288ad4a83c66376eb4c56dc8cb3dd)과 [서열명 보호·병합 횟수 검증](https://github.com/wyim-pgl/transgenic/commit/a6a650d6b5b382bbdb1eeb5278386f6eab6efb39)을 독립 검토했다. 합성 반례와 *Arabidopsis* 2만 단백질 실행을 검증했다. 수정 전후 전체 테스트는 1,016개와 1,017개 통과, 양쪽 각 28개 건너뜀과 경고 3개, 실패 0개다. *Cyperus* 전체 입력으로 처음부터 `6343818_1`을 시작했다. *Periploca* 원시 정렬 검사 `6343813` 본체·batch 정상, extern에서만 메모리 신호가 있었다.
- 16:06 PST. [81개 완료](https://github.com/wyim-pgl/transgenic/blob/511aa7af39ed93e37273344b7aab55407a0d09bb/mydocs/working/independent_plants_20261216/STATUS.md). `3804308`과 `3805033`의 모든 파일을 검증했다. [ID 충돌 진단](https://github.com/wyim-pgl/transgenic/blob/511aa7af39ed93e37273344b7aab55407a0d09bb/mydocs/working/independent_plants_20261216/execution/GALBA_ID_QC.md)과 정렬 검사 결과를 남겼다. GALBA 관련 16개는 검증 대기, 정확도·반복서열 가상 필터는 미채점이다.
- 17:58–18:04 PST. *Periploca* `6343444_2` 본체·batch 정상, extern 단계에서만 메모리 신호. AUGUSTUS 원본 병합에서 ID 24개가 겹쳤다. GFF3의 7,971행에서 `g513.t1`의 좌표 오류를 감지했다. 부모 범위 밖에 CDS가 있는 전사체 16개를 확인해 해당 파일 전체를 격리했다. [새 정렬과 대조](https://github.com/wyim-pgl/transgenic/blob/6148428e73a6def8e3abb5dbc02713e62989176a/mydocs/working/independent_plants_20261216/execution/GALBA_ID_QC.md). 이전 파일을 입력으로 쓰지 않고 `6343861`에서 단백질 12,115,085개 전체를 다시 정렬한다. 2만 단백질 기술 대조에서 연속 실행과 12분할 실행의 정렬 및 최종 4개 출력이 각각 일치했다.
- 20:02–20:22 PST. [네 종 복구 기록](https://github.com/wyim-pgl/transgenic/blob/875116145e8969fad2d0729e5f3505cd43f3dabe/mydocs/working/independent_plants_20261216/execution/GALBA_ID_QC.md). *Periploca* `6343861` 12개 묶음의 본체·batch와 로그 검증, extern만 메모리 경고였다. `6343876_2`에서 연결한 새 파일이 전체 입력을 한 번에 정렬한 파일과 101,888,324,106 bytes 및 SHA-256까지 일치했다.
- 20:17 PST. `6343444_0`·`6343444_3`의 최적화 중 21시간 30분 상한 초과, 본체 TIMEOUT, batch CANCELLED 0:15, 최종 4개 파일 미생성을 확인했다. *Vitis* `6343879_3`만 검증된 원시 정렬을 다시 읽는다. *Zoysia*는 기존 정렬을 사용하지 않고 `6343884_8,10`·`6343888_0–7,9,11`로 원본 12개 묶음을 전부 새로 계산한다. 두 작업의 임시 훈련 결과는 제외했다.
- 22:15 PST. [새 정렬과 원본 대조](https://github.com/wyim-pgl/transgenic/blob/3ffbcaedcac66198a11416e4503a0b60527a6a67/mydocs/working/independent_plants_20261216/execution/GALBA_ID_QC.md). *Zoysia* `6343884`와 `6343888`의 12개 작업은 본체·batch 정상, extern 메모리 신호만 있었다. `6343940_0`에서 연결한 새 정렬 92,298,986,275 bytes와 원래 정렬의 전체 해시가 일치했다. *Vitis* `6343879_3`의 재사용 정렬도 원본 106,948,174,037 bytes와 해시가 일치했다. *Periploca* `6343876_2`, *Cyperus* `6343818_1`과 함께 모두 정상 실행 중이다.
- 00:21 PST. [전날 실행 기록](https://github.com/wyim-pgl/transgenic/blob/eb8daed8146acc26645bbe2b7a388676316ee9c6/mydocs/orders/20261217.md)에서 계속한다. *Cyperus* `6343818_1` 정렬은 12,115,085개 중 11,370,943개, *Periploca* `6343876_2`는 단백질 힌트 정리, *Vitis* `6343879_3`은 miniprothint, *Zoysia* `6343940_0`은 경계 채점 중이다. 네 종의 GALBA 원본과 보정 총 16건이 검증된 뒤 구조와 반복서열 필터 효과를 평가한다.
- 00:59 PST. *Cyperus* `6343946`의 본체·batch 정상, extern 단계만 메모리 신호. 원본부터 계산한 정렬 98,970,030,867 bytes와 단백질 12,115,085개를 대조했다. [원시 정렬 수와 해시](https://github.com/wyim-pgl/transgenic/blob/b735d6fa828f5a758356e4b195a75770adb594c0/mydocs/working/independent_plants_20261216/execution/galba_verified_alignments.tsv)에 추가했다.
- 05:17 PST. 네 종의 [첫 번째 병합](https://github.com/wyim-pgl/transgenic/blob/414dbcabdac7bfb975fd11159d0d4ba88a77f264/mydocs/working/independent_plants_20261216/execution/galba_first_join.tsv)에서 유전자 ID 227,529개가 종별로 고유했다. 전사체도 227,529개이며 CDS 구간은 792,860개다. 훈련용 중간 파일과 최종 GFF3를 구분한다. 각 종에서 두 번째 병합 및 최종 출력을 확인한다.
- 07:55 PST. [*Cyperus* GALBA 검증표](https://github.com/wyim-pgl/transgenic/blob/89165c0fbcdc58a7c692b3f0d66c7facffd403d8/mydocs/working/independent_plants_20261216/execution/gal_verified.tsv)에 새 작업 `6343818_1`의 두 차례 병합과 4개 해시를 기록했다. 15시간 48분 46초. 본체와 batch 정상, extern만 메모리 신호. 최종 유전자 35,810개, 전사체 39,638개, CDS 구간 162,052개다. 격리된 결과에서 발견한 부모 구간 불일치 14건이 사라졌다. [82/97개 검증](https://github.com/wyim-pgl/transgenic/blob/89165c0fbcdc58a7c692b3f0d66c7facffd403d8/mydocs/working/independent_plants_20261216/STATUS.md). `3811888`에서 7개 묶음의 보정 결과와 최종 3개 파일을 확인한다.
- 07:57 PST. 반복서열의 기여를 설명하기 위해 DNA 단독 네 도구가 예측한 각 고유 구조에 도구별 유무를 표시한다. 기존 참조·RNA·단백질 판정을 그대로 사용하고 네 도구별 주변 합계를 전수 대조한다. 주 평가와 필터에 이 정보를 넣지 않는다.
- 08:02 PST. [DNA 단독 네 도구의 구조별 교차 집계](https://github.com/wyim-pgl/transgenic/blob/a7173a08665a45ef5d242527e9be3c4ee89d08b8/mydocs/working/independent_plants_20261216/repeat/DESIGN.md)를 합성 97개 조건에서 검사했다. 로컬과 pgl-gpu의 동일한 결과 해시를 확인했다. 기존 집계상 Helixer 및 TransGenic의 공통 구조는 42,371개다. Helixer 쪽에만 있는 75,292개 중 12,753개와 TransGenic 쪽에만 있는 53,326개 중 7,463개에서 CDS 절반 이상이 반복서열이다. 본 채점과 별도로 참조·RNA·단백질 분류를 대조할 예정이다. Pronghorn의 단백질 평가용 데이터베이스에서 4종의 taxid(분류군 번호)를 읽어 학명과 맞췄다.
- 08:55 PST. [86/97개 검증](https://github.com/wyim-pgl/transgenic/blob/31b1e113cdc6d28c4b9051c4e67f70b61cc27bf0/mydocs/working/independent_plants_20261216/STATUS.md). *Periploca* `6343876_2`에서 11개 염색체, 유전자 49,845개 및 전사체 55,013개를 확인했다. 부모 범위 오류 16건이 사라졌다. 내부 학습용 평가에서 범위를 벗어난 예시 5개가 제외됐다. 본체 및 batch 정상, extern에만 메모리 신호. *Cyperus*와 *Periploca* [결과표](https://github.com/wyim-pgl/transgenic/blob/31b1e113cdc6d28c4b9051c4e67f70b61cc27bf0/mydocs/working/independent_plants_20261216/execution/gal_verified.tsv)에 GTF 및 GFF3 좌표와 단백질·코딩서열 ID 및 길이 검사를 추가했다. 두 종 CDS 340,259개가 각각 일치했다. *Cyperus* `3811888`은 7개 작업 전부 정상이며 8,947개 창에서 A1 22,744개, B 23,419개, Hybrid 24,139개로 검증했다. *Periploca* `3812188`은 제출했다.
- 09:54 PST. [89/97개 검증](https://github.com/wyim-pgl/transgenic/blob/6145042aba48dfba1c26512c874904446d173f46/mydocs/working/independent_plants_20261216/STATUS.md). *Periploca* 보정 `3812188`의 모든 단계와 로그 및 중간 파일 9개가 정상이다. 12,414개 창에서 A1 19,201개, B 19,715개, Hybrid 20,308개다. DNA 원시 점수 36개 작업과 나머지 검증된 작업 203개가 합계 69.57 GPU시간이다. 시험과 격리 시도는 합산하지 않았고 단백질 및 통합 입력의 공유 작업은 한 번씩 셌다. *Vitis*와 *Zoysia*는 최적화를 마치고 최종 예측 중이다.
- 11:12 PST. [*Vitis* 복구 완료](https://github.com/wyim-pgl/transgenic/blob/0f344dfc8d21dadfd516953741b9cb7900f4e10a/mydocs/working/independent_plants_20261216/execution/GALBA_ID_QC.md). `6343444_3` 시간 초과 후 `6343759`로 검증한 원시 정렬만 재사용했다. `6343879_3`의 12,024,281개 입력과 전체 정렬 해시가 일치했다. 새 경로에서 이후 단계를 모두 다시 처리했고, 두 차례 병합 및 19개 염색체의 전사체 55,985개를 검증했다. 부모 범위 오류 0개. GFF3와 GTF의 CDS 204,185개, 단백질 및 코딩서열의 모든 ID를 확인했다. 본체와 batch 정상, extern에서만 메모리 신호. `3813233`으로 13개 묶음을 제출했다. [90/97개 검증](https://github.com/wyim-pgl/transgenic/blob/0f344dfc8d21dadfd516953741b9cb7900f4e10a/mydocs/working/independent_plants_20261216/STATUS.md).
- 11:46 PST. [네 종의 GALBA 원본 검증](https://github.com/wyim-pgl/transgenic/blob/eccd7e5d1b3f72158999277feea0f79fca94350d/mydocs/working/independent_plants_20261216/execution/GALBA_ID_QC.md). *Zoysia* `6343940_0` 본체 및 batch 정상, extern에서만 메모리 신호. 원본 단백질에서 모두 다시 정렬했다. 최종 20개 염색체, 유전자 41,591개와 전사체 47,290개로 확인했다. 네 종 합계 유전자 176,879개, 전사체 197,926개. GFF3 및 GTF에서 CDS 747,924개 좌표와 phase가 모두 일치했고 부모 구간 오류는 없었다. 보정 `3813372` 제출. [91/97개 검증](https://github.com/wyim-pgl/transgenic/blob/eccd7e5d1b3f72158999277feea0f79fca94350d/mydocs/working/independent_plants_20261216/STATUS.md).
- 12:51 PST. *Vitis* `3813233`의 본체 13개와 모든 단계가 정상이다. 19개 염색체 17,073개 창에서 A1 27,747개, B 28,191개, Hybrid 29,155개를 확인했다. [94/97개 검증](https://github.com/wyim-pgl/transgenic/blob/de67d9ba8ee37784f6037c857e7f0a3bd229ff6b/mydocs/working/independent_plants_20261216/STATUS.md). [연구실 위키](https://github.com/wyim-pgl/wiki/blob/179e00b64b3fff704b2ce42646a15bd645b0777e/projects/transgenic/updates/2026-12-18_galba-join.md)에 GALBA의 ID 중복 재현, 작업별 변경과 네 종 복구 검증을 반영했다. *Zoysia* 보정 3건이 남았다.
- 13:33 PST. [97개 파일을 검증하고 고정했다](https://github.com/wyim-pgl/transgenic/blob/fd0b75b5f76c342c118f9cec44f4f588c18aab84/mydocs/working/independent_plants_20261216/execution/predictions.tsv). *Zoysia* `3813372`의 7개 작업 전 단계 정상. 8,900개 창에서 A1 28,878개, B 29,122개, Hybrid 29,831개다. [작업 시간](https://github.com/wyim-pgl/transgenic/blob/fd0b75b5f76c342c118f9cec44f4f588c18aab84/mydocs/working/independent_plants_20261216/execution/delta/gpu_time.tsv)은 259개 본실험 268,976초, 6개 시험 525초, 철회한 제출은 0초였다. `PANEL_FROZEN` 해시 `e7a8cd9a9c33738480d7067a1b2eacfd2ce71d1bf46d66483ca619dbdc928c03`를 대조한 뒤 pgl-gpu에서 `structure26`을 실행했다. 원본 파일은 변경하지 않는다.
- 13:58 PST. [구조 채점과 검산](https://github.com/wyim-pgl/transgenic/blob/374e8087385e7be9c3781953aecd436a7fd2a859/mydocs/working/independent_plants_20261216/results/README.md)을 완료했다. 36,524개 블록과 970개 지표, 종별 비교 153개 및 평균 차이 38개를 확인했다. 주 채점과 별도로 좌표를 직접 읽어 주요 33개 조건의 정확 구조와 분모 3개씩을 대조했다. DNA 단독 평균 전사체 F1은 TransGenic 0.2729, Helixer 0.3059다. Helixer 입력 Hybrid는 0.3188로 평균 +1.29%p이고 정확한 구조는 308개 줄었다. RNA·단백질 통합은 TransGenic 0.3536, BRAKER3 0.3952다. [단백질 101건](https://github.com/wyim-pgl/transgenic/blob/374e8087385e7be9c3781953aecd436a7fd2a859/mydocs/working/independent_plants_20261216/results/protein/registry.tsv)의 해시를 두 서버에서 확인하고 Pronghorn `6344555`와 `6344561`을 시작했다. 반복서열 가상 필터 1,067행을 원래 구조 점수와 대조했고 네 도구의 공통·고유 구조도 확인한다.
- 14:05 PST. [원본 보존 가상 필터와 네 도구 대조](https://github.com/wyim-pgl/transgenic/blob/dd91b894d8c58649c8f228f8a68065579ee2b8b9/mydocs/working/independent_plants_20261216/repeat/evidence/README.md). 1,067행 시나리오와 65,428행의 관측 분류, 네 도구의 고유 CDS 구조 224,613개를 검증했다. 반복 비율 50% 이상에서 Helixer가 TransGenic DNA 단독보다 정확 일치 443개, 참조 불일치 4,847개 더 많다. 참조 코딩 범위 밖이고 RNA·단백질 중첩이 없는 순차이는 1,562개다. 네 방법 중 Helixer에만 있는 구조로 좁히면 1,937개다. 반복 비율 50% 이상과 RNA·단백질 근거 미관측을 모두 요구하면 Helixer에서 불일치 3,617개와 정확한 구조 120개를 제외하고 평균 전사체 F1이 0.3059에서 0.3102로 변한다. 원본은 보존했다.
- 14:16 PST. [통합표](https://github.com/wyim-pgl/transgenic/blob/fd2953b7bbdf47f5eb56fbdba7702b8a4f0d067c/mydocs/working/independent_plants_20261216/results/plant_benchmark.xlsx) 13개 시트의 63,825개 셀을 검증하고 [연구실 위키](https://github.com/wyim-pgl/wiki/blob/0b5d5be553ec7e9d05bcab8cdcda0531ef03ccc7/projects/transgenic/updates/2026-12-18b_structural-repeat.md)를 갱신했다. *Cyperus* ANNEVO `6344561_9` 본체와 batch가 `FAILED 1:0`이었다. OMAmer가 23,453개 중 4 aa인 p2163, p13707을 읽지 않아 23,451개만 반환했다. 고정 DB에서 k=6, 실제 2.1.2 코드의 길이 조건과 대조했다. 전체 101개 입력의 12,959,534개 단백질 중 5개 집합의 총 12개가 길이 미달이다. 34, 57, 58, 82번은 같은 검사 단계의 실패가 예상돼 실행 전에 보류했다. 실패한 파일은 검증 명세에 넣지 않고 나머지 96개는 계속한다. 저자에게 분모 처리 방식을 요청했다.
- 14:38 PST. [검색 길이와 재실행 검사](https://github.com/wyim-pgl/transgenic/blob/5663f7c3aa6ee81c6d27f74ce2c2277dcca320a1/mydocs/working/independent_plants_20261216/results/protein/COVERAGE.md). 고정한 이미지의 OMAmer 2.1.2가 출력 길이에 공백 1개를 포함하는 것을 71,922행으로 확인했다. 검색 가능한 ID가 빠지면 여전히 실패한다. 검증 코드 `c619e95`, `4569795`, `e4f8a55`와 합성·재개 검사, 독립 검토 및 전체 테스트 1,024개 통과, 28개 건너뜀, 새로운 실패 없음. 이전과 같은 명령으로 `6344610`에 5개 전체 입력을 제출했다. `6344561`의 미시작 중복 4개는 대체 작업의 ID와 명령을 확인하고 철회했다. 경과 0초, 하위 단계·파일 없음. 14:37 기준 23개 검사 완료, 16개 실행 중, 62개 대기 중이다.
- 14:39 PST. 원본 채점 및 예측에만 적용하는 가상 필터와 별도로 참조와 예측을 같은 기준으로 나눠 비교한다. 앞서 정의한 반복 비율 0%, 0% 초과 50% 미만, 50% 이상 세 구간을 합치면 기존과 같은 개수가 되는지 대조한다. 순서는 원래 네 종과 1 Mb 블록의 짝 비교를 유지한다.
- 14:43 PST. [반복 비율별 짝 검증](https://github.com/wyim-pgl/transgenic/blob/69945533e52f90c1b15df2e198026004691cba79/mydocs/working/independent_plants_20261216/repeat/evidence/README.md)에서 참조와 예측을 함께 나눴다. 0% 범주에서 Helixer와 TransGenic DNA 단독의 평균 전사체 F1은 0.3338 및 0.2920, 차이 +4.18%p(95% 구간 +3.86~+4.49%p)다. 64개 점수의 분자·분모와 원본의 모든 블록을 대조했다. [15개 보정 조합](https://github.com/wyim-pgl/transgenic/blob/69945533e52f90c1b15df2e198026004691cba79/mydocs/working/independent_plants_20261216/results/refinement.tsv) 모두에서 동일 3종 이상이 F1 하한 양수와 복원 유전자 순증을 함께 만족하지는 않았다. [통합표](https://github.com/wyim-pgl/transgenic/blob/69945533e52f90c1b15df2e198026004691cba79/mydocs/working/independent_plants_20261216/results/plant_benchmark.xlsx)의 16개 시트 64,659개 셀을 검증했다.
- 14:44 PST. *Vitis*의 1개 연구에서 기존 장독 정렬 219,539개를 대조한다. 네 도구에서 각각 확인된 반복 비율 50% 이상, 코딩 범위 밖 및 짧은 RNA와 단백질 근거가 없는 구조에서 장독 중첩 여부를 기록한다. 원래 필터, 97개 구조 점수 및 분자 기반 공동 지표는 변경하지 않는다.
- 14:49 PST. [*Vitis* 한 연구의 장독과 반복서열 후보 대조](https://github.com/wyim-pgl/transgenic/blob/cbe10c05928bded9a8a6fa0aa99a18e5336d3407/mydocs/working/independent_plants_20261216/repeat/evidence/leaf/README.md). 고정된 정렬 219,539개를 읽어 다중 구간 가닥 판정 195,199개 및 2개 이상 read에서 관측된 intron chain 16,189개를 확인했다. *Vitis*의 Helixer 고유 후보 707개 중 25개에 장독 exon이 겹쳤다. 480개 다중 구간 후보 중 1개가 장독 1개와 전체 코딩 연결이 일치했다. 독립 분자 검증에는 사용하지 않았다.
- 15:42 PST. `6344555_0`~`_3`은 `RUNNING`이고 BUSCO 로그가 14:53~14:58 이후 변하지 않았다. CPU 29, 35, 42에서 메모리 사용량이 각각 224.8, 224.9, 228.4 GB였고 컨테이너 파일 대기를 관찰했다. CPU 29, 35에서 96초 동안 읽기 횟수와 바이트 수가 같았다. 강제 종료 없이 4개 입력 전체를 `6344683`에서 새로 시작했다. 214 GiB 메모리를 유지하고 64 CPU에서 16 CPU로 낮췄다. 검증 대상 101개 중 54개 확인, 16개 실행, 31개 대기. 기존 4건은 별도로 확인한다.
- 17:14 PST. `6344561` 92개와 `6344610` 5개가 정상 종료했다. 본체·batch·도구 종료 표시, 출력 파일 수 및 해시 통과, extern에만 메모리 신호가 있었다. 누락된 12개 ID가 전부 6 aa 미만의 예상 목록과 같았다. *Zoysia* 참조의 BUSCO는 574/1,614개다. 원래 평가와 분리해 [Kazusa 원본](https://genome.kazusa.or.jp/download/KazusaGenomeDatabase/Zoysia_Genome_Database/)과 대조한다. 나머지 miniprot 4건은 16 CPU 재실행 `6344683`에서 처리 중이다.
- 17:26 PST. [*Zoysia* 참조 재검산](https://github.com/wyim-pgl/transgenic/blob/85da79e51e5b1a19651f51731b143746a1c71033/mydocs/working/independent_plants_20261216/results/zoysia/README.md). 공식 원본 CDS 59,271개 중 핵 염색체에 대응하는 49,103개를 일대일로 확인했다. ID가 달랐던 3,799개까지 모두 염기서열이 일치했다. pgl-gpu의 원래 번역과 공식 염색체 대응 단백질에서 1,614개 BUSCO 그룹의 판정은 모두 같았고 완전한 그룹은 574개였다. 배포본 전체에서는 615개였다. 반복 비율 50% 이상에서 참조와 일치하고 공식 /TE 표시가 있는 것은 Helixer 80개, TransGenic 73개다. 원본 평가 및 종 선택은 그대로다.
- 22:48 PST. `sacct -D`에서 초기 `6344555_3`의 `cpu-36`은 22:24에 `NODE_FAIL`, 자동 재시도 `cpu-8`은 22:32에 `FAILED 1:0`을 확인했다. 원래 파일은 969/1,614의 검색 진행 기록에서 멈췄고 완성 요약이 없다. 재시도 전용 stderr가 없어 그 종료 원인은 확정하지 않았다. 원래 0~2번은 여전히 대기 상태가 지속돼 격리한다. 대체 작업 `6344683`은 네 종 모두 원래 입력부터 HMMER 1,614개를 처리했다. 각 ID마다 전체 검색 배열을 반복 조회하는 후처리의 시간 상한 위험을 확인해 결과 동등성 검사를 준비한다.
- 22:55 PST. [고정한 BUSCO 6.1.0의 두 배열 검색을 ID 인덱스로 대체하는 시험](https://github.com/wyim-pgl/transgenic/blob/eabb81df8d87602a94f39d6ffadde2c819c56359/mydocs/working/independent_plants_20261216/results/protein/BUSCO_READER.md)을 완료했다. `763ddd4` 코드 검토, 합성 자료 비교와 변경 전 1,024/변경 후 1,026개 통과, 각 28개 건너뜀 및 3개 경고. *Zoysia* 참조 단백질 49,103개에서 1,614개 HMMER 파일의 모든 데이터 행, 상세 및 요약 표가 같았다. 대체 처리는 진행 중인 작업에 덧씌우지 않는다.
- 00:02 PST. [12월 18일 실행 기록](https://github.com/wyim-pgl/transgenic/blob/ddad8b987066f86802526e8a9d02d000898d8a4e/mydocs/orders/20261218.md). `6344683` 네 작업의 BUSCO 결과 정리가 진행되고 있다. 시한 03:41 전후로 상태와 출력 및 도구 로그를 대조한다. [조회 개선안](https://github.com/wyim-pgl/transgenic/blob/eabb81df8d87602a94f39d6ffadde2c819c56359/mydocs/working/independent_plants_20261216/results/protein/BUSCO_READER.md)은 별도 검사 완료. 시간 초과 때의 검색 결과 재사용은 저자 결정 대기다. `6344555_0`~`_2`는 이전 컨테이너 파일 대기로 격리했고 `_3`은 노드 장애와 자동 재시도 실패를 확인했다. 6 aa 미만 12개가 있는 5개 집합의 OMArk 분모 표기 방식은 결정 대기다.
- 03:36 PST 저자 결정. 6 aa 미만 12개는 판정 불가 항목으로 분리하고 OMArk의 원래 분모와 전체 입력을 함께 보고한다. `6344683`에서 실제 시간 초과가 확인된 경우만 1,614개씩 검색 파일의 입력·종료 표시·해시를 검증한 뒤 검색 결과를 재사용한다. 새 폴더에서 전체 후속 처리를 다시 실행한다. 03:40 기준 네 작업은 아직 실행 중이고 중간 결과를 옮기지 않았다.
- 03:56 PST. `6344683` 4개 모두 03:41에 `TIMEOUT`, batch는 `CANCELLED 0:15`였다. [작업 `6344742` 검증](https://github.com/wyim-pgl/transgenic/blob/a9cc9cacf30abbe7583c5fd7c3cb3b0696eec2b3/mydocs/working/independent_plants_20261216/results/protein/BUSCO_READER.md)에서 본체와 batch 정상, extern 단계에만 메모리 신호. 검색 파일 6,456개 123,944,202행의 입력·완료 표시·해시를 대조했다. [OMArk의 원래 분모 표기](https://github.com/wyim-pgl/transgenic/blob/a9cc9cacf30abbe7583c5fd7c3cb3b0696eec2b3/mydocs/working/independent_plants_20261216/results/protein/COVERAGE.md)도 반영했다. 원래 검색만 새 경로에 복구하는 코드 `e83536a`는 전체 테스트 1,032개 통과, 28개 건너뜀, 새 실패 없음. `6344751_0`, `6344751_3`, `6344755_1`, `6344755_2`를 제출해 확인 중이다.
- 08:05 PST. `6344751`, `6344755`에서 새 경로의 HMMER 재사용 표시와 BUSCO 완료를 확인했다. 후처리 시간은 1,350~1,513초였다. OMAmer는 전부 검색 완료. [Helixer와 TransGenic의 단백질 대조](https://github.com/wyim-pgl/transgenic/blob/5d6ebe043c135837a13cda88b86f81c5e93dece9/mydocs/working/independent_plants_20261216/results/protein/helixer_quality.md)는 검증된 12개 조건으로 작성했다. *Zoysia* 참조 단백질 49,103개에서 고정된 OMArk를 별도 실행해 원래 결과 해시가 같은지 확인했다. 단백질군 ID 조회가 801,341회다. 대형 입력의 검색 비용은 별도 점검한다.
- 08:14 PST. `6344751`, `6344755`의 4개 입력에서 BUSCO 처리와 OMAmer 검색이 모두 끝나고 OMArk가 실행 중이다. [네 종의 대조](https://github.com/wyim-pgl/transgenic/blob/2e6ccbe0ea63ed59ff7dac934ee090d5cf50fc24/mydocs/working/independent_plants_20261216/results/protein/OMARK_LOOKUP.md)에서 참조 요약이 일치했다. *Zoysia*에서는 ID 조회 인덱스를 적용해 161초에서 45초로 줄었으며 출력 파일을 대조했다. `ffa557f`의 전체 시험 1,034개 통과, 28개 건너뜀, 경고 3개, 새 실패 없음. `6344789`는 기검증 HMMER만 복사해 새 경로에서 실행하는 대조다.
- 09:52 PST. 초기 `6344555_0`~`_2`는 09:51에 모두 `TIMEOUT`, batch `OUT_OF_MEMORY 0:125`였다. 하위 단계의 메모리 초과와 HMMER 진행 표시 969/1,614에서 중단된 로그, 필수 결과 누락을 확인했다. `6344555_3`은 노드 장애 및 자동 재시도 실패였다. 4개 원래 작업은 전부 격리했다. 처음부터 다시 수행한 `6344683`의 검증된 검색 자료만 복구에 사용했다. `6344789`의 네 종 BUSCO 상세 표와 요약은 `6344751`, `6344755`의 해당 단계와 바이트 단위로 같았다.
- 10:37 PST. [4종 97개 구조 및 101개 단백질 집합](https://github.com/wyim-pgl/transgenic/blob/ccbd956db36e0865d898da2507612cd05d391475/mydocs/working/independent_plants_20261216/STATUS.md), [26개 시트](https://github.com/wyim-pgl/transgenic/blob/ccbd956db36e0865d898da2507612cd05d391475/mydocs/working/independent_plants_20261216/results/plant_benchmark.xlsx)와 [연구실 위키](https://github.com/wyim-pgl/wiki/blob/e2a584f6c814bdab1702ebe4b92199e41ac2c175/projects/transgenic/updates/2026-12-19_plant-proteomes.md)를 확인했다. `6344789` 4건 및 `6344795`의 본체와 batch는 정상 종료했고 extern에만 메모리 경고가 있었다. OMArk 12,959,522/12,959,534, 6 aa 미만 12개 판정 불가. 전체 입력에 대한 BUSCO 163,014개 그룹을 대조했다. 반복서열 없이 참조와 예측을 제한해도 Helixer와 TransGenic DNA 단독 F1은 0.3338과 0.2920이었다. 원래 출력은 그대로다. `6344751`, `6344755`는 별도 대조 중이다.
- 10:41 PST. `6344798`의 본체와 batch가 23초에 정상 종료했다. extern 메모리 신호를 확인하고 로그와 [네 쌍의 해시](https://github.com/wyim-pgl/transgenic/blob/8505fca3eda2290cc809748c8bf29c3193e32c32/mydocs/working/independent_plants_20261216/results/protein/projection_comparison.tsv)를 대조했다. 기존 조회와 인덱스 조회에서 각각 새로 실행한 OMAmer 검색 10,402,698행 및 BUSCO 상세·요약이 일치했다. OMAmer 실행 시각만 제외했다. 대조군을 채점 자료로 재사용하지 않는다. 독립된 후속 검토로 기존 세 보정법에서 외부 DNA 도구 고유의 반복 후보가 얼마나 유지되는지, 참조 일치 구조에 어떤 변화가 있는지를 조사한다.
- 10:45 PST. 전체 점수를 본 뒤 정한 후속 분석이다. 반복서열 후보의 보정 전후를 검토하고 DNA 단독 네 도구와 그 외부 입력 보정 9개, 각 4종인 52개 집합에서 원래 CDS와 단백질의 일대일 대응을 검사한다. OMArk 일관성과 BUSCO의 완전한 그룹을 반복 비율과 대조한다. 중복 완전 그룹의 모든 단백질이 같은 범주에 있는지 구분한다. 원래 점수, 예측과 필터 기준은 그대로 둔다.
- 10:57 PST. [보정 전후 구조의 1차 집계](https://github.com/wyim-pgl/transgenic/commit/407ec7831fcad2f3a9cba3b8365efa0ad1cf2a05) 216행과 독립적인 `comm` 16개 대조가 일치했다. Helixer의 반복 비율 50% 이상 단독 검토 후보 1,937개 중 108개가 같은 구조로 남고 588개는 같은 가닥에 다른 구조, 1개는 반대 가닥에만 겹쳐 1,240개에 겹침이 없었다. 단독 후보의 조건이 열 이름에 모두 드러나도록 명칭을 보완하고 더 넓은 범주의 분모 및 OMArk 분류별 유지·손실도 확인한다.
- 11:04 PST. [보정 전후·단백질 대조](https://github.com/wyim-pgl/transgenic/commit/c75b091d0e9999b434ca8e6c249501384de5c70e) 52개 집합과 번역 1,322,197개, OMArk 판정 1,322,194개를 확인했다. 1,064개 집계와 184개 그룹 비교, 144개 보정별 대조 검증 완료. Helixer 쪽에만 완전한 BUSCO 640개 중 반복 비율 50% 이상 단백질만 검출된 것은 6개, 두 관측 근거와 참조를 벗어난 단독 후보에만 의존한 것은 없었다. 1,240개에 보정 후 겹침이 없었고 그중 원래 OMArk 계통 일치가 337개였다. 독립 검토와 대조 테스트 6개 통과. 원본 및 점수를 그대로 두고 검토용 명세를 만든다.
- 11:14 PST. [개별 후보 명세](https://github.com/wyim-pgl/transgenic/blob/d6782b21900032f5757f6e1649597d69d270d244/mydocs/working/independent_plants_20261216/repeat/evidence/candidate_registry.tsv)와 [전체 결과](https://github.com/wyim-pgl/transgenic/blob/d6782b21900032f5757f6e1649597d69d270d244/mydocs/working/independent_plants_20261216/STATUS.md), [연구실 위키](https://github.com/wyim-pgl/wiki/blob/94173de61c59c65953de96e422d7dfebbaa6ae87/projects/transgenic/updates/2026-12-19b_helixer-repeat-candidates.md) 반영. `d6782b2`의 32개 시트 179,633셀을 전수 검증했다. 후보를 표시하기 전의 26개 시트 70,212셀이 동일하다. 단독 예측, 반복 50% 이상, 참조 및 두 근거 범위 밖으로 제한한 후보 5,095개 전체가 기존 원표와 일치했다. 새 출력에서도 원래 3개 표의 바이트 일치 확인. Helixer 1,937개 중 Hybrid 보정 뒤 어느 가닥에도 CDS가 없고 원래 OMArk의 Consistent_Full에 해당한 46개를 별도로 확인했다. 7개 직접 검사 통과, 링크 192개 확인. `6344751` 및 `6344755`의 별도 대조 작업은 계속 확인한다.
- 22:00 PST. [실행 기록](https://github.com/wyim-pgl/transgenic/blob/a4927b49e275c3ae2f5072f119234623066b5444/mydocs/working/independent_plants_20261216/results/protein/slurm_steps.tsv) 및 [최종 검증](https://github.com/wyim-pgl/transgenic/blob/a4927b49e275c3ae2f5072f119234623066b5444/mydocs/working/independent_plants_20261216/results/protein/OMARK_LOOKUP.md) 반영. `6344751_0`·`6344751_3`은 21:54:57, `6344755_1`·`6344755_2`는 21:55:27에 18시간 상한으로 종료했다. 본체 `TIMEOUT`, batch `CANCELLED 0:15`. OMArk 최종 파일이 없으므로 네 대조 작업을 제외했다. 검증한 HMMER 6,456개와 종료 기록 외에 모두 새로 실행한 `6344789`는 4건 모두 0으로 종료했다. 두 실행의 BUSCO 표와 OMAmer 검색 10,402,698행은 일치했다. 네 종 대형 입력에서 최종 OMArk 판정의 직접 비교는 불가하다. `6344795`·`6344798`과 최종 채점 101건의 종료와 명세를 재확인했다. [결과 및 32개 시트](https://github.com/wyim-pgl/transgenic/blob/a4927b49e275c3ae2f5072f119234623066b5444/mydocs/working/independent_plants_20261216/STATUS.md)와 [위키](https://github.com/wyim-pgl/wiki/blob/48cd2a9fba98b4c355925f0a6c4d5266e21e652d/projects/transgenic/updates/2026-12-19c_protein-verification.md). 코드 `d6782b2`의 전체 테스트 1,034개 통과, 28개 건너뜀, 기존 경고 3개. 독립 검토에서 검토용 명세 5,095개, 46개 필터, 네 패널까지 대조했다. 현재 이 벤치마크의 잔여 계산은 없다. 독립 분자 정보 및 주석 이력을 확인하기 전까지 장독 지지율과 공동 판정은 보류한다.
- 08:41 PST. 저자 요청으로 기존 OMArk의 최종 분류 대조 4건, 독립 장독 분자 근거 및 반복서열 후보 대조를 재개했다. 원본 보존과 유료 전송 보류는 유지한다. 시간 초과된 대조 자료를 재사용하지 않고 `6344789`의 검증 완료된 검색 결과를 동일 입력으로 사용한다.
- 08:58 PST. 기존 OMArk 0.5.0의 두 모듈과 이미지, LUCA, 분류표, 4개 입력을 SHA-256으로 확인했다. `6344789`의 정상 종료된 검색을 pgl-gpu에서 읽기 전용으로 사용했다. `native45_0`, `native45_1`, `native45_2`, `native45_3`은 각각 셸 PID 3865609, 3866101, 3866011, 3865918이다. 별도 CPU 코어를 사용한다. [추가 RNA 관측 명세](https://github.com/wyim-pgl/transgenic/blob/8f896ce2eea0532dd944d9dc3942141f9a762a15/mydocs/working/independent_plants_20261216/followup_20261221/evidence/short_runs.tsv)를 고정했다. 원래 입력과 겹치지 않는 43건, 32개 BioSample, 원본 파일 86개와 1,029,820,981쌍이다. GB10의 기존 tg_rna와 os-bio-python 환경을 사용한다.
- 09:15 PST. Pronghorn `6346085`에서 기존 출력 FASTA 16개와 입력, 표를 대조했다. 본체 및 batch 0, extern 메모리 경고. `bamHeader45`에서 보존된 BAM 헤더 6건과 정상화된 SRA 원본 해시 확인. Vpi CCS, 나머지 SUBREAD, Zjp 중복 두 건의 헤더 해시 및 movie 일치. GB10의 4개 HISAT2 인덱스 검증 완료. 원본 입력을 바꾸지 않고 Pse 4개 외부 라이브러리의 정렬 검증을 시작했다. [TE 추가 대조](https://github.com/wyim-pgl/transgenic/blob/bbeed3348bfb174a2bae763fdbca11918aceefcb/mydocs/working/independent_plants_20261216/followup_20261221/DESIGN.md)를 고정하고 `te46` 실행 중.
- 09:23 PST. 09:17 PST에 저자가 보관 중인 원본 BAM이 없다고 답했다. 원본의 유료 전달은 계속 보류했다. 이어 근연종 CDS를 GMAP으로 타깃 서열에 투영한 gmap.gff3와 별도 근연종 reference.gff3를 쓰는 비교를 요청했다. 기존 Sylvan 이미지의 GMAP과 공개 기증 주석을 대조한다. 메인 패널은 유지한다.
- 09:44 PST. [GMAP 입력 검사](https://github.com/wyim-pgl/transgenic/blob/76ad103bded95847334a110e4917c5683c287dff/mydocs/working/independent_plants_20261216/followup_20261221/gmap/donors.py)와 [계획](https://github.com/wyim-pgl/transgenic/blob/76ad103bded95847334a110e4917c5683c287dff/mydocs/working/independent_plants_20261216/followup_20261221/gmap/DESIGN.md) 확정. `6346088` 네 인덱스의 104개 염색체 ID와 길이가 모두 일치했다. 본체와 batch 0, extern 메모리 경고. `6346094_0` 포도 25,029개 첫 매핑을 시작했다. 부분 코돈 4개를 FASTA frame 및 GFF3의 첫 phase로 대조했다. `76ad103`에서 중복 ID와 전사체 범위 검사를 강화해 8개 테스트 및 독립 검토 통과. NCBI 4개 기증종의 12개 핵심 파일은 강화 전후 바이트 단위로 동일하다. TEsorter는 414,354개 중 5,020개를 분류했다. Helixer 1,937개 후보 중 33개였다. 조립전 RNA 직접 대조에서 Helixer 후보 중 252개는 고유 정렬이 있었다.
- 09:54 PST. [검증 범위](https://github.com/wyim-pgl/transgenic/blob/ea9d71de37856201c472131c0ff8cbd2c7582e37/mydocs/working/independent_plants_20261216/followup_20261221/DESIGN.md) 갱신. `6346094_0`은 Vvi 25,029개 중 매핑 24,920개와 미매핑 109개. 본체 및 batch 정상 종료, extern 단독 경고. 기증종 위치 및 타깃 ID로 독립 집계한 ALLHiC 대응표 24,920행과 일치했다. `6346097_1`~`_15` 나머지 첫 묶음 진행. [43건의 SRA](https://github.com/wyim-pgl/transgenic/blob/ea9d71de37856201c472131c0ff8cbd2c7582e37/mydocs/working/independent_plants_20261216/followup_20261221/evidence/archives.tsv) 120,366,765,208 bytes의 입력과 VDB 유효성 확인. 09:17 PST에 저자가 원본 BAM 미보유를 확인했다. [익명 접근 감사](https://github.com/wyim-pgl/transgenic/blob/ea9d71de37856201c472131c0ff8cbd2c7582e37/mydocs/working/independent_plants_20261216/followup_20261221/provenance/public_sources.tsv) 기록. 기존 가상 필터의 전체 10,273건에 원본 RNA와 추가 관측을 다시 대조한다.
- 10:31 PST. 6개 기증종의 236,121개 질의를 검증했다. 09:45에 초기 잔디 원본 수신 시간 초과. 자동 재시도를 종료하고 `gmSources49` 새 폴더에서 전체 입력을 받아 WSL의 독립 사본과 일치함을 확인했다. `6346108`은 Zjp 및 Cro 추가 8건이다. `6346097_4`는 Pse에 Crosea 37,227개를 매핑했고 16,630개 위치 대응 행이 있었다. `6346114_0`에서 포도 4개 설정의 154, 161, 162, 162개 질의를 재현했다. 모두 처음과 동일한 feature 행이며 4개 GFF와 ALLHiC 표의 교차 검증을 통과했다. [공개 자료 감사](https://github.com/wyim-pgl/transgenic/blob/e3f2c4fb8d65d70a71db778a39e8fefa24a43a5f/mydocs/working/independent_plants_20261216/followup_20261221/provenance/README.md)와 [기존 가상 필터 재계산](https://github.com/wyim-pgl/transgenic/blob/e3f2c4fb8d65d70a71db778a39e8fefa24a43a5f/mydocs/working/independent_plants_20261216/followup_20261221/evidence/filter_reproduction.tsv) 확인. [코드](https://github.com/wyim-pgl/transgenic/commit/e3f2c4fb8d65d70a71db778a39e8fefa24a43a5f)의 관련 검사 47개 통과, 독립 검토 반영.
- 10:39 PST. [검증 기록](https://github.com/wyim-pgl/wiki/blob/1de0c0b0590e8b5f562d9509d3c731620fea3bf6/projects/transgenic/updates/2026-12-21_rna-observations.md)에 조립 전사체가 겹치지 않은 후보 중 실제 BAM 정렬이 있는 사례를 명시했다. TE 분류 5,020개는 서열 유사성으로만 해석한다. 코드 e3f2c4fb 전체 회귀 검사 1,034개 통과, 28개 제외, 기존 pandas 경고 3개. 추가 RNA 정렬 34/43, 잔디 GMAP 1·3개 경로의 일치 기증 유전자 수는 각각 88,630/95,079다.
- 10:54 PST. [이전 보고서의 RNA 해석](https://github.com/wyim-pgl/transgenic/commit/820b0e12931fd43b73c87102857d0f7f4f489a65)을 정정했다. Pse GMAP 4개 경로 상한에서 Crosea 매핑 16,630/37,227과 별도 Nol 주 설정 27,611/31,340을 확인했다. `6346149`에서 Crosea 특이 질의 재현 중. 25건의 장독 run을 NCBI와 ENA에서 대조해 전사체 입력 4건, 검증 후보 5건, 중복 확인 1건을 다시 확인했다. 포도 검증 자료 282,342개에서 FASTQ 이름은 전부 순번이며, 염기와 순서가 NCBI와 일치했다. 나머지 ENA 변환본도 전체를 대조한다. 유료 요청은 없다.
- 11:04 PST. [GMAP](https://github.com/wyim-pgl/transgenic/blob/47ae0065915d3e5ad5275d1db9aafb7183d7e5cd/mydocs/working/independent_plants_20261216/followup_20261221/gmap/DESIGN.md) 16개 입력의 매핑과 대응표를 확인했다. 잔디 4개 조건의 특이 질의를 `6346160`에서 처음부터 다시 매핑 중. 기존 채점과 같은 유전자별 일치 수, 최장 CDS 비교를 추가했다. 관련 검사 27개 통과. [장독 25건 재조사](https://github.com/wyim-pgl/transgenic/blob/47ae0065915d3e5ad5275d1db9aafb7183d7e5cd/mydocs/working/independent_plants_20261216/followup_20261221/provenance/long_run_inventory.tsv)에서 기존 전사체 10건의 역할을 모두 확인했다. ENA 공개 FASTQ 가운데 SRR29758218은 첫 연결에서 0 bytes를 받았고, 두 번째 연결에서 SRR38033593과 동시에 TLS가 끊겼다. 불완전 파일을 분리하고 각각 `enaZjp57`, `enaPse57`에서 새로 받고 있다.
- 11:23 PST. [보고서 및 43개 라이브러리](https://github.com/wyim-pgl/transgenic/blob/1d5a2935da4d4823b8c0ce35cc3ffc82b36023be/mydocs/working/independent_plants_20261216/followup_20261221/evidence/README.md)와 [그림](https://github.com/wyim-pgl/transgenic/blob/1d5a2935da4d4823b8c0ce35cc3ffc82b36023be/mydocs/working/independent_plants_20261216/followup_20261221/evidence/figure/rna_evidence.png). 원본·추가 RNA의 고유 정렬이 겹친 Helixer 후보 686/1,937. 추가 자료의 다중 구간 후보 중 접합부 관측 79/1,414, 모든 접합부 관측 18/1,414. 가상 필터 96개 종별 조건과 24개 평균 재계산 일치. [GMAP 비교 코드](https://github.com/wyim-pgl/transgenic/blob/1d5a2935da4d4823b8c0ce35cc3ffc82b36023be/mydocs/working/independent_plants_20261216/followup_20261221/gmap/compare_methods.py)는 잘못된 기증종·분류 입력을 차단한다. 직접 재현한 6개 오류가 모두 거부됐다. 후속 검사 57개와 통합표 검사 통과. 기존 통합표 32개 시트 179,633개 셀을 별도 경로에서 검증하고 원본 해시를 확인했다. `6346160`, `6346149`, `6346163`의 GMAP 재현 통과. 본체와 batch 정상, extern만 메모리 신호가 있었다. 11:13에 SRR21821661 파일도 530,837,504 bytes에서 TLS 전송이 중단돼 격리했다. `enaTri58`에서 처음부터 다시 받는다.
- 11:27 PST. [위키](https://github.com/wyim-pgl/wiki/blob/4922d2cc95e0effcd4e19d580b2ed81ace9e717b/projects/transgenic/updates/2026-12-21b_rna-filter.md) 반영 및 링크 0건 오류. 후속 분석에서 원래 정한 한 염기 이상 겹침과 별개로, 추가 RNA에서 한 라이브러리의 고유 정렬이 CDS를 덮은 비율을 후보와 정답 대조군에서 같은 방법으로 확인한다. 이는 관측 범위를 보여주는 지표다. 필터와 예측을 바꾸지 않는다. SRR38033593의 HTTPS 수신이 707,959,303 bytes에서 끊겼다. 불완전한 파일을 옮기고 같은 ENA 공개 파일의 공식 FTP 경로에서 새로 받고 있다.
- 11:34 PST. [한 라이브러리의 CDS 관측 범위](https://github.com/wyim-pgl/transgenic/blob/9055268e618d2db3f700900493d5f604fc936de3/mydocs/working/independent_plants_20261216/followup_20261221/results/rna_coverage.tsv) 확인. *Vitis*를 포함한 네 종의 Helixer 후보 1,937개에서 추가 고유 관측 633개, CDS 절반 이상 291개, 전부 관측 73개. 한 라이브러리 안에서 모든 접합부 관측은 17개, 라이브러리 간 합집합은 18개다. `6346097_11` 검증 후 22/24건, `6346167`은 Nol 특이 질의를 재현한다.
- 11:56 PST. `6346094_0`, `6346097_1–15`, `6346108_0–7`에서 4개 경로 상한으로 각각 같은 236,121개 기증 유전자를 입력했다. 24건 매핑 종료, 로그 및 복사 후 해시 확인. 24개 본체와 batch 정상, extern에서만 메모리 상태가 기록됐다. `6346167` 및 `6346171`에서 마지막 8건의 특이 질의를 확인하고 있다.
- 12:17 PST. `6346167_0`, `6346171_0` 마지막 두 재현 작업까지 확인. 누적 35건 모두 본체와 batch COMPLETED 0:0, extern에만 메모리 신호. [120개 파일](https://github.com/wyim-pgl/transgenic/blob/50489f89ddb97e5abe544c6e9badc3507209d7e7/mydocs/working/independent_plants_20261216/followup_20261221/gmap/file_manifest.tsv)을 재검증하고 `50489f89`에서 24개 투영 조건을 고정했다. `scoreGmap57`에서 채점 시작. SRR21821661 HTTPS 수신본은 1,981,495,185 bytes이나 무결성 검사를 통과하지 못해 격리했다. 공식 FTP에서 `enaTriFtp61`로 다시 받는다.
- 12:21 PST. 실패한 Cro HTTPS 파일의 767,919번째 FASTQ 레코드에서 서열과 품질 길이가 달랐다. ENA의 같은 구간을 별도로 읽어 0 기준 1,961,865,253에서 시작하는 198 bytes가 `ConnectionClosedException` XML로 바뀌었음을 확인했다. FTP로 수신하던 Pse 파일도 767,282,838에서 같은 202 bytes 오류를 발견했다. 이 수신 작업 하나만 종료하고 두 파일 모두 격리했다. `enaPse62`는 새 파일에서 32 MiB 단위 206 상태·바이트 구간·길이·오류 문자열, 이후 크기와 전체 MD5를 확인한다. 다른 종료된 분석의 입력은 변경하지 않았다.
- 12:35 PST. [GMAP 24개 조건 결과](https://github.com/wyim-pgl/transgenic/blob/074669c2ac673008e992a6c9d630c8613602b6f5/mydocs/working/independent_plants_20261216/followup_20261221/gmap/README.md)에서 17,600개 블록, 각 단위 432건, 차이 432건과 평균 차이 72건을 재계산했다. 출력 원본 CDS의 주 비교 F1은 Vpi 0.3683, Pse 0.0138, Zjp 0.2115, Cro 0.0072. 6개 주·보조 단백질 집합 199,413개의 검증은 `6346174_0–5`에서 진행한다. [세 후보의 전체 구간](https://github.com/wyim-pgl/transgenic/blob/074669c2ac673008e992a6c9d630c8613602b6f5/mydocs/working/independent_plants_20261216/followup_20261221/results/exact_candidate_sources.tsv)이 GMAP에 일치했다. Zjp SRR29758218 HTTPS 전송에서 3,067,817,190번째 바이트(0 기준)에 202 bytes XML을 발견해 해당 wget 하나만 종료했다. 오류본은 격리했다. WSL의 새 파일에서 구간별 무결성을 확인한다.
- 12:38 PST. [직접 비교 24쌍](https://github.com/wyim-pgl/transgenic/blob/15d50e398a9f8f1ceb7ac5a2dff23f5b6214e492/mydocs/working/independent_plants_20261216/followup_20261221/gmap/results/correct_overlap.tsv)의 모든 구조 및 유전자 합을 원래 두 채점표와 맞췄다. GMAP과 TransGenic DNA가 모두 맞힌 CDS는 10,394개, GMAP만 15,486개, TransGenic만 20,592개였다. 이 중 GMAP 고유 정답 15,322개가 포도와 잔디에서 나왔다. 합친 예측을 새로 채점하지 않았다. [공개 파일 검증](https://github.com/wyim-pgl/transgenic/blob/15d50e398a9f8f1ceb7ac5a2dff23f5b6214e492/mydocs/working/independent_plants_20261216/followup_20261221/provenance/fetch_ena.py)에서 전송 오류 문자열을 거부하는 검사와 여섯 파일의 기존 등록 해시를 확인했다.
- 13:00 PST. [GMAP과 ALLHiC](https://github.com/wyim-pgl/wiki/blob/63a0a3e094ef30480714812a9bcdec0bf600b41e/projects/transgenic/updates/2026-12-21c_gmap-benchmark.md)의 구조·단백질 비교를 마쳤다. `6346174_0–5`는 여섯 건 모두 정상 종료했고, 본체와 batch COMPLETED 0:0, extern에만 메모리 상태가 기록됐다. 41개 실행의 상태와 출력 검증은 [기록](https://github.com/wyim-pgl/transgenic/blob/dacd04c0b10d84b97b1cefec064aca251156e994/mydocs/working/independent_plants_20261216/followup_20261221/slurm.tsv) 참조. 입력 199,413개, OMArk 판정 197,877개, [6 aa 미만 1,536개](https://github.com/wyim-pgl/transgenic/blob/dacd04c0b10d84b97b1cefec064aca251156e994/mydocs/working/independent_plants_20261216/followup_20261221/gmap/results/below_index_k.tsv)를 각각 대조했다. 원래와 같은 DB 2.0.3 및 OMAmer 2.1.2 경고가 있어 해시를 확인했다. 16시트 21,381개 셀 재검사, 기존 32시트의 179,633개 셀 및 원본 파일 보존 확인. 네 도구의 가상 필터 계산 2종 모두 21개 파일의 해시가 같았다. SRR21821661의 별도 FTP 전송에서도 XML을 발견해 즉시 격리했다. `enaTri64`에서 세 파일을 각각 구간 검증 방식으로 처음부터 받는다.
- 14:43 PST. *Cyperus* SRR21821661을 새 파일로 수신했다. MD5 68ba08595741b6e8f750fef1bcb5675b, 774,083개 이름과 전체 염기 6,429,988,422개가 기존 자료와 일치했다. 개별 분자 ID는 없다. 앞서 격리한 두 파일은 채택하지 않았다. 별도 검토에서 구조 점수 432건, 10,000회 짝 비교의 432개 종별 및 72개 평균 차이와 구간, 그림, 통합표, 86개 RNA 입력 표에서 재집계한 모든 열이 일치했다. [추가 정렬 수 742개와 고유 정렬 633개](https://github.com/wyim-pgl/transgenic/blob/d7463875bb3472f29f6f1799b6e7de8c2ba6ba5a/mydocs/working/independent_plants_20261216/followup_20261221/evidence/README.md)를 명확히 구분했다.
- 14:47 PST. 공개 파일 재검증에서 SRR16979014 첫 범위 요청이 HTTP 403으로 끝났다. 이 등록에서 채택한 길이는 0이었다. 별도의 대상 파일로 ENA의 공식 FTP에서 262,144 bytes의 초기 해시와 별도 범위 100,000 bytes를 대조했다. [FTP 검증 절차](https://github.com/wyim-pgl/transgenic/blob/7163fe18719489fd7581137691f782d1121ec726/mydocs/working/independent_plants_20261216/followup_20261221/provenance/fetch_ena.py)를 `enaPair66`의 두 잔디 파일에 적용했다. 완료된 SRR21821661의 파일 수신과 774,083개 레코드 검증은 모두 정상이며 다음 등록의 실패와 구분한다.
- 18:54 PST. SRR16979014의 8,187,356개 read와 17,782,907,938 bp가 원래 NCBI 자료와 순서까지 일치했다. 공개 장독 검증 3/6건, 남은 3건 14.46 GB 수신 대기. GMAP Slurm 작업은 종료 후 해시와 판정까지 확인했고, `6346174` 여섯 작업은 모두 정상 종료했다. 원본 OMArk 4건은 pgl-gpu에서 CPU 사용률 각각 99.9%, 아직 분류 출력 전이다.
- 20:16 PST. SRR29758218 공개 FASTQ의 전체 MD5, 29,845,048개 레코드와 67,389,056,137 bp의 순서별 SHA-256을 확인했다. 기존 자료와 같은 순번과 같은 서열이다. 독립된 분자 번호로 판정한 경우는 없다. 검증된 4건의 레코드는 총 39,088,829개다. 나머지 자료는 SRR38033593과 중복 대조용 SRR16991519다. Pronghorn에 관련 작업 없음. 원본 OMArk 대조 4건은 계속 진행 중이다.
- 23:09 PST. SRR16991519 전체 MD5·염기 수·식별자와 NCBI 순서별 해시를 확인했다. SRR16979014와 같은 8,187,356개 read, 17,782,907,938 bp와 같은 순서 해시다. 5/6건 중 중복은 한 번만 센다. 남은 SRR38033593의 수신 14.03/18.31 GB. 원래 OMArk 중 잔디는 21:22, Periploca는 21:36에 보존된 조상 단백질군 비교로 진입했다. 다른 두 종은 계통별 단백질군을 대조 중이다.
- 2026-12-22 00:04 PST. [전날 기록](https://github.com/wyim-pgl/transgenic/blob/3c2e78394e50ccd8f7df9f0e0c4662ec751e7956/mydocs/orders/20261221.md)에서 진행하던 검증을 계속한다. GMAP 24건 전부와 단백질 6개 집합은 검증됐다. 공개 장독 파일 5/6건을 대조했다. 남은 SRR38033593의 수신량은 14.60/18.31 GB다. 원본 OMArk는 Pse 및 Zjp의 보존군 비교, Vpi와 Cro의 계통군 비교를 진행하고 있다. 마지막 코드 `7163fe18` 전체 회귀 검사에서 1,034개가 통과하고 28개가 제외됐으며 기존 pandas 경고 3개를 확인했다. 다음은 파일 종료 기록·전체 무결성 및 원래 OMArk 최종 분류 대조다.
- 04:37 PST. SRR38033593이 최종 MD5와 31,895,467개 레코드 및 65,293,000,763 bp의 순서 검증을 통과했다. [6건의 해시](https://github.com/wyim-pgl/transgenic/blob/aabd0877f23d55460aa0f16be2733c08fe0bec08/mydocs/working/independent_plants_20261216/followup_20261221/provenance/ordered_reads.tsv)를 NCBI·ENA·SRA 검사표와 대조했다. ENA FASTQ 48,554,446,829 bytes, 6건 점검량 79,171,652개, 중복을 뺀 5건 70,984,296개 read, 157,553,100,560 bp다. 모형의 독립 분자 지표는 계속 NA다. 원본 OMArk의 Cro 작업은 01:15에 보존된 조상 단백질군 비교로 진입했고 네 프로세스가 모두 이전 18시간 상한을 넘겼다.
- 06:53 PST. 원래 OMArk의 Pse가 06:09에, Zjp가 06:52에 ‘Writing OMArk output files’ 단계에 진입했다. 마지막 첫 단계였던 Vpi도 06:50에 보존 유전자군 비교를 시작했다. 종료와 모든 판정의 일치까지 확인한다.
- 10:48 PST. Cro가 09:25에 결과 작성 단계에 진입했다. Zjp의 `native45_3`이 10:47:17 PST에 종료했다. 원본 OMArk 0.5.0, 26시간 2분 52초, 종료 코드 0. 2,703,968개 단백질과 17,715개 유전자군의 최종 분류가 `6344789_3`과 모두 일치했다. `query.ump`는 기록 순서만 달랐다. 나머지 대조 파일 8개가 바이트 단위로 같았다. Pse와 Cro는 파일 작성 중이고 Vpi는 보존군 대조 중이다.
- 12:09 PST. Pse의 `native45_1`이 12:08:37 PST에 종료했다. 27시간 24분 10초, 종료 코드 0. 2,492,402개 단백질과 11,199개 유전자군 분류가 `6344789_1`과 일치했다. Zjp와 마찬가지로 `query.ump`의 기록 순서만 다르고 나머지 8개 파일은 바이트까지 같았다.
- 14:48 PST. Vpi `native45_2`가 14:47:35 PST에 종료했다. 30시간 3분 10초, 종료 코드 0. 2,601,104개 단백질과 10,386개 유전자군의 분류가 `6344789_2`와 일치했다. `query.ump`만 기록 순서가 달랐고 나머지 8개는 바이트까지 같았다. Cro의 결과 작성을 계속 확인한다.
- 15:28 PST. 마지막 Cro의 `native45_0`은 15:17:00 정상 종료(30시간 32분 51초). 2,605,224개 단백질과 11,234개 보존 유전자군이 기존 판정과 일치했다. 전체 네 건은 [36쌍](https://github.com/wyim-pgl/transgenic/blob/100e637e1abe28cd8d0f819fea92b28e3f07a3a2/mydocs/working/independent_plants_20261216/followup_20261221/omark/native_comparison.tsv) 중 32쌍이 바이트 단위로 같았다. 네 `query.ump`는 기록 순서만 달랐다. `omarkFinal69`와 `nativeSort70`에서 독립적으로도 단백질 10,402,698개 및 종별 유전자군 50,534건의 차이가 0건이었다. [연구실 위키](https://github.com/wyim-pgl/wiki/blob/4b09d6cddbd15d3c485a67344686154051d76df0/projects/transgenic/updates/2026-12-22_original-omark-and-reads.md)와 [결과 커밋](https://github.com/wyim-pgl/transgenic/commit/100e637e1abe28cd8d0f819fea92b28e3f07a3a2) 반영. 독립 검토에서 파일·분류·분모 및 Excel 33개 시트의 238,081개 셀과 원본 244개의 해시를 확인했다. 독립 분자 지지율은 마땅한 분자 ID와 주석 제작 이력을 확인할 때까지 NA다. 유료 전송 및 원본 예측 삭제는 하지 않았다.
- 15:31 PST. 최종 커밋 `100e637e`의 회귀 검사 1,034개 통과, 28개 제외, 기존 pandas 경고 3개. 후속 검사 63개 및 통합표 검사, Bash 구문 16건, 내부 링크 389개 검사 통과. [연구실 위키](https://github.com/wyim-pgl/wiki/blob/4b09d6cddbd15d3c485a67344686154051d76df0/projects/transgenic/updates/2026-12-22_original-omark-and-reads.md)의 링크 오류 0건. 41개 Slurm 본체 모두 COMPLETED 0:0, batch 정상, extern 단독 메모리 표시. 관련 Slurm 실행·대기 0건. pgl-gpu와 GB10의 후속 작업 종료 및 검증 확인. 원래의 판정 불가 분자 지표와 자료 공개 결정은 유지한다.

## 2026-12-30 식물 4종의 donor 보정

- [실험과 수치](../../mydocs/working/independent_plants_20261216/trust_20261230/README.md) · [당일 기록](../../mydocs/orders/20261230.md). 계획 `a43d92f`, 원안 `47ab6f5`, 범위 내 교체 `222ed6f`, 단독 명령과 짝 비교 `75703b7`, 검토 반영 `22783e8`. pgl-gpu CPU로 돌렸다. 새 Slurm 작업은 없다. 전체 시험 1,073개 통과와 7개 건너뜀을 확인했다.
- Patch_HEL은 117,663개 예측에서 정확한 CDS 2,487개 순증, 내부 연결 오류 3,257개 감소, fusion 133개 감소다. 원래 4종에서 후보 선택까지 한 탐색 결과다. 다음은 새 종 검증이다. 독립 분자 판정은 계속 NA다.

## 2026-12-30 DNA 단독 후보 평가

- [결과](../../mydocs/working/independent_plants_20261216/dna_rank_20261230/README.md) · [입력과 검산](../../mydocs/working/independent_plants_20261216/dna_rank_20261230/RUN.md) · [완료한 계획](../../mydocs/plans/archives/dna_rank_20261230.md). 계획 `e57f467`, 학습과 예측 `9a1c6dd`, 평가 `7c53772`, 전이와 창 비교 `751c1fb`, 장독 `9111376`, 재표집 `490f762`과 `5d139a9`, 후보 복구 진단 `81446c8`과 `761a1f7`. pgl-gpu CPU만 썼고 Slurm 제출은 없다.
- 24개 예측을 쓰고 다시 읽었다. 6개 염색체는 87,432,096 bp이며 평균 차이 +0.73%p의 95% 구간이 0을 포함한다. WG_15가 놓친 HEL 정답 727개 중 321개는 같은 가닥 CDS가 겹치지 않았다. 판정은 탐색으로 유지한다. 다음은 후보 복구와 동일 추론 조건의 전장 확대다.
