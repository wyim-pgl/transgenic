#!/bin/bash
# FINAL LINK (2026-11-20, design notes/b6_wp5_prep_20261022/B6_FINAL_LINK_E22_DESIGN_20261120.md, author: option A):
# derived from ops/b6_a2_continue_e12_a4b37ca_20261102/b6_continue_link.sbatch (sha256 ac1734e0...). Differences:
# MODE=final only, no STOP and no --stop-at-global-step (the trainer ends at max_epochs 22 and writes TRAINING_DONE;
# epoch 22 closes at update 45,094 with 12 pending micro-batches that are never applied: existing trainer behaviour),
# a start check (epoch_20 at 40,995, STAGE_STOP 40,995, no TRAINING_DONE) and a final payload check. A link that ends
# without TRAINING_DONE (time limit: latest_state written) exits 4 and is resubmitted unchanged. The inherited
# comments below describe the parent script.
# A2 B6 continuation links past epoch 8 on DeltaAI (author 2026-11-02: continue B6, GPU budget available). Derived from
# ops/b6_a2_continue_a4b37ca_20261028/b6_continue_link.sbatch (sha256 8a1d337c...), itself from 86356dac...; changes:
# STOP also 24597/32796/40995 (ends of epochs 12/16/20, one 48 h link each), epoch companions for epochs 3-22, payload
# check for every allowed stage stop that also requires the checkpoint files to be present and non-empty. The epoch-22
# end update 45094 is NOT a stop: 12 micro-batches are still pending there (49,194 x 22 / 24 = 45,094.5), so the trainer
# would stop before epoch_22 closes; the last link to max_epochs needs its own design (Codex review, 2026-11-02).
#
#   MODE=bridge    first link: --bridge-from-pilot <pilot latest_state> into a NEW run dir under the full config (or
#                  a restart of a bridge that crashed before its initial commit; see PLAN.md section 17).
#                  The trainer refuses any pilot/full difference other than recipe_sha256 and the pilot stop, and
#                  at update 4,099 compares the replayed step_04099 with the archived pilot step_04099 bitwise
#                  (torch.equal per tensor; aborts the link on any mismatch).
#   MODE=continue  a later link of a bridged run: --resume auto in the existing run dir (no bridge options); the
#                  trainer enforces the replay obligation on every resume.
#   STOP           --stop-at-global-step: 4099 (replay validation only), 8199 (end of epoch 4, Stage 1),
#                  16398 (end of epoch 8: per-rank micro-batches per epoch 49,194 = 2,049 x 24 + 18, derived from
#                  epoch_02/03/04 meta global_step 4099/6149/8199 with pending_micro 12/6/0) or 24597/32796/40995
#                  (ends of epochs 12/16/20, nothing pending). Epoch end G(e) = floor(49,194 * e / 24),
#                  checked against the published epoch_05..08 metas (10248/12298/14348/16398).
#
# Required env (sbatch --export=ALL,...): WORK REPO_DIR SOURCE_COMMIT SIF IMAGE_SHA256 ARM MODE STOP RUN_DIR CACHE_TAG
#   and for MODE=bridge: PILOT_RUN. RUN_DIR and PILOT_RUN are relative to WORK.
#SBATCH --job-name=b6-a2-bridge
#SBATCH --account=bilv-dtai-gh
#SBATCH --partition=ghx4
#SBATCH --nodes=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=64
#SBATCH --time=2-00:00:00
#SBATCH --signal=B:USR1@900
#SBATCH --exclude=gh062,gh093
#SBATCH --no-requeue
#SBATCH --output=%x-%j.out

# Supervisor as in ops/b6_continuation_50a7fac_20261020/b6_production_link.sbatch: USR1 (900 s before the limit)
# becomes SIGTERM to the trainer ranks, which write latest_state at the next optimizer update and exit.
_descendants() { local p; for p in $(pgrep -P "$1" 2>/dev/null); do echo "$p"; _descendants "$p"; done; }
_ranks() {
  local p pp c
  for p in $(_descendants "$TRAIN_PID"); do
    c=$(tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null) || continue
    case "$c" in *train_HyenaTransgenic_B6.py*) ;; *) continue;; esac
    case "$c" in *accelerate*|*"bash -c"*) continue;; esac
    pp=$(ps -o ppid= -p "$p" 2>/dev/null | tr -d ' ')
    case "$(tr '\0' ' ' < "/proc/$pp/cmdline" 2>/dev/null)" in *accelerate*) echo "$p";; esac
  done
}
launch_and_wait() {
  local TRAIN_PID TRAIN_RC=0 R
  "$@" &
  TRAIN_PID=$!
  trap 'trap "" USR1; R=$(_ranks); echo "USR1: SIGTERM to trainer ranks: ${R:-NONE FOUND}"; for p in $R; do kill -TERM "$p" 2>/dev/null || true; done' USR1
  while :; do
    if wait "$TRAIN_PID"; then TRAIN_RC=0; break; else TRAIN_RC=$?; fi
    kill -0 "$TRAIN_PID" 2>/dev/null || break
  done
  trap - USR1
  return "$TRAIN_RC"
}
set -euo pipefail
: "${WORK:?}" "${REPO_DIR:?}" "${SOURCE_COMMIT:?}" "${SIF:?}" "${IMAGE_SHA256:?}" "${ARM:?}" "${MODE:?}"
: "${RUN_DIR:?}" "${CACHE_TAG:?}"
[ "${SLURM_GPUS_ON_NODE:-0}" = 4 ]
[ "${SLURM_RESTART_COUNT:-0}" = 0 ]
case "$ARM" in B6|C2) ;; *) echo "arm must be B6 or C2" >&2; exit 2;; esac
[ -z "${STOP:-}" ] || { echo "the final link takes no STOP (it runs to max_epochs)" >&2; exit 2; }
[ "$MODE" = final ] || { echo "MODE must be final" >&2; exit 2; }
[ "$ARM" = B6 ] || { echo "the final link is designed for B6 only" >&2; exit 2; }
case "$ARM:$CACHE_TAG" in B6:b6_history_v1|C2:c2_history_v1) ;; *)
  # the pilot compile-history fingerprint binds these exact Inductor/Triton cache paths
  echo "CACHE_TAG must be the pilot's (B6: b6_history_v1, C2: c2_history_v1)" >&2; exit 2;; esac
[ "$(cat "$REPO_DIR/SOURCE_COMMIT")" = "$SOURCE_COMMIT" ]
(cd "$REPO_DIR" && sha256sum --quiet -c validation_sources.sha256)
[ "$(sha256sum "$SIF" | cut -d' ' -f1)" = "$IMAGE_SHA256" ]
command -v apptainer >/dev/null 2>&1 || module load apptainer
RUN_HOST="$WORK/$RUN_DIR"
TRAIN=(--config /work/repo/configs/b6_400m_win_v3.json --arm "$ARM" --seed 123
       --bindings /work/b6_prep_20260925/bindings/train_v1.deltaai.json --output-dir "/work/$RUN_DIR"
       --save-every-n-steps 200 --batch-size 1 --mixed-precision bf16 --deterministic
       --epoch-step-companions 6149,8199,10248,12298,14348,16398,18447,20497,22547,24597,26646,28696,30746,32796,34845,36895,38945,40995,43044,45094)   # decoder-compatible step_<G> of epochs 3-22
# Start state: a bridged run stopped at the end of epoch 20 (or a later latest_state of this same final link).
[ -f "$RUN_HOST/BRIDGE_FROM_PILOT.json" ] || { echo "start check failed: no BRIDGE_FROM_PILOT.json in $RUN_HOST" >&2; exit 2; }
[ ! -e "$RUN_HOST/TRAINING_DONE" ] || { echo "start check failed: TRAINING_DONE exists (the run is complete)" >&2; exit 2; }
python3 - "$RUN_HOST" <<'PRE' || { echo "start check failed" >&2; exit 2; }
import json, os, sys
run = sys.argv[1]
m = json.load(open(os.path.join(run, "epoch_20", "meta.json")))
assert m["epoch"] == 20 and m["global_step"] == 40995 and m.get("pending_micro", 0) == 0, m
s = json.load(open(os.path.join(run, "STAGE_STOP.json")))
assert s["global_step"] == 40995 and s["checkpoint"] == "epoch_20" and s["reason"] == "stop_at_global_step", s
assert not s.get("stop_rule_triggered"), s
st = m.get("stopper") or {}
assert int(st.get("bad_epochs", 0)) < int(st.get("patience", 3)), st
print("start check ok: epoch_20 at 40995")
PRE
TRAIN+=(--resume auto)
python3 "$REPO_DIR/revision/scripts/b6/storage_preflight.py" "$WORK/runs"
mkdir -p "$RUN_HOST"
LOGDIR="$RUN_HOST/links/${SLURM_JOB_ID}"
mkdir -p "$LOGDIR"
mkdir -p "$WORK/compiler_cache/$CACHE_TAG/inductor" "$WORK/compiler_cache/$CACHE_TAG/triton"
BINDS=(--bind "$WORK":/work --bind "$REPO_DIR":/work/repo:ro
 --bind /work/hdd/bilv/wcyim/transgenic/b6_prep_20260925:/hdd_prep:ro
 --bind "$WORK/b6_prep_20260925":/work/b6_prep_20260925:ro
 --bind "$WORK/genomes":/work/genomes:ro
 --bind "$WORK/b6_prep_20260925/intervals":/data/gpfs/assoc/pgl/data/Transgenic/evidence/b6_prepare_20260925/intervals:ro)
# Same runtime values as the pilot links (the compile-history fingerprint binds them; a drift refuses the bridge).
ENVIRONMENT=(--cleanenv
 --env CUBLAS_WORKSPACE_CONFIG=:4096:8 --env TRITON_LIBCUDA_PATH=/.singularity.d/libs
 --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1 --env NCCL_DEBUG=WARN --env OMP_NUM_THREADS=8
 --env PYTHONDONTWRITEBYTECODE=1 --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
 --env TORCH_LOGS=recompiles --env B6_OBS_CACHE_REQUIRE_PREBUILT=1
 --env TORCHINDUCTOR_CACHE_DIR="/work/compiler_cache/$CACHE_TAG/inductor"
 --env TRITON_CACHE_DIR="/work/compiler_cache/$CACHE_TAG/triton"
 --env PYTHONPATH=/work/repo/src:/work/repo --env HF_HOME=/work/repo/HFmodels
 --env SLURM_JOB_ID="$SLURM_JOB_ID")
TRAIN_RC=0
launch_and_wait apptainer exec --nv --writable-tmpfs "${ENVIRONMENT[@]}" "${BINDS[@]}" "$SIF" \
 bash -c 'cd /work/repo; exec accelerate launch --num_processes=4 --mixed_precision=bf16 train/train_HyenaTransgenic_B6.py "$@"' _ \
 "${TRAIN[@]}" > "$LOGDIR/train.log" 2>&1 || TRAIN_RC=$?
echo "trainer exit $TRAIN_RC" | tee "$LOGDIR/exit_code"
[ "$TRAIN_RC" -eq 0 ] || exit "$TRAIN_RC"
# Success is the payload's own markers, never the Slurm state.
[ -e "$RUN_HOST/TRAINING_DONE" ] || { echo "no TRAINING_DONE: the link ended before max_epochs (latest_state); resubmit this script unchanged" >&2; exit 4; }
python3 - "$RUN_HOST" <<'PY' || exit 3
import json, os, sys
run = sys.argv[1]
assert os.path.isfile(os.path.join(run, "TRAINING_DONE"))
s = json.load(open(os.path.join(run, "STAGE_STOP.json")))           # unchanged record of the epoch-20 stage stop
assert s["global_step"] == 40995 and s["checkpoint"] == "epoch_20" and s["reason"] == "stop_at_global_step", s
r = json.load(open(os.path.join(run, "BRIDGE_REPLAY.json")))
assert r["equal"] and r["tensors_equal"] and r["global_step"] == 4099, r["mismatches"][:5]
G = {e: 49194 * e // 24 for e in range(3, 23)}                   # epoch-end updates (per-rank 49,194 micro / 24)
PENDING = {21: 18, 22: 12}                                        # 49,194 * e mod 24: micro-batches never applied
assert G[21] == 43044 and G[22] == 45094
need = ["model.safetensors", "meta.json", "eval.json"] + ["accelerate_state/" + f for f in
        ("model.safetensors", "optimizer.bin", "scheduler.bin", "random_states_0.pkl", "random_states_1.pkl",
         "random_states_2.pkl", "random_states_3.pkl")]
for e in (21, 22):
    ep = os.path.join(run, "epoch_%02d" % e)
    for f in need:
        assert os.path.isfile(os.path.join(ep, f)) and os.path.getsize(os.path.join(ep, f)) > 0, (ep, f)
    m = json.load(open(os.path.join(ep, "meta.json")))
    assert m["epoch"] == e and m["global_step"] == G[e] and m["pending_micro"] == PENDING[e], (e, m)
    assert not m.get("stage_stop"), (e, m.get("stage_stop"))      # these epochs close without a stage stop
for e in range(3, 23):                                            # companions (validated by the trainer)
    m = json.load(open(os.path.join(run, "step_%05d" % G[e], "meta.json")))
    assert m["checkpoint_kind"] == "epoch_companion" and m["source"]["epoch_dir"] == "epoch_%02d" % e, m["source"]
import glob, re                                               # epoch-end records of epochs 21 and 22, over every link log
seen = {21: 0, 22: 0}                                             # (a resubmitted final link has more than one log)
for log in sorted(glob.glob(os.path.join(run, "links", "*", "train.log"))):
    with open(log, errors="replace") as fh:
        for line in fh:
            hit = re.search(r'"epoch_end": (\d+),', line)
            if hit and int(hit.group(1)) in seen:
                seen[int(hit.group(1))] += 1
assert seen == {21: 1, 22: 1}, seen
print("final link verified: TRAINING_DONE, epoch_21 @43044, epoch_22 @45094, epoch_end 21 and 22 logged")
PY
