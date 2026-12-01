#!/bin/bash
# Tests for b6_continue_link.sbatch (e12+): STOP gate at the 4-epoch stage ends 24597/32796/40995 (45094, the epoch-22
# end update, is rejected: 12 micro-batches are still pending there, so the trainer stops before epoch_22 closes),
# companions for epochs 3-22, and the payload check (stage-stop markers AND non-empty checkpoint files).
# Epoch end update G(e) = floor(49,194 * e / 24) (per-rank micro-batches per epoch 49,194, accumulation 24).
set -u
S=${1:?sbatch path}; T=$(mktemp -d); fail=0
ok(){ echo "ok   $1"; }; bad(){ echo "FAIL $1"; fail=1; }
mkdir -p $T/repo; echo abc > $T/repo/SOURCE_COMMIT; : > $T/repo/validation_sources.sha256
gate(){ env -i "PATH=/usr/local/bin:/usr/bin:/bin" WORK=$T REPO_DIR=$T/repo SOURCE_COMMIT=abc SIF=x IMAGE_SHA256=y ARM=B6 MODE=continue \
  STOP=$1 RUN_DIR=runs/x CACHE_TAG=b6_history_v1 SLURM_GPUS_ON_NODE=4 bash "$S" 2>&1; }
for g in 24597 32796 40995 16398 8199 4099; do
  out=$(gate $g); echo "$out" | grep -q "STOP must be" && bad "STOP $g accepted" || ok "STOP $g accepted"; done
for g in 20000 24596 24598 26646 45094 45095; do
  out=$(gate $g); echo "$out" | grep -q "STOP must be" && ok "STOP $g rejected" || bad "STOP $g rejected"; done
C=6149,8199,10248,12298,14348,16398,18447,20497,22547,24597,26646,28696,30746,32796,34845,36895,38945,40995,43044,45094
grep -q -- "--epoch-step-companions $C)" "$S" && ok "companions epochs 3-22" || bad "companions epochs 3-22"
grep -q "^#SBATCH --time=2-00:00:00" "$S" && ok "time 48 h" || bad "time 48 h"
# payload check (heredoc after <<'PY')
sed -n "/<<'PY'/,/^PY$/p" "$S" | sed '1d;$d' > $T/payload.py
end(){ echo $(( 49194 * $1 / 24 )); }
mk(){ local name=$1 last=$2; R=$T/run_$name; E=$R/$(printf epoch_%02d $last); mkdir -p $E/accelerate_state
  for f in model.safetensors optimizer.bin scheduler.bin random_states_0.pkl random_states_1.pkl random_states_2.pkl \
           random_states_3.pkl; do echo x > $E/accelerate_state/$f; done
  for f in model.safetensors meta.json eval.json; do echo x > $E/$f; done
  echo "{\"global_step\":$(end $last),\"reason\":\"stop_at_global_step\",\"checkpoint\":\"$(printf epoch_%02d $last)\"}" > $R/STAGE_STOP.json
  echo '{"equal":true,"tensors_equal":true,"global_step":4099,"mismatches":[]}' > $R/BRIDGE_REPLAY.json
  for e in $(seq 3 $last); do d=$R/$(printf step_%05d $(end $e)); mkdir -p $d
    printf '{"checkpoint_kind":"epoch_companion","source":{"epoch_dir":"epoch_%02d"}}' $e > $d/meta.json; done; echo $R; }
for last in 8 12 16 20; do
  R=$(mk ok$last $last); python3 $T/payload.py $R $(end $last) >/dev/null 2>&1 \
    && ok "payload passes at epoch $last ($(end $last))" || bad "payload passes at epoch $last ($(end $last))"; done
R=$(mk nocomp 12); rm -r $R/step_22547; python3 $T/payload.py $R 24597 >/dev/null 2>&1 && bad "payload rejects missing step_22547" || ok "payload rejects missing step_22547"
R=$(mk noacc 12); rm -r $R/epoch_12/accelerate_state; python3 $T/payload.py $R 24597 >/dev/null 2>&1 && bad "payload rejects missing epoch_12 state" || ok "payload rejects missing epoch_12 state"
R=$(mk wrongep 12); sed -i 's/epoch_12/epoch_11/' $R/STAGE_STOP.json; python3 $T/payload.py $R 24597 >/dev/null 2>&1 && bad "payload rejects wrong stop epoch" || ok "payload rejects wrong stop epoch"
R=$(mk emptyacc 12); rm $R/epoch_12/accelerate_state/*; python3 $T/payload.py $R 24597 >/dev/null 2>&1 && bad "payload rejects empty accelerate_state" || ok "payload rejects empty accelerate_state"
R=$(mk zeroopt 12); : > $R/epoch_12/accelerate_state/optimizer.bin; python3 $T/payload.py $R 24597 >/dev/null 2>&1 && bad "payload rejects empty optimizer.bin" || ok "payload rejects empty optimizer.bin"
R=$(mk norng 12); rm $R/epoch_12/accelerate_state/random_states_3.pkl; python3 $T/payload.py $R 24597 >/dev/null 2>&1 && bad "payload rejects missing random_states_3" || ok "payload rejects missing random_states_3"
R=$(mk nomodel 12); rm $R/epoch_12/model.safetensors; python3 $T/payload.py $R 24597 >/dev/null 2>&1 && bad "payload rejects missing epoch model" || ok "payload rejects missing epoch model"
R=$(mk done 12); touch $R/TRAINING_DONE; python3 $T/payload.py $R 24597 >/dev/null 2>&1 && bad "payload rejects TRAINING_DONE" || ok "payload rejects TRAINING_DONE"
rm -rf $T; exit $fail
