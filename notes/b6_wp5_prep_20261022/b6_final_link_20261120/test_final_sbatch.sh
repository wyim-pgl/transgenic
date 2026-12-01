#!/bin/bash
# Tests for b6_final_link.sbatch: gate (MODE=final, no STOP, B6 only), no --stop-at-global-step, companions 3-22,
# 48 h limit, the start check (epoch_20 at 40,995) and the final payload check (TRAINING_DONE, epoch_21 @43044 pending
# 18, epoch_22 @45094 pending 12, no stage stop on them, complete files, companions, unchanged STAGE_STOP 40,995).
set -u
S=${1:?sbatch path}; T=$(mktemp -d); fail=0
ok(){ echo "ok   $1"; }; bad(){ echo "FAIL $1"; fail=1; }
mkdir -p $T/repo; echo abc > $T/repo/SOURCE_COMMIT; : > $T/repo/validation_sources.sha256
gate(){ env -i "PATH=/usr/local/bin:/usr/bin:/bin" WORK=$T REPO_DIR=$T/repo SOURCE_COMMIT=abc SIF=x IMAGE_SHA256=y RUN_DIR=runs/x \
  CACHE_TAG=b6_history_v1 SLURM_GPUS_ON_NODE=4 "$@" bash "$S" 2>&1; }
out=$(gate ARM=B6 MODE=final STOP=40995); echo "$out" | grep -q "takes no STOP" && ok "STOP rejected" || bad "STOP rejected"
out=$(gate ARM=B6 MODE=continue); echo "$out" | grep -q "MODE must be final" && ok "MODE=continue rejected" || bad "MODE=continue rejected"
out=$(gate ARM=B6 MODE=bridge); echo "$out" | grep -q "MODE must be final" && ok "MODE=bridge rejected" || bad "MODE=bridge rejected"
out=$(gate ARM=C2 MODE=final); echo "$out" | grep -q "B6 only" && ok "ARM=C2 rejected" || bad "ARM=C2 rejected"
grep -v '^#' "$S" | grep -q -- "--stop-at-global-step" && bad "no --stop-at-global-step" || ok "no --stop-at-global-step"
C=6149,8199,10248,12298,14348,16398,18447,20497,22547,24597,26646,28696,30746,32796,34845,36895,38945,40995,43044,45094
grep -q -- "--epoch-step-companions $C)" "$S" && ok "companions epochs 3-22" || bad "companions epochs 3-22"
grep -q "^#SBATCH --time=2-00:00:00" "$S" && ok "time 48 h" || bad "time 48 h"
grep -q -- "--resume auto" "$S" && ok "resume auto" || bad "resume auto"
sed -n "/<<'PRE'/,/^PRE$/p" "$S" | sed '1d;$d' > $T/pre.py
sed -n "/<<'PY'/,/^PY$/p" "$S" | sed '1d;$d' > $T/payload.py
[ -s $T/pre.py ] && ok "start check present" || bad "start check present"
end(){ echo $(( 49194 * $1 / 24 )); }
FILES="model.safetensors optimizer.bin scheduler.bin random_states_0.pkl random_states_1.pkl random_states_2.pkl random_states_3.pkl"
mk(){ local name=$1; R=$T/run_$name; mkdir -p $R
  for e in 20 21 22; do E=$R/epoch_$e; mkdir -p $E/accelerate_state
    for f in $FILES; do echo x > $E/accelerate_state/$f; done; for f in model.safetensors eval.json; do echo x > $E/$f; done; done
  echo '{"epoch":20,"global_step":40995,"pending_micro":0,"stage_stop":{"global_step":40995},"stopper":{"bad_epochs":0,"patience":3}}' > $R/epoch_20/meta.json
  echo '{"epoch":21,"global_step":43044,"pending_micro":18}' > $R/epoch_21/meta.json
  echo '{"epoch":22,"global_step":45094,"pending_micro":12,"stage_stop":null}' > $R/epoch_22/meta.json
  echo '{"global_step":40995,"reason":"stop_at_global_step","checkpoint":"epoch_20","stop_rule_triggered":false}' > $R/STAGE_STOP.json
  echo '{"equal":true,"tensors_equal":true,"global_step":4099,"mismatches":[]}' > $R/BRIDGE_REPLAY.json
  for e in $(seq 3 22); do d=$R/$(printf step_%05d $(end $e)); mkdir -p $d
    printf '{"checkpoint_kind":"epoch_companion","source":{"epoch_dir":"epoch_%02d"}}' $e > $d/meta.json; done
  mkdir -p $R/links/1 $R/links/2; echo 'x {"epoch_end": 20, "arm": "B6"}' > $R/links/1/train.log
  echo '{"epoch_end": 21, "arm": "B6"}' >> $R/links/1/train.log; echo '{"epoch_end": 22, "arm": "B6"}' > $R/links/2/train.log
  touch $R/TRAINING_DONE; echo $R; }
pre(){ python3 $T/pre.py "$1" >/dev/null 2>&1; }; pay(){ python3 $T/payload.py "$1" >/dev/null 2>&1; }
rej(){ local what=$1 f=$2 R=$3; $f $R && bad "$what" || ok "$what"; }
R=$(mk ok); pre $R && ok "start check passes at epoch 20" || bad "start check passes at epoch 20"
pay $R && ok "payload passes on a finished run" || bad "payload passes on a finished run"
R=$(mk s16); sed -i 's/40995/32796/' $R/epoch_20/meta.json; rej "start rejects epoch_20 at another update" pre $R
R=$(mk spend); sed -i 's/"pending_micro":0/"pending_micro":6/' $R/epoch_20/meta.json; rej "start rejects pending micro at epoch 20" pre $R
R=$(mk sstage); sed -i 's/40995/32796/; s/epoch_20/epoch_16/' $R/STAGE_STOP.json; rej "start rejects another stage stop" pre $R
R=$(mk strig); sed -i 's/"stop_rule_triggered":false/"stop_rule_triggered":true/' $R/STAGE_STOP.json; rej "start rejects a triggered stop rule" pre $R
R=$(mk sexh); sed -i 's/"bad_epochs":0/"bad_epochs":3/' $R/epoch_20/meta.json; rej "start rejects an exhausted stopper" pre $R
R=$(mk nodone); rm $R/TRAINING_DONE; rej "payload rejects missing TRAINING_DONE" pay $R
R=$(mk no22); rm -r $R/epoch_22; rej "payload rejects missing epoch_22" pay $R
R=$(mk no21); rm -r $R/epoch_21; rej "payload rejects missing epoch_21" pay $R
R=$(mk g22); sed -i 's/45094/45095/' $R/epoch_22/meta.json; rej "payload rejects epoch_22 at 45095" pay $R
R=$(mk p22); sed -i 's/"pending_micro":12/"pending_micro":0/' $R/epoch_22/meta.json; rej "payload rejects epoch_22 pending 0" pay $R
R=$(mk p21); sed -i 's/"pending_micro":18/"pending_micro":12/' $R/epoch_21/meta.json; rej "payload rejects epoch_21 pending 12" pay $R
R=$(mk st22); sed -i 's/"stage_stop":null/"stage_stop":{"global_step":45094}/' $R/epoch_22/meta.json; rej "payload rejects a stage stop on epoch_22" pay $R
R=$(mk zopt); : > $R/epoch_22/accelerate_state/optimizer.bin; rej "payload rejects empty optimizer.bin" pay $R
R=$(mk norng); rm $R/epoch_21/accelerate_state/random_states_3.pkl; rej "payload rejects missing random_states_3" pay $R
R=$(mk nomodel); rm $R/epoch_22/model.safetensors; rej "payload rejects missing epoch_22 model" pay $R
R=$(mk nocomp); rm -r $R/step_45094; rej "payload rejects missing step_45094" pay $R
R=$(mk nocomp21); rm -r $R/step_43044; rej "payload rejects missing step_43044" pay $R
R=$(mk wcomp); sed -i 's/epoch_22/epoch_21/' $R/step_45094/meta.json; rej "payload rejects companion of the wrong epoch" pay $R
R=$(mk newstage); sed -i 's/40995/45094/; s/epoch_20/epoch_22/' $R/STAGE_STOP.json; rej "payload rejects a new stage stop record" pay $R
R=$(mk replay); sed -i 's/"equal":true/"equal":false/' $R/BRIDGE_REPLAY.json; rej "payload rejects a failed bridge replay" pay $R
R=$(mk nolog22); rm $R/links/2/train.log; rej "payload rejects missing epoch_end 22 record" pay $R
R=$(mk nolog21); sed -i '/"epoch_end": 21/d' $R/links/1/train.log; rej "payload rejects missing epoch_end 21 record" pay $R
R=$(mk duplog); cp $R/links/2/train.log $R/links/1/dup.log; mkdir $R/links/3; cp $R/links/2/train.log $R/links/3/train.log; rej "payload rejects a duplicated epoch_end 22 record" pay $R
# Whole-script runs with stubs (apptainer, storage_preflight): exit codes and messages of the real shell paths.
X=$T/x; mkdir -p $X/bin $X/repo/revision/scripts/b6 $X/runs; echo abc > $X/repo/SOURCE_COMMIT; echo sif > $X/sif
(cd $X/repo && sha256sum SOURCE_COMMIT > validation_sources.sha256); echo 'print("preflight stub")' > $X/repo/revision/scripts/b6/storage_preflight.py
cat > $X/bin/apptainer <<'STUB'
#!/bin/bash
# stub trainer: FAKE_DONE=1 writes TRAINING_DONE into the run dir; exits FAKE_RC
[ "${FAKE_DONE:-0}" = 1 ] && touch "$FAKE_RUN/TRAINING_DONE"
exit "${FAKE_RC:-0}"
STUB
chmod +x $X/bin/apptainer
run(){ local name=$1; shift; env -i "PATH=$X/bin:/usr/local/bin:/usr/bin:/bin" WORK=$X REPO_DIR=$X/repo SOURCE_COMMIT=abc SIF=$X/sif \
  IMAGE_SHA256=$(sha256sum $X/sif | cut -d' ' -f1) RUN_DIR=runs/$name CACHE_TAG=b6_history_v1 SLURM_GPUS_ON_NODE=4 SLURM_JOB_ID=9 \
  ARM=B6 MODE=final FAKE_RUN=$X/runs/$name "$@" bash "$S" > $X/$name.out 2>&1; echo $?; }
mkx(){ local name=$1; R=$(mk x$name); mv $R $X/runs/$name; rm $X/runs/$name/TRAINING_DONE; touch $X/runs/$name/BRIDGE_FROM_PILOT.json; }
exp(){ local what=$1 want=$2 got=$3 pat=$4 name=$5; [ "$got" = "$want" ] && grep -q "$pat" $X/$name.out && ok "$what (exit $want)" || bad "$what (exit $got, want $want)"; }
mkx fin;   exp "run: finished run verified" 0 "$(run fin FAKE_DONE=1)" "final link verified" fin
mkx unf;   exp "run: no TRAINING_DONE after trainer exit 0" 4 "$(run unf)" "no TRAINING_DONE" unf
mkx trc;   exp "run: trainer exit code passes through" 7 "$(run trc FAKE_RC=7)" "trainer exit 7" trc
mkx bad;   rm -r $X/runs/bad/epoch_22; exp "run: payload failure" 3 "$(run bad FAKE_DONE=1)" "AssertionError" bad
mkx nobr;  rm $X/runs/nobr/BRIDGE_FROM_PILOT.json; exp "run: missing bridge record" 2 "$(run nobr)" "no BRIDGE_FROM_PILOT" nobr
mkx done;  touch $X/runs/done/TRAINING_DONE; exp "run: existing TRAINING_DONE" 2 "$(run done)" "TRAINING_DONE exists" done
mkx st;    sed -i 's/40995/32796/' $X/runs/st/epoch_20/meta.json; exp "run: start check failure" 2 "$(run st)" "start check failed" st
rm -rf $T; exit $fail
