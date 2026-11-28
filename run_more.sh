#!/bin/bash
# 追加組（相場・選挙・ブラックホール・恒星・夢・進化）を Zenn と青空で育てる。
# 落ちたら再実行: tmux new -d -s tinymore ./run_more.sh （結果 JSON があれば飛ばす。恒星・夢は途中の設定から再開）
cd "$(dirname "$0")" || exit 1
mkdir -p results
PY=${PY:-python3}
ST=results/pipeline_status.txt
log() { echo "$(date '+%F %T') $*" | tee -a "$ST"; }
step() {
  local name=$1 done_file=$2; shift 2
  if [ -e "$done_file" ]; then log "skip  more $name"; return 0; fi
  log "start more $name"
  if "$@"; then log "done  more $name"; else log "FAIL  more $name rc=$?"; fi
}
log "=== more 起動 ==="
for c in zenn aozora; do
  if [ $c = zenn ]; then ORD=2; VOPT=""; else ORD=3; VOPT="--valid-chars 100000"; fi
  step "進化 $c"      results/evolve_knobs_$c.json  bash -c "LM_CORPUS=$c nice -n 19 $PY evolve_knobs.py > results/evolve_knobs_$c.log 2>&1"
  step "社会・天体 $c" results/family_e_$c.json      bash -c "LM_CORPUS=$c nice -n 19 $PY family_e.py --order $ORD $VOPT > results/family_e_$c.log 2>&1"
  step "夢 $c"        results/family_dream_$c.done  bash -c "LM_CORPUS=$c LM_ORDER=$ORD nice -n 19 $PY family_dream.py >> results/family_dream_$c.log 2>&1 && touch results/family_dream_$c.done"
  step "恒星 $c"      results/family_stellar_$c.done bash -c "LM_CORPUS=$c nice -n 19 $PY family_stellar.py >> results/family_stellar_$c.log 2>&1 && touch results/family_stellar_$c.done"
done
log "=== more 終了 ==="
