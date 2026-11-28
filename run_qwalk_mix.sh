#!/bin/bash
# 量子ウォーク＋記憶＋伝染（進化）を Zenn → 青空で。落ちたら再実行: tmux new -d -s tinyqmix ./run_qwalk_mix.sh
cd "$(dirname "$0")" || exit 1
PY=${PY:-python3}
ST=results/pipeline_status.txt
log() { echo "$(date '+%F %T') $*" | tee -a "$ST"; }
for c in zenn aozora; do
  if [ -e results/qwalk_mix_$c.json ]; then log "skip  qwalk_mix $c"; continue; fi
  log "start qwalk_mix $c"
  if LM_CORPUS=$c LM_THREADS=6 nice -n 19 $PY qwalk_mix.py > results/qwalk_mix_$c.log 2>&1; then log "done  qwalk_mix $c"; else log "FAIL  qwalk_mix $c rc=$?"; fi
done
