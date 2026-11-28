#!/bin/bash
# 数理系5匹（量子ウォーク・組み紐・p進・ホモロジー・合体）を Zenn → 青空で。tinyunits（恒星単位 GPT）の終了を待ってから始める。
# 落ちたら再実行: tmux new -d -s tinymath ./run_math.sh （結果 JSON があれば飛ばす）
cd "$(dirname "$0")" || exit 1
PY=${PY:-python3}
ST=results/pipeline_status.txt
log() { echo "$(date '+%F %T') $*" | tee -a "$ST"; }
while tmux has-session -t tinyunits 2>/dev/null; do sleep 60; done
for c in zenn aozora; do
  if [ $c = zenn ]; then ORD=2; else ORD=3; fi
  if [ -e results/family_f_$c.json ]; then log "skip  math $c"; continue; fi
  log "start math $c"
  if LM_CORPUS=$c LM_THREADS=6 nice -n 19 $PY family_f.py --order $ORD --valid-chars 30000 > results/family_f_$c.log 2>&1; then
    log "done  math $c"; else log "FAIL  math $c rc=$?"; fi
done
