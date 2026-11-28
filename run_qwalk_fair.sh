#!/bin/bash
# 量子対古典の公平な比べ直し＋場面分析を valid でもやり直す。落ちたら再実行: tmux new -d -s tinyqf ./run_qwalk_fair.sh
cd "$(dirname "$0")" || exit 1
PY=${PY:-python3}
ST=results/pipeline_status.txt
log() { echo "$(date '+%F %T') $*" | tee -a "$ST"; }
for c in aozora zenn; do
  [ -e results/qwalk_fair_$c.json ] || { log "start qwalk_fair $c"; LM_CORPUS=$c nice -n 19 $PY qwalk_fair.py > results/qwalk_fair_$c.log 2>&1 && log "done  qwalk_fair $c" || log "FAIL  qwalk_fair $c"; }
done
[ -e results/qwalk_where_aozora_valid.json ] || { log "start qwalk_where aozora valid"; LM_CORPUS=aozora LM_SPLIT=valid nice -n 19 $PY qwalk_where.py > results/qwalk_where_aozora_valid.log 2>&1 && log "done  qwalk_where aozora valid" || log "FAIL  qwalk_where aozora valid"; }
