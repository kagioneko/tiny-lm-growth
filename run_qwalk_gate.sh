#!/bin/bash
# 場面で切り替える混ぜ方（量子ウォーク）。落ちたら再実行: tmux new -d -s tinyqg ./run_qwalk_gate.sh
cd "$(dirname "$0")" || exit 1
PY=${PY:-python3}
ST=results/pipeline_status.txt
log() { echo "$(date '+%F %T') $*" | tee -a "$ST"; }
[ -e results/qwalk_gate_aozora.json ] && { log "skip  qwalk_gate aozora（済み）"; exit 0; }
log "start qwalk_gate aozora"
if LM_CORPUS=aozora nice -n 19 $PY qwalk_gate.py > results/qwalk_gate_aozora.log 2>&1; then
  log "done  qwalk_gate aozora"; else log "FAIL  qwalk_gate aozora rc=$?"; fi
