#!/bin/bash
# 恒星単位 GPT に動的評価＋夜の読み返し。tinyqmix（量子ウォーク混ぜ）の終了を待ってから始める。
# 落ちたら再実行: tmux new -d -s tinyudyn ./run_units_dyn.sh （済んだ設定は JSON から飛ばす）
cd "$(dirname "$0")" || exit 1
PY=${PY:-python3}
ST=results/pipeline_status.txt
log() { echo "$(date '+%F %T') $*" | tee -a "$ST"; }
while tmux has-session -t tinyqmix 2>/dev/null; do sleep 60; done
if python3 -c "import json,sys; sys.exit(0 if 'dynamic_sleep' in json.load(open('results/units_dyn_aozora.json')).get('test',{}) else 1)" 2>/dev/null; then
  log "skip  units_dyn aozora"; exit 0; fi
log "start units_dyn aozora"
if LM_CORPUS=aozora LM_THREADS=6 nice -n 19 $PY units_dyn.py checkpoints/aozora_units_24k.pt >> results/units_dyn_aozora.log 2>&1; then
  log "done  units_dyn aozora"; else log "FAIL  units_dyn aozora rc=$?"; fi
