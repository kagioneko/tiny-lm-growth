#!/bin/bash
# トークナイザーのはしご 第1段（数え上げ n-gram）。落ちたら再実行: tmux new -d -s tinytok ./run_tok_ladder.sh
# 済んだ設定は results/tok_ladder_aozora.json から飛ばす。
cd "$(dirname "$0")" || exit 1
PY=${PY:-python3}
ST=results/pipeline_status.txt
log() { echo "$(date '+%F %T') $*" | tee -a "$ST"; }
log "start tok_ladder aozora（Lmax 2,4,8 × M 0〜10000）"
if LM_CORPUS=aozora nice -n 19 $PY tok_ladder.py >> results/tok_ladder_aozora.log 2>&1; then
  log "done  tok_ladder aozora"; else log "FAIL  tok_ladder aozora rc=$?"; fi
