#!/bin/bash
# 恒星＋記憶＋伝染＋進化（青空）。落ちたら再実行: tmux new -d -s tinystar ./run_stellar_mix.sh
cd "$(dirname "$0")" || exit 1
PY=${PY:-python3}
ST=results/pipeline_status.txt
log() { echo "$(date '+%F %T') $*" | tee -a "$ST"; }
if [ -e results/stellar_mix_aozora.json ]; then log "skip  stellar_mix aozora"; exit 0; fi
log "start stellar_mix aozora"
if LM_CORPUS=aozora nice -n 19 $PY stellar_mix.py > results/stellar_mix_aozora.log 2>&1; then log "done  stellar_mix aozora"; else log "FAIL  stellar_mix aozora rc=$?"; fi
