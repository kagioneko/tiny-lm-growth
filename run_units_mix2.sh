#!/bin/bash
# 単位の全部載せ・GPT 2匹（48k＋24k）。落ちたら再実行: tmux new -d -s tinyumix2 ./run_units_mix2.sh
cd "$(dirname "$0")" || exit 1
PY=${PY:-python3}
ST=results/pipeline_status.txt
log() { echo "$(date '+%F %T') $*" | tee -a "$ST"; }
OUT=results/units_mix_aozora_48k24k.json
[ -e $OUT ] && { log "skip  units_mix aozora 48k24k（済み）"; exit 0; }
log "start units_mix aozora 48k24k"
if LM_CORPUS=aozora LM_GPT_TAGS=_48k, LM_OUT_TAG=_48k24k LM_THREADS=6 nice -n 19 $PY units_mix.py checkpoints/aozora_units_48k.pt checkpoints/aozora_units_24k.pt > results/units_mix_aozora_48k24k.log 2>&1; then
  log "done  units_mix aozora 48k24k"; else log "FAIL  units_mix aozora 48k24k rc=$?"; fi
