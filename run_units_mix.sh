#!/bin/bash
# 単位の全部載せ（48k 単位 GPT＋単位の n-gram・キャッシュ・広がり・一様）。
# 落ちたら再実行: tmux new -d -s tinyumix ./run_units_mix.sh  （GPT の確率は npy に保存済みなら再利用）
cd "$(dirname "$0")" || exit 1
PY=${PY:-python3}
ST=results/pipeline_status.txt
log() { echo "$(date '+%F %T') $*" | tee -a "$ST"; }
OUT=results/units_mix_aozora_48k.json
[ -e $OUT ] && { log "skip  units_mix aozora 48k（済み）"; exit 0; }
log "start units_mix aozora 48k"
if LM_CORPUS=aozora LM_TAG=_48k LM_THREADS=6 nice -n 19 $PY units_mix.py checkpoints/aozora_units_48k.pt > results/units_mix_aozora_48k.log 2>&1; then
  log "done  units_mix aozora 48k"; else log "FAIL  units_mix aozora 48k rc=$?"; fi
