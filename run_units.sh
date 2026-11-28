#!/bin/bash
# 恒星の単位で GPT 24000回（青空）。tinystar（stellar_mix）が終わるのを待ってから始める。
# 落ちたら再実行: tmux new -d -s tinyunits ./run_units.sh （学習は途中再開できず最初から。結果 JSON があれば飛ばす）
cd "$(dirname "$0")" || exit 1
PY=${PY:-python3}
ST=results/pipeline_status.txt
log() { echo "$(date '+%F %T') $*" | tee -a "$ST"; }
OUT=results/neural_units_aozora_24k.json
# 結果だけでなく学習済みの重みもそろっているときだけ飛ばす（公開リポジトリをそのまま clone した場合、重みは無い）
if [ -e $OUT ] && [ -e checkpoints/aozora_units_24k.pt ]; then log "skip  units aozora 24k"; exit 0; fi
while tmux has-session -t tinystar 2>/dev/null; do sleep 60; done
log "start units aozora 24k"
if LM_CORPUS=aozora LM_THREADS=6 nice -n 19 $PY neural_units.py --steps 24000 --eval-every 500 --valid-limit 100000 \
     --save checkpoints/aozora_units_24k.pt --out $OUT > results/neural_units_aozora_24k.log 2>&1; then
  log "done  units aozora 24k"; else log "FAIL  units aozora 24k rc=$?"; fi
