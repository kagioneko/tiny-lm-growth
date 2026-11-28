#!/bin/bash
# 恒星単位 GPT 48000回 → 動的評価＋夜の読み返し（学習率は 3e-5〜3e-4 に広げる）。
# 落ちたら再実行: tmux new -d -s tinyu48 ./run_units48k.sh
#   学習は途中再開できない（結果 JSON が無ければ最初から）。動的評価は済んだ設定を飛ばす。
cd "$(dirname "$0")" || exit 1
PY=${PY:-python3}
ST=results/pipeline_status.txt
log() { echo "$(date '+%F %T') $*" | tee -a "$ST"; }
OUT=results/neural_units_aozora_48k.json
if [ ! -e $OUT ] || [ ! -e checkpoints/aozora_units_48k.pt ]; then   # 重みが無ければ（clone 直後など）学び直す
  log "start units aozora 48k"
  if LM_CORPUS=aozora LM_THREADS=6 nice -n 19 $PY neural_units.py --steps 48000 --eval-every 1000 --valid-limit 100000 \
       --save checkpoints/aozora_units_48k.pt --out $OUT > results/neural_units_aozora_48k.log 2>&1; then
    log "done  units aozora 48k"; else log "FAIL  units aozora 48k rc=$?"; exit 1; fi
fi
log "start units_dyn aozora 48k"
if LM_CORPUS=aozora LM_TAG=_48k LM_DYN_LRS=3e-5,1e-4,3e-4 LM_THREADS=6 nice -n 19 $PY units_dyn.py checkpoints/aozora_units_48k.pt >> results/units_dyn_aozora_48k.log 2>&1; then
  log "done  units_dyn aozora 48k"; else log "FAIL  units_dyn aozora 48k rc=$?"; fi
