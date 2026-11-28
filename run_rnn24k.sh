#!/bin/bash
# Transformer を使わないちびLM（minGRU＋トークンシフト、rnn_lm.py）を GPT 24k と同じ条件で育てる → 読みながら学習＋夜 → 単位の全部載せ。
# 落ちたら再実行: tmux new -d -s tinyrnn ./run_rnn24k.sh   （済んだ段は飛ばす。学習そのものは途中再開できない）
cd "$(dirname "$0")" || exit 1
PY=${PY:-python3}
ST=results/pipeline_status.txt
log() { echo "$(date '+%F %T') $*" | tee -a "$ST"; }
TR=results/neural_units_rnn_aozora_24k.json
if [ ! -e $TR ] || [ ! -e checkpoints/aozora_rnn_units_24k.pt ]; then   # 重みが無ければ（clone 直後など）学び直す
  log "start rnn units aozora 24k"
  if LM_CORPUS=aozora LM_THREADS=6 nice -n 19 $PY neural_units.py --arch rnn --steps 24000 --eval-every 1000 --valid-limit 100000 \
       --save checkpoints/aozora_rnn_units_24k.pt --out $TR > results/neural_units_rnn_aozora_24k.log 2>&1; then
    log "done  rnn units aozora 24k"; else log "FAIL  rnn units aozora 24k rc=$?"; exit 1; fi
fi
DY=results/units_dyn_aozora_rnn24k.json
if ! grep -q dynamic_sleep $DY 2>/dev/null; then
  log "start units_dyn rnn 24k"
  if LM_CORPUS=aozora LM_TAG=_rnn24k LM_DYN_LRS=3e-5,1e-4,3e-4 LM_THREADS=6 nice -n 19 $PY units_dyn.py checkpoints/aozora_rnn_units_24k.pt >> results/units_dyn_aozora_rnn24k.log 2>&1; then
    log "done  units_dyn rnn 24k"; else log "FAIL  units_dyn rnn 24k rc=$?"; exit 1; fi
fi
MX=results/units_mix_aozora_rnn24k.json
if [ ! -e $MX ]; then
  log "start units_mix rnn 24k（Transformer なしの全部載せ）"
  if LM_CORPUS=aozora LM_GPT_TAGS=_rnn24k LM_OUT_TAG=_rnn24k LM_THREADS=6 nice -n 19 $PY units_mix.py checkpoints/aozora_rnn_units_24k.pt > results/units_mix_aozora_rnn24k.log 2>&1; then
    log "done  units_mix rnn 24k"; else log "FAIL  units_mix rnn 24k rc=$?"; fi
fi
