#!/bin/bash
# <unk> を1字として数え直した units_mix の再計算（保存した確率を使う）。落ちたら再実行: tmux new -d -s tinyfix ./run_units_mix_fix.sh
cd "$(dirname "$0")" || exit 1
PY=${PY:-python3}
ST=results/pipeline_status.txt
log() { echo "$(date '+%F %T') $*" | tee -a "$ST"; }
# 訂正後の数え方で計算した印（unk_counts_as_one_char）がある結果だけ飛ばす（2026-11-29 Codex 公開前レビュー）
run() { local out=$1; shift; grep -q '"unk_counts_as_one_char": true' results/$out.json 2>/dev/null && return 0; log "start fix $out"; if env "$@" nice -n 19 $PY units_mix.py ${CKS} > results/$out.log 2>&1; then log "done  fix $out"; else log "FAIL  fix $out"; fi; }
CKS="checkpoints/aozora_units_48k.pt" run units_mix_aozora_48k LM_CORPUS=aozora LM_TAG=_48k LM_THREADS=6
CKS="checkpoints/aozora_units_48k.pt checkpoints/aozora_units_24k.pt" run units_mix_aozora_48k24k LM_CORPUS=aozora LM_GPT_TAGS=_48k, LM_OUT_TAG=_48k24k LM_THREADS=6
CKS="checkpoints/aozora_rnn_units_24k.pt" run units_mix_aozora_rnn24k LM_CORPUS=aozora LM_GPT_TAGS=_rnn24k LM_OUT_TAG=_rnn24k LM_THREADS=6
