#!/bin/bash
# トークナイザーのはしご 第2段: 小さい GPT と minGRU（6層・d=256・文脈128マス、4000回）を、上限4字 × 合体 0/300/1000/3000/10000 で学習。
# 落ちたら再実行: tmux new -d -s tinytok2 ./run_tok_ladder2.sh （結果 JSON がある設定は飛ばす。学習は途中再開できない）
cd "$(dirname "$0")" || exit 1
PY=${PY:-python3}
ST=results/pipeline_status.txt
log() { echo "$(date '+%F %T') $*" | tee -a "$ST"; }
mkdir -p results/tok2 checkpoints/tok2
for arch in gpt rnn; do
  for M in 300 1000 0 3000 10000; do
    OUT=results/tok2/${arch}_L4_M${M}.json
    # 結果と重みの両方があるときだけ飛ばす（公開リポジトリを clone した直後は重みが無い）
    [ -e $OUT ] && [ -e checkpoints/tok2/${arch}_L4_M${M}.pt ] && continue
    log "start tok2 ${arch} L4 M${M}"
    if LM_CORPUS=aozora LM_TOK_M=$M LM_TOK_LMAX=4 LM_THREADS=6 nice -n 19 $PY neural_units.py --arch $arch --steps 4000 --eval-every 1000 \
         --valid-limit 100000 --save checkpoints/tok2/${arch}_L4_M${M}.pt --out $OUT > results/tok2/${arch}_L4_M${M}.log 2>&1; then
      log "done  tok2 ${arch} L4 M${M}"; else log "FAIL  tok2 ${arch} L4 M${M} rc=$?"; fi
  done
done
