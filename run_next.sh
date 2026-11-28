#!/bin/bash
# 11/24 夕: 伝染の広がり分布を全部混ぜに → 睡眠の格子拡張（48k のみ）→ 最新版で全部混ぜを取り直し。
# 落ちたら再実行: tmux new -d -s tinynext ./run_next.sh （各段は印ファイルで飛ばす）
cd "$(dirname "$0")" || exit 1
mkdir -p results/next
PY=${PY:-python3}
ST=results/pipeline_status.txt
log() { echo "$(date '+%F %T') $*" | tee -a "$ST"; }
step() {
  local name=$1; shift
  local m="results/next/$name.done"
  if [ -e "$m" ]; then log "skip  next $name"; return 0; fi
  log "start next $name"
  if "$@"; then touch "$m"; log "done  next $name"; else log "FAIL  next $name rc=$?"; return 1; fi
}
CK="checkpoints/aozora_iid_48k.pt checkpoints/aozora_iid_24k.pt"
export LM_CORPUS=aozora
log "=== next 起動 ==="
# 1) 今の睡眠版（N16 R16）に広がり分布を足す
step spread1 bash -c "LM_MIX_DYN=1 LM_MIX_PREFIX=sleep_dyn LM_MIX_SPREAD=30,300 nice -n 19 $PY mix_all.py $CK > results/mix_all_aozora_sleep_dyn_spread.log 2>&1 && cp results/mix_all_aozora_sleep_dyn_spread.json results/next/mix_spread_round1.json"
# 2) 睡眠の格子拡張（48k だけ。済んだ設定は飛ばす）。前の結果を退避してから
step keep_round1 bash -c "cp results/mix_all_aozora_sleep_dyn.json results/next/mix_sleep_round1.json && cp results/sleep_dyn_aozora_aozora_iid_48k.json results/next/sleep48k_round1.json"
step sleep_extra bash -c "LM_SLEEP_EXTRA=1 nice -n 19 $PY sleep_dyn.py checkpoints/aozora_iid_48k.pt >> results/sleep_dyn_aozora_aozora_iid_48k.log 2>&1"
# 3) 最新の睡眠版で全部混ぜ（広がりなし・あり）を取り直す
step remix bash -c "LM_MIX_DYN=1 LM_MIX_PREFIX=sleep_dyn nice -n 19 $PY mix_all.py $CK > results/mix_all_aozora_sleep_dyn.log 2>&1"
step remix_spread bash -c "LM_MIX_DYN=1 LM_MIX_PREFIX=sleep_dyn LM_MIX_SPREAD=30,300 nice -n 19 $PY mix_all.py $CK > results/mix_all_aozora_sleep_dyn_spread.log 2>&1"
log "=== next 終了 ==="
