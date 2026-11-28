"""トークナイザーのはしご（第1段: 数え上げ n-gram）— 「作った LM にちょうどいいトークナイザー」を探す（2026-11-28〜）。

恒星LM（family_stellar.py）の合体（BPE と同じ貪欲法、長さの上限 Lmax＝超新星）を、合体の数 M と Lmax を振って比べる。
合体は順番に積み重なるので、Lmax ごとに M=最大まで1回学べば、途中の M はその先頭を使えばよい（同じトークナイザーになる）。
各 (Lmax, M) で:
  - 1字あたりの単位数（どれだけ縮むか）・語彙の大きさ・埋め込み表の部品数（d=256 のとき）
  - 数え上げ n-gram（補間つき絶対値割引、文脈 k 単位）の bits/char。k は valid（先頭 LM_VALID_LIMIT 字）で選び、test は1回だけ
bits/char = Σ 単位の bits / 文字数（区切り方を1通りに決めた符号長＝本当の確率より悪い側の値。恒星LMと同じ）。
結果は results/tok_ladder_{corpus}.json に1設定ずつ保存し、済んだ設定は飛ばす（落ちても続きから）。
  LM_CORPUS=aozora python tok_ladder.py
"""
import json
import math
import os
import pathlib
import sys
import time

import numpy as np

from family_stellar import apply_merge, bits_per_char, learn_merges
from memory_lm import NgramBase
from sleep_growth import build_vocab, encode, load

MS = [int(x) for x in os.environ.get("LM_TOK_MS", "0,300,1000,3000,10000").split(",")]
LMAXES = [int(x) for x in os.environ.get("LM_TOK_LMAX", "2,4,8").split(",")]
KS = [1, 2, 3]
D_EMB = 256


def segment_snapshots(ids, merges, ms):
    """merges を順に当てながら、合体数が ms のときの区切りを取っておく。"""
    want = sorted(set(ms))
    out = {}
    seq = ids.astype(np.int64)
    if 0 in want:
        out[0] = seq.copy()
    for i, (a, b, new) in enumerate(merges, 1):
        seq = apply_merge(seq, a, b, new)
        if i in want:
            out[i] = seq.copy()
    for m in want:                                   # 合体が途中で尽きた（もう2回以上出る組がない）ときは最後の形
        out.setdefault(m, seq.copy())
    return out


def main():
    pathlib.Path("results").mkdir(exist_ok=True)
    corpus = os.environ.get("LM_CORPUS", "aozora")
    vlim = int(os.environ.get("LM_VALID_LIMIT", "100000"))
    learn_chars = int(os.environ.get("LM_TOK_LEARN_CHARS", "1000000"))
    out_p = pathlib.Path(f"results/tok_ladder_{corpus}.json")
    res = json.loads(out_p.read_text()) if out_p.exists() else {"corpus": corpus, "configs": {}}
    texts = load()
    itos, stoi = build_vocab(texts["train"])
    V = len(itos)
    tr, va, te = (encode(texts[k], stoi) for k in ("train", "valid", "test"))
    va = va[:vlim]
    print(f"[{corpus}] 字 {V}・train {len(tr):,} 字・valid {len(va):,}・test {len(te):,}", flush=True)
    for lmax in LMAXES:
        if all(f"L{lmax}_M{m}" in res["configs"] for m in MS):
            continue
        t0 = time.time()
        merges, lens = learn_merges(tr[:learn_chars], V, max(MS), lmax)
        print(f"  Lmax={lmax}: 合体 {len(merges)} 回を学習（{time.time() - t0:.0f}s）", flush=True)
        snaps = {name: segment_snapshots(x, merges, MS) for name, x in (("train", tr), ("valid", va), ("test", te))}
        for m in MS:
            key = f"L{lmax}_M{m}"
            if key in res["configs"]:
                continue
            t1 = time.time()
            Vt = V + min(m, len(merges))
            trs, vas, tes = snaps["train"][m], snaps["valid"][m], snaps["test"][m]
            valid = {}
            for k in KS:
                base = NgramBase(trs, Vt, k)
                valid[k] = bits_per_char(base, vas, len(va))
            kbest = min(valid, key=valid.get)
            base = NgramBase(trs, Vt, kbest)
            test = bits_per_char(base, tes, len(te))
            unit_lens = np.array(lens[:Vt])
            res["configs"][key] = {
                "Lmax": lmax, "M": min(m, len(merges)), "vocab": Vt,
                "units_per_char": len(tes) / len(te), "chars_per_unit": len(te) / len(tes),
                "mean_unit_len_in_vocab": float(unit_lens.mean()), "max_unit_len": int(unit_lens.max()),
                "emb_params_d256": Vt * D_EMB,
                "valid_by_k": {str(k): v for k, v in valid.items()}, "k": kbest, "test_bpc": test,
                "sec": round(time.time() - t1, 1),
            }
            out_p.write_text(json.dumps(res, ensure_ascii=False, indent=1))
            print(f"  {key}: 語彙 {Vt}・1字あたり {len(tes) / len(te):.3f} 単位・k={kbest} → test {test:.4f}"
                  f"（valid {valid[kbest]:.4f}、{time.time() - t1:.0f}s）", flush=True)


if __name__ == "__main__":
    sys.exit(main())
