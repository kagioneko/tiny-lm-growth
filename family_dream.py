"""夢LM（夢で使った遷移が、起きている間の遷移に染み込む）を教材で育てる — 追加組（DESIGN_more.md の D）。

原典（Dream LM v0.1）: 覚醒の遷移 W と夢の遷移 D を持ち、夢で実際に使った遷移を割合 ε だけ覚醒側に混ぜていく（汚染が蓄積）。確率版:
  覚醒 = train の数え上げ n-gram（土台）。夢 = いまのモデルから温度 T でサンプリングした文章（自分の生成）。
  1晩ごとに、train の r 倍の長さの夢を見て、その数え上げを足す（夢は晩ごとに積み重なる）。G 晩後のモデルで bits/char。
  「自分の生成で学ぶと劣化する（モデル崩壊）」の玩具版。r=0（夢なし）は土台と完全一致（対照）。
(r, T, G) は valid で選び、test は選んだ設定だけ。
"""
import json
import math
import os
import pathlib
import time

import numpy as np

from memory_lm import NgramBase
from sleep_growth import build_vocab, encode, load

LOG2 = math.log(2)


def dream(base, n, T, rng, start):
    out = np.empty(n, dtype=np.int64)
    hist = list(start)
    u = rng.random(n)
    for i in range(n):
        p = base.dist(hist[-base.order:] if base.order else [])
        if T != 1.0:
            p = p ** (1.0 / T)
        cs = np.cumsum(p)
        c = int(np.searchsorted(cs, u[i] * cs[-1]))
        c = min(c, len(p) - 1)
        out[i] = c
        hist.append(c)
        if len(hist) > 16:
            del hist[:-8]
    return out


def bpc(base, ids):
    L = ids.tolist()
    nll = 0.0
    for t in range(1, len(L)):
        nll -= math.log(base.dist(L[max(0, t - base.order):t])[L[t]])
    return nll / (len(L) - 1) / LOG2


def main():
    pathlib.Path("results").mkdir(exist_ok=True)
    corpus = os.environ.get("LM_CORPUS", "zenn")
    order = int(os.environ.get("LM_ORDER", "2"))
    vlim = int(os.environ.get("LM_VALID_LIMIT", "100000"))
    out_p = pathlib.Path(f"results/family_dream_{corpus}.json")
    res = json.loads(out_p.read_text()) if out_p.exists() else {"corpus": corpus, "order": order, "valid": {}}
    texts = load()
    itos, stoi = build_vocab(texts["train"])
    V = len(itos)
    tr, va, te = (encode(texts[k], stoi) for k in ("train", "valid", "test"))
    va = va[:vlim]
    rs, Ts, G = [0.05, 0.2], [0.7, 1.0, 1.3], 3
    res.update({"rs": rs, "Ts": Ts, "G": G, "valid_chars": len(va)})
    if "base" not in res["valid"]:
        res["valid"]["base"] = {"r": 0, "T": 1.0, "g": 0, "bpc": bpc(NgramBase(tr, V, order), va)}
        out_p.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(f"[{corpus}] 土台 valid {res['valid']['base']['bpc']:.4f}", flush=True)
    samples = {}
    for r in rs:
        for T in Ts:
            if all(f"r{r}|T{T}|g{g}" in res["valid"] for g in range(1, G + 1)):
                continue
            rng = np.random.default_rng(0)
            corpus_ids = tr
            base = NgramBase(corpus_ids, V, order)
            for g in range(1, G + 1):
                t0 = time.time()
                d = dream(base, int(r * len(tr)), T, rng, tr[:order])
                corpus_ids = np.concatenate([corpus_ids, d])        # 夢の数え上げを積み重ねる
                base = NgramBase(corpus_ids, V, order)
                b = bpc(base, va)
                res["valid"][f"r{r}|T{T}|g{g}"] = {"r": r, "T": T, "g": g, "bpc": b}
                samples[f"r{r}|T{T}|g{g}"] = "".join(itos[i] for i in d[:120])
                out_p.write_text(json.dumps(res, ensure_ascii=False, indent=1))
                print(f"[{corpus}] r={r} T={T} 晩{g}: valid {b:.4f}（{time.time() - t0:.0f}s）", flush=True)
    best = min(res["valid"].values(), key=lambda x: x["bpc"])
    res["chosen"] = best
    rng = np.random.default_rng(0)
    corpus_ids = tr
    base = NgramBase(corpus_ids, V, order)
    for g in range(1, best["g"] + 1):
        d = dream(base, int(best["r"] * len(tr)), best["T"], rng, tr[:order])
        corpus_ids = np.concatenate([corpus_ids, d])
        base = NgramBase(corpus_ids, V, order)
    res["test"] = {"base": bpc(NgramBase(tr, V, order), te), "dream": bpc(base, te), "chosen": best}
    if corpus == "aozora":
        res["dream_samples"] = samples                          # 青空文庫（著作権切れ）由来の生成文だけ残す
    else:
        res.pop("dream_samples", None)                          # 以前の実行で残った Zenn 由来の生成文も消す
    out_p.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(f"[{corpus}] test: 土台 {res['test']['base']:.4f} / 夢 {res['test']['dream']:.4f}（{best}）", flush=True)


if __name__ == "__main__":
    main()
