"""恒星LM（字が合体して複合語になる）を教材で育てる — 追加組（DESIGN_more.md の S）。

原典（Stellar LM v0.1）: 語が重力で近づくと核融合して複合語になり、重すぎる（臨界質量を超えた）星は超新星で元の語に散る。確率版:
  融合  : train でいちばん多く隣り合う単位の組を合体させる（BPE と同じ貪欲法）を M 回。
  超新星: 合体後の長さ（字数＝質量）が Lmax を超える組は合体させない。
  単位の列に、土台と同じ補間つき絶対値割引の n-gram（文脈 = 直前 k 単位）。
  bits/char = Σ −log2 P(単位) / 文字数。区切り方を1通りに決めた符号長（同じ文字列を作る他の区切り方の確率は捨てる＝本当の値より悪い側）。
M=0 は字の n-gram と完全一致（対照）。(M, Lmax, k) は valid で選び、test は選んだ設定だけ。
"""
import json
import math
import os
import pathlib
import sys
import time

import numpy as np

from memory_lm import NgramBase
from sleep_growth import build_vocab, encode, load

LOG2 = math.log(2)


def learn_merges(ids, V, M, Lmax):
    """貪欲に M 回合体。返り値: merges [(a, b, new_id)] と各単位の字数 lens。"""
    seq = ids.astype(np.int64).copy()
    lens = [1] * V
    merges = []
    nxt = V
    for _ in range(M):
        key = seq[:-1] * (1 << 32) + seq[1:]
        uniq, cnt = np.unique(key, return_counts=True)
        a_all, b_all = uniq >> 32, uniq & ((1 << 32) - 1)
        L = np.asarray(lens)
        ok = (L[a_all] + L[b_all]) <= Lmax                   # 超新星: 重すぎる合体はしない
        if not ok.any():
            break
        j = np.argmax(np.where(ok, cnt, -1))
        if cnt[j] < 2:
            break
        a, b = int(a_all[j]), int(b_all[j])
        seq = apply_merge(seq, a, b, nxt)
        merges.append((a, b, nxt))
        lens.append(lens[a] + lens[b])
        nxt += 1
    return merges, lens


def apply_merge(seq, a, b, new):
    m = (seq[:-1] == a) & (seq[1:] == b)
    if a == b:                                                # aaa → (aa)a: 重ならないよう左から
        idx = np.flatnonzero(m)
        keep = []
        last = -2
        for i in idx:
            if i > last + 1:
                keep.append(i)
                last = i
        m = np.zeros_like(m)
        m[keep] = True
    pos = np.flatnonzero(m)
    out = seq.copy()
    out[pos] = new
    drop = np.zeros(len(seq), dtype=bool)
    drop[pos + 1] = True
    return out[~drop]


def segment(ids, merges):
    seq = ids.astype(np.int64)
    for a, b, new in merges:
        seq = apply_merge(seq, a, b, new)
    return seq


def bits_per_char(base, toks, n_chars):
    L = toks.tolist()
    nll = -math.log(base.uni[L[0]])
    for t in range(1, len(L)):
        nll -= math.log(base.dist(L[max(0, t - base.order):t])[L[t]])
    return nll / n_chars / LOG2


def main():
    pathlib.Path("results").mkdir(exist_ok=True)
    corpus = os.environ.get("LM_CORPUS", "zenn")
    vlim = int(os.environ.get("LM_VALID_LIMIT", "100000"))
    out_p = pathlib.Path(f"results/family_stellar_{corpus}.json")
    res = json.loads(out_p.read_text()) if out_p.exists() else {"corpus": corpus, "valid": {}}
    texts = load()
    itos, stoi = build_vocab(texts["train"])
    V = len(itos)
    tr, va, te = (encode(texts[k], stoi) for k in ("train", "valid", "test"))
    va = va[:vlim]
    Ms = [0, 300, 1000, 3000]
    Lmaxs = [2, 4, 8]
    ks = [1, 2, 3]
    learn_src = tr[:int(os.environ.get("LM_MERGE_LEARN", "1000000"))]   # 合体の学習は train の先頭（速さのため）
    res.update({"Ms": Ms, "Lmaxs": Lmaxs, "ks": ks, "merge_learn_chars": len(learn_src), "valid_chars": len(va)})
    cache = {}
    for M in Ms:
        for Lmax in (Lmaxs if M else [1]):
            t0 = time.time()
            merges, lens = learn_merges(learn_src, V, M, Lmax) if M else ([], [1] * V)
            Vt = V + len(merges)
            trs, vas = segment(tr, merges), segment(va, merges)
            cache[(M, Lmax)] = (merges, Vt)
            for k in ks:
                key = f"M{M}|L{Lmax}|k{k}"
                if key in res["valid"]:
                    continue
                base = NgramBase(trs, Vt, k)
                b = bits_per_char(base, vas, len(va))
                res["valid"][key] = {"M": M, "Lmax": Lmax, "k": k, "units": Vt, "merges": len(merges),
                                     "tok_per_char": round(len(vas) / len(va), 4), "bpc": b}
                out_p.write_text(json.dumps(res, ensure_ascii=False, indent=1))
                print(f"[{corpus}] {key}: valid {b:.4f}（単位 {Vt}・1字あたり {len(vas) / len(va):.3f} 単位・{time.time() - t0:.0f}s）",
                      flush=True)
    best = min(res["valid"].values(), key=lambda r: r["bpc"])
    best_char = min((r for r in res["valid"].values() if r["M"] == 0), key=lambda r: r["bpc"])
    res["test"] = {}
    for name, cfg in (("stellar", best), ("char_ngram", best_char)):
        merges, Vt = cache.get((cfg["M"], cfg["Lmax"])) or (learn_merges(learn_src, V, cfg["M"], cfg["Lmax"])[0], None)
        Vt = V + len(merges)
        base = NgramBase(segment(tr, merges), Vt, cfg["k"])
        res["test"][name] = {**cfg, "test_bpc": bits_per_char(base, segment(te, merges), len(te))}
        if name == "stellar" and corpus == "aozora":           # Zenn（作者の記事）由来の断片は保存しない
            res["sample_units"] = ["".join(expand(u, merges, V, itos)) for u in range(V, min(Vt, V + 40))][:40]
    out_p.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(f"[{corpus}] test: 恒星 {res['test']['stellar']['test_bpc']:.4f}（{best}）/ 字の n-gram {res['test']['char_ngram']['test_bpc']:.4f}",
          flush=True)


def expand(u, merges, V, itos):
    if u < V:
        return [itos[u]]
    a, b, _ = merges[u - V]
    return expand(a, merges, V, itos) + expand(b, merges, V, itos)


if __name__ == "__main__":
    sys.setrecursionlimit(10000)
    main()
