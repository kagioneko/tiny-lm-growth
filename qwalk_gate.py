"""場面で切り替える混ぜ方 — 量子ウォークを「効く場面」だけで使えるか（2026-11-28、qwalk_where.py の続き）。

qwalk_where の結果: 当てる字が直前 3000 字に出ていない（初登場）とき量子ウォークは大きく効き、出ていた（再登場）ときは
キャッシュの邪魔になって、差し引きほぼ 0。初登場かどうかは当てる前には分からないので、当てる前に分かる手がかりで切り替える:
  s1 = 土台 P0 の予測のうち、直前 3000 字に出た字に乗っている確率の合計（低いほど初登場が来そう）→ valid の分位で5段階
  s2 = 作品の書き出しから 100 字以内か
場面（5×2＝10通り）ごとに、部品 [P0, 量子ウォーク, キャッシュ H=300, キャッシュ H=3000] の重みを valid で EM。
test は選んだ重みで1回だけ。比べる相手: 場面で分けない1つの重み（量子ありと、量子なし）。
  LM_CORPUS=aozora python qwalk_gate.py
"""
import json
import math
import os
import pathlib

import numpy as np

import family_f as F
from gpt_cache import cache_probs
from memory_lm import NgramBase
from mix_all import em, ngram_probs
from qwalk_where import work_starts_aozora
from sleep_growth import build_vocab, encode, load

LOG2 = math.log(2)
WINDOW = 3000
NBIN = 5


def work_starts(split_mod, text):
    if split_mod == 9:
        return work_starts_aozora(text)
    from corpus_aozora import D, clean
    works = sorted(D.glob("raw/*.txt"), key=lambda p: int(p.stem))
    starts, pos = [], 0
    for i, p in enumerate(works):
        if i % 10 != split_mod:
            continue
        _, _, t = p.read_text(encoding="utf-8").partition("\n")
        starts.append(pos)
        pos += len(clean(t))
    if pos != len(text):
        raise SystemExit("作品の長さの合計が合わない")
    return np.array(starts)


def recent_mass(base, ids):
    """各位置 t で、土台の予測分布のうち「直前 WINDOW 字に出た字」に乗っている確率の合計（t の字は見ない）。"""
    V = base.V
    last = np.full(V, -10 ** 9, dtype=np.int64)
    L = ids.tolist()
    out = np.empty(len(L))
    for t in range(len(L)):
        if t == 0:
            out[t] = 0.0
        else:
            d = base.dist(L[max(0, t - base.order):t])
            out[t] = float(d[(t - last) <= WINDOW].sum())
        last[L[t]] = t
    return out


def components(base, Q, ids):
    p0 = ngram_probs(base, ids)
    pq = np.empty(len(ids))
    pq[0] = p0[0]
    pq[1:] = Q[ids[:-1], ids[1:]]
    pc = cache_probs(ids, [300, 3000])
    pc = np.where(np.isnan(pc), p0[None, :], pc)
    return np.stack([p0, pq, pc[0], pc[1]], 1)


def bpc(P, w):
    return float(-np.log2(P @ w).mean())


def main():
    corpus = os.environ.get("LM_CORPUS", "aozora")
    ff = json.loads(pathlib.Path(f"results/family_f_{corpus}.json").read_text())
    f1, order = ff["chosen"]["F1"], ff["order"]
    texts = load()
    itos, stoi = build_vocab(texts["train"])
    V = len(itos)
    tr = encode(texts["train"], stoi)
    vtxt = texts["valid"]
    va, te = encode(vtxt, stoi), encode(texts["test"], stoi)
    base = NgramBase(tr, V, order)
    Q, _ = F.walk_tables(F.transition(tr, V), f1["k"], f1["beta"], f1["alpha"])
    data = {}
    for name, ids, txt, mod in (("valid", va, vtxt, 8), ("test", te, texts["test"], 9)):
        P = components(base, Q, ids)
        rm = recent_mass(base, ids)
        st = work_starts(mod, txt) if corpus == "aozora" else np.array([0])
        idx = np.searchsorted(st, np.arange(len(ids)), side="right") - 1
        early = (np.arange(len(ids)) - st[idx]) < 100
        data[name] = (P, rm, early)
        print(f"[{corpus}] {name}: {len(ids):,} 字の部品と手がかりを用意", flush=True)
    edges = np.quantile(data["valid"][1], np.linspace(0, 1, NBIN + 1)[1:-1])   # valid の分位で区切る

    def scene(rm, early):
        return np.digitize(rm, edges) * 2 + early.astype(int)

    names = ["土台", "量子ウォーク", "キャッシュH300", "キャッシュH3000"]
    Pv, Pt = data["valid"][0], data["test"][0]
    sv, stt = scene(*data["valid"][1:]), scene(*data["test"][1:])
    res = {"corpus": corpus, "components": names, "edges_recent_mass": edges.tolist(), "valid": {}, "test": {}, "scenes": {}}
    noq = [0, 2, 3]
    w_all = em(Pv)
    w_noq = np.zeros(4); w_noq[noq] = em(Pv[:, noq])
    for key, w in (("1つの重み・量子あり", w_all), ("1つの重み・量子なし", w_noq)):
        res["valid"][key], res["test"][key] = bpc(Pv, w), bpc(Pt, w)
        res.setdefault("weights", {})[key] = dict(zip(names, map(float, w)))
    # 場面ごと（量子あり / なし）
    for key, cols in (("場面ごと・量子あり", [0, 1, 2, 3]), ("場面ごと・量子なし", noq)):
        pv_mix, pt_mix = np.empty(len(Pv)), np.empty(len(Pt))
        for s in range(NBIN * 2):
            mv, mt = sv == s, stt == s
            if mv.sum() < 200:                          # 場面が少なすぎるときは全体の重み
                w = (w_all if 1 in cols else w_noq)
            else:
                w = np.zeros(4); w[cols] = em(Pv[mv][:, cols])
            pv_mix[mv], pt_mix[mt] = Pv[mv] @ w, Pt[mt] @ w
            if 1 in cols:
                res["scenes"][str(s)] = {"直前に出た字への確率（段階）": int(s // 2), "書き出し100字": bool(s % 2),
                                         "valid の字数": int(mv.sum()), "test の割合": float(mt.mean()),
                                         "重み": dict(zip(names, map(float, w)))}
        res["valid"][key], res["test"][key] = float(-np.log2(pv_mix).mean()), float(-np.log2(pt_mix).mean())
    pathlib.Path(f"results/qwalk_gate_{corpus}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    for key in res["test"]:
        print(f"  {key:12s} valid {res['valid'][key]:.4f}  test {res['test'][key]:.4f}")
    print("  場面ごとの量子ウォークの重み:", {k: round(v["重み"]["量子ウォーク"], 3) for k, v in res["scenes"].items()})


if __name__ == "__main__":
    main()
