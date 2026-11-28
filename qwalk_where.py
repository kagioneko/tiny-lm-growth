"""量子ウォークはどんな場面で効くのか — キャッシュと「得したビット」を場面ごとに分けて数える（2026-11-28）。

単体だと量子ウォーク（family_f の F1）は土台を 0.18 改善するのに、全部載せでは進化が重み 0 にした（キャッシュに吸収）。
そこで test の1字ずつ、土台 P0（数え上げ n-gram）に対して
  Q   = (1−μ)·P0 + μ·P_Q(·|直前の字)      量子ウォーク（valid で選んだ k・β・α・μ）
  C   = (1−λ)·P0 + λ·キャッシュ(H)        混ぜ合わせ型キャッシュ（第4弾で選んだ λ・H。痕跡が空なら P0）
  QC  = (1−μ−λ)·P0 + μ·P_Q + λ·キャッシュ  両方
がそれぞれ何ビット得したか（log2 P_x − log2 P0、正が得）を、場面ごとに平均する。
場面: 作品の書き出しからの距離（青空のみ、元ファイルから作品の長さを数え直して復元）／当てる字が直前 3000 字に出ていたか／字の種類。
値は記述のためのもの（設定は既存の valid 選択をそのまま使い、test を見て何も選ばない）。
  LM_CORPUS=aozora python qwalk_where.py
"""
import json
import math
import os
import pathlib

import numpy as np

import family_f as F
from gpt_cache import cache_probs
from memory_lm import NgramBase
from mix_all import ngram_probs
from sleep_growth import build_vocab, encode, load

LOG2 = math.log(2)


def work_starts_aozora(test_text):
    """corpus_aozora.py と同じ規則で test の作品（10本に1本）を並べ、各作品の書き出し位置を返す。"""
    from corpus_aozora import D, clean
    works = sorted(D.glob("raw/*.txt"), key=lambda p: int(p.stem))
    starts, pos = [], 0
    for i, p in enumerate(works):
        if i % 10 != 9:
            continue
        _, _, text = p.read_text(encoding="utf-8").partition("\n")
        starts.append(pos)
        pos += len(clean(text))
    if pos != len(test_text):
        raise SystemExit(f"作品の長さの合計 {pos} が test の長さ {len(test_text)} と合わない")
    return np.array(starts)


def char_kind(ch):
    if len(ch) != 1:
        return "未知の字（<unk>）"
    o = ord(ch)
    if 0x3041 <= o <= 0x309F:
        return "ひらがな"
    if 0x30A0 <= o <= 0x30FF:
        return "カタカナ"
    if 0x4E00 <= o <= 0x9FFF or 0x3400 <= o <= 0x4DBF:
        return "漢字"
    if ch in "。、「」『』！？・…―（）\n　 ":
        return "記号・改行"
    return "その他"


def main():
    corpus = os.environ.get("LM_CORPUS", "aozora")
    ff = json.loads(pathlib.Path(f"results/family_f_{corpus}.json").read_text())
    f1 = ff["chosen"]["F1"]
    order = ff["order"]
    mc = json.loads(pathlib.Path(f"results/memory_{corpus}.json").read_text())
    texts = load()
    itos, stoi = build_vocab(texts["train"])
    V = len(itos)
    split = os.environ.get("LM_SPLIT", "test")           # valid でも同じ分析をする（Codex 公開前レビュー: 設計を test 分析に頼らない）
    tr, te = encode(texts["train"], stoi), encode(texts[split], stoi)
    base = NgramBase(tr, V, order)
    p0 = ngram_probs(base, te)
    Q, _ = F.walk_tables(F.transition(tr, V), f1["k"], f1["beta"], f1["alpha"])
    pq = np.empty(len(te))
    pq[0] = p0[0]
    pq[1:] = Q[te[:-1], te[1:]]
    cache_cfg = mc["chosen"]["mixture_ref"]                 # 第4弾で valid で選んだ混ぜ合わせ型キャッシュ
    lam = float(cache_cfg.get("lambda", 0.1))
    H = float(cache_cfg.get("H", 3000 if corpus == "aozora" else 300))
    pc = cache_probs(te, [H])[0]
    pc = np.where(np.isnan(pc), p0, pc)
    mu = float(f1["mu"])
    P = {"Q": (1 - mu) * p0 + mu * pq, "C": (1 - lam) * p0 + lam * pc, "QC": (1 - mu - lam) * p0 + mu * pq + lam * pc}
    gain = {k: (np.log(v) - np.log(p0)) / LOG2 for k, v in P.items()}
    gain["QC−C"] = gain["QC"] - gain["C"]               # キャッシュの上に量子ウォークを足した分

    # 場面
    N = len(te)
    seen = np.zeros(N, dtype=bool)
    last = {}
    for t, c in enumerate(te.tolist()):
        seen[t] = c in last and t - last[c] <= 3000
        last[c] = t
    chars = [itos[c] if c < len(itos) else "?" for c in te.tolist()]
    groups = {"当てる字が直前3000字に": np.where(seen, "出ていた", "出ていない")}
    groups["字の種類"] = np.array([char_kind(ch) for ch in chars])
    if corpus == "aozora":
        from qwalk_gate import work_starts
        starts = work_starts(9 if split == "test" else 8, texts[split])
        idx = np.searchsorted(starts, np.arange(N), side="right") - 1
        dist = np.arange(N) - starts[idx]
        groups["作品の書き出しから"] = np.select([dist < 100, dist < 1000, dist < 10000], ["〜100字", "100〜1000字", "1000〜1万字"], "1万字〜")
    res = {"corpus": corpus, "settings": {"walk": {k: f1[k] for k in ("k", "beta", "alpha", "mu")}, "cache": {"lambda": lam, "H": H},
                                          "order": order},
           "overall_bpc": {"base": float(-np.log2(p0).mean()), **{k: float(-np.log2(v).mean()) for k, v in P.items()}},
           "groups": {}}
    for gname, lab in groups.items():
        res["groups"][gname] = {}
        for v in sorted(set(lab.tolist())):
            m = lab == v
            res["groups"][gname][v] = {"share": float(m.mean()), **{k: float(g[m].mean()) for k, g in gain.items()},
                                       "Q_wins_C": float((gain["Q"][m] > gain["C"][m]).mean())}
    res["split"] = split
    pathlib.Path(f"results/qwalk_where_{corpus}{'' if split == 'test' else '_' + split}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res["overall_bpc"], ensure_ascii=False))
    for gname, d in res["groups"].items():
        print(f"== {gname}（1字あたり得したビット。Q=量子, C=キャッシュ, QC−C=キャッシュの上に量子を足した分）")
        for v, r in d.items():
            print(f"  {v:10s} 割合 {r['share']:.3f} | Q {r['Q']:+.3f}  C {r['C']:+.3f}  QC {r['QC']:+.3f}  QC−C {r['QC−C']:+.4f} | Q が C に勝つ字 {r['Q_wins_C']:.2f}")


if __name__ == "__main__":
    main()
