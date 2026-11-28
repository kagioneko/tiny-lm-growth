"""恒星＋記憶＋伝染を、進化でつまみ合わせ — 追加組の当たり2匹（恒星・進化）の組み合わせ。

恒星LM（family_stellar.py）の単位（字の合体）の列に、第4弾のキャッシュ・第6弾の伝染の広がり・一様を混ぜる:
  P(単位) = (1−λ−μ−u)·P_ng(単位) + λ·キャッシュ(半減期 Hc) + μ·広がり(半減期 Hs) + u/V_単位
キャッシュ・広がりは単位の列の上で数える（広がりは単位どうしの ±K 単位以内の共起 PPMI）。
つまみ5つは evolve_knobs.py と同じ進化（fitness = valid 前半、holdout = valid 後半）。比較: 恒星単体（λ=μ=u=0）と、
第4弾・第6弾で字の上で選んだ値をそのまま使う格子版。bits/char = Σ 単位の bits / 文字数。
  LM_CORPUS=aozora python stellar_mix.py
"""
import json
import math
import os
import pathlib

import numpy as np

import evolve_knobs as EK
from family_c import build_networks, pmi_matrix
from family_stellar import learn_merges, segment
from memory_lm import NgramBase
from sleep_growth import build_vocab, encode, load


def main():
    pathlib.Path("results").mkdir(exist_ok=True)
    corpus = os.environ.get("LM_CORPUS", "aozora")
    st = json.loads(pathlib.Path(f"results/family_stellar_{corpus}.json").read_text())
    cfg = st["test"]["stellar"]
    texts = load()
    itos, stoi = build_vocab(texts["train"])
    V = len(itos)
    tr, va, te = (encode(texts[k], stoi) for k in ("train", "valid", "test"))
    learn_src = tr[:st.get("merge_learn_chars", 1000000)]
    merges = learn_merges(learn_src, V, cfg["M"], cfg["Lmax"])[0] if cfg["M"] else []
    Vt = V + len(merges)
    half = int(os.environ.get("LM_FIT_CHARS", "50000"))
    trs = segment(tr, merges)
    fit_ids, hold_ids, te_ids = segment(va[:half], merges), segment(va[half:2 * half], merges), segment(te, merges)
    nchars = {"fitness": half, "holdout": len(va[half:2 * half]), "test": len(te)}
    base = NgramBase(trs, Vt, cfg["k"])
    W, _ = build_networks(pmi_matrix(trs, Vt, 40))          # 単位は平均 1.3 字なので ±40 単位 ≈ ±50 字
    print(f"[{corpus}] 恒星 M={cfg['M']} Lmax={cfg['Lmax']} k={cfg['k']}: 単位 {Vt}・fitness {len(fit_ids):,} 単位", flush=True)
    sc = {"fitness": EK.Scorer(base, fit_ids, W)}

    def per_char(scorer, name, g):          # Scorer は単位あたりの平均 → 文字あたりに直す
        return scorer.bpc(g) * (len(scorer.ids) - 1) / nchars[name]

    class FitScorer:                        # 進化は「文字あたり」で比べる（単位数が個体で変わらないので順位は同じ）
        def bpc(self, g):
            return per_char(sc["fitness"], "fitness", g)
    champ, hist = EK.evolve(FitScorer(), np.random.default_rng(EK.SEED))
    sc["holdout"], sc["test"] = EK.Scorer(base, hold_ids, W), EK.Scorer(base, te_ids, W)
    fc = json.loads(pathlib.Path(f"results/family_c_{corpus}.json").read_text())
    grid = [fc["A"]["lambda"], math.log10(fc["A"]["H"]), fc["chosen"]["C2"]["mu"], math.log10(fc["chosen"]["C2"]["H"]), 0.0]
    names = [x[0] for x in EK.GENES]
    res = {"corpus": corpus, "stellar": cfg, "units": Vt, "chars": nchars, "history": hist,
           "champion": dict(zip(names, map(float, champ))), "grid_from_chars": dict(zip(names, grid)), "scores": {}}
    for nm, g in (("champion", champ), ("grid_from_chars", grid), ("stellar_only", [0, 2, 0, 2, 0])):
        res["scores"][nm] = {k: per_char(sc[k], k, g) for k in ("fitness", "holdout", "test")}
    print(json.dumps(res["scores"], ensure_ascii=False, indent=1), flush=True)
    pathlib.Path(f"results/stellar_mix_{corpus}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
