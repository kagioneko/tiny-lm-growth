"""量子ウォーク＋記憶＋伝染を進化でつまみ合わせ — 数理系の当たり（Q-Walk）を数え上げ系の最良形に足す。

  P = (1−λ−μ−u−q)·P0 + λ·キャッシュ(Hc) + μ·伝染の広がり(Hs) + u/V + q·P_Q(·|直前の字)
P_Q は family_f.py の量子ウォーク（valid で選んだ k・β・α の表）。つまみ6つ（λ, log10 Hc, μ, log10 Hs, u, q）を
evolve_knobs.py と同じ進化で選ぶ（fitness = valid 前半、holdout = 後半）。比較: 量子なし（q=0）で同じ進化をした値
（evolve_knobs の結果）と、古典ウォークで同じことをした値。
"""
import json
import math
import os
import pathlib

import numpy as np

import evolve_knobs as EK
import family_f as F
from family_c import build_networks, pmi_matrix
from memory_lm import NgramBase
from sleep_growth import build_vocab, encode, load

LOG2 = math.log(2)
GENES = EK.GENES + [("q", 0.0, 0.4)]


class WalkScorer(EK.Scorer):
    def __init__(self, base, ids, W, table):
        super().__init__(base, ids, W)
        L = ids.tolist()
        self.pw = np.array([table[L[t - 1], L[t]] for t in range(1, len(L))])

    def bpc(self, g):
        lam, lhc, mu, lhs, u, q = g
        r = (1 - lam - mu - u - q) * self.p0 + lam * self.cache(10 ** lhc) + mu * self.spread(10 ** lhs) + u / self.V + q * self.pw
        return float(-np.log(r).mean() / LOG2)


def evolve(sc, rng):
    lo = np.array([x[1] for x in GENES])
    hi = np.array([x[2] for x in GENES])
    w_idx = [0, 2, 4, 5]                                   # 混ぜる重み（土台の分が残るように合計 0.95 以下）

    def fix(c):
        c = np.clip(c, lo, hi)
        if c[w_idx].sum() > 0.95:
            c[w_idx] *= 0.95 / c[w_idx].sum()
        return EK.quant(c)
    pop = [fix(lo + rng.random(len(GENES)) * (hi - lo)) for _ in range(EK.POP)]
    hist = []
    for gen in range(EK.GENS):
        fit = [sc.bpc(g) for g in pop]
        order = np.argsort(fit)
        hist.append({"gen": gen, "best": float(fit[order[0]]), "champion": [float(x) for x in pop[order[0]]]})
        print(f"  世代 {gen}: 最良 {fit[order[0]]:.4f}", flush=True)
        nxt = [pop[i] for i in order[:EK.ELITE]]
        while len(nxt) < EK.POP:
            par = []
            for _ in range(2):
                cand = rng.choice(EK.POP, EK.TOUR, replace=False)
                par.append(pop[min(cand, key=lambda i: fit[i])])
            child = np.where(rng.random(len(GENES)) < 0.5, par[0], par[1])
            child = child + (rng.random(len(GENES)) < EK.PMUT) * rng.normal(0, 0.1 * (hi - lo))
            nxt.append(fix(child))
        pop = nxt
    fit = [sc.bpc(g) for g in pop]
    return pop[int(np.argmin(fit))], hist


def main():
    pathlib.Path("results").mkdir(exist_ok=True)
    corpus = os.environ.get("LM_CORPUS", "aozora")
    texts = load()
    itos, stoi = build_vocab(texts["train"])
    V = len(itos)
    tr, va, te = (encode(texts[k], stoi) for k in ("train", "valid", "test"))
    fc = json.loads(pathlib.Path(f"results/family_c_{corpus}.json").read_text())
    ff = json.loads(pathlib.Path(f"results/family_f_{corpus}.json").read_text())["chosen"]["F1"]
    half = int(os.environ.get("LM_FIT_CHARS", str(min(len(va) // 2, 50000))))
    fit_ids, hold_ids = va[:half], va[half:2 * half]
    base = NgramBase(tr, V, fc["order"])
    W, _ = build_networks(pmi_matrix(tr, V, fc.get("window", 50)))
    Q, C = F.walk_tables(F.transition(tr, V), ff["k"], ff["beta"], ff["alpha"])
    res = {"corpus": corpus, "walk": {k: ff[k] for k in ("k", "beta", "alpha")}, "scores": {}, "champions": {}}
    names = [x[0] for x in GENES]
    for kind, table in (("quantum", Q), ("classical", C)):
        print(f"[{corpus}] {kind} walk", flush=True)
        sc = WalkScorer(base, fit_ids, W, table)
        champ, hist = evolve(sc, np.random.default_rng(EK.SEED))
        sh, st = WalkScorer(base, hold_ids, W, table), WalkScorer(base, te, W, table)
        res["champions"][kind] = dict(zip(names, map(float, champ)))
        res["scores"][kind] = {"fitness": sc.bpc(champ), "holdout": sh.bpc(champ), "test": st.bpc(champ)}
        res[f"history_{kind}"] = hist
        print(f"  {kind}: {res['scores'][kind]}  {res['champions'][kind]}", flush=True)
    ev = json.loads(pathlib.Path(f"results/evolve_knobs_{corpus}.json").read_text())
    res["scores"]["no_walk_evolved"] = ev["scores"]["champion"]
    print(json.dumps(res["scores"], ensure_ascii=False, indent=1), flush=True)
    pathlib.Path(f"results/qwalk_mix_{corpus}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
