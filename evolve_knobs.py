"""進化LM（調整つまみを遺伝子として進化させる）を教材で育てる — 追加組（DESIGN_more.md の V）。

原典（Evolution LM v0.1）: 数え上げ n-gram＋キャッシュ＋一様ジャンプの調整つまみ5個を遺伝的アルゴリズムで進化させ、
fitness 分割の bits/char を適応度にする。ここでは12匹の数え上げ系の最良形（第6弾 C2）に一様ジャンプを足した混合
  P = (1−λ−μ−u)·P0 + λ·キャッシュ(半減期 Hc) + μ·伝染の広がり(半減期 Hs) + u/V
の5つ（λ, log10 Hc, μ, log10 Hs, u）を遺伝子にする（土台 P0 は固定の数え上げ n-gram）。
適応度 = valid の前半（fitness 区間）の bits/char。valid の後半（holdout）は進化に使わず、過適合の確認用。
比較: 格子探索で選んだ値（第6弾 C2 の λ,H,μ,H2、u=0）を同じ関数で測る。test は両者を1回ずつ。
設定は原典どおり: 個体 16（原典20）・世代 12（原典25）・トーナメント3・一様交叉・突然変異（遺伝子ごと確率0.2、σ=0.1×範囲）・エリート2・シード固定。
"""
import json
import math
import os
import pathlib

import numpy as np

from family_c import build_networks, pmi_matrix
from memory_lm import NgramBase
from sleep_growth import build_vocab, encode, load

LOG2 = math.log(2)
GENES = [("lam", 0.0, 0.5), ("log10_Hc", 1.0, 4.0), ("mu", 0.0, 0.2), ("log10_Hs", 1.0, 3.5), ("u", 0.0, 0.02)]
POP, GENS, TOUR, PMUT, ELITE, SEED = 16, 12, 3, 0.2, 2, 20261124


class Scorer:
    """位置ごとの土台確率と、半減期ごとのキャッシュ・広がり確率を覚えておき、混合の bits/char を速く出す。"""

    def __init__(self, base, ids, W):
        self.ids = ids
        L = ids.tolist()
        self.p0 = np.array([base.dist(L[max(0, t - base.order):t])[L[t]] for t in range(1, len(L))])
        self.W, self.V = W, base.V
        self.memo_c, self.memo_s = {}, {}

    def cache(self, H):
        H = round(H, 1)
        if H not in self.memo_c:
            dec = 0.5 ** (1.0 / H)
            V = self.V
            last = np.zeros(V, dtype=np.int64)
            val = np.zeros(V)
            S = 0.0
            out = np.zeros(len(self.ids) - 1)
            L = self.ids.tolist()
            for t, c in enumerate(L):
                if t > 0:
                    out[t - 1] = val[c] * dec ** (t - last[c]) / (S * dec) if S > 0 else 0.0
                val[c] = val[c] * dec ** (t - last[c]) + 1.0
                last[c] = t
                S = S * dec + 1.0
            self.memo_c[H] = out
        return self.memo_c[H]

    def spread(self, H):
        H = round(H, 1)
        if H not in self.memo_s:
            dec = 0.5 ** (1.0 / H)
            sp = np.zeros(self.V)
            S = 0.0
            out = np.zeros(len(self.ids) - 1)
            L = self.ids.tolist()
            for t, c in enumerate(L):
                if t > 0:
                    out[t - 1] = sp[c] / S
                sp *= dec
                sp += self.W[c]
                S = S * dec + 1.0
            self.memo_s[H] = out
        return self.memo_s[H]

    def bpc(self, g):
        lam, lhc, mu, lhs, u = g
        q = (1 - lam - mu - u) * self.p0 + lam * self.cache(10 ** lhc) + mu * self.spread(10 ** lhs) + u / self.V
        return float(-np.log(q).mean() / LOG2)


def quant(g):
    g = list(g)
    g[1] = round(g[1] * 20) / 20                     # 半減期は 10^(0.05 刻み) に丸めて覚えておく
    g[3] = round(g[3] * 20) / 20
    return g


def evolve(sc, rng):
    lo = np.array([x[1] for x in GENES])
    hi = np.array([x[2] for x in GENES])
    pop = [quant(lo + rng.random(len(GENES)) * (hi - lo)) for _ in range(POP)]
    hist = []
    for gen in range(GENS):
        fit = [sc.bpc(g) for g in pop]
        order = np.argsort(fit)
        arr = np.array(pop)
        div = float(np.mean([np.abs((arr[i] - arr[j]) / (hi - lo)).mean() for i in range(POP) for j in range(i + 1, POP)]))
        hist.append({"gen": gen, "best": float(fit[order[0]]), "median": float(np.median(fit)), "diversity": div,
                     "champion": dict(zip([x[0] for x in GENES], map(float, pop[order[0]])))})
        print(f"  世代 {gen}: 最良 {fit[order[0]]:.4f} / 中央値 {np.median(fit):.4f} / 多様度 {div:.3f}", flush=True)
        nxt = [pop[i] for i in order[:ELITE]]
        while len(nxt) < POP:
            par = []
            for _ in range(2):
                cand = rng.choice(POP, TOUR, replace=False)
                par.append(pop[min(cand, key=lambda i: fit[i])])
            child = np.where(rng.random(len(GENES)) < 0.5, par[0], par[1])
            mut = rng.random(len(GENES)) < PMUT
            child = child + mut * rng.normal(0, 0.1 * (hi - lo))
            child = np.clip(child, lo, hi)
            if child[0] + child[2] + child[4] > 0.95:             # 土台の重みが残るように
                child[[0, 2, 4]] *= 0.95 / (child[0] + child[2] + child[4])
            nxt.append(quant(child))
        pop = nxt
    fit = [sc.bpc(g) for g in pop]
    return pop[int(np.argmin(fit))], hist


def main():
    pathlib.Path("results").mkdir(exist_ok=True)
    corpus = os.environ.get("LM_CORPUS", "zenn")
    texts = load()
    itos, stoi = build_vocab(texts["train"])
    V = len(itos)
    tr, va, te = (encode(texts[k], stoi) for k in ("train", "valid", "test"))
    fc = json.loads(pathlib.Path(f"results/family_c_{corpus}.json").read_text())
    order = fc["order"]
    half = int(os.environ.get("LM_FIT_CHARS", str(min(len(va) // 2, 50000))))
    fit_ids, hold_ids = va[:half], va[half:2 * half]
    base = NgramBase(tr, V, order)
    W, _ = build_networks(pmi_matrix(tr, V, fc.get("window", 50)))
    print(f"[{corpus}] fitness {len(fit_ids):,}字 / holdout {len(hold_ids):,}字 / test {len(te):,}字", flush=True)
    sc_fit = Scorer(base, fit_ids, W)
    champ, hist = evolve(sc_fit, np.random.default_rng(SEED))
    grid = [fc["A"]["lambda"], math.log10(fc["A"]["H"]), fc["chosen"]["C2"]["mu"], math.log10(fc["chosen"]["C2"]["H"]), 0.0]
    sc_hold, sc_te = Scorer(base, hold_ids, W), Scorer(base, te, W)
    names = [x[0] for x in GENES]
    res = {"corpus": corpus, "order": order, "fitness_chars": len(fit_ids), "holdout_chars": len(hold_ids),
           "settings": {"pop": POP, "gens": GENS, "tournament": TOUR, "p_mut": PMUT, "elite": ELITE, "seed": SEED},
           "history": hist,
           "champion": dict(zip(names, map(float, champ))), "grid_C2": dict(zip(names, grid)),
           "scores": {}}
    for nm, g in (("champion", champ), ("grid_C2", grid), ("base", [0, 2, 0, 2, 0])):
        res["scores"][nm] = {"fitness": sc_fit.bpc(g), "holdout": sc_hold.bpc(g), "test": sc_te.bpc(g)}
    print(json.dumps(res["scores"], ensure_ascii=False, indent=1), flush=True)
    pathlib.Path(f"results/evolve_knobs_{corpus}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
