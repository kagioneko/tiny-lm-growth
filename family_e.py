"""社会・天体系（相場LM・選挙LM・ブラックホールLM）を教材で育てる — 追加組（DESIGN_more.md の E）。

原典（追加組 v0.1）: 11語の玩具。相場＝株価の高い語が出やすい／選挙＝得票1位の語が出る（ロビー・現職ボーナス）／
ブラックホール＝超重量の語に捕まると連打、他の語が漏れる（放射）たびに軽くなって脱出。確率版（土台は数え上げ n-gram）:
  E1 相場       : P ∝ P0·pr^γ。字 c が出ると pr_c *= 1 + (b0 + b1·max(0,trend_c))/√pr_c、trend_c は c の対数リターンの EMA、
                  毎字 pr ← 1 + (pr−1)(1−ρ)。b0=0.05・b1=0.6 は原典の値。ニュースショック（乱数）は予測を悪くするだけなので省く
  E2 選挙       : P ∝ P0·exp(β·V·L[直前] + δ·[c=直前])。L = train の隣り合い（±1字）の PPMI を行正規化（ロビー）、直前の字＝現職
  E3 ブラックホール: 重い字 = train で固まって出やすい字（1000字ごとの出現数の分散/平均）上位 K 字（20回以上出る字から）。
                  重い字が出ると捕獲（その字が BH）。捕獲中 P = (1−κ)P0 + κ·[BH]、他の字が出る（放射）たびに残り L が1減り、0で脱出
  各 +A         : 第4弾の混ぜ合わせ型キャッシュ（λ,H は第4弾で選んだ値）を足す (1−λ)·P_x + λ·痕跡分布
γ=0 / β=δ=0 / κ=0 は土台と完全一致（対照）。つまみは valid で格子探索、test は選んだ設定だけ。
"""
import argparse
import json
import math
import os
import pathlib

import numpy as np

from family_c import build_networks, pmi_matrix
from memory_lm import NgramBase
from sleep_growth import build_vocab, encode, load

LOG2 = math.log(2)
B0, B1, TREND_A = 0.05, 0.6, 0.1


def heavy_chars(ids, V, K, block=1000, min_count=20):
    nb = len(ids) // block
    m = np.zeros((nb, V))
    for b in range(nb):
        m[b] = np.bincount(ids[b * block:(b + 1) * block], minlength=V)
    mean = m.mean(0)
    disp = np.where(m.sum(0) >= min_count, m.var(0) / np.maximum(mean, 1e-12), -1.0)
    return np.argsort(-disp)[:K]


def evaluate(base, ids, L1, heavy_sets, lamA, HA, gammas, rhos, betas, deltas, Ks, Ls, kappas):
    V = base.V
    order = base.order
    g = np.asarray(gammas)[None, :, None]
    rho = np.asarray(rhos)[:, None]
    pr = np.ones((len(rhos), V))
    tr_ = np.zeros((len(rhos), V))
    be = np.asarray(betas)[:, None]
    de = np.asarray(deltas)
    is_heavy = np.zeros((len(Ks), V), dtype=bool)
    for i, hs in enumerate(heavy_sets):
        is_heavy[i, hs] = True
    bh = -np.ones((len(Ks), len(Ls)), dtype=int)          # 捕獲中の字（-1 = 捕獲なし）
    left = np.zeros((len(Ks), len(Ls)), dtype=int)
    kap = np.asarray(kappas)[None, None, :]
    decA = 0.5 ** (1.0 / HA)
    trc = np.zeros(V)
    trS = 0.0
    z = lambda *s: np.zeros(s)
    nll = {"base": 0.0, "A": 0.0, "E1": z(len(rhos), len(gammas)), "E1A": z(len(rhos), len(gammas)),
           "E2": z(len(betas), len(deltas)), "E2A": z(len(betas), len(deltas)),
           "E3": z(len(Ks), len(Ls), len(kappas)), "E3A": z(len(Ks), len(Ls), len(kappas))}
    L = ids.tolist()
    for t in range(1, len(L)):
        c, prev = L[t], L[t - 1]
        p = base.dist(L[max(0, t - order):t])
        pc = p[c]
        nll["base"] -= math.log(pc)
        pcache = trc[c] / trS if trS > 0 else pc
        nll["A"] -= math.log((1 - lamA) * pc + lamA * pcache)
        mix = lambda q: (1 - lamA) * q + lamA * pcache
        # E1 相場
        w = p[None, None, :] * pr[:, None, :] ** g                      # (nρ, nγ, V)
        q1 = w[:, :, c] / w.sum(-1)
        nll["E1"] -= np.log(q1)
        nll["E1A"] -= np.log(mix(q1))
        # E2 選挙（ロビー＝直前の字の支持、現職＝直前の字）
        lw = np.log(p)[None, :] + be * V * L1[prev][None, :]            # (nβ, V) 対数で計算（青空は V が大きく exp があふれる）
        wl = np.exp(lw - lw.max(-1, keepdims=True))
        zsum = wl.sum(-1)[:, None] + (np.exp(de)[None, :] - 1) * wl[:, prev][:, None]   # (nβ, nδ)
        num = wl[:, c][:, None] * (np.exp(de)[None, :] if c == prev else 1.0)
        q2 = num / zsum
        nll["E2"] -= np.log(q2)
        nll["E2A"] -= np.log(mix(q2))
        # E3 ブラックホール
        onehot = (bh == c).astype(float)[:, :, None]                    # (nK, nL, 1)
        q3 = (1 - kap * (bh >= 0)[:, :, None]) * pc + kap * onehot
        nll["E3"] -= np.log(q3)
        nll["E3A"] -= np.log(mix(q3))
        # 状態更新: 相場
        old = pr[:, c].copy()
        pr[:, c] *= 1 + (B0 + B1 * np.maximum(0, tr_[:, c])) / np.sqrt(pr[:, c])
        tr_[:, c] = (1 - TREND_A) * tr_[:, c] + TREND_A * np.log(pr[:, c] / old)
        pr = 1 + (pr - 1) * (1 - rho)
        # ブラックホール: 捕獲中に他の字が出たら放射（残り −1、0 で脱出）。捕獲されていなければ重い字で捕獲
        cap = bh >= 0
        leak = cap & (bh != c)
        left[leak] -= 1
        bh[leak & (left <= 0)] = -1
        newcap = (bh < 0) & is_heavy[:, c][:, None]
        bh[newcap] = c
        left[newcap] = np.broadcast_to(np.asarray(Ls)[None, :], bh.shape)[newcap]
        # キャッシュ
        trc *= decA
        trc[c] += 1.0
        trS = trS * decA + 1.0
    n = len(L) - 1
    return {k: v / n / LOG2 for k, v in nll.items()}


def main():
    pathlib.Path("results").mkdir(exist_ok=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--order", type=int, default=2)
    ap.add_argument("--valid-chars", type=int, default=0)
    ap.add_argument("--test-chars", type=int, default=0)
    a = ap.parse_args()
    corpus = os.environ.get("LM_CORPUS", "zenn")
    texts = load()
    itos, stoi = build_vocab(texts["train"])
    V = len(itos)
    tr, va, te = (encode(texts[k], stoi) for k in ("train", "valid", "test"))
    if a.valid_chars:
        va = va[:a.valid_chars]
    if a.test_chars:
        te = te[:a.test_chars]
    mem = json.loads(pathlib.Path(f"results/memory_{corpus}.json").read_text())
    lamA, HA = mem["chosen"]["mixture_ref"]["lambda"], mem["chosen"]["mixture_ref"]["H"]
    base = NgramBase(tr, V, a.order)
    L1, _ = build_networks(pmi_matrix(tr, V, 1))
    grid = {"gammas": [0.0, 0.1, 0.3, 1.0], "rhos": [0.005, 0.02, 0.1],
            "betas": [0.0, 0.03, 0.1, 0.3], "deltas": [-1.0, -0.3, 0.0, 0.3, 1.0],
            "Ks": [30, 100, 300], "Ls": [5, 20, 80], "kappas": [0.0, 0.05, 0.1, 0.2]}
    heavy = [heavy_chars(tr, V, k) for k in grid["Ks"]]
    print(f"[{corpus}] 重い字（上位10）:", "".join(itos[i] for i in heavy[0][:10]), flush=True)
    r = evaluate(base, va, L1, heavy, lamA, HA, **grid)
    knobs = {"E1": ("rhos", "gammas"), "E2": ("betas", "deltas"), "E3": ("Ks", "Ls", "kappas")}
    pick = {}
    for k in ("E1", "E1A", "E2", "E2A", "E3", "E3A"):
        names = knobs[k[:2]]
        i = np.unravel_index(np.nanargmin(r[k]), r[k].shape)
        pick[k] = {**{nm: grid[nm][j] for nm, j in zip(names, i)}, "valid": float(r[k][i])}
    print(f"[{corpus}] valid（{len(va):,}字）: 土台 {r['base']:.3f} / A {r['A']:.3f}")
    for k, v in pick.items():
        print(f"  {k} {v}", flush=True)
    rt = {}
    for k, v in pick.items():
        g1 = {nm: [v[nm]] if nm in v else [grid[nm][0]] for nm in grid}
        h1 = [heavy_chars(tr, V, x) for x in g1["Ks"]]
        rr = evaluate(base, te, L1, h1, lamA, HA, **g1)
        rt[k] = float(rr[k].ravel()[0])
        rt["base"], rt["A"] = rr["base"], rr["A"]
    print(f"  test: 土台 {rt['base']:.3f} / A {rt['A']:.3f} / " + " / ".join(f"{k} {rt[k]:.3f}" for k in pick), flush=True)
    out = {"corpus": corpus, "order": a.order, "valid_chars": len(va), "test_chars": len(te),
           "A": {"lambda": lamA, "H": HA}, "consts": {"b0": B0, "b1": B1, "trend_ema": TREND_A},
           "heavy_top10": "".join(itos[i] for i in heavy[0][:10]),
           "grid": {**grid, **{k: np.asarray(r[k]).tolist() for k in pick}},
           "valid": {"base": r["base"], "A": r["A"], **{k: pick[k]["valid"] for k in pick}},
           "chosen": pick, "test": rt}
    pathlib.Path(f"results/family_e_{corpus}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
