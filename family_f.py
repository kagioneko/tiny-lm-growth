"""数理系（量子ウォーク・組み紐・p進・ホモロジー・合体）を教材で育てる — 追加組その2（2026-11-25 の仕様書5本）。

土台は数え上げ n-gram（Zenn は文脈2字、青空は文脈3字）。仕様書の仕組みを、土台を「傾ける／混ぜる」確率版にする:
  F1 Q-Walk   : train の隣り合い（2字の並び）の遷移確率 T の平方根を振幅に、位相ねじれ exp(iα·((7u+13v) mod 11)/11) を掛けた
                複素行列 A で、いまの字 u から k 歩の Lazy ウォーク a ← normalize(cosβ·a + sinβ·A a)。P_Q(v|u)=|a_v|²。
                P = (1−μ)·P0 + μ·P_Q。比較: 干渉なしの古典 k 歩（T^k を Lazy で混ぜたもの）を同じ μ で混ぜる F1c。
                ※仕様書はエッジ上の Grover/Fourier コインだが、ここは「多経路の位相干渉」の本質だけを残したノード版（簡約）
  F2 Braid    : 字を FNV-1a ハッシュで生成元 σ_i^±1（N 本）に割り当て、文の始まりからの組み紐語を自由簡約しながら追跡。
                Burau 表現（t=e^{1.1i}）の張力 T=||B−I||_F の変化 Δ(c) で傾ける: 文頭から τ 字までは +0.6λΔ（絡める）、以降は −λΔ（ほどく）。
                文末（。！？.）でリセット。λ=0 は土台と一致
  F3 p-adic   : 字を FNV-1a ハッシュで p 進4桁に割り当て、共通接頭辞 k 桁の超距離 d=p^{−k}。時刻 t（文頭からの字数）の付値 v_p(t)=0
                なら −β·d(u,v)、v_p(t)≥1 なら別の枝（d=1）の字に +κ(0.6+0.3·v_p(t))。β=κ=0 は土台と一致
  F4 Homology : 直近 W 字の遷移グラフ（頂点＝字、辺＝隣り合い）。b1 ≈ 辺 − 頂点 + 1 − 三角形（近似）。b1 < b1* の間は
                「既出の字へ戻って穴を作る」字（窓にあり、u と未接続）に +1.2η、b1 ≥ b1* なら「三角形を閉じる」字（u の隣の隣）に +1.5η。η=0 は土台と一致
  F5 Hyper    : F1〜F4 を同時に（つまみは各自の valid 最良を固定して、全部かけた版）。BPE の部分は恒星LM（family_stellar）の結果を参照
各 +A（第4弾のキャッシュを混ぜる）は省略（12匹・追加組で、傾ける形はキャッシュに吸収されると分かっているため）。
"""
import argparse
import json
import math
import os
import pathlib
import time

import numpy as np

from memory_lm import NgramBase
from sleep_growth import build_vocab, encode, load

LOG2 = math.log(2)
ENDS = set("。！？.!?\n")


def fnv1a(s: str) -> int:
    h = 0x811C9DC5
    for b in s.encode("utf-8"):
        h = ((h ^ b) * 0x01000193) & 0xFFFFFFFF
    return h


# ── F1 量子ウォーク ─────────────────────────────────────────────
def transition(ids, V):
    T = np.zeros((V, V))
    np.add.at(T, (ids[:-1], ids[1:]), 1.0)
    T += 1e-3
    return T / T.sum(1, keepdims=True)


def walk_tables(T, k, beta, alpha):
    """全ての出発字 u について k 歩後の分布 (V, V): 量子（位相干渉）と古典。"""
    V = T.shape[0]
    u = np.arange(V)
    twist = alpha * ((7 * u[:, None] + 13 * u[None, :]) % 11) / 11.0
    A = (np.sqrt(T) * np.exp(1j * twist)).astype(np.complex64)
    a = np.eye(V, dtype=np.complex64)
    c = np.eye(V, dtype=np.float32)
    Tf = T.astype(np.float32)
    for _ in range(k):
        a = math.cos(beta) * a + math.sin(beta) * (a @ A)
        a /= np.linalg.norm(a, axis=1, keepdims=True) + 1e-12
        c = math.cos(beta) ** 2 * c + math.sin(beta) ** 2 * (c @ Tf)
        c /= c.sum(1, keepdims=True)
    q = np.abs(a) ** 2
    q /= q.sum(1, keepdims=True)
    return q.astype(np.float32), c


# ── F2 組み紐 ──────────────────────────────────────────────────
def burau(N, i, sign, t):
    """N 本の Burau 表現（被約でない形）の生成元 σ_i^{sign}（i は 0..N−2）。"""
    B = np.eye(N, dtype=np.complex128)
    blk = np.array([[1 - t, t], [1, 0]], dtype=np.complex128)
    if sign < 0:
        blk = np.linalg.inv(blk)
    B[i:i + 2, i:i + 2] = blk
    return B


class BraidState:
    def __init__(self, N, t=np.exp(1.1j)):
        self.N, self.t = N, t
        self.gens = [(i, s) for i in range(N - 1) for s in (1, -1)]
        self.mats = {g: burau(N, g[0], g[1], t) for g in self.gens}
        self.reset()

    def reset(self):
        self.word = []
        self.B = np.eye(self.N, dtype=np.complex128)

    def tension(self, B):
        return float(np.linalg.norm(B - np.eye(self.N)))

    def deltas(self):
        """各生成元を足したときの張力の変化 {gen: Δ}（簡約は B の積で自動的に反映される）。"""
        t0 = self.tension(self.B)
        return {g: self.tension(self.B @ self.mats[g]) - t0 for g in self.gens}

    def push(self, g):
        if self.word and self.word[-1] == (g[0], -g[1]):     # σσ^{-1} = e（自由簡約）
            self.word.pop()
        else:
            self.word.append(g)
        self.B = self.B @ self.mats[g]


def evaluate(base, ids, itos, Q, C, mus, Ns, lams, taus, ps, betas, kappas, Ws, b1s, etas, hyper=None):
    V = base.V
    order = base.order
    L = ids.tolist()
    is_end = np.array([ch in ENDS for ch in itos])
    # F2: 字 → 生成元（ハッシュ）
    hashes = np.array([fnv1a(ch) for ch in itos], dtype=np.uint64)
    braids = {N: BraidState(N) for N in Ns}
    gen_of = {N: [(int(h % (N - 1)), 1 if (int(h) >> 8) & 1 else -1) for h in hashes] for N in Ns}
    gen_idx = {N: np.array([braids[N].gens.index(g) for g in gen_of[N]]) for N in Ns}
    # F3: 字 → p 進4桁
    digits = {p: np.stack([(hashes // (p ** j)) % p for j in range(4)], 1).astype(np.int64) for p in ps}
    # F4: 窓の遷移グラフ
    from collections import deque, defaultdict
    win = {W: deque() for W in Ws}
    adj = {W: defaultdict(lambda: defaultdict(int)) for W in Ws}
    vcount = {W: defaultdict(int) for W in Ws}
    nll = {"base": 0.0,
           "F1": np.zeros(len(mus)), "F1c": np.zeros(len(mus)),
           "F2": np.zeros((len(Ns), len(lams), len(taus))),
           "F3": np.zeros((len(ps), len(betas), len(kappas))),
           "F4": np.zeros((len(Ws), len(b1s), len(etas))),
           "F5": 0.0}
    mu = np.asarray(mus)
    since = 0                                            # 文頭からの字数
    for t in range(1, len(L)):
        c, u = L[t], L[t - 1]
        p0 = base.dist(L[max(0, t - order):t])
        pc = p0[c]
        nll["base"] -= math.log(pc)
        # F1
        nll["F1"] -= np.log((1 - mu) * pc + mu * Q[u, c])
        nll["F1c"] -= np.log((1 - mu) * pc + mu * C[u, c])
        logp0 = np.log(p0)
        bonus_parts = {}
        # F2
        for a, N in enumerate(Ns):
            d = braids[N].deltas()
            dv = np.array([d[g] for g in braids[N].gens])[gen_idx[N]]        # (V,)
            for b, lam in enumerate(lams):
                for e, tau in enumerate(taus):
                    bon = (0.6 * lam * dv) if since < tau else (-lam * dv)
                    lw = logp0 + bon
                    m = lw.max()
                    nll["F2"][a, b, e] -= lw[c] - m - math.log(np.exp(lw - m).sum())
                    if hyper and (N, lam, tau) == hyper["F2"]:
                        bonus_parts["F2"] = bon
        # F3
        tt = since + 1
        for a, p in enumerate(ps):
            vp = 0
            while tt % (p ** (vp + 1)) == 0:
                vp += 1
            same = (digits[p] == digits[p][u]).cumprod(1).sum(1)              # 先頭から一致する桁数
            dist = p ** (-same.astype(float))
            for b, be in enumerate(betas):
                for e, ka in enumerate(kappas):
                    bon = (-be * dist) if vp == 0 else (ka * (0.6 + 0.3 * vp) * (same == 0))
                    lw = logp0 + bon
                    m = lw.max()
                    nll["F3"][a, b, e] -= lw[c] - m - math.log(np.exp(lw - m).sum())
                    if hyper and (p, be, ka) == hyper["F3"]:
                        bonus_parts["F3"] = bon
        # F4
        for a, W in enumerate(Ws):
            nv = len(vcount[W])
            ne = sum(len(x) for x in adj[W].values()) // 2
            nbr_u = adj[W][u]
            tri = 0
            b1 = max(0, ne - nv + 1)
            inwin = np.zeros(V, dtype=bool)
            if vcount[W]:
                inwin[list(vcount[W].keys())] = True
            open_c = inwin.copy()
            open_c[u] = False
            if nbr_u:
                open_c[list(nbr_u.keys())] = False
            close_c = np.zeros(V, dtype=bool)
            for w in nbr_u:
                nb = adj[W][w]
                if nb:
                    close_c[list(nb.keys())] = True
            close_c[u] = False
            for b, b1s_ in enumerate(b1s):
                for e, eta in enumerate(etas):
                    bon = (1.2 * eta * open_c) if b1 < b1s_ else (1.5 * eta * close_c)
                    lw = logp0 + bon
                    m = lw.max()
                    nll["F4"][a, b, e] -= lw[c] - m - math.log(np.exp(lw - m).sum())
                    if hyper and (W, b1s_, eta) == hyper["F4"]:
                        bonus_parts["F4"] = bon
        # F5: 全部同時（F1 は混ぜ、F2〜F4 は傾けの和）
        if hyper:
            lw = logp0 + sum(bonus_parts.values())
            m = lw.max()
            pt = np.exp(lw - m)
            pt /= pt.sum()
            mu1 = hyper["F1"]
            nll["F5"] -= math.log((1 - mu1) * pt[c] + mu1 * Q[u, c])
        # 状態更新
        for N in Ns:
            if is_end[c]:
                braids[N].reset()
            else:
                braids[N].push(gen_of[N][c])
        for W in Ws:
            win[W].append((u, c))
            adj[W][u][c] += 1
            adj[W][c][u] += 1
            vcount[W][c] += 1
            if len(win[W]) > W:
                x, y = win[W].popleft()
                for s_, d_ in ((x, y), (y, x)):
                    adj[W][s_][d_] -= 1
                    if adj[W][s_][d_] == 0:
                        del adj[W][s_][d_]
                vcount[W][y] -= 1
                if vcount[W][y] == 0:
                    del vcount[W][y]
        since = 0 if is_end[c] else since + 1
    n = len(L) - 1
    return {k: v / n / LOG2 for k, v in nll.items()}


def main():
    pathlib.Path("results").mkdir(exist_ok=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--order", type=int, default=2)
    ap.add_argument("--valid-chars", type=int, default=30000)
    ap.add_argument("--test-chars", type=int, default=0)
    a = ap.parse_args()
    corpus = os.environ.get("LM_CORPUS", "zenn")
    texts = load()
    itos, stoi = build_vocab(texts["train"])
    V = len(itos)
    tr, va, te = (encode(texts[k], stoi) for k in ("train", "valid", "test"))
    va = va[:a.valid_chars]
    if a.test_chars:
        te = te[:a.test_chars]
    base = NgramBase(tr, V, a.order)
    T = transition(tr, V)
    grid = {"mus": [0.0, 0.01, 0.03, 0.1], "Ns": [3, 5], "lams": [0.0, 0.1, 0.3, 1.0], "taus": [8, 16],
            "ps": [2, 3, 5], "betas": [0.0, 0.3, 1.0], "kappas": [0.0, 0.3, 1.0],
            "Ws": [50, 300], "b1s": [2, 10], "etas": [0.0, 0.1, 0.3, 1.0]}
    walks = {"ks": [1, 2, 3], "beta_w": [0.8, 1.57], "alpha": [0.0, 1.5]}
    t0 = time.time()
    best_walk = None
    res = {"corpus": corpus, "order": a.order, "valid_chars": len(va), "test_chars": len(te), "grid": grid, "walks": walks,
           "walk_valid": []}
    for k in walks["ks"]:
        for bw in walks["beta_w"]:
            for al in walks["alpha"]:
                Q, C = walk_tables(T, k, bw, al)
                r = evaluate(base, va, itos, Q, C, mus=grid["mus"], Ns=[3], lams=[0.0], taus=[8], ps=[2], betas=[0.0],
                             kappas=[0.0], Ws=[50], b1s=[2], etas=[0.0])
                iq, ic = int(np.argmin(r["F1"])), int(np.argmin(r["F1c"]))
                row = {"k": k, "beta": bw, "alpha": al, "F1": float(r["F1"][iq]), "mu": grid["mus"][iq],
                       "F1c": float(r["F1c"][ic]), "mu_c": grid["mus"][ic], "base": r["base"]}
                res["walk_valid"].append(row)
                print(f"[{corpus}] walk k={k} β={bw} α={al}: 量子 {row['F1']:.4f}(μ={row['mu']}) / 古典 {row['F1c']:.4f}(μ={row['mu_c']}) / 土台 {r['base']:.4f}（{time.time() - t0:.0f}s）",
                      flush=True)
                if best_walk is None or row["F1"] < best_walk[0]["F1"]:
                    best_walk = (row, Q, C)
    row, Q, C = best_walk
    r = evaluate(base, va, itos, Q, C, mus=grid["mus"], Ns=grid["Ns"], lams=grid["lams"], taus=grid["taus"], ps=grid["ps"],
                 betas=grid["betas"], kappas=grid["kappas"], Ws=grid["Ws"], b1s=grid["b1s"], etas=grid["etas"])
    pick = {}
    for key, names in (("F2", ("Ns", "lams", "taus")), ("F3", ("ps", "betas", "kappas")), ("F4", ("Ws", "b1s", "etas"))):
        i = np.unravel_index(np.argmin(r[key]), r[key].shape)
        pick[key] = {**{nm: grid[nm][j] for nm, j in zip(names, i)}, "valid": float(r[key][i])}
        print(f"[{corpus}] {key} 最良 {pick[key]}", flush=True)
    hyper = {"F1": row["mu"], "F2": (pick["F2"]["Ns"], pick["F2"]["lams"], pick["F2"]["taus"]),
             "F3": (pick["F3"]["ps"], pick["F3"]["betas"], pick["F3"]["kappas"]),
             "F4": (pick["F4"]["Ws"], pick["F4"]["b1s"], pick["F4"]["etas"])}
    one = lambda x: [x]
    rv = evaluate(base, va, itos, Q, C, mus=[row["mu"]], Ns=one(hyper["F2"][0]), lams=one(hyper["F2"][1]), taus=one(hyper["F2"][2]),
                  ps=one(hyper["F3"][0]), betas=one(hyper["F3"][1]), kappas=one(hyper["F3"][2]),
                  Ws=one(hyper["F4"][0]), b1s=one(hyper["F4"][1]), etas=one(hyper["F4"][2]), hyper=hyper)
    pick["F1"] = {k: row[k] for k in ("k", "beta", "alpha", "mu", "F1", "mu_c", "F1c")}
    pick["F5"] = {"valid": rv["F5"]}
    print(f"[{corpus}] F5（全部同時）valid {rv['F5']:.4f}", flush=True)
    # test: 選んだ設定だけ（F1c は古典ウォークを自分の μ で）
    rt = evaluate(base, te, itos, Q, C, mus=[row["mu"], row["mu_c"]], Ns=one(hyper["F2"][0]), lams=one(hyper["F2"][1]),
                  taus=one(hyper["F2"][2]), ps=one(hyper["F3"][0]), betas=one(hyper["F3"][1]), kappas=one(hyper["F3"][2]),
                  Ws=one(hyper["F4"][0]), b1s=one(hyper["F4"][1]), etas=one(hyper["F4"][2]), hyper=hyper)
    res["chosen"] = pick
    res["test"] = {"base": rt["base"], "F1_qwalk": float(rt["F1"][0]), "F1c_classical_walk": float(rt["F1c"][1]),
                   "F2_braid": float(rt["F2"].ravel()[0]), "F3_padic": float(rt["F3"].ravel()[0]),
                   "F4_homology": float(rt["F4"].ravel()[0]), "F5_hyper": rt["F5"]}
    print(f"[{corpus}] test: " + " / ".join(f"{k} {v:.4f}" for k, v in res["test"].items()), flush=True)
    pathlib.Path(f"results/family_f_{corpus}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
