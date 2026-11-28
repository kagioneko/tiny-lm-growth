"""量子ウォーク対古典ウォークを公平に比べ直す（2026-11-29、Codex 公開前レビューの指摘）。

family_f.py は量子ウォークの valid 最良の (k, β, α) を選び、古典ウォークはその同じ (k, β) で μ だけ選び直していた
（古典に不利な比べ方）。ここでは family_f の valid の表（walk_valid）から、量子・古典それぞれが**自分の** valid 最良の
(k, β, α, μ) を選び、test を1回ずつ測る。P = (1−μ)·土台 + μ·P_walk(·|直前の字)。
  LM_CORPUS=aozora python qwalk_fair.py
"""
import json
import math
import os
import pathlib

import numpy as np

import family_f as F
from memory_lm import NgramBase
from mix_all import ngram_probs
from sleep_growth import build_vocab, encode, load

LOG2 = math.log(2)


def main():
    corpus = os.environ.get("LM_CORPUS", "aozora")
    ff = json.loads(pathlib.Path(f"results/family_f_{corpus}.json").read_text())
    rows = ff["walk_valid"]
    q = min(rows, key=lambda r: r["F1"])
    c = min(rows, key=lambda r: r["F1c"])
    texts = load()
    itos, stoi = build_vocab(texts["train"])
    V = len(itos)
    tr, te = encode(texts["train"], stoi), encode(texts["test"], stoi)
    base = NgramBase(tr, V, ff["order"])
    p0 = ngram_probs(base, te)
    T = F.transition(tr, V)
    res = {"corpus": corpus, "base_test": float(-np.log2(p0).mean())}
    for name, row, mu_key, which in (("quantum", q, "mu", 0), ("classical", c, "mu_c", 1)):
        tables = F.walk_tables(T, row["k"], row["beta"], row["alpha"])
        W = tables[which]
        pw = np.empty(len(te))
        pw[0] = p0[0]
        pw[1:] = W[te[:-1], te[1:]]
        mu = float(row[mu_key])
        bpc = float(-np.log2((1 - mu) * p0 + mu * pw).mean())
        res[name] = {"k": row["k"], "beta": row["beta"], "alpha": row["alpha"], "mu": mu,
                     "valid": float(row["F1" if which == 0 else "F1c"]), "test": bpc}
        print(f"[{corpus}] {name}: 自分の valid 最良 k={row['k']} β={row['beta']} α={row['alpha']} μ={mu}"
              f" → valid {res[name]['valid']:.4f}  test {bpc:.4f}", flush=True)
    pathlib.Path(f"results/qwalk_fair_{corpus}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
