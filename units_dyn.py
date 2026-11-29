"""恒星単位の GPT に、本流と同じ「動的評価」と「夜の読み返し（睡眠）」をかける。

neural_units.py で育てた単位 GPT（checkpoints/aozora_units_24k.pt）を使い、sleep_dyn.sleep_dyn_logp（窓ごとに採点→1歩学習、
N 窓ごとに train の読み返し R 歩）を単位の列にそのまま適用する。bits/char = 数えた単位の bits の合計 / その単位に含まれる文字数。
学習率は valid（先頭 LM_VALID_LIMIT 字）で {1e-5, 3e-5, 1e-4} から、夜は {なし, train N16R16, train N8R16} から選ぶ。test は選んだ設定で1回。
比較: 字の GPT 24000回（動的 4.012、＋夜 3.976）。
"""
import json
import math
import os
import pathlib
import sys
import time

import numpy as np
import torch

from family_stellar import segment
from rnn_lm import make_model
from sleep_dyn import sleep_dyn_logp
from sleep_growth import build_vocab, encode, load

LOG2 = math.log(2)


def per_char(lg, ids, lens):
    m = ~np.isnan(lg)
    return float(-lg[m].sum() / lens[ids[m]].sum() / LOG2)


def main():
    pathlib.Path("results").mkdir(exist_ok=True)
    ck = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/aozora_units_24k.pt"
    corpus = os.environ.get("LM_CORPUS", "aozora")
    vlim = int(os.environ.get("LM_VALID_LIMIT", "100000"))
    torch.set_num_threads(int(os.environ.get("LM_THREADS", "6")))
    out_p = pathlib.Path(f"results/units_dyn_{corpus}{os.environ.get('LM_TAG', '')}.json")
    res = json.loads(out_p.read_text()) if out_p.exists() else {"corpus": corpus, "valid": {}}
    d = torch.load(ck, weights_only=False)
    units = d["units"]
    model, ctx = make_model(len(units), d["arch"])          # GPT でも Transformer なしの RNN でも
    model.load_state_dict(d["state"])
    init = {k: v.clone() for k, v in model.state_dict().items()}
    lens = np.array([1 if i == 0 else len(s) for i, s in enumerate(units)])   # 0 は <unk>＝1字（"<unk>" の5字ではない。2026-11-29 訂正）
    texts = load()
    itos, stoi = build_vocab(texts["train"])
    tr_c, va_c, te_c = (encode(texts[k], stoi) for k in ("train", "valid", "test"))
    merges = [tuple(m) for m in d["merges"]]
    tr, va, te = segment(tr_c, merges), segment(va_c[:vlim], merges), segment(te_c, merges)
    lrs = [float(x) for x in os.environ.get("LM_DYN_LRS", "1e-5,3e-5,1e-4").split(",")]
    grid = [("none", 0, 0, lr) for lr in lrs]
    for key0 in ("static",):
        if key0 not in res["valid"]:
            model.load_state_dict(init)
            res["valid"][key0] = per_char(sleep_dyn_logp(model, va, ctx, 0.0, 0, 0, "none", tr), va, lens)
            out_p.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(f"[{corpus}] 静的 valid {res['valid']['static']:.4f}", flush=True)

    def run(cfg):
        key = f"{cfg[0]}|N{cfg[1]}|R{cfg[2]}|lr{cfg[3]:g}"
        if key not in res["valid"]:
            t0 = time.time()
            model.load_state_dict(init)
            lg = sleep_dyn_logp(model, va, ctx, cfg[3], cfg[1], cfg[2], cfg[0], tr)
            res["valid"][key] = per_char(lg, va, lens)
            out_p.write_text(json.dumps(res, ensure_ascii=False, indent=1))
            print(f"  valid {key}: {res['valid'][key]:.4f}（{time.time() - t0:.0f}s）", flush=True)
        return key
    for cfg in grid:
        run(cfg)
    lr = min(grid, key=lambda c: res["valid"][run(c)])[3]
    for cfg in (("train", 16, 16, lr), ("train", 8, 16, lr)):
        run(cfg)
    best_key = min((k for k in res["valid"] if k != "static"), key=lambda k: res["valid"][k])
    src, N, R, lrb = best_key.split("|")
    cfg = (src, int(N[1:]), int(R[1:]), float(lrb[2:]))
    dyn_key = min((k for k in res["valid"] if k.startswith("none|")), key=lambda k: res["valid"][k])
    dyn_cfg = ("none", 0, 0, float(dyn_key.split("|")[3][2:]))
    res["test"] = {}
    for name, c in (("static", ("none", 0, 0, 0.0)), ("dynamic", dyn_cfg), ("dynamic_sleep", cfg)):
        model.load_state_dict(init)
        res["test"][name] = {"cfg": list(c), "bpc": per_char(sleep_dyn_logp(model, te, ctx, c[3], c[1], c[2], c[0], tr), te, lens)}
        out_p.write_text(json.dumps(res, ensure_ascii=False, indent=1))
        print(f"[{corpus}] test {name} {c}: {res['test'][name]['bpc']:.4f}", flush=True)


if __name__ == "__main__":
    main()
