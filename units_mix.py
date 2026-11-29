"""単位の全部載せ — 恒星単位 GPT（読みながら学習＋夜の読み返し）に、単位の上で数えた部品を線形に混ぜる。

字の全部載せ（mix_all.py、test 3.780）は「次の1字」の確率を混ぜる。単位 GPT は「次の単位（字のかたまり）」の確率を出すので、
字の確率に直すと単位の切れ目が先の字に依存する分だけ未来を覗く。そこで部品を全部「単位の上」で数え直して混ぜる:
  P(単位) = Σ_k w_k·P_k(単位)、部品 = 単位 GPT / 単位 n-gram / 単位キャッシュ（半減期3つ）/ 単位の広がり / 一様
単位への切り方は GPT の checkpoint の merges と同じ（Qwen と同じく「切ってから測る」条件）。
重みは valid（先頭 LM_VALID_LIMIT 字）で EM、test は決めた重みで1回だけ。bits/char = Σ 単位の bits / その単位の字数。
GPT の位置ごとの確率は results/units_sd{TAG}_{split}.npy に保存し、あれば再利用（落ちても続きから）。
  LM_CORPUS=aozora LM_TAG=_48k python units_mix.py checkpoints/aozora_units_48k.pt
GPT を複数混ぜるとき: checkpoint を並べ、LM_GPT_TAGS にそれぞれの units_dyn の TAG をカンマで（24k は空）、出力名は LM_OUT_TAG。
  LM_GPT_TAGS=_48k, LM_OUT_TAG=_48k24k python units_mix.py checkpoints/aozora_units_48k.pt checkpoints/aozora_units_24k.pt
"""
import hashlib
import json
import math
import os
import pathlib
import sys

import numpy as np
import torch

import evolve_knobs as EK
from family_c import build_networks, pmi_matrix
from family_stellar import segment
from memory_lm import NgramBase
from mix_all import em
from rnn_lm import make_model
from sleep_dyn import sleep_dyn_logp
from sleep_growth import build_vocab, encode, load

LOG2 = math.log(2)
CACHE_HS = [25, 230, 2300]     # 字の 30 / 300 / 3000 を単位（平均 1.3 字）に直した値
SPREAD_H = 25


def main():
    pathlib.Path("results").mkdir(exist_ok=True)
    cks = sys.argv[1:] or ["checkpoints/aozora_units_48k.pt"]
    corpus = os.environ.get("LM_CORPUS", "aozora")
    tags = os.environ.get("LM_GPT_TAGS", os.environ.get("LM_TAG", "")).split(",")
    if len(tags) != len(cks):
        raise SystemExit("LM_GPT_TAGS の数と checkpoint の数が合いません")
    out_tag = os.environ.get("LM_OUT_TAG", tags[0])
    vlim = int(os.environ.get("LM_VALID_LIMIT", "100000"))
    torch.set_num_threads(int(os.environ.get("LM_THREADS", "6")))
    texts = load()
    itos, stoi = build_vocab(texts["train"])
    tr_c, va_c, te_c = (encode(texts[k], stoi) for k in ("train", "valid", "test"))
    gpts, cfgs, ref = [], [], None
    for ck, tag in zip(cks, tags):
        dyn = json.loads(pathlib.Path(f"results/units_dyn_{corpus}{tag}.json").read_text())
        src, N, R, lr = dyn["test"]["dynamic_sleep"]["cfg"]      # valid で選ばれた設定（test を見て選んでいない）
        d = torch.load(ck, weights_only=False)
        if ref is None:
            ref = d
            units = d["units"]; Vt = len(units)
            lens = np.array([1 if i == 0 else len(s) for i, s in enumerate(units)])   # 0 は <unk>＝1字（"<unk>" の5字ではない。2026-11-29 訂正）
            merges = [tuple(m) for m in d["merges"]]
            tr, ids = segment(tr_c, merges), {"valid": segment(va_c[:vlim], merges), "test": segment(te_c, merges)}
        elif d["merges"] != ref["merges"] or d["units"] != ref["units"]:
            raise SystemExit(f"{ck} は単位の切り方が違うので混ぜられません")
        model, ctx = make_model(Vt, d["arch"]); model.load_state_dict(d["state"])
        init = {k: v.clone() for k, v in model.state_dict().items()}
        g = {}
        ck_sha = hashlib.sha256(pathlib.Path(ck).read_bytes()).hexdigest()
        for split in ("valid", "test"):
            f = pathlib.Path(f"results/units_sd{tag}_{corpus}_{split}.npy")
            meta_f = f.with_suffix(".meta.json")
            # 保存した確率は、同じ重み・同じ設定・同じ長さのときだけ使い回す（Codex 公開前レビュー）
            want = {"ckpt_sha256": ck_sha, "cfg": [src, int(N), int(R), float(lr)], "valid_limit": vlim,
                    "corpus": corpus, "split": split, "length": int(len(ids[split])),
                    # 同じ長さで中身だけ違う教材・区切り方も見分ける
                    "ids_sha256": hashlib.sha256(np.ascontiguousarray(ids[split], dtype=np.int64).tobytes()).hexdigest()}
            have = json.loads(meta_f.read_text()) if meta_f.exists() else None
            if not f.exists() or have != want:
                model.load_state_dict(init)
                np.save(f, sleep_dyn_logp(model, ids[split], ctx, float(lr), int(N), int(R), src, tr))
                meta_f.write_text(json.dumps(want, ensure_ascii=False, indent=1))
            g[split] = np.load(f)
            if len(g[split]) != want["length"]:        # 印は合うのに中身の長さが違う＝ファイルが壊れている
                raise SystemExit(f"{f} が壊れている（長さが印と合わない）。消してから実行し直してください")
            print(f"[{corpus}] GPT{tag or '_24k'} {split} 用意済み（{f.name}）", flush=True)
        gpts.append(g); cfgs.append([ck, src, N, R, lr])

    base = NgramBase(tr, Vt, 2)
    W, _ = build_networks(pmi_matrix(tr, Vt, 40))
    res = {"corpus": corpus, "gpts": cfgs, "cache_hs": CACHE_HS, "spread_h": SPREAD_H,
           "unk_counts_as_one_char": True}   # 2026-11-29 の訂正後の数え方で計算した印
    P, nch = {}, {}
    for split in ("valid", "test"):
        sc = EK.Scorer(base, ids[split], W)              # 配列の i 番目 = ids[i+1] の確率
        gs = [g[split][1:] for g in gpts]
        m = np.logical_and.reduce([~np.isnan(x) for x in gs])
        cols = [np.exp(x[m]) for x in gs] + [sc.p0[m]] + [sc.cache(h)[m] for h in CACHE_HS] + [sc.spread(SPREAD_H)[m], np.full(m.sum(), 1.0 / Vt)]
        P[split] = np.stack(cols, 1)
        nch[split] = int(lens[ids[split][1:][m]].sum())
    names = [f"gpt{t or '_24k'}" for t in tags] + ["ngram"] + [f"cache{h}" for h in CACHE_HS] + [f"spread{SPREAD_H}", "uniform"]

    def per_char(split, w):
        return float(-np.log(P[split] @ w).sum() / nch[split] / LOG2)
    w = em(P["valid"])
    only = np.eye(len(names))[0]
    res["weights"] = dict(zip(names, map(float, w)))
    for split in ("valid", "test"):           # GPT それぞれ単体の値（units_dyn の結果と一致するはず＝健全性の確認）
        res[split] = {f"{names[i]}_only": per_char(split, np.eye(len(names))[i]) for i in range(len(gpts))}
        res[split]["mix"] = per_char(split, w)
    print(json.dumps({k: res[k] for k in ("weights", "valid", "test")}, ensure_ascii=False, indent=1), flush=True)
    pathlib.Path(f"results/units_mix_{corpus}{out_tag}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
