"""恒星の単位で小さい GPT を育てる — 追加組の当たり（恒星LM）を本流の GPT に。

字の GPT（neural_lm.py）と同じ作り・同じ大きさ・同じ学習（iid、AdamW＋OneCycleLR、valid で止めどき）で、
入力と予測の単位だけを恒星LMの合体単位（family_stellar.py の valid 最良設定の合体規則）に変える。
128マスの文脈が、単位なら平均 ~1.3 字ぶん長く見える。
bits/char = 数えた単位の −log2 P の合計 / その単位に含まれる文字数（字の GPT と同じ物差し。窓の切り方も neural_lm.bpc と同じ）。
  LM_CORPUS=aozora python neural_units.py --steps 24000 --save checkpoints/aozora_units_24k.pt --out results/neural_units_aozora_24k.json
"""
import argparse
import json
import math
import os
import pathlib
import time

import numpy as np
import torch
import torch.nn.functional as F

from family_stellar import expand, learn_merges, segment
from neural_lm import TinyGPT, batch_from
from sleep_growth import build_vocab, encode, load

torch.set_num_threads(int(os.environ.get("LM_THREADS", "6")))
LOG2 = math.log(2)


def bpc_units(model, ids, ctx, lens):
    """neural_lm.bpc と同じ窓（半分ずつずらし、先頭窓は全部・以降は後半）で、文字あたりの bits。"""
    model.eval()
    half = ctx // 2
    tot, nch = 0.0, 0
    starts = list(range(0, len(ids) - ctx - 1, half))
    with torch.no_grad():
        for i in range(0, len(starts), 64):
            ss = starts[i:i + 64]
            x = torch.from_numpy(np.stack([ids[s:s + ctx] for s in ss]))
            y = np.stack([ids[s + 1:s + ctx + 1] for s in ss])
            lp = F.log_softmax(model(x), -1).gather(-1, torch.from_numpy(y)[..., None])[..., 0]
            for j, s in enumerate(ss):
                k = 0 if s == 0 else half
                tot -= lp[j, k:].sum().item()
                nch += int(lens[y[j, k:]].sum())
    model.train()
    return tot / nch / LOG2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=24000)
    ap.add_argument("--arch", choices=["gpt", "rnn"], default="gpt", help="rnn = Transformer を使わない minGRU（rnn_lm.py）")
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--drop", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--ctx", type=int, default=128)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--valid-limit", type=int, default=100000, help="途中評価に使う valid の先頭の文字数")
    ap.add_argument("--save", default="checkpoints/units.pt")
    ap.add_argument("--out", default="results/neural_units.json")
    a = ap.parse_args()
    corpus = os.environ.get("LM_CORPUS", "aozora")
    st = json.loads(pathlib.Path(f"results/family_stellar_{corpus}.json").read_text())
    cfg = st["test"]["stellar"]
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    texts = load()
    itos, stoi = build_vocab(texts["train"])
    V = len(itos)
    tr_c, va_c, te_c = (encode(texts[k], stoi) for k in ("train", "valid", "test"))
    # トークナイザーのはしご第2段（2026-11-28）: LM_TOK_M / LM_TOK_LMAX で合体の数と長さの上限を上書きできる（既定は恒星LMの値）
    cfg = dict(cfg, M=int(os.environ.get("LM_TOK_M", cfg["M"])), Lmax=int(os.environ.get("LM_TOK_LMAX", cfg["Lmax"])))
    merges = learn_merges(tr_c[:st.get("merge_learn_chars", 1000000)], V, cfg["M"], cfg["Lmax"])[0]
    Vt = V + len(merges)
    unit_str = ["".join(expand(u, merges, V, itos)) for u in range(Vt)]
    lens = np.array([1 if i == 0 else len(s) for i, s in enumerate(unit_str)])   # 0 は <unk>＝1字（"<unk>" の5字ではない。2026-11-29 訂正）
    tr, va, te = segment(tr_c, merges), segment(va_c[:a.valid_limit], merges), segment(te_c, merges)
    print(f"[{corpus}] 単位 {Vt}（合体 {len(merges)}）・1字あたり {len(tr) / len(tr_c):.3f} 単位 → 128マス ≈ {128 * len(tr_c) / len(tr):.0f} 字",
          flush=True)
    if a.arch == "rnn":
        from rnn_lm import TinyRNN
        model = TinyRNN(Vt, ctx=a.ctx, d=a.d, layers=a.layers, drop=a.drop)
    else:
        model = TinyGPT(Vt, ctx=a.ctx, d=a.d, layers=a.layers, heads=a.heads, drop=a.drop)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.05)
    n_params = sum(p.numel() for p in model.parameters())
    curve, best, best_state = [], None, None
    t0 = time.time()
    for step in range(1, a.steps + 1):
        x, y = batch_from(tr, 0, len(tr), 32, a.ctx, rng)
        loss = F.cross_entropy(model(x).reshape(-1, Vt), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % a.eval_every == 0 or step == a.steps:
            v = bpc_units(model, va, a.ctx, lens)
            curve.append({"step": step, "valid_bpc": v, "sec": round(time.time() - t0, 1)})
            print(f"  step {step}: valid {v:.4f}（{time.time() - t0:.0f}s）", flush=True)
            if best is None or v < best["valid_bpc"]:
                best = {"step": step, "valid_bpc": v}
                best_state = {k: t.clone() for k, t in model.state_dict().items()}
    model.load_state_dict(best_state)
    pathlib.Path(a.save).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": best_state, "units": unit_str, "merges": merges, "stellar": cfg,
                "arch": ({"kind": "rnn", "ctx": a.ctx, "d": a.d, "layers": a.layers, "drop": a.drop} if a.arch == "rnn"
                         else {"ctx": a.ctx, "d": a.d, "layers": a.layers, "heads": a.heads, "drop": a.drop}), "best": dict(best)}, a.save)
    best["test_bpc"] = bpc_units(model, te, a.ctx, lens)
    # 実際に使ったトークナイザー（恒星LMの元の結果 bpc などは引き継がない。2026-11-29 Codex 公開前レビュー）
    tok = {"M": cfg["M"], "Lmax": cfg["Lmax"], "merges": len(merges), "units": Vt}
    out = {"corpus": corpus, "arch": a.arch, "tokenizer": tok, "units": Vt, "params": n_params, "steps": a.steps,
           "unit_per_char": len(tr) / len(tr_c), "best": best, "curve": curve, "sec": round(time.time() - t0, 1)}
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(f"[{corpus}] 恒星単位 {a.arch.upper()}: 最良 step {best['step']} valid {best['valid_bpc']:.4f} test {best['test_bpc']:.4f}", flush=True)


if __name__ == "__main__":
    main()
