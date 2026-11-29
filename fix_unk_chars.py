"""単位で読むモデルの bits/char を、<unk> を1字として数え直す（2026-11-29 の訂正）。

neural_units.py / units_dyn.py / units_mix.py は「単位の字数」を len(単位の文字列) で数えていたため、<unk>（ID 0、
表の上の文字列は "<unk>"）を5字と数えていた。足し合わせたビット数は正しいので、同じ位置の
「古い字数の合計 / 本当の字数の合計」を掛ければ正しい値になる（数える位置は3つとも、窓を半分ずつずらして
2番目の単位から最後の窓の終わりまで＝ sleep_dyn_logp・bpc_units と同じ）。
  python fix_unk_chars.py           # 結果 JSON を書き換える（元の値は unk_char_fix.before に残す）
数え上げ系（family_stellar・tok_ladder・stellar_mix）は本当の字数で割っているので対象外。
"""
import glob
import json
import os
import pathlib
import sys

import numpy as np
import torch

from family_stellar import segment
from sleep_growth import build_vocab, encode, load

os.environ.setdefault("LM_CORPUS", "aozora")


def scored_mask(n, ctx):
    """sleep_dyn_logp / bpc_units が数える位置（True）。"""
    assert ctx >= 2 and ctx % 2 == 0, ctx        # 窓を半分ずつずらす前提（bpc_units / sleep_dyn_logp と同じ）
    half = ctx // 2
    starts = list(range(0, n - ctx - 1, half))
    m = np.zeros(n, dtype=bool)
    if starts:
        m[1:starts[-1] + ctx + 1] = True
    return m


class Corpus:
    def __init__(self):
        texts = load()
        self.itos, self.stoi = build_vocab(texts["train"])
        self.chars = {k: encode(texts[k], self.stoi) for k in ("valid", "test")}

    def factor(self, ck_path, split, vlim=100000, mask=None):
        d = torch.load(ck_path, map_location="cpu", weights_only=False)
        units, merges = d["units"], [tuple(m) for m in d["merges"]]
        ctx = d["arch"]["ctx"]
        ch = self.chars[split][:vlim] if split == "valid" else self.chars[split]
        ids = segment(ch, merges)
        old = np.array([len(s) for s in units])
        new = np.array([1 if i == 0 else len(s) for i, s in enumerate(units)])
        m = scored_mask(len(ids), ctx) if mask is None else mask
        return float(old[ids[m]].sum() / new[ids[m]].sum()), int(len(ids))


def fix_file(path, fn):
    p = pathlib.Path(path)
    o = json.loads(p.read_text())
    if "unk_char_fix" in o:
        print(f"  済み: {path}")
        return
    before = json.loads(json.dumps(o))
    info = fn(o)
    o["unk_char_fix"] = {"note": "<unk> を1字として数え直した（2026-11-29）", **info,
                         "before": {k: before[k] for k in ("best", "valid", "test") if k in before}}
    p.write_text(json.dumps(o, ensure_ascii=False, indent=1))
    print(f"  直した: {path} {info}")


def main():
    C = Corpus()
    # 1) neural_units の結果（静的評価・途中の valid）
    runs = {"results/neural_units_aozora_24k.json": "checkpoints/aozora_units_24k.pt",
            "results/neural_units_aozora_48k.json": "checkpoints/aozora_units_48k.pt",
            "results/neural_units_rnn_aozora_24k.json": "checkpoints/aozora_rnn_units_24k.pt"}
    runs.update({f: f"checkpoints/tok2/{pathlib.Path(f).stem}.pt" for f in sorted(glob.glob("results/tok2/*.json"))})
    for res, ck in runs.items():
        fv, _ = C.factor(ck, "valid")
        ft, _ = C.factor(ck, "test")

        def fn(o, fv=fv, ft=ft):
            o["best"]["valid_bpc"] *= fv
            o["best"]["test_bpc"] *= ft
            for c in o.get("curve", []):
                c["valid_bpc"] *= fv
            return {"factor_valid": fv, "factor_test": ft}
        fix_file(res, fn)
    # 2) units_dyn の結果（valid の格子・test の3通り）
    for res, ck in (("results/units_dyn_aozora.json", "checkpoints/aozora_units_24k.pt"),
                    ("results/units_dyn_aozora_48k.json", "checkpoints/aozora_units_48k.pt"),
                    ("results/units_dyn_aozora_rnn24k.json", "checkpoints/aozora_rnn_units_24k.pt")):
        fv, _ = C.factor(ck, "valid")
        ft, _ = C.factor(ck, "test")

        def fn(o, fv=fv, ft=ft):
            o["valid"] = {k: v * fv for k, v in o["valid"].items()}
            for t in o["test"].values():
                t["bpc"] *= ft
            return {"factor_valid": fv, "factor_test": ft}
        fix_file(res, fn)
    print("units_mix は保存した確率から計算し直す（run_units_mix*.sh / run_rnn24k.sh の最後の段）")


if __name__ == "__main__":
    sys.exit(main())
