"""Transformer を使わないちびLM — minGRU（線形の再帰）＋RWKV 風のトークンシフト。

TinyGPT と同じ形（TinyRNN(V, ctx, d, layers, drop)、forward(idx) → 各位置の次トークンのロジット、.head）にして、
学習（neural_units.py --arch rnn）・読みながら学習＋夜（sleep_dyn / units_dyn）・混ぜ合わせ（units_mix）をそのまま使えるようにする。

minGRU（Feng ら 2024「Were RNNs All We Needed?」）:  z_t = σ(W_z x_t)、h̃_t = g(W_h x_t)、h_t = (1−z_t)·h_{t−1} + z_t·h̃_t
  ゲートが前の状態 h_{t−1} に依存しないので、学習時は全位置を log 空間の累積和でまとめて計算できる（注意機構なし・位置埋め込みなし）。
トークンシフト（RWKV）: 再帰に入れる前に x_t と x_{t−1} を学習した割合で混ぜる。
ブロック: x ← x + 出力射影(minGRU(シフト(LN(x))))、x ← x + MLP(LN(x))。部品数は同じ d・層数の TinyGPT とほぼ同じ。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _log_g(x):
    # g(x) = x + 0.5（x ≥ 0）/ σ(x)（x < 0）の log。h̃ を正に保ち、log 空間で足し合わせられるようにする
    return torch.where(x >= 0, torch.log(F.relu(x) + 0.5), -F.softplus(-x))


class MinGRU(nn.Module):
    def __init__(self, d, dh):
        super().__init__()
        self.proj = nn.Linear(d, 2 * dh)
        self.shift = nn.Parameter(torch.full((d,), 0.5))     # トークンシフトの割合（次元ごと）

    def forward(self, x):
        prev = F.pad(x, (0, 0, 1, -1))                         # x_{t−1}（先頭は 0）
        mu = torch.sigmoid(self.shift)
        k, h = self.proj(mu * x + (1 - mu) * prev).chunk(2, dim=-1)
        log_z = -F.softplus(-k)                                # log σ(k)
        log_keep = -F.softplus(k)                              # log(1 − σ(k))
        log_v = log_z + _log_g(h)
        a = torch.cumsum(log_keep, dim=1)                      # h_t = Σ_{s≤t} exp(a_t − a_s)·v_s（h_0 = 0）
        return torch.exp(a + torch.logcumsumexp(log_v - a, dim=1))


class RBlock(nn.Module):
    def __init__(self, d, drop, expand=1.5):
        super().__init__()
        dh = int(d * expand)
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.rnn = MinGRU(d, dh)
        self.out = nn.Linear(dh, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d), nn.Dropout(drop))
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = x + self.drop(self.out(self.rnn(self.ln1(x))))
        return x + self.mlp(self.ln2(x))


class TinyRNN(nn.Module):
    def __init__(self, V, ctx=128, d=256, layers=6, drop=0.1, heads=None):   # heads は TinyGPT と引数をそろえるためだけ
        super().__init__()
        self.ctx = ctx
        self.tok = nn.Embedding(V, d)
        self.drop = nn.Dropout(drop)
        self.blocks = nn.ModuleList(RBlock(d, drop) for _ in range(layers))
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, V, bias=False)
        self.head.weight = self.tok.weight                     # 重み共有（TinyGPT と同じ）

    def forward(self, idx):
        x = self.drop(self.tok(idx))
        for b in self.blocks:
            x = b(x)
        return self.head(self.ln(x))


def make_model(V, arch):
    """checkpoint の arch（ctx を除いたもの＋kind）から、GPT か RNN を作る。"""
    arch = dict(arch)
    kind = arch.pop("kind", "gpt")
    ctx = arch.pop("ctx")
    if kind == "rnn":
        return TinyRNN(V, ctx=ctx, **arch), ctx
    from neural_lm import TinyGPT
    return TinyGPT(V, ctx=ctx, **arch), ctx
