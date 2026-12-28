"""CosyVoice3's flow estimator (DiT) rewritten for fixed shapes and accelerators.

Differences from cosyvoice/flow/DiT, none of which change the result:
* the adaLN modulation depends only on the diffusion time, and the app uses a fixed
  schedule, so its 138M parameters become a small table (`modulation_table`);
* the graph is split into front (projection + causal convs), blocks and head;
* padding is masked with an additive attention bias.
"""
import math
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

DIM, HEADS, DEPTH, MEL = 1024, 16, 22, 80
HEAD_DIM = DIM // HEADS
SCORE_SCALE = 1 / 64
MASKED = -5e4  # attention bias (at SCORE_SCALE)
# mean of the keys per block, from one utterance (work/attn_sim2.py); see Block
MEAN_KEY = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'mean_key.npy'))


def rope_tables(t, start=0):
    inv = 1.0 / (10000 ** (torch.arange(0, HEAD_DIM, 2).float() / HEAD_DIM))
    a = torch.outer(torch.arange(start, start + t).float(), inv)
    return a.cos(), a.sin()  # [t, 32]


def norm(x, scale=1 / 32):
    """Layer norm; the squares of the activations (up to several hundred) overflow fp16 without the scale."""
    return F.layer_norm(x * scale, (x.shape[-1],), eps=1e-6 * scale ** 2)


def apply_rope(x, cos, sin):
    """x: [b, t, 1024], before the split into heads.

    The original passes 64-wide frequencies here, and x_transformers leaves the other features
    alone ("partial rotary"): only head 0 is rotated. The weights were trained that way.
    The rotated pairs are de-interleaved into halves by Block.load.
    """
    h = HEAD_DIM // 2
    a, b = x[..., :h], x[..., h:2 * h]
    return torch.cat([a * cos - b * sin, a * sin + b * cos, x[..., 2 * h:]], -1)


class Block(nn.Module):
    """A DiT block whose attention fits into fp16.

    The attention scores of blocks 2-7 and 17-20 reach 3e6 (fp16 ends at 65504), mostly because of an
    offset common to all keys. Softmax ignores what is added to a whole row, so
    * a constant "mean key" is subtracted in the bias of the key projection (not in head 0, where the
      rotation makes the offset depend on the position);
    * the scores are computed at 1/64, reduced by the maximum of the row and only then scaled back.
    """

    def __init__(self):
        super().__init__()
        self.q, self.k, self.v, self.o = (nn.Linear(DIM, DIM) for _ in range(4))
        self.f1, self.f2 = nn.Linear(DIM, 2 * DIM), nn.Linear(2 * DIM, DIM)

    def load(self, sd, i):
        p = f'decoder.estimator.transformer_blocks.{i}.'
        # x_transformers rotates interleaved (even, odd) pairs; permuting the rows of the q and k
        # projections turns that into a rotation of two halves, which needs no gather
        perm = torch.arange(DIM)
        perm[:HEAD_DIM] = torch.arange(HEAD_DIM).view(HEAD_DIM // 2, 2).T.reshape(-1)
        for mine, theirs in dict(q='attn.to_q', k='attn.to_k', v='attn.to_v', o='attn.to_out.0',
                                 f1='ff.ff.0.0', f2='ff.ff.2').items():
            w, b = sd[p + theirs + '.weight'].float(), sd[p + theirs + '.bias'].float()
            if mine in 'qk':
                w, b = w[perm], b[perm]
            if mine == 'k':
                shift = torch.from_numpy(MEAN_KEY[i].astype(np.float32))
                assert not shift[:HEAD_DIM].any()
                b = b - shift
            m = getattr(self, mine)
            m.weight, m.bias = nn.Parameter(w, False), nn.Parameter(b, False)
        return self

    def forward(self, x, mod, bias, cos, sin):
        """x [b,t,d]; mod [1,6,d]; bias [1,1,1 or t,t]: 0, or MASKED to ignore a frame."""
        b, t, _ = x.shape
        s1, c1, g1, s2, c2, g2 = (mod[:, i:i + 1] for i in range(6))
        h = norm(x) * (1 + c1) + s1
        q, k, v = apply_rope(self.q(h), cos, sin), apply_rope(self.k(h), cos, sin), self.v(h)
        # 4 heads at a time: all 16 score matrices don't fit into the TPU's memory at once (2x slower)
        y = []
        for i in range(0, DIM, 4 * HEAD_DIM):
            qi, ki, vi = (m[..., i:i + 4 * HEAD_DIM].view(b, t, 4, HEAD_DIM).transpose(1, 2) for m in (q, k, v))
            a = torch.matmul(qi * (HEAD_DIM ** -0.5 * SCORE_SCALE), ki.transpose(2, 3))
            if bias is not None:
                a = a + bias
            a = torch.clamp(a - a.amax(-1, keepdim=True), min=-900.) * (1 / SCORE_SCALE)
            y.append(torch.matmul(a.softmax(-1), vi).transpose(1, 2).reshape(b, t, 4 * HEAD_DIM))
        y = torch.cat(y, -1)
        x = x + g1 * self.o(y)
        h = norm(x) * (1 + c2) + s2
        return x + g2 * self.f2(F.gelu(self.f1(h), approximate='tanh'))


class Blocks(nn.Module):
    """A run of consecutive blocks for a fixed number of frames."""

    def __init__(self, blocks, t):
        super().__init__()
        self.blocks = nn.ModuleList(blocks)
        cos, sin = rope_tables(t)
        self.register_buffer('cos', cos)
        self.register_buffer('sin', sin)

    def forward(self, x, mod, bias):
        """mod: [n, 6, d]"""
        for i, b in enumerate(self.blocks):
            x = b(x, mod[i:i + 1], bias, self.cos, self.sin)
        return x


class Front(nn.Module):
    """[x, cond, mu, spk] -> tokens."""

    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(4 * MEL, DIM)
        self.c1 = nn.Conv1d(DIM, DIM, 31, groups=16)
        self.c2 = nn.Conv1d(DIM, DIM, 31, groups=16)

    def load(self, sd):
        p = 'decoder.estimator.input_embed.'
        for m, n in ((self.proj, 'proj'), (self.c1, 'conv_pos_embed.conv1.0'), (self.c2, 'conv_pos_embed.conv2.0')):
            m.weight = nn.Parameter(sd[p + n + '.weight'].float(), False)
            m.bias = nn.Parameter(sd[p + n + '.bias'].float(), False)
        return self

    @staticmethod
    def conv(c, x):
        """A causal convolution with every group on its own: the TPU compiler has no grouped convolution."""
        x = F.pad(x, (c.kernel_size[0] - 1, 0))
        return torch.cat([F.conv1d(p, w, b) for p, w, b in zip(
            x.chunk(c.groups, 1), c.weight.chunk(c.groups), c.bias.chunk(c.groups))], 1)

    def forward(self, inp):
        """inp [b, t, 320]"""
        x = self.proj(inp)
        y = x.transpose(1, 2)
        for c in (self.c1, self.c2):
            y = self.conv(c, y)
            y = y * torch.tanh(F.softplus(y))  # mish
        return y.transpose(1, 2) + x


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(DIM, MEL)

    def load(self, sd):
        self.proj.weight = nn.Parameter(sd['decoder.estimator.proj_out.weight'].float(), False)
        self.proj.bias = nn.Parameter(sd['decoder.estimator.proj_out.bias'].float(), False)
        return self

    def forward(self, x, mod):
        """mod [1, 2, d]: scale, shift"""
        return self.proj(norm(x) * (1 + mod[:, :1]) + mod[:, 1:])


class Estimator(nn.Module):
    """Blocks [first, last) for t frames, with the front before block 0 and the head after the last."""

    def __init__(self, sd, first, last, t):
        super().__init__()
        self.front = Front().load(sd) if first == 0 else None
        self.blocks = Blocks([Block().load(sd, i) for i in range(first, last)], t)
        self.head = Head().load(sd) if last == DEPTH else None

    def forward(self, x, mod, bias, head_mod=None):
        if self.front is not None:
            x = self.front(x)
        x = self.blocks(x, mod, bias)
        return x if self.head is None else self.head(x, head_mod)


def modulation_table(sd, ts):
    """times [n] -> blocks [n, 22, 6, d], head [n, 2, d]"""
    p = 'decoder.estimator.'
    e = torch.exp(torch.arange(128).float() * -(math.log(10000) / 127))
    a = 1000 * ts[:, None].float() * e[None]
    g = lambda n: sd[p + n].float()  # noqa: E731
    h = F.linear(torch.cat([a.sin(), a.cos()], -1), g('time_embed.time_mlp.0.weight'), g('time_embed.time_mlp.0.bias'))
    h = F.silu(F.linear(F.silu(h), g('time_embed.time_mlp.2.weight'), g('time_embed.time_mlp.2.bias')))
    blocks = [F.linear(h, g(f'transformer_blocks.{i}.attn_norm.linear.weight'),
                       g(f'transformer_blocks.{i}.attn_norm.linear.bias')).view(-1, 6, DIM) for i in range(DEPTH)]
    head = F.linear(h, g('norm_out.linear.weight'), g('norm_out.linear.bias')).view(-1, 2, DIM)
    return torch.stack(blocks, 1), head
