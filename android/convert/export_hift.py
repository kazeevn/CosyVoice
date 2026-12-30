"""CosyVoice3's vocoder (CausalHiFTGenerator) -> two LiteRT graphs for windows of W mel frames.

f0.tflite      [1, 80, W] mel -> [1, W] pitch in Hz
hift_mixed.tflite  [1, 80, W] mel, [1, 18, 120 W + 1] STFT of the excitation -> [1, 18, 120 W + 1] log magnitude, phase
hift.bin       the linear layer that mixes the 9 harmonics
The excitation, its STFT and the inverse STFT are computed by the app (vocoder.h).
Everything is causal but for 3 (f0) and 4 (mel) frames, so windows with enough left context reproduce the
whole; the frames beyond the end of an utterance must be zeros.
Usage: export_hift.py HF_DIR OUT_DIR [WINDOW]
"""
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../..'))
W = 160
RES_K, RES_D = (3, 7, 11), (1, 3, 5)


def load_original(path):
    from cosyvoice.hifigan.f0_predictor import CausalConvRNNF0Predictor
    from cosyvoice.hifigan.generator import CausalHiFTGenerator
    d = [list(RES_D)] * 3
    g = CausalHiFTGenerator(80, 512, 8, 24000, .1, .003, 10, [8, 5, 3], [16, 11, 7], dict(n_fft=16, hop_len=4),
                            [3, 7, 11], d, [7, 7, 11], d, .1, .99, 4, CausalConvRNNF0Predictor(1, 80, 512))
    g.load_state_dict({k.replace('generator.', ''): v for k, v in
                       torch.load(path, map_location='cpu', weights_only=True).items()})
    return g.eval()


def plain(m):
    """The weight and bias of a (weight-normed) convolution."""
    return m.weight.detach().clone(), None if m.bias is None else m.bias.detach().clone()


class Conv(nn.Module):
    def __init__(self, m, left=0, right=0, stride=1, dilation=1):
        super().__init__()
        w, b = plain(m)
        self.w, self.b = nn.Parameter(w, False), nn.Parameter(b, False)
        self.pad, self.s, self.d = (left, right), stride, dilation

    def forward(self, x):
        return F.conv1d(F.pad(x, self.pad), self.w, self.b, self.s, 0, self.d)


class Up(nn.Module):
    """CausalConv1dUpsample: nearest neighbour upsampling + causal convolution."""

    def __init__(self, m, u):
        super().__init__()
        w, b = plain(m)
        self.w, self.b, self.u = nn.Parameter(w, False), nn.Parameter(b, False), u

    def forward(self, x):
        b, c, t = x.shape
        x = x[..., None].expand(b, c, t, self.u).reshape(b, c, t * self.u)
        return F.conv1d(F.pad(x, (self.w.shape[2] - 1, 0)), self.w, self.b)


class Res(nn.Module):
    def __init__(self, r):
        super().__init__()
        self.c1, self.c2 = nn.ModuleList(), nn.ModuleList()
        for c1, c2, d in zip(r.convs1, r.convs2, RES_D):
            k = c1.weight.shape[2] - 1
            self.c1.append(Conv(c1, k * d, dilation=d))
            self.c2.append(Conv(c2, k))
        self.a = nn.ParameterList([nn.Parameter(a.alpha.detach().clone(), False)
                                   for p in zip(r.activations1, r.activations2) for a in p])

    @staticmethod
    def snake(x, a):
        a = a.view(1, -1, 1)
        # Some 1/a constants overflow FP16. Scale before squaring so the
        # constant is only 1/sqrt(|a|), retaining the sign of negative alphas.
        scale = a.abs().rsqrt()
        y = torch.sin(x * a) * scale
        return x + y.square() * a.sign()

    def forward(self, x):
        for i, (c1, c2) in enumerate(zip(self.c1, self.c2)):
            x = x + c2(self.snake(c1(self.snake(x, self.a[2 * i])), self.a[2 * i + 1]))
        return x


class F0(nn.Module):
    def __init__(self, g):
        super().__init__()
        c = [m for m in g.f0_predictor.condnet if not isinstance(m, nn.ELU)]
        self.convs = nn.ModuleList([Conv(c[0], 0, 3)] + [Conv(m, 2) for m in c[1:]])
        self.lin = g.f0_predictor.classifier

    def forward(self, mel):
        x = mel
        for c in self.convs:
            x = F.elu(c(x))
        return self.lin(x.transpose(1, 2)).abs().squeeze(-1)


class Decoder(nn.Module):
    def __init__(self, g):
        super().__init__()
        self.pre = Conv(g.conv_pre, 0, 4)
        self.ups = nn.ModuleList([Up(m, u) for m, u in zip(g.ups, g.upsample_rates)])
        self.downs = nn.ModuleList([Conv(m, u - 1, 0, u) if u > 1 else Conv(m)
                                    for m, u in zip(g.source_downs, (15, 3, 1))])
        self.src = nn.ModuleList([Res(r) for r in g.source_resblocks])
        self.res = nn.ModuleList([Res(r) for r in g.resblocks])
        self.post = Conv(g.conv_post, 6)

    def forward(self, mel, stft):
        x = self.pre(mel)
        for i in range(3):
            x = self.ups[i](F.leaky_relu(x, 0.1))
            if i == 2:
                x = torch.cat([x[..., 1:2], x], -1)  # reflection padding by 1
            x = x + self.src[i](self.downs[i](stft))
            x = (self.res[3 * i](x) + self.res[3 * i + 1](x) + self.res[3 * i + 2](x)) / 3
        return self.post(F.leaky_relu(x))


def main():
    hf, out = sys.argv[1:3]
    window = int(sys.argv[3]) if len(sys.argv) > 3 else W
    os.makedirs(out, exist_ok=True)
    torch.set_grad_enabled(False)
    g = load_original(f'{hf}/hift.pt')
    f0, dec = F0(g).eval(), Decoder(g).eval()
    # against the original, on a noisy but plausible input
    mel = F.interpolate(torch.randn(1, 80, 12) * 2 - 5, size=window, mode='linear')
    ref = g.f0_predictor(mel)
    print('f0 error', (f0(mel) - ref).abs().max().item(), 'Hz')
    s, _, _ = g.m_source(g.f0_upsamp(ref[:, None]).transpose(1, 2))
    stft = torch.cat(g._stft(s[..., 0]), 1)
    y = dec(mel, stft)
    wav = g._istft(torch.exp(y[:, :9]), torch.sin(y[:, 9:]))
    want = g.decode(mel, s.transpose(1, 2))
    print('waveform error', (wav.clamp(-.99, .99) - want).abs().max().item(), 'peak', want.abs().max().item())
    lin = g.m_source.l_linear
    np.concatenate([lin.weight.numpy().ravel(), lin.bias.numpy()]).astype(np.float32).tofile(f'{out}/hift.bin')
    import litert_torch
    litert_torch.convert(f0, (mel,)).export(f'{out}/f0.tflite')
    litert_torch.convert(dec, (mel, stft)).export(f'{out}/hift_mixed.tflite')


if __name__ == '__main__':
    main()
