"""CosyVoice3's flow matching decoder -> LiteRT graph and tables.

dit_full.tflite       TPU (compile with aot.py): [1, T, 320] (x, cond, mu, spk) -> 22 blocks -> [1, T, 80]
flow.bin              token embedding, pre-lookahead convolutions, speaker projection, modulation of every
                      time of the diffusion schedules, initial noise (see main)
Usage: export_flow.py HF_DIR OUT_DIR
"""
import math
import os
import sys

import numpy as np
import torch

import dit

T = 512
STEPS = (4, 6, 10)


def schedule(n):
    return 1 - torch.cos(torch.linspace(0, 1, n + 1) * 0.5 * math.pi)


def noise():
    """The fixed noise of CausalConditionalCFM (set_all_random_seed(0)); the app needs T frames of it."""
    torch.manual_seed(0)
    return torch.randn([1, 80, 50 * 300])[0, :, :T].T


def main():
    import litert_torch
    hf, out = sys.argv[1:3]
    os.makedirs(out, exist_ok=True)
    torch.set_grad_enabled(False)
    sd = torch.load(f'{hf}/flow.pt', map_location='cpu', mmap=True, weights_only=True)
    with open(f'{out}/flow.bin', 'wb') as f:
        def put(x):
            f.write(np.ascontiguousarray(x.float().numpy(), np.float32).tobytes())
        f.write(np.array([T, len(STEPS), *STEPS], np.int32).tobytes())
        for n in ('input_embedding.weight', 'pre_lookahead_layer.conv1.weight', 'pre_lookahead_layer.conv1.bias',
                  'pre_lookahead_layer.conv2.weight', 'pre_lookahead_layer.conv2.bias',
                  'spk_embed_affine_layer.weight', 'spk_embed_affine_layer.bias'):
            put(sd[n])
        put(noise())
        for n in STEPS:
            blocks, head = dit.modulation_table(sd, schedule(n)[:-1])
            put(schedule(n))
            put(blocks)
            put(head)
    x, bias = torch.randn(1, T, 4 * dit.MEL), torch.zeros(1, 1, 1, T)
    mod = torch.randn(dit.DEPTH, 6, dit.DIM)
    head_mod = torch.randn(1, 2, dit.DIM)
    estimator = dit.Estimator(sd, T).eval()
    litert_torch.convert(estimator, (x, mod, bias, head_mod)).export(f'{out}/dit_full.tflite')


if __name__ == '__main__':
    main()
