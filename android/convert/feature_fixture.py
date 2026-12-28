"""Expected spectrograms of a synthetic signal for FeaturesTest.kt:  feature_fixture.py OUT.json  (librosa, torchaudio)"""
import json, sys

import librosa
import numpy as np
import torch
import torchaudio.compliance.kaldi as kaldi


def signal(sr):
    t = np.arange(sr) / sr
    return (0.3 * np.sin(2 * np.pi * 220 * t) + 0.2 * np.sin(2 * np.pi * (1000 + 1500 * t) * t) * t + 0.01 * np.sin(1e4 * t * t)).astype(np.float32)


def stft(x, n, hop, pad):
    y = np.pad(x, pad, mode='reflect')
    return np.abs(torch.stft(torch.from_numpy(y), n, hop, n, torch.hann_window(n), center=False, return_complex=True).numpy()) ** 2


a, b = signal(16000), signal(24000)
m = np.log10(np.maximum(librosa.filters.mel(sr=16000, n_fft=400, n_mels=128) @ stft(a, 400, 160, 200)[:, :100], 1e-10))
whisper = ((np.maximum(m, m.max() - 8) + 4) / 4).T
mel = np.log(np.maximum(librosa.filters.mel(sr=24000, n_fft=1920, n_mels=80, fmin=0, fmax=None) @ np.sqrt(stft(b, 1920, 480, 720) + 1e-9), 1e-5)).T
k = kaldi.fbank(torch.from_numpy(a)[None], num_mel_bins=80, dither=0, sample_frequency=16000)
k = (k - k.mean(0, keepdim=True)).numpy()
print(whisper.shape, mel.shape, k.shape)
# every 7th frame
json.dump({n: dict(frames=len(v), values=[[round(float(x), 4) for x in r] for r in v[::7]]) for n, v in dict(whisper=whisper, mel=mel, kaldi=k).items()}, open(sys.argv[1], 'w'))
