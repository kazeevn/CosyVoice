"""Voice prompts for the app from recordings, with the original models (the app's Cloner.kt does the same on the phone).

    make_voice.py HF_DIR OUT.voice RECORDING "exact words of the recording"

Format: see app/src/main/cpp/voice_file.h."""
import struct, sys

import librosa
import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F
import torchaudio.compliance.kaldi as kaldi

from export_tokenizer import load as load_tokenizer


def whisper_mel(x):
    fb = torch.from_numpy(librosa.filters.mel(sr=16000, n_fft=400, n_mels=128)).float()
    s = torch.stft(torch.from_numpy(x), 400, 160, window=torch.hann_window(400), return_complex=True)[..., :-1].abs() ** 2
    m = torch.clamp(fb @ s, min=1e-10).log10()
    return ((torch.maximum(m, m.max() - 8) + 4) / 4).numpy()


def mel(x):
    fb = torch.from_numpy(librosa.filters.mel(sr=24000, n_fft=1920, n_mels=80, fmin=0, fmax=None)).float()
    y = F.pad(torch.from_numpy(x)[None, None], (720, 720), mode='reflect')[0]
    s = torch.stft(y, 1920, 480, 1920, window=torch.hann_window(1920), center=False, return_complex=True)
    return torch.log(torch.clamp(fb @ torch.sqrt(s.real ** 2 + s.imag ** 2 + 1e-9), min=1e-5))[0].T.numpy()


def main():
    hf, out, wav, text = sys.argv[1:]
    x16, x24 = (librosa.load(wav, sr=r, mono=True)[0] for r in (16000, 24000))
    m = whisper_mel(x16)[None]
    s = ort.InferenceSession(f'{hf}/speech_tokenizer_v3.onnx')
    tokens = s.run(None, dict(zip((i.name for i in s.get_inputs()), (m, np.array([m.shape[2]], np.int32)))))[0].ravel()
    fb = kaldi.fbank(torch.from_numpy(x16)[None], num_mel_bins=80, dither=0, sample_frequency=16000)
    fb = (fb - fb.mean(0, keepdim=True))[None].numpy()
    s = ort.InferenceSession(f'{hf}/campplus.onnx')
    speaker = s.run(None, {s.get_inputs()[0].name: fb})[0].ravel()
    y = mel(x24)
    n = min(len(y) // 2, len(tokens))
    ids = load_tokenizer(hf).encode(text)
    with open(out, 'wb') as f:
        f.write(b'CV3V' + struct.pack('<2i', len(ids), n) + np.array(ids, '<i4').tobytes() + tokens[:n].astype('<i4').tobytes())
        f.write(speaker.astype('<f4').tobytes() + y[:2 * n].astype('<f4').tobytes())
    print(out, n / 25, 's')


if __name__ == '__main__':
    main()
