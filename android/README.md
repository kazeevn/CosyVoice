# Fun-CosyVoice 3.0 on the Pixel 8a

An Android app that runs [Fun-CosyVoice3-0.5B-2512](https://huggingface.co/FunAudioLLM/Fun-CosyVoice3-0.5B-2512)
entirely on the phone: speech synthesis in Russian, English, Chinese, Japanese, Korean, German, Spanish, French
and Italian, with voice cloning. It is built for one device, the **Pixel 8a (Tensor G3) with Android 17**, and
doesn't run on others: the transformer is compiled for this chip's TPU.

* a screen to type or share text to, with voices, styles (loud, soft, happy...), speed, saving and sharing
* a system text-to-speech engine, for any app that reads aloud (Settings → Text-to-speech output)
* a content provider (`SynthesisProvider`) for apps that play the audio themselves, such as Readest
* new voices from 3–12 seconds of speech, recorded or from a file
* Russian numbers, dates, times, units, currencies and abbreviations are read out in words

## How it works

Three stages run at the same time, each on the processor that suits it, all on LiteRT:

| Stage | Where | Notes |
|---|---|---|
| Language model (Qwen2, 0.5B): text → 25 speech tokens/s | GPU prefill (OpenCL fp16) + CPU decode (4 × Cortex-A715, XNNPACK), LiteRT | 4-bit block-32 weights (8-bit `lm_head`); the vocabulary is only the 6761 speech tokens |
| Flow matching (DiT, 22 blocks): tokens → mel spectrogram | TPU, LiteRT, compiled ahead of time, Sustained Performance mode | Fixed 512-frame fp16 windows include 3 s of the voice and up to 1 s of preceding speech |
| Vocoder (HiFT): mel → 24 kHz audio | GPU, LiteRT | FP16 with FP32 accumulation |

What it took, in case you port something similar:

* **Hybrid LiteRT LLM** (`convert/export_llm.py`, `llm.h`): prefill runs on the Mali-G715 GPU in a stateless
  graph (`prefill_192`, `prefill_256`) using pure 4D grouped attention (avoiding 5D reshapes unsupported by the
  GPU delegate) and fused `odml.rms_norm` FP32 composites (Qwen2 residual activations exceed 1000 in deeper
  layers, so unfused `x²` overflows fp16). It omits layer-23 attention/MLP and `lm_head`, and reads back only
  the active K/V slices (~4.7 MB for `T=192`) into the CPU KV buffers; GPU calls are serialized with HiFT via
  a shared mutex (`graph.h`). Decode runs on a separate single-signature pure-CPU XNNPACK graph
  (`apply_gpu_composites=False`, 4 × Cortex-A715), cutting native heap memory nearly in half vs a 3-signature
  CPU LiteRT graph (`359 MB` vs `698 MB`, and below `llama.cpp`'s `398 MB`).
* **DiT on the TPU** (`convert/dit.py`): the time-dependent modulation became a table (330M → 185M parameters).
  Attention scores reach 2.7·10⁶, beyond fp16, so the mean of the keys is moved into a bias and softmax runs on
  scaled scores. Heads go in groups of 4 and grouped convolutions are split, or it is slow or doesn't compile.
  The result is within 1 % of the original in fp32.
* **FSU 3** is the default quality. With [first-step unguided sampling](https://arxiv.org/html/2611.11179v1#S4),
  the first step uses only the conditioned prediction. The two later steps use guidance as usual.
  This takes five TPU calls per window, compared with eight for Fast, twelve for Balanced and twenty for Best.
  Every other point of the six-step cosine schedule gives the three-step grid, so existing model files work.
  A saved quality selection still applies to all clients, including Readest.
* **One TPU graph** (`dit_full.tflite`) runs all 22 blocks in a single dispatch per guidance pass. In eight
  paired tests with 154 speech tokens, median flow time fell from 1,394 ms with two graphs to 1,347 ms
  with one. Both produced identical mel values. These timings cover flow matching alone.
* **Heat is the limit**, not peak speed. The A715 cores need 30 % less energy per token than the X3 with an A715,
  and the other stages' threads are kept off them (`affinity.h`). A TPU window costs the same however full it is,
  so after the first one the engine waits as long as playback allows (`engine.h`).
* **HiFT** uses 160-frame windows. After 28 frames of left context and 4 of lookahead, a full interior window
  yields 128 new frames. The previous 96-frame models still work and yield 64.
* The app maps uncompressed assets from the APK. The TPU runtime also allocates shared RAM for the compiled model.

## Measurements

With the screen dozing, USB power and a 712 MHz A715 cap, FSU 3 used 2.48 J per generated second versus
3.16 J for Balanced on the Pixel 8a. RTF was 0.876 and 0.949 respectively. These short native engine runs
used two requests in flight, the same eight Russian sentences and the same voice. FSU 3 ran once and Balanced
twice. Both scored 2.67% GigaAM WER. Energy is the sum of 24 Perfetto power rails, including background use.
The tests exclude playback and model loading.

With FSU 3 and three requests in flight, the same sentences produced 41.48 s of audio. For both
FP16 modes, the HiFT exporter rescales the sine in the Snake activation by `1 / sqrt(abs(a))` before
squaring it to avoid an FP16 overflow in `1 / a`. The last column counts samples at the ±0.99
output limit out of 995,520 samples per run.

| HiFT GPU precision | Runs | J per generated second | RTF | Samples at limit |
|---|---:|---:|---:|---:|
| FP32 | 2 | 2.575 | 0.899 | 34 |
| FP16 | 2 | 2.302 | 0.847 | 319 |
| FP16 with FP32 accumulation (default) | 1 | 2.221 | 0.851 | 33 |

FP16 raised the RMS level by 1.41 dB. FP32 accumulation kept it within 0.01 dB of the FP32 baseline.
The single mixed-precision run needs repetition before drawing conclusions about energy savings.

Earlier measurements on a Pixel 8a, cool, voice "Анастасия", a 14 s sentence. RTF is synthesis time / duration; below 1 is faster than real time.

| Quality | Diffusion steps | First sound | RTF | Similarity to the voice¹ |
|---|---|---|---|---|
| Fast | 4 | 3.4 s | 0.73 | 0.73 |
| Balanced | 6 | 3.5 s | 0.66 | 0.77 |
| Best | 10 | 5.9 s² | 1.01² | 0.79 |

¹ Cosine of the CAM++ speaker embeddings, mean of two voices. ² The phone was already warm.

* Through `SynthesisProvider`, which makes whole sentences: 0.57 with two requests under way, 0.81 with one;
  once the phone is warm, 0.66 and 1.00 (`DeviceTest.overlap`). In a separate 15-minute comparison with two
  requests at Balanced quality and the earlier two 512-frame graphs, TPU Sustained Performance mode gave 0.859 RTF
  overall and 0.903 in the final five minutes. High Performance mode gave 0.876 and 0.959 respectively.
  These are single runs per mode. Thermal conditions can change the results between runs.
* First sound of a short phrase after 2–3 s. Loading takes 2–5 s, ~10–20 s once after installation while OpenCL
  programs are cached.
* Word error rate of Russian test sentences, transcribed by GigaAM: 0–3 % (2.67 % on the 8-sentence prose benchmark;
  0.825 mean CAM++ speaker similarity).
* The earlier two-graph build used 359 MB of native heap and about 400 MiB of TPU buffers. APK: 1.3 GiB (1.4 GB).

## Building

Needs Android SDK 37.2, NDK r30, CMake 4.4.5, JDK 17+ and about 15 GB of disk space.

```bash
uv venv -p 3.12 work/.venv && uv pip install -p work/.venv -r convert/requirements.txt
PYTHON=work/.venv/bin/python convert/all.sh   # downloads the weights, makes app/src/main/assets/cosyvoice
./gradlew :app:assembleRelease
adb install -r app/build/outputs/apk/release/app-release.apk
```

Compiling the full DiT graph peaked at 9.2 GiB of host RAM. Allow extra headroom and use a disk-backed
output directory. `convert/aot.py` runs LiteRT's compiler plugin directly to avoid holding an extra copy of
the model in Python. The conversion steps have been tested individually.

To upgrade an existing asset directory from FP32 HiFT, regenerate the vocoder in the conversion
environment from `android/` before rebuilding the APK. The new filename prevents accidental use
of a graph whose Snake constants overflow in FP16.

```bash
python convert/export_hift.py work/hf work/models
cp --remove-destination work/models/{f0.tflite,hift_mixed.tflite,hift.bin} app/src/main/assets/cosyvoice/
rm -f app/src/main/assets/cosyvoice/hift.tflite
```

If the asset directory still contains the old split flow graphs, also rebuild the flow model.

```bash
python convert/export_flow.py work/hf work/models
python convert/aot.py work/models/tpu work/models/dit_full.tflite
cp --remove-destination work/models/{flow.bin,tpu/dit_full.tflite} app/src/main/assets/cosyvoice/
rm -f app/src/main/assets/cosyvoice/dit_{a,b}.tflite
```

Without a keystore (`cosyvoice.keystore*` Gradle properties or `COSYVOICE_KEYSTORE*` variables) the release is
signed with the debug key.

| | |
|---|---|
| `./gradlew :app:testReleaseUnitTest` | tokenizer and spectrograms against the originals, normalization, segmentation |
| `./device_test.sh` | on the phone, through the system API: all languages, stopping, speed, cloning |
| `./tools.sh` | builds `cv_cli`, which runs the engine or single stages from `adb shell` |
| `convert/make_voice.py` | a built-in voice from a recording |

Versions: LiteRT 2.5.0, ONNX Runtime 1.32.0 (cloning only), Kotlin 2.5.0, AGP 9.5.3, Gradle 9.9.4.

### LLM backend thermal benchmark (llama.cpp vs LiteRT)

Pixel 8a, Balanced (6 steps), two `SynthesisProvider` requests in flight, eight Russian prose sentences repeated
for 15 minutes (`900 s`), reporting the last 5 minutes (`tailSeconds=300`). All four runs used the same voice pack
and started from a matched cool state (`VIRTUAL-SKIN` 38.0–39.9 °C, A715 ≥ 2130 MHz). This earlier comparison
used TPU High Performance mode for flow matching in all four runs.

| Metric (15-min run; tail = last 5 min) | `llama.cpp` | `LiteRT CPU` | `LiteRT GPU` | **`LiteRT Hybrid`** |
|---|---:|---:|---:|---:|
| Full 15-min RTF | 1.210 | 1.030 | 1.307 | **0.934** |
| Completed requests (15 min) | 149 | 180 | 139 | **187** |
| Tail audio produced (5 min) | 236.2 s | **277.2 s** | 221.2 s | 263.8 s |
| Tail RTF | 1.270 | **1.082** | 1.356 | 1.137 |
| Tail LLM prefill to first token | 1937 ms | 1559 ms | **389 ms** | 411 ms |
| Tail LLM decode | 29.7 tok/s | 35.0 tok/s | 19.7 tok/s | **37.4 tok/s** |
| Tail stage s / audio s (LLM / Flow / Voc) | 1.23 / 0.28 / 0.28 | 1.03 / 0.30 / 0.28 | 1.35 / 0.28 / 0.24 | **0.75** / 0.72 / 0.30 |
| Tail A715 cap / GPU freq | 712 / 221 MHz | 712 / 241 MHz | 712 / 541 MHz | 712 / 288 MHz |
| `VIRTUAL-SKIN` (start → tail / max) | 38.3 → 44.9 / 45.1 °C | 38.5 → 45.7 / 46.1 °C | 39.9 → 44.6 / 45.7 °C | 38.0 → 45.1 / 45.6 °C |
| 5-rail power / J per audio s | 1.67 W / 2.12 J | 1.89 W / 2.04 J | 1.46 W / 1.97 J | **1.33 W / 1.52 J** |
| `PARTIAL_SYSTEM_POWER` / J per audio s | 2.58 W / 3.27 J | 2.97 W / 3.22 J | 2.45 W / 3.32 J | **2.59 W / 2.94 J** |
| Tail native heap | 398 MB | 698 MB | **153 MB** | 359 MB |
| Quality (GigaAM WER / CAM++ SIM) | 2.67 % / 0.818 | 2.67 % / 0.761 | 2.67 % / 0.814 | **2.67 % / 0.825** |

Key takeaways:

* **Total system energy matters more than the 5 monitored SoC rails**: `SOC binded power rails` covers only
  CPU/GPU/TPU (`CPUCL0/1/2`, `G3D`, `TPU`). `pixel-thermal`'s `PARTIAL_SYSTEM_POWER` also captures memory/fabric
  rails and showed that pure `LiteRT GPU` actually uses *more* total energy per audio second than `llama.cpp`
  (`3.32` vs `3.27 J/audio s`) despite looking 7 % lower on the 5 rails, whereas **`LiteRT Hybrid` saves 10.0 %
  total system energy per audio second vs `llama.cpp`** (`2.94` vs `3.27 J/audio s`, and −8.5 % vs `LiteRT CPU`).
* **LLM is no longer the sustained bottleneck**: `LiteRT Hybrid` runs faster than real time for the first 9 full
  minutes (`RTF 0.77 → 0.90 → 0.93`) and holds the LLM at `0.75 s / audio s` even at the 712 MHz A715 floor.
  Under continuous 2-in-flight saturation past minute 9, feeding tokens 37 % faster triggers Tensor G3's TPU
  thermal step-down (`S7M_VDD_TPU` `0.91 → 0.50 W`, `flow` `0.36 → 0.73 s / audio s`), which is why `LiteRT CPU`
  edges out `LiteRT Hybrid` on raw tail RTF (`1.082` vs `1.137`) at the cost of hotter skin (`45.7` vs `45.1 °C`),
  +9.3 % higher energy/audio s, and nearly 2× the native heap (`698` vs `359 MB`).
* **Other evaluated LiteRT backends** (isolated `hello` microbenchmark, 169 prompt → 150 speech tokens):
  * `LiteRT CPU YNNPACK 2.5.0`: `17.6–31.7 tok/s` (`69–91 mJ/eff`) on 4 × A715 — slower and less efficient than
    XNNPACK (`79.8 tok/s`, `46.0 mJ/eff`).
  * `LiteRT TPU (Tensor G3)`: 24-layer `q4b32` compiles 100 % onto TPU (`28.1 tok/s`, `1.05 W`, `40.6 mJ/eff`),
    but uses ~2× GPU power, contends with Flow DiT on the TPU, and Tensor G3's 4-bit TPU compiler produced
    numerically corrupted logits (`±2898`).
  * Stateful GPU → CPU KV readback: reading back a 24 MB `OpenClBufferFp16` KV cache from a stateful GPU graph
    took `225 ms` and scrambled tensor layout under `external_tensor_patterns`, motivating the stateless K/V-slice
    prefill design (~10 ms readback for `T=192`).
* **Storage trade-off**: keeping separate GPU prefill (`185 MB`) and CPU decode (`197 MB`) graphs adds ~168 MB to
  the APK compared to `llm.gguf` (`214 MB`), while removing `llama.cpp` entirely and lowering runtime native heap
  (`359 MB` vs `398 MB`).

### Running the sustained provider benchmark

Build a separate, unshrunk app with the `.bench` suffix. This leaves the main installation and its settings intact.
Use the same voice pack, charging state, screen state and initial temperature across runs.

```bash
./gradlew -Pcosyvoice.bench :app:assembleRelease :app:assembleReleaseAndroidTest
adb install -r app/build/outputs/apk/release/app-release.apk
adb install -r app/build/outputs/apk/androidTest/release/app-release-androidTest.apk
python3 benchmark.py work/sustained.log
```

The test cycles through eight Russian sentences with three requests in flight at FSU 3 quality. It measures
15 minutes after warm-up, then reports the last five minutes separately. It saves the first pass as 24 kHz
mono PCM16 in the benchmark app's external `files/test` directory. The host log includes thermal status,
A715 and GPU clocks, skin and battery temperatures, per-request timings, 5-rail power and `PARTIAL_SYSTEM_POWER`.

Use `--threads 2`, `3` or `4` for CPU comparisons, `--seconds 60` for a smoke test, and `--report` to reread an
existing log. To update an existing model directory, rerun `convert/export_llm.py HF_DIR/llm.rl.pt OUT_DIR` or
`convert/export_hift.py HF_DIR OUT_DIR` in the conversion environment and copy the outputs to
`app/src/main/assets/cosyvoice` before rebuilding.

## Limitations

* Stress can't be set: the model has no notation for it, and it sometimes errs in homographs.
* Kanji are sometimes misread; the original recommends writing Japanese in katakana.
* Text in a language other than the voice's is spoken with its timbre only, as in the original's cross-lingual mode;
  so are styles.
* Cloning without a transcript also takes only the timbre. Clone only voices whose owners agreed to it.

## Licences

The model and the code of CosyVoice are under Apache 2.0. The number and abbreviation reading (`text/Russian*.kt`)
comes from the Android app in silero-models; mind that repository's CC BY-NC-SA licence if you aren't its author.

The built-in voices are [LibriVox](https://librivox.org) readers; the recordings are in the public domain:
Анастасия — Anastasiia Solokha (Японские народные сказки), Ксения — Xenium5 (Повести Белкина),
Марк — Mark Chulsky (Short stories, children to adults), Товарищ — tovarisch (Обрыв).
