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

Three stages run at the same time, each on the processor that suits it:

| Stage | Where | Notes |
|---|---|---|
| Language model (Qwen2, 0.5B): text → 25 speech tokens/s | CPU, 4 × Cortex-A715, llama.cpp | 4-bit weights; the vocabulary is only the 6761 speech tokens |
| Flow matching (DiT, 22 blocks): tokens → mel spectrogram | TPU, LiteRT, compiled ahead of time | fp16; windows of 512 frames: 3 s of the voice, 1 s of the preceding speech, the rest new |
| Vocoder (HiFT): mel → 24 kHz audio | GPU, LiteRT | fp32: 1/α of its Snake activations overflows fp16 |

What it took, in case you port something similar:

* **DiT on the TPU** (`convert/dit.py`): the time-dependent modulation became a table (330M → 185M parameters).
  Attention scores reach 2.7·10⁶, beyond fp16, so the mean of the keys is moved into a bias and softmax runs on
  scaled scores. Heads go in groups of 4 and grouped convolutions are split, or it is slow or doesn't compile.
  The result is within 1 % of the original in fp32.
* **One buffer between the two TPU graphs**: copying it on the CPU took a third of the time, device memory is uncached.
* **Heat is the limit**, not peak speed. The A715 cores need 30 % less energy per token than the X3 with an A715,
  and the other stages' threads are kept off them (`affinity.h`). A TPU window costs the same however full it is,
  so after the first one the engine waits as long as playback allows (`engine.h`).
* **Repeated prompts** reuse the LLM's cached keys and values for the common instruction and transcript.
  The current sentence comes before the recording's speech tokens, so those tokens have to be processed again.
* **HiFT** uses 160-frame windows. After 28 frames of left context and 4 of lookahead, a full interior window
  yields 128 new frames. The previous 96-frame models still work and yield 64.
* The models are mapped straight from the APK, there is no second copy.

## Measurements

Pixel 8a, cool, voice "Анастасия", a 14 s sentence. RTF is synthesis time / duration; below 1 is faster than real time.

| Quality | Diffusion steps | First sound | RTF | Similarity to the voice¹ |
|---|---|---|---|---|
| Fast | 4 | 3.4 s | 0.73 | 0.73 |
| Balanced (default) | 6 | 3.5 s | 0.66 | 0.77 |
| Best | 10 | 5.9 s² | 1.01² | 0.79 |

¹ Cosine of the CAM++ speaker embeddings, mean of two voices. ² The phone was already warm.

* Through `SynthesisProvider`, which makes whole sentences: 0.68 with two requests under way, 1.00 with one; once the
  phone is warm, 1.02 and 1.31 (`DeviceTest.overlap`).
* First sound of a short phrase after 2–3 s. Loading takes 2–5 s, 20 s once after installation.
* After some minutes of uninterrupted synthesis the phone throttles its CPU to less than half the speed; then
  synthesis falls to about real time or somewhat below, and there can be pauses.
* Word error rate of Russian test sentences, transcribed by GigaAM: 0–3 %.
* Memory: 0.7 GB. APK: 1.2 GB.

## Building

Needs Android SDK 37.2, NDK r30, CMake 4.4.5, JDK 17+ and about 15 GB of disk space.

```bash
uv venv -p 3.12 work/.venv && uv pip install -p work/.venv -r convert/requirements.txt
PYTHON=work/.venv/bin/python convert/all.sh   # downloads the weights, makes app/src/main/assets/cosyvoice
./gradlew :app:assembleRelease
adb install -r app/build/outputs/apk/release/app-release.apk
```

The TPU compiler alone takes over 3 GB of RAM: have at least 6 GB free. The steps of `convert/all.sh` were each run by
themselves for the released app; the script as a whole hasn't been run from start to finish yet.

Without a keystore (`cosyvoice.keystore*` Gradle properties or `COSYVOICE_KEYSTORE*` variables) the release is
signed with the debug key.

| | |
|---|---|
| `./gradlew :app:testReleaseUnitTest` | tokenizer and spectrograms against the originals, normalization, segmentation |
| `./device_test.sh` | on the phone, through the system API: all languages, stopping, speed, cloning |
| `./tools.sh` | builds `cv_cli`, which runs the engine or single stages from `adb shell` |
| `convert/make_voice.py` | a built-in voice from a recording |

Versions: LiteRT 2.5.0, llama.cpp 1.2.0, ONNX Runtime 1.32.0 (cloning only), Kotlin 2.5.0, AGP 9.5.3, Gradle 9.9.4.

### Sustained provider benchmark

Pixel 8a, Balanced, two provider requests in flight, eight Russian sentences repeated for 15 minutes.
Both runs used the same local voice override with a 26-token transcript and 137 speech tokens.
The last five minutes averaged a 712 MHz A715 cap in both runs.

| Last five minutes | Original | Prefix reuse and 160-frame HiFT |
|---|---:|---:|
| Audio produced | 224.8 s | 234.6 s |
| RTF | 1.335 | 1.279 |
| Mean time to first speech token | 2.20 s | 1.89 s |
| Estimated monitored energy per audio second | 2.16 J | 2.11 J |

These are single runs. The optimized run started warmer (41.9 vs 39.9 °C virtual skin temperature),
so startup times are not directly comparable. The first eight outputs matched the reference
in length and differed by one PCM count at two samples in total. Four A715 threads and polling level
50 remain the defaults. Short trials with fewer cores or paired LLM decoding were slower.

Build a separate, unshrunk app with the `.bench` suffix. This leaves the main installation and its settings intact.
Use the same voice pack, charging state, screen state and initial temperature across runs.

```bash
./gradlew -Pcosyvoice.bench :app:assembleRelease :app:assembleReleaseAndroidTest
adb install -r app/build/outputs/apk/release/app-release.apk
adb install -r app/build/outputs/apk/androidTest/release/app-release-androidTest.apk
python3 benchmark.py work/sustained.log
```

The test cycles through eight Russian sentences with two requests in flight at Balanced quality. It measures
15 minutes after warm-up, then reports the last five minutes separately. It saves the first pass as 24 kHz
mono PCM16 in the benchmark app's external `files/test` directory. The host log includes thermal status,
A715 clocks and per-request timings. Energy is estimated from the Pixel thermal service's periodic CPU,
GPU and TPU rail samples and excludes other components.

Use `--no-prefix` to disable prefix reuse, `--threads 2`, `3` or `4` and `--poll 0`, `1`, `5` or `50` for CPU
comparisons, and `--seconds 60` for a smoke test. Use `--report` to reread an existing log.
To update an existing model directory, rerun `convert/export_hift.py HF_DIR OUT_DIR` in the conversion
environment and replace `hift.bin`, `hift.tflite` and `f0.tflite` together before rebuilding. Pass `96` as
the last argument to export the old window size.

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
