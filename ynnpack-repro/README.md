# LiteRT 2.5.0 YNNPACK vs XNNPACK Performance Report (Qwen2-0.5B on ARMv9 / Pixel 8a)

While migrating an on-device Qwen2-0.5B speech-token LLM ([Fun-CosyVoice 3.0](../android/README.md)) on Pixel 8a (Google Tensor G3) from `llama.cpp` to LiteRT `2.5.0`, we evaluated `litert-ynnpack-2.5.0.aar` (`enable_ynnpack = true`) against XNNPACK on 4 × Cortex-A715.

YNNPACK was **1.8×–4.0× slower on decode** and used **+48% to +195% more SoC energy per token** than XNNPACK across both blockwise 4-bit (`w4b32`) and per-channel 4-bit/8-bit (`w4c`, `w8c`) composite-free Qwen2-0.5B graphs.

This directory contains a **self-contained reproduction** using deterministic synthetic-weight models (no external HuggingFace checkpoints or app code required).

---

## Summary of Findings

1. **Blockwise INT4 (`w4b32` / `w4b64`) is rejected by `YNNPackDelegate`, shattering LLM graphs into 436 alternating YNNPACK/XNNPACK partitions:**
   - Every `FULLY_CONNECTED` produced by `litert_quantizer.recipe.dynamic_wi4b32_afp32()` (and `dynamic_wi4b64_afp32()`) fails delegation with:
     ```
     ERROR: third_party/tensorflow/lite/delegates/ynnpack/utils.cc:559 allow_blockwise was not true.
     ```
     (Occurs regardless of `FullyConnectedOptions.asymmetric_quantize_inputs`.)
   - Because LiteRT runs `YNNPackDelegate` first and `TfLiteXNNPackDelegate` second, YNNPACK delegates the surrounding elementwise/attention/reshape ops (`998/1217` nodes → **242 partitions**) and XNNPACK delegates the 169 rejected `FULLY_CONNECTED` ops (`169/340` nodes → **194 partitions**), versus **50 partitions** for XNNPACK alone.
   - Alternating 169 times per token between two separate thread pools (`slinky::thread_pool` and XNNPACK `pthreadpool`) pinned to 4 cores causes severe thread-scaling degradation and contention:
     - Single-signature decode (`qwen2_dec_w4b32_v6761`, 4 × A715): **48.5 tok/s** (`18.4 tok/s` with `flags = 75`, **18.6 tok/s** sustained) vs **93.0 tok/s** (**74.6 tok/s** sustained) on XNNPACK (**1.9×–4.0× slower**), burning **110.5 mJ/tok** vs **37.5 mJ/tok** (**2.95× energy**).
     - Multi-signature `prefill_128 + decode` (`qwen2_pf128_w4b32_v6761`, 4 × A715): **725.0 ms** prefill / **25.3 tok/s** decode vs **338.7 ms** / **90.1 tok/s** on XNNPACK (**2.14× slower prefill, 3.56× slower decode**).

2. **Odd output channel count (`N % 2 != 0`) is rejected for INT4 weights:**
   - Any INT4 `FULLY_CONNECTED` with odd `N` (e.g. CosyVoice3's speech-token `lm_head` with `vocab_size = 6761`) fails delegation for both blockwise (`w4b32`) and per-channel (`w4c`) INT4 with:
     ```
     ERROR: third_party/tensorflow/lite/delegates/ynnpack/dot.cc:486 weights.dims->data[0] % 2 != 0 (1 != 0)
     ```
   - XNNPACK delegates `N = 6761` INT4 cleanly, and YNNPACK delegates `N = 6761` INT8 cleanly.

3. **Even when 100% delegated to YNNPACK (zero XNNPACK fallback), YNNPACK is significantly slower than XNNPACK on ARMv9 INT4 (`w4c`) and INT8 (`w8c`) linear layers and full Qwen2-0.5B:**
   - Switching to per-channel INT4 with an even vocabulary (`qwen2_dec_w4c_v6762`) eliminates all delegation errors (`YNNPackDelegate: 1167/1217 nodes, 49 partitions`, 0 XNNPACK nodes), yet YNNPACK is still **2.19× slower** on 4 × A715 decode (**46.1 vs 100.9 tok/s**; sustained **35.9 vs 83.8 tok/s**, **58.1 vs 33.1 mJ/tok**) and **1.93× slower** on `prefill_128` (**460.6 vs 238.8 ms**).
   - Isolated single-op `FULLY_CONNECTED` (`1 × 896` × `896 × 4864`, 100% delegated, bit-identical `max_diff = 0`) pinpoints both a **single-thread kernel gap** and **weaker multi-thread scaling**:
     - On 1 × Cortex-A715, YNNPACK `w4c` (**0.205 ms**) is **1.50× slower** than XNNPACK `w4c` (**0.137 ms**) — and **1.35× slower than YNNPACK's own `w8c` (`0.152 ms`)** despite reading half the weight bytes.
     - On 4 × Cortex-A715, YNNPACK `w4c` (**0.074 ms**) is **1.84× slower** than XNNPACK `w4c` (**0.040 ms**) and ties YNNPACK `w8c` (**0.075 ms**).
     - On `M = 128` prefill GEMM (`128 × 896` × `896 × 4864`, 4 × A715), YNNPACK is **1.36× slower** on `w4c` (`1.788 vs 1.312 ms`) and **1.20× slower** on `w8c` (`1.354 vs 1.130 ms`).

### Where YNNPACK wins (sanity check)
- **Model load time & multi-signature RSS**: YNNPACK packs weights lazily on first invocation (`39–192 ms` load vs `928–3,296 ms` for XNNPACK) and shares packed weights across signatures (`482 MB` vs `630 MB` RSS on `pf128 + decode w4c`; `821 MB` vs `1,139 MB` on `w8c`).
- **`STABLEHLO_COMPOSITE` graphs (`apply_gpu_composites=True`)**: On an earlier INT8 Qwen2-0.5B model exported with GPU attention/KV-cache composites (`odml.sdpa_transposed`, `odml.cache_update`), YNNPACK delegated the composites cleanly and outperformed XNNPACK (`359 vs 676 ms` prefill, `55.4 vs 50.9 tok/s` decode). All benchmarks below use `apply_gpu_composites=False`, which is the faster configuration for CPU XNNPACK.

---

## Hardware & Software Environment

| Component | Details |
|---|---|
| Device | Google Pixel 8a (`akita`), Google Tensor G3 |
| CPU Topology | 4 × Cortex-A510 (`0xd46`, 1704 MHz), 4 × Cortex-A715 (`0xd4d`, 2367 MHz), 1 × Cortex-X3 (`0xd4e`, 2914 MHz) |
| ARM64 ISA Features | `asimd`, `asimddp` (dotprod), `i8mm`, `sve`, `sve2`, `svei8mm`, `svebf16`, `fphp`, `asimdhp`, `asimdfhm` |
| OS / Kernel | Android 17 (API 37, `CP4A.261205.008.B2`), Linux `6.1.172-android14-11` (`aarch64`) |
| LiteRT Runtime | `com.google.ai.edge.litert:litert-ynnpack:2.5.0` (`libLiteRt.so`, 8,660,792 bytes) + `litert_cc_sdk` v2.5.0 |
| Export Toolchain | `torch==2.16.0+cpu`, `transformers==5.27.1`, `litert-torch==0.12.0`, `litert-quantizer==0.13.0`, `ai-edge-litert==2.5.0` |
| NDK Compiler | Android NDK `30.0.16248370` (`aarch64-linux-android35-clang++`, `-std=c++20 -O3`) |

Raw JSON output for every measurement below is included in [pixel8a_results.json](pixel8a_results.json).

---

## 1. Isolated Single `FULLY_CONNECTED` Benchmarks

Shape: `K = 896`, `N = 4864` (Qwen2-0.5B MLP `gate_proj`/`up_proj`) or `N = 6761` (CosyVoice3 `lm_head`). All runs executed at full `2367 MHz` A715 clock after a ≥ 150 ms DVFS warmup, 400 timed iterations (`M = 1`) or 80–120 iterations (`M = 128`).

### 1a. Delegation matrix (`M = 1`, 4 × Cortex-A715)

| Model / Quantization Recipe | `N` | XNNPACK (`flags=75`) p50 | YNNPACK (`enable_ynnpack=true`) p50 | YNNPACK Delegated? | YNNPACK Delegation Error | `max_abs_diff` |
|---|---:|---:|---:|---|---|---:|
| `fc_w4b32_m1_n4864` (`dynamic_wi4b32_afp32`) | 4864 | 0.0466 ms | 0.0476 ms | **No** (XNN fallback) | `utils.cc:559 allow_blockwise was not true.` | `0` |
| `fc_w4b32_m1_n6761` (`dynamic_wi4b32_afp32`) | 6761 | 0.0626 ms | 0.0627 ms | **No** (XNN fallback) | `dot.cc:486 weights.dims->data[0] % 2 != 0 (1 != 0)` | `0` |
| `fc_w4b64_m1_n4864` (`dynamic_wi4b64_afp32`) | 4864 | 0.0432 ms | 0.0419 ms | **No** (XNN fallback) | `utils.cc:559 allow_blockwise was not true.` | `0` |
| `fc_w4c_m1_n4864` (`dynamic_wi4c_afp32`) | 4864 | **0.0404 ms** | 0.0754 ms (**1.87×**) | **Yes** (`1/1`) | — | `0` |
| `fc_w4c_m1_n6761` (`dynamic_wi4c_afp32`) | 6761 | 0.0592 ms | 0.0535 ms | **No** (XNN fallback) | `dot.cc:486 weights.dims->data[0] % 2 != 0 (1 != 0)` | `0` |
| `fc_w8c_m1_n4864` (`dynamic_wi8c_afp32`) | 4864 | **0.0558 ms** | 0.0714 ms (**1.28×**) | **Yes** (`1/1`) | — | `0` |
| `fc_w8c_m1_n6761` (`dynamic_wi8c_afp32`) | 6761 | **0.0617 ms** | 0.0901 ms (**1.46×**) | **Yes** (`1/1`) | — | `0` |
| `fc_wo_w4_m1_n4864` (`weight_only_wi4_afp32`) | 4864 | **2.0591 ms** | 2.8576 ms (**1.39×**) | Partial (`1/2`, FC only) | `elementwise.cc:447 IsTensorSupported(input) was not true.` (`DEQUANTIZE`) | `9.5e-7` |

### 1b. Thread & core scaling on 100%-delegated `w4c` vs `w8c` (`K = 896, N = 4864`)

All rows below are `1/1` delegated with zero XNNPACK fallback and `max_abs_diff = 0`:

| Op (`896 → 4864`) | Batch `M` | Threads / Cores | XNNPACK p50 | YNNPACK p50 | YNN / XNN |
|---|---:|---|---:|---:|---:|
| **`w4c` (INT4 per-ch)** | 1 | 1T / A715 | **0.1366 ms** | 0.2045 ms | **1.50× slower** |
| **`w4c` (INT4 per-ch)** | 1 | 2T / A715 | **0.0724 ms** | 0.1135 ms | **1.57× slower** |
| **`w4c` (INT4 per-ch)** | 1 | 4T / A715 | **0.0403 ms** | 0.0743 ms | **1.84× slower** |
| **`w4c` (INT4 per-ch)** | 1 | 1T / Cortex-X3 | **0.0669 ms** | 0.1049 ms | **1.57× slower** |
| **`w8c` (INT8 per-ch)** | 1 | 1T / A715 | **0.1263 ms** | 0.1517 ms | **1.20× slower** |
| **`w8c` (INT8 per-ch)** | 1 | 2T / A715 | **0.0624 ms** | 0.0929 ms | **1.49× slower** |
| **`w8c` (INT8 per-ch)** | 1 | 4T / A715 | **0.0556 ms** | 0.0749 ms | **1.35× slower** |
| **`w8c` (INT8 per-ch)** | 1 | 1T / Cortex-X3 | **0.1092 ms** | 0.1168 ms | **1.07× slower** |
| **`w4c` (INT4 per-ch)** | 128 | 1T / A715 | **5.3269 ms** | 6.2308 ms | **1.17× slower** |
| **`w4c` (INT4 per-ch)** | 128 | 4T / A715 | **1.3118 ms** | 1.7877 ms | **1.36× slower** |
| **`w8c` (INT8 per-ch)** | 128 | 1T / A715 | **4.5256 ms** | 4.8964 ms | **1.08× slower** |
| **`w8c` (INT8 per-ch)** | 128 | 4T / A715 | **1.1299 ms** | 1.3544 ms | **1.20× slower** |

Note that on 1 × Cortex-A715, YNNPACK `w4c` (`0.2045 ms`) is **1.35× slower than YNNPACK `w8c` (`0.1517 ms`)**, and at 4 × A715 YNNPACK `w4c` (`0.0743 ms`) gets no speedup over `w8c` (`0.0749 ms`), whereas XNNPACK `w4c` (`0.0403 ms`) is **1.38× faster** than XNNPACK `w8c` (`0.0556 ms`).

---

## 2. Full 24-Layer Qwen2-0.5B Benchmarks (Synthetic Weights)

Architecture: 24 layers, `hidden_size=896`, `intermediate_size=4864`, 14 Q heads / 2 KV heads (`head_dim=64`), `cache_length=1024`, `apply_gpu_composites=False`, pinned to Cortex-A715 (`cores 4–7`), cool start (`2367 MHz`, skin 32–37 °C). Steady-state metrics average runs 1–2 (excluding run 0, which includes YNNPACK's lazy weight packing).

### 2a. Single-signature decode-only (`prefill=32` token-by-token, `decode=64`, 3 runs)

| Model | Threads | Backend | Decode Delegation (`replaced/total`, partitions) | Load | Run 0 PF | Steady Decode | Peak RSS | Logits `max_diff` / RMSE |
|---|---:|---|---|---:|---:|---:|---:|---:|
| `qwen2_dec_w4b32_v6761` | 1 | `xnn_f75` | XNN `918/972` (50p) | 1959 ms | 822 ms | **39.42 tok/s** | 470 MB | ref |
| `qwen2_dec_w4b32_v6761` | 1 | `ynn` | YNN `998/1217` (242p) + XNN `169/340` (194p) | 1271 ms | 1007 ms | 33.21 tok/s (**1.19× slower**) | 476 MB | 0.115 / 0.031 |
| `qwen2_dec_w4b32_v6761` | 4 | `xnn_f75` | XNN `918/972` (50p) | 928 ms | 355 ms | **93.03 tok/s** (2.36× vs 1T) | 470 MB | ref |
| `qwen2_dec_w4b32_v6761` | 4 | `ynn` | YNN `998/1217` (242p) + XNN `169/340` (194p) | 962 ms | 704 ms | 48.49 tok/s (**1.92× slower**) | 477 MB | 0.115 / 0.031 |
| `qwen2_dec_w4b32_v6761` | 4 | `ynn_f75` | YNN `998/1217` (242p) + XNN `169/340` (194p) | 975 ms | 726 ms | 18.39 tok/s (**5.06× slower**¹) | 477 MB | 0.115 / 0.031 |
| `qwen2_dec_w4c_v6762` | 1 | `xnn_f75` | XNN `918/972` (50p) | 1757 ms | 697 ms | **42.99 tok/s** | 434 MB | ref |
| `qwen2_dec_w4c_v6762` | 1 | `ynn` | **YNN `1167/1217` (49p, 0 XNN)** | 1011 ms | 1110 ms | 30.17 tok/s (**1.42× slower**) | 442 MB | 0.167 / 0.037 |
| `qwen2_dec_w4c_v6762` | 4 | `xnn_f75` | XNN `918/972` (50p) | 1245 ms | 333 ms | **100.93 tok/s** (2.35× vs 1T) | 434 MB | ref |
| `qwen2_dec_w4c_v6762` | 4 | `ynn` | **YNN `1167/1217` (49p, 0 XNN)** | **39 ms** | 1045 ms | 46.11 tok/s (**2.19× slower**, 1.53× vs 1T) | 444 MB | 0.167 / 0.037 |
| `qwen2_dec_w8c_v6762` | 4 | `xnn_f75` | XNN `918/972` (50p) | 1340 ms | 527 ms | **62.17 tok/s** | 781 MB | ref |
| `qwen2_dec_w8c_v6762` | 4 | `ynn` | **YNN `1167/1217` (49p, 0 XNN)** | **107 ms** | 1350 ms | 35.10 tok/s (**1.77× slower**) | 791 MB | 0.134 / 0.037 |

¹ Under 436-partition dual-threadpool execution (`slinky::thread_pool` + XNNPACK `pthreadpool` on 4 pinned cores), decode throughput exhibits bimodal collapse down to ~18 tok/s even while A715 stays at `2367 MHz` (also reproduced on sustained `ynn` without `flags=75` in Table 3 below).

### 2b. Multi-signature `prefill_128 + decode` (4 × Cortex-A715, 3 runs)

| Model | Backend | Decode Delegation | Load | Run 0 PF128 | Steady PF128 | Steady Decode | Peak RSS |
|---|---|---|---:|---:|---:|---:|---:|
| `qwen2_pf128_w4b32_v6761` | `xnn_f75` | XNN `918/972` (50p) | 3296 ms | 362 ms | **338.7 ms** | **90.11 tok/s** | 681 MB |
| `qwen2_pf128_w4b32_v6761` | `ynn` | YNN `998/1217` (242p) + XNN `169/340` (194p) | 1855 ms | 671 ms | 725.0 ms (**2.14×**) | 25.28 tok/s (**3.56×**) | 699 MB |
| `qwen2_pf128_w4c_v6762` | `xnn_f75` | XNN `918/972` (50p) | 2950 ms | 291 ms | **238.8 ms** | **99.57 tok/s** | 630 MB |
| `qwen2_pf128_w4c_v6762` | `ynn` | **YNN `1167/1217` (49p, 0 XNN)** | **89 ms** | 1039 ms | 460.6 ms (**1.93×**) | 46.78 tok/s (**2.13×**) | **482 MB** |
| `qwen2_pf128_w8c_v6762` | `xnn_f75` | XNN `918/972` (50p) | 2343 ms | 320 ms | **231.5 ms** | **46.70 tok/s** | 1139 MB |
| `qwen2_pf128_w8c_v6762` | `ynn` | **YNN `1167/1217` (49p, 0 XNN)** | **193 ms** | 1117 ms | 432.4 ms (**1.87×**) | 32.81 tok/s (**1.42×**) | **821 MB** |

*(Note: on the real Fun-CosyVoice3 checkpoint `llm_decode_cpu.tflite` with 169 prompt tokens on 4 × A715, we observed the exact same behavior: XNNPACK `91–93 tok/s` vs YNNPACK `18–47 tok/s`, and `17.6–31.7 tok/s` on the 3-signature model.)*

---

## 3. Pixel 8a SoC Power & Energy per Token (4 × Cortex-A715)

Measured over ~25–65 s continuous decode-only runs (`--prefill 32 --decode 128 --decode-only`, 8–16 runs) from a matched cool state (`VIRTUAL-SKIN` 36.4–37.9 °C, A715 `2367 MHz`), sampling `pixel-thermal`'s 5 SoC power rails (`CPUCL0`, `CPUCL1`, `CPUCL2`, `G3D`, `TPU`):

| Model | Backend | Steady Decode | 5-Rail Power | Energy / Token | `VIRTUAL-SKIN` | A715 Max Clock |
|---|---|---:|---:|---:|---|---|
| `qwen2_dec_w4b32_v6761` | `xnn_f75` | **74.63 tok/s** | 2.80 W | **37.5 mJ/tok** | 36.7 → 38.1 °C | 2367 → 1418 MHz |
| `qwen2_dec_w4b32_v6761` | `ynn` | 18.60 tok/s (**4.01× slower**) | 2.05 W | 110.5 mJ/tok (**2.95×**) | 36.4 → 38.3 °C | 2367 → 1418 MHz |
| `qwen2_dec_w4c_v6762` | `xnn_f75` | **83.83 tok/s** | 2.78 W | **33.1 mJ/tok** | 36.9 → 38.5 °C | 2367 → 1418 MHz |
| `qwen2_dec_w4c_v6762` | `ynn` | 35.89 tok/s (**2.34× slower**) | 2.09 W | 58.1 mJ/tok (**1.76×**) | 37.2 → 38.4 °C | 2367 → 1418 MHz |
| `qwen2_dec_w8c_v6762` | `xnn_f75` | **46.35 tok/s** | 2.10 W | **45.2 mJ/tok** | 36.9 → 38.2 °C | 2367 → 2130 MHz |
| `qwen2_dec_w8c_v6762` | `ynn` | 26.28 tok/s (**1.76× slower**) | 1.75 W | 66.8 mJ/tok (**1.48×**) | 37.9 → 38.9 °C | 2367 → 1418 MHz |

---

## How to Reproduce

Prerequisites: Linux host with Python 3.12, Android NDK (r29/r30), `curl`, `unzip`, and an ARM64 Android device connected via `adb`.

```bash
cd ynnpack-repro

# 1. Fetch LiteRT 2.5.0 (litert-ynnpack-2.5.0.aar + litert_cc_sdk.zip)
./setup.sh

# 2. Cross-compile the minimal C++ benchmark binary (work/bin/ynnpack_bench)
./build.sh

# 3. Create Python venv and export synthetic-weight models (no HF downloads required)
uv venv -p 3.12 work/.venv
uv pip install -p work/.venv -r requirements.txt
work/.venv/bin/python export_models.py --mode all   # or --mode fc for a ~15 s single-op repro

# 4. Push to device and run the benchmark suite
python3 run_bench.py --suite all                    # or --suite fc / --suite llm / --suite power
```

### Files

- [setup.sh](setup.sh) — downloads `litert-ynnpack-2.5.0.aar` and `litert_cc_sdk.zip` into `work/litert/`.
- [build.sh](build.sh) — builds `bench.cpp` for `aarch64-linux-android` against `libLiteRt.so`.
- [export_models.py](export_models.py) — exports all synthetic single-FC and 24-layer Qwen2-0.5B `.tflite` models.
- [bench.cpp](bench.cpp) — minimal standalone LiteRT C API benchmark (`fc` and `llm` modes, delegation logging, RSS, numerical diff).
- [run_bench.py](run_bench.py) — stages artifacts on device via `adb`, runs the matrix with thermal/frequency monitoring and optional Pixel 5-rail power logging, and writes JSON results.
- [pixel8a_results.json](pixel8a_results.json) — full raw output from the Pixel 8a runs reported above.
