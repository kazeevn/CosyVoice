// Minimal, self-contained LiteRT 2.5.0 CPU benchmark comparing XNNPACK vs YNNPACK.
//
// Modes:
//   fc  : Single-signature 1-input/1-output microbenchmark (e.g. isolated FULLY_CONNECTED).
//   llm : Autoregressive Qwen2 benchmark (auto-detects prefill_* + decode signatures and KV cache).
//
// Backends:
//   xnn     : CPU accelerator with default XNNPACK flags
//   xnn_f75 : CPU accelerator with flags = 75 (QS8 | QU8 | DYNAMIC_FC | LATEST_OPS)
//   ynn     : CPU accelerator with enable_ynnpack = true
//   ynn_f75 : CPU accelerator with enable_ynnpack = true and flags = 75
//
// Usage:
//   ynnpack_bench fc  LIB_DIR BACKEND MODEL.tflite [OPTIONS]
//   ynnpack_bench llm LIB_DIR BACKEND MODEL.tflite [OPTIONS]
//
// Options:
//   --threads N        CPU threads (default: 4)
//   --cores SPEC       CPU affinity digits, e.g. "4567" or "8" or "all" (default: "all")
//   --warmup N         Warmup iterations for fc (default: 30)
//   --iters N          Timed iterations for fc (default: 300)
//   --prefill N        Prompt length for llm (default: 128)
//   --decode N         Decode steps per run for llm (default: 64)
//   --runs N           Timed runs for llm (default: 3)
//   --decode-only      Run prefill token-by-token through decode signature
//   --dump-out PATH    Save final output float tensor to PATH
//   --ref-out PATH     Compare final output float tensor against PATH (max_abs_diff, rmse)

#include <fcntl.h>
#include <sched.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "litert/c/litert_common.h"
#include "litert/c/litert_compiled_model.h"
#include "litert/c/litert_environment.h"
#include "litert/c/litert_model.h"
#include "litert/c/litert_opaque_options.h"
#include "litert/c/litert_options.h"
#include "litert/c/litert_tensor_buffer.h"
#include "litert/c/litert_tensor_buffer_requirements.h"

static double now_ms() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static void check(LiteRtStatus s, const char* what) {
  if (s != kLiteRtStatusOk) {
    throw std::runtime_error(std::string(what) + " failed with LiteRtStatus=" + std::to_string(s));
  }
}
#define CHECK(x) check((x), #x)

static double read_vm_hwm_mb() {
  std::ifstream f("/proc/self/status");
  std::string line;
  while (std::getline(f, line)) {
    if (line.rfind("VmHWM:", 0) == 0) {
      long kb = 0;
      sscanf(line.c_str() + 6, "%ld", &kb);
      return kb / 1024.0;
    }
  }
  return -1.0;
}

static void write_buf(LiteRtTensorBuffer buf, const void* data, size_t bytes) {
  void* p = nullptr;
  CHECK(LiteRtLockTensorBuffer(buf, &p, kLiteRtTensorBufferLockModeWrite));
  std::memcpy(p, data, bytes);
  CHECK(LiteRtUnlockTensorBuffer(buf));
}

static void read_buf(LiteRtTensorBuffer buf, void* data, size_t bytes) {
  void* p = nullptr;
  CHECK(LiteRtLockTensorBuffer(buf, &p, kLiteRtTensorBufferLockModeRead));
  std::memcpy(data, p, bytes);
  CHECK(LiteRtUnlockTensorBuffer(buf));
}

static void save_floats(const std::string& path, const std::vector<float>& v) {
  std::ofstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot write " + path);
  f.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(float)));
}

static void compare_floats(const std::string& ref_path, const std::vector<float>& v,
                           double* max_diff, double* rmse, int* argmax_match) {
  std::ifstream f(ref_path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot read ref " + ref_path);
  std::vector<float> ref(v.size());
  f.read(reinterpret_cast<char*>(ref.data()), static_cast<std::streamsize>(ref.size() * sizeof(float)));
  if (static_cast<size_t>(f.gcount()) != ref.size() * sizeof(float)) {
    throw std::runtime_error("ref size mismatch");
  }
  double md = 0.0, sq = 0.0;
  for (size_t i = 0; i < v.size(); ++i) {
    double d = std::abs(static_cast<double>(v[i]) - static_cast<double>(ref[i]));
    if (d > md) md = d;
    sq += d * d;
  }
  *max_diff = md;
  *rmse = std::sqrt(sq / static_cast<double>(v.size()));
  auto a1 = std::max_element(v.begin(), v.end()) - v.begin();
  auto a2 = std::max_element(ref.begin(), ref.end()) - ref.begin();
  *argmax_match = (a1 == a2) ? 1 : 0;
}

static LiteRtTensorBuffer alloc_buf(LiteRtEnvironment env, LiteRtModel model, LiteRtCompiledModel compiled,
                                    LiteRtParamIndex sig_idx, LiteRtParamIndex idx, bool is_in,
                                    size_t* out_bytes = nullptr) {
  LiteRtSignature sig = nullptr;
  CHECK(LiteRtGetModelSignature(model, sig_idx, &sig));
  LiteRtTensor t = nullptr;
  LiteRtTensorBufferRequirements r = nullptr;
  if (is_in) {
    CHECK(LiteRtGetSignatureInputTensorByIndex(sig, idx, &t));
    CHECK(LiteRtGetCompiledModelInputBufferRequirements(compiled, sig_idx, idx, &r));
  } else {
    CHECK(LiteRtGetSignatureOutputTensorByIndex(sig, idx, &t));
    CHECK(LiteRtGetCompiledModelOutputBufferRequirements(compiled, sig_idx, idx, &r));
  }
  LiteRtRankedTensorType type{};
  CHECK(LiteRtGetRankedTensorType(t, &type));
  LiteRtTensorBuffer buf = nullptr;
  CHECK(LiteRtCreateManagedTensorBufferFromRequirements(env, &type, r, &buf));
  if (out_bytes) CHECK(LiteRtGetTensorBufferPackedSize(buf, out_bytes));
  return buf;
}

struct Args {
  std::string mode;
  std::string lib_dir;
  std::string backend;
  std::string model_path;
  int threads = 4;
  std::string cores = "all";
  int warmup = 30;
  int iters = 300;
  int prefill = 128;
  int decode = 64;
  int runs = 3;
  bool decode_only = false;
  std::string dump_out;
  std::string ref_out;
};

static Args parse_args(int argc, char** argv) {
  if (argc < 5) {
    fprintf(stderr, "Usage: %s fc|llm LIB_DIR xnn|xnn_f75|ynn|ynn_f75 MODEL.tflite [options]\n", argv[0]);
    std::exit(2);
  }
  Args a;
  a.mode = argv[1];
  a.lib_dir = argv[2];
  a.backend = argv[3];
  a.model_path = argv[4];
  for (int i = 5; i < argc; ++i) {
    std::string k = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) throw std::runtime_error("missing value for " + k);
      return argv[++i];
    };
    if (k == "--threads") a.threads = std::stoi(next());
    else if (k == "--cores") a.cores = next();
    else if (k == "--warmup") a.warmup = std::stoi(next());
    else if (k == "--iters") a.iters = std::stoi(next());
    else if (k == "--prefill") a.prefill = std::stoi(next());
    else if (k == "--decode") a.decode = std::stoi(next());
    else if (k == "--runs") a.runs = std::stoi(next());
    else if (k == "--decode-only") a.decode_only = true;
    else if (k == "--dump-out") a.dump_out = next();
    else if (k == "--ref-out") a.ref_out = next();
    else throw std::runtime_error("unknown option: " + k);
  }
  return a;
}

static void apply_affinity(const std::string& cores) {
  if (cores.empty() || cores == "all" || cores == "unpin") return;
  cpu_set_t set;
  CPU_ZERO(&set);
  for (char c : cores) {
    if (c >= '0' && c <= '9') CPU_SET(c - '0', &set);
  }
  if (sched_setaffinity(0, sizeof(set), &set) != 0) {
    perror("sched_setaffinity");
  }
}

static LiteRtCompiledModel create_compiled(LiteRtEnvironment env, LiteRtModel model,
                                           const std::string& backend, int threads) {
  LiteRtOptions opts = nullptr;
  CHECK(LiteRtCreateOptions(&opts));
  CHECK(LiteRtSetOptionsHardwareAccelerators(opts, kLiteRtHwAcceleratorCpu));
  std::string toml = "num_threads = " + std::to_string(threads);
  if (backend == "xnn") {
    // default XNNPACK flags
  } else if (backend == "xnn_f75") {
    toml += "\nflags = 75";
  } else if (backend == "ynn") {
    toml += "\nenable_ynnpack = true";
  } else if (backend == "ynn_f75") {
    toml += "\nenable_ynnpack = true\nflags = 75";
  } else {
    throw std::runtime_error("unknown backend: " + backend);
  }
  LiteRtOpaqueOptions oo = nullptr;
  CHECK(LiteRtCreateOpaqueOptions("xnnpack", strdup(toml.c_str()), free, &oo));
  CHECK(LiteRtAddOpaqueOptions(opts, oo));

  LiteRtCompiledModel compiled = nullptr;
  LiteRtStatus st = LiteRtCreateCompiledModel(env, model, opts, &compiled);
  LiteRtDestroyOptions(opts);
  CHECK(st);
  return compiled;
}

static void run_fc(const Args& a, LiteRtEnvironment env, LiteRtModel model,
                   LiteRtCompiledModel compiled, double load_ms) {
  size_t in_bytes = 0, out_bytes = 0;
  LiteRtTensorBuffer bi = alloc_buf(env, model, compiled, 0, 0, true, &in_bytes);
  LiteRtTensorBuffer bo = alloc_buf(env, model, compiled, 0, 0, false, &out_bytes);

  std::vector<float> in_data(in_bytes / sizeof(float));
  for (size_t i = 0; i < in_data.size(); ++i) {
    in_data[i] = static_cast<float>(static_cast<int>(i % 17) - 8) * 0.1f;
  }
  write_buf(bi, in_data.data(), in_bytes);

  // First invoke captures lazy weight packing (notably in YNNPACK).
  double tf0 = now_ms();
  CHECK(LiteRtRunCompiledModel(compiled, 0, 1, &bi, 1, &bo));
  double first_ms = now_ms() - tf0;

  // Warmup: run at least `a.warmup` iterations and >= 150 ms so CPU DVFS ramps cleanly.
  double tw0 = now_ms();
  for (int i = 1; i < a.warmup || (now_ms() - tw0) < 150.0; ++i) {
    CHECK(LiteRtRunCompiledModel(compiled, 0, 1, &bi, 1, &bo));
  }

  std::vector<double> times(a.iters);
  for (int i = 0; i < a.iters; ++i) {
    double t0 = now_ms();
    CHECK(LiteRtRunCompiledModel(compiled, 0, 1, &bi, 1, &bo));
    times[i] = now_ms() - t0;
  }
  double mean_ms = std::accumulate(times.begin(), times.end(), 0.0) / times.size();
  std::sort(times.begin(), times.end());
  double p50_ms = times[times.size() / 2];
  double min_ms = times.front();

  std::vector<float> out_data(out_bytes / sizeof(float));
  read_buf(bo, out_data.data(), out_bytes);
  if (!a.dump_out.empty()) save_floats(a.dump_out, out_data);

  double max_diff = -1.0, rmse = -1.0;
  int argmax_match = -1;
  if (!a.ref_out.empty()) compare_floats(a.ref_out, out_data, &max_diff, &rmse, &argmax_match);

  std::string base = a.model_path.substr(a.model_path.find_last_of('/') + 1);
  printf("RESULT mode=fc model=%s backend=%s threads=%d cores=%s load_ms=%.2f first_ms=%.3f "
         "mean_ms=%.4f p50_ms=%.4f min_ms=%.4f rss_mb=%.1f max_diff=%.6g rmse=%.6g argmax_match=%d\n",
         base.c_str(), a.backend.c_str(), a.threads, a.cores.c_str(), load_ms, first_ms,
         mean_ms, p50_ms, min_ms, read_vm_hwm_mb(), max_diff, rmse, argmax_match);
}

struct SigInfo {
  LiteRtParamIndex idx = 0;
  std::string key;
  std::vector<std::string> in_names, out_names;
  std::vector<LiteRtTensorBuffer> in_bufs, out_bufs;
  int idx_emb = -1, idx_pos = -1, idx_mask = -1, idx_logits = -1;
  int seq_len = 0, hidden = 0, cache_len = 0, vocab = 0;
  bool mask_is_bool = false;
};

static void fill_synth_emb(int token_step, int hidden, float* dst) {
  for (int i = 0; i < hidden; ++i) {
    dst[i] = 0.05f * std::sin(static_cast<float>(token_step * 31 + i) * 0.013f);
  }
}

static void run_llm(const Args& a, LiteRtEnvironment env, LiteRtModel model,
                    LiteRtCompiledModel compiled, double load_ms) {
  LiteRtParamIndex num_sigs = 0;
  CHECK(LiteRtGetNumModelSignatures(model, &num_sigs));
  std::map<std::string, SigInfo> sigs;
  std::vector<std::string> prefill_keys;

  for (LiteRtParamIndex s = 0; s < num_sigs; ++s) {
    LiteRtSignature sig = nullptr;
    CHECK(LiteRtGetModelSignature(model, s, &sig));
    const char* key = nullptr;
    CHECK(LiteRtGetSignatureKey(sig, &key));
    SigInfo info;
    info.idx = s;
    info.key = key;
    LiteRtParamIndex ni = 0, no = 0;
    CHECK(LiteRtGetNumSignatureInputs(sig, &ni));
    CHECK(LiteRtGetNumSignatureOutputs(sig, &no));
    info.in_names.resize(ni);
    info.in_bufs.resize(ni, nullptr);
    for (LiteRtParamIndex i = 0; i < ni; ++i) {
      const char* name = nullptr;
      LiteRtTensor t = nullptr;
      CHECK(LiteRtGetSignatureInputName(sig, i, &name));
      CHECK(LiteRtGetSignatureInputTensorByIndex(sig, i, &t));
      info.in_names[i] = name;
      LiteRtRankedTensorType type{};
      CHECK(LiteRtGetRankedTensorType(t, &type));
      if (info.in_names[i] == "embeddings") {
        info.idx_emb = static_cast<int>(i);
        info.seq_len = type.layout.dimensions[1];
        info.hidden = type.layout.dimensions[2];
      } else if (info.in_names[i] == "input_pos") {
        info.idx_pos = static_cast<int>(i);
      } else if (info.in_names[i] == "mask") {
        info.idx_mask = static_cast<int>(i);
        info.cache_len = type.layout.dimensions[3];
        info.mask_is_bool = (type.element_type == kLiteRtElementTypeBool);
      }
    }
    info.out_names.resize(no);
    info.out_bufs.resize(no, nullptr);
    for (LiteRtParamIndex i = 0; i < no; ++i) {
      const char* name = nullptr;
      LiteRtTensor t = nullptr;
      CHECK(LiteRtGetSignatureOutputName(sig, i, &name));
      CHECK(LiteRtGetSignatureOutputTensorByIndex(sig, i, &t));
      info.out_names[i] = name;
      if (info.out_names[i] == "logits") {
        info.idx_logits = static_cast<int>(i);
        LiteRtRankedTensorType type{};
        CHECK(LiteRtGetRankedTensorType(t, &type));
        info.vocab = type.layout.dimensions[type.layout.rank - 1];
      }
    }
    if (info.key.rfind("prefill_", 0) == 0) prefill_keys.push_back(info.key);
    sigs[info.key] = std::move(info);
  }
  if (!sigs.count("decode")) throw std::runtime_error("missing decode signature");
  std::sort(prefill_keys.begin(), prefill_keys.end(),
            [&](const std::string& x, const std::string& y) { return sigs[x].seq_len > sigs[y].seq_len; });

  auto& dec = sigs["decode"];
  std::map<std::string, LiteRtTensorBuffer> kv;
  for (size_t i = 0; i < dec.in_names.size(); ++i) {
    if (dec.in_names[i].rfind("kv_cache_", 0) == 0) {
      size_t bytes = 0;
      LiteRtTensorBuffer b = alloc_buf(env, model, compiled, dec.idx, i, true, &bytes);
      std::vector<uint8_t> zeros(bytes, 0);
      write_buf(b, zeros.data(), bytes);
      kv[dec.in_names[i]] = b;
    }
  }
  for (auto& [k, s] : sigs) {
    for (size_t i = 0; i < s.in_names.size(); ++i) {
      s.in_bufs[i] = (s.in_names[i].rfind("kv_cache_", 0) == 0)
                         ? kv.at(s.in_names[i])
                         : alloc_buf(env, model, compiled, s.idx, i, true);
    }
    for (size_t i = 0; i < s.out_names.size(); ++i) {
      s.out_bufs[i] = (s.out_names[i].rfind("kv_cache_", 0) == 0)
                          ? kv.at(s.out_names[i])
                          : alloc_buf(env, model, compiled, s.idx, i, false);
    }
  }

  std::vector<float> logits(dec.vocab);
  auto run_decode_step = [&](int step_id, int p) {
    std::vector<float> emb(dec.hidden);
    fill_synth_emb(step_id, dec.hidden, emb.data());
    int32_t ip = p;
    write_buf(dec.in_bufs[dec.idx_emb], emb.data(), emb.size() * 4);
    write_buf(dec.in_bufs[dec.idx_pos], &ip, 4);
    if (dec.idx_mask >= 0) {
      if (dec.mask_is_bool) {
        std::vector<uint8_t> m(dec.cache_len, 0);
        std::memset(m.data(), 1, static_cast<size_t>(p + 1));
        write_buf(dec.in_bufs[dec.idx_mask], m.data(), m.size());
      } else {
        std::vector<float> m(dec.cache_len, -10000.f);
        for (int c = 0; c <= p; ++c) m[c] = 0.f;
        write_buf(dec.in_bufs[dec.idx_mask], m.data(), m.size() * 4);
      }
    }
    CHECK(LiteRtRunCompiledModel(compiled, dec.idx, dec.in_bufs.size(), dec.in_bufs.data(),
                                 dec.out_bufs.size(), dec.out_bufs.data()));
    read_buf(dec.out_bufs[dec.idx_logits], logits.data(), logits.size() * 4);
  };

  std::vector<double> pf_times, dec_tps;
  for (int run = 0; run < a.runs; ++run) {
    // Zero KV cache between runs so every run executes identically and deterministically.
    for (auto& [k, b] : kv) {
      size_t bytes = 0;
      CHECK(LiteRtGetTensorBufferPackedSize(b, &bytes));
      void* p = nullptr;
      CHECK(LiteRtLockTensorBuffer(b, &p, kLiteRtTensorBufferLockModeWrite));
      std::memset(p, 0, bytes);
      CHECK(LiteRtUnlockTensorBuffer(b));
    }

    double t0 = now_ms();
    int pos = 0;
    if (!a.decode_only && !prefill_keys.empty()) {
      while (pos < a.prefill) {
        int rem = a.prefill - pos;
        std::string chosen = prefill_keys.back();
        for (int k = static_cast<int>(prefill_keys.size()) - 1; k >= 0; --k) {
          chosen = prefill_keys[k];
          if (sigs[chosen].seq_len >= rem) break;
        }
        auto& pf = sigs[chosen];
        int chunk = std::min(rem, pf.seq_len);
        std::vector<float> emb(static_cast<size_t>(pf.seq_len) * pf.hidden, 0.f);
        std::vector<int32_t> ipos(pf.seq_len, 0);
        for (int j = 0; j < chunk; ++j) {
          fill_synth_emb(pos + j, pf.hidden, emb.data() + static_cast<size_t>(j) * pf.hidden);
          ipos[j] = pos + j;
        }
        write_buf(pf.in_bufs[pf.idx_emb], emb.data(), emb.size() * 4);
        write_buf(pf.in_bufs[pf.idx_pos], ipos.data(), ipos.size() * 4);
        if (pf.idx_mask >= 0) {
          if (pf.mask_is_bool) {
            std::vector<uint8_t> m(static_cast<size_t>(pf.seq_len) * pf.cache_len, 0);
            for (int r = 0; r < chunk; ++r) std::memset(m.data() + static_cast<size_t>(r) * pf.cache_len, 1, pos + r + 1);
            write_buf(pf.in_bufs[pf.idx_mask], m.data(), m.size());
          } else {
            std::vector<float> m(static_cast<size_t>(pf.seq_len) * pf.cache_len, -10000.f);
            for (int r = 0; r < chunk; ++r)
              for (int c = 0; c <= pos + r; ++c) m[static_cast<size_t>(r) * pf.cache_len + c] = 0.f;
            write_buf(pf.in_bufs[pf.idx_mask], m.data(), m.size() * 4);
          }
        }
        CHECK(LiteRtRunCompiledModel(compiled, pf.idx, pf.in_bufs.size(), pf.in_bufs.data(),
                                     pf.out_bufs.size(), pf.out_bufs.data()));
        pos += chunk;
      }
    } else {
      for (; pos < a.prefill; ++pos) run_decode_step(pos, pos);
    }
    double t1 = now_ms();
    for (int step = 0; step < a.decode; ++step) {
      run_decode_step(pos, pos);
      ++pos;
    }
    double t2 = now_ms();

    double pf_ms = t1 - t0;
    double dec_ms = t2 - t1;
    double tps = a.decode / (dec_ms / 1000.0);
    pf_times.push_back(pf_ms);
    dec_tps.push_back(tps);
    printf("RUN idx=%d prefill_toks=%d prefill_ms=%.2f decode_toks=%d decode_ms=%.2f decode_tps=%.2f\n",
           run, a.prefill, pf_ms, a.decode, dec_ms, tps);
    fflush(stdout);
  }

  if (!a.dump_out.empty()) save_floats(a.dump_out, logits);
  double max_diff = -1.0, rmse = -1.0;
  int argmax_match = -1;
  if (!a.ref_out.empty()) compare_floats(a.ref_out, logits, &max_diff, &rmse, &argmax_match);

  // Steady-state averages exclude run 0 (which includes YNNPACK lazy weight packing).
  size_t ss_start = (pf_times.size() > 1) ? 1 : 0;
  double ss_pf = std::accumulate(pf_times.begin() + ss_start, pf_times.end(), 0.0) / (pf_times.size() - ss_start);
  double ss_tps = std::accumulate(dec_tps.begin() + ss_start, dec_tps.end(), 0.0) / (dec_tps.size() - ss_start);

  std::string base = a.model_path.substr(a.model_path.find_last_of('/') + 1);
  printf("RESULT mode=llm model=%s backend=%s threads=%d cores=%s load_ms=%.1f "
         "run0_prefill_ms=%.2f ss_prefill_ms=%.2f ss_decode_tps=%.2f ss_decode_ms_tok=%.2f "
         "rss_mb=%.1f max_diff=%.6g rmse=%.6g argmax_match=%d\n",
         base.c_str(), a.backend.c_str(), a.threads, a.cores.c_str(), load_ms,
         pf_times[0], ss_pf, ss_tps, 1000.0 / ss_tps,
         read_vm_hwm_mb(), max_diff, rmse, argmax_match);
}

int main(int argc, char** argv) try {
  Args a = parse_args(argc, argv);
  apply_affinity(a.cores);

  LiteRtEnvOption eo[2] = {};
  eo[0].tag = kLiteRtEnvOptionTagDispatchLibraryDir;
  eo[0].value.type = kLiteRtAnyTypeString;
  eo[0].value.str_value = a.lib_dir.c_str();
  eo[1].tag = kLiteRtEnvOptionTagRuntimeLibraryDir;
  eo[1].value.type = kLiteRtAnyTypeString;
  eo[1].value.str_value = a.lib_dir.c_str();

  LiteRtEnvironment env = nullptr;
  CHECK(LiteRtCreateEnvironment(2, eo, &env));

  int fd = open(a.model_path.c_str(), O_RDONLY);
  struct stat st{};
  if (fd < 0 || fstat(fd, &st) != 0) throw std::runtime_error("cannot open " + a.model_path);
  LiteRtModel model = nullptr;
  CHECK(LiteRtCreateModelFromFd(env, fd, 0, st.st_size, &model));
  close(fd);

  double t0 = now_ms();
  LiteRtCompiledModel compiled = create_compiled(env, model, a.backend, a.threads);
  double load_ms = now_ms() - t0;

  if (a.mode == "fc") run_fc(a, env, model, compiled, load_ms);
  else if (a.mode == "llm") run_llm(a, env, model, compiled, load_ms);
  else throw std::runtime_error("unknown mode: " + a.mode);

  fflush(stdout);
  _exit(0);
} catch (const std::exception& e) {
  fprintf(stderr, "FAILED: %s\n", e.what());
  fflush(stderr);
  _exit(1);
}
