// The language model: text and voice prompt -> speech tokens (25 per second).
// Hybrid LiteRT execution: stateless GPU OpenCL FP16 prefill + single-signature CPU XNNPACK decode on 4x Cortex-A715.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "affinity.h"
#include "blob.h"
#include "graph.h"

namespace cv {

class Llm {
 public:
  static constexpr int kSpeech = 6561, kVocab = 6761;           // tokens >= kSpeech end the speech
  static constexpr int kSos = kSpeech, kTask = kSpeech + 2;     // CosyVoice3LM
  static constexpr int kDim = 896, kLayers = 24, kKvHeads = 2, kHeadDim = 64;
  // The Tensor G3's Cortex-A715 cores. The X3 is faster until the phone is warm, but takes 40 % more energy
  // per token; the other stages get it, and the A510s, so that they don't hold up these threads (affinity.h).
  static constexpr int kCores[] = {4, 5, 6, 7}, kThreads = 4;

  struct Config {
    int threads = kThreads;
  };

  struct Params {
    float top_p = 0.8f;
    int top_k = 25;
    uint32_t seed = 0;
    int min_tokens = 0, max_tokens = 1500;
  };

  Llm(Env& env, const Files& files, const std::string& cache = "") : Llm(env, files, cache, Config{}) {}
  Llm(Env& env, const Files& files, const std::string& cache, Config config)
      : env_(env), config_(config), text_(files("text_emb.bin")), speech_(files("speech_emb.bin")) {
    if (config_.threads < 2 || config_.threads > kThreads) throw std::invalid_argument("invalid CPU configuration");
    rows_ = text_.at<int32_t>(0)[0];

    // Precompute RoPE cos/sin for positions 0..511 (Qwen2 rope_theta = 1e6).
    rope_cos_.resize(512 * kHeadDim);
    rope_sin_.resize(512 * kHeadDim);
    float inv_freq[kHeadDim / 2];
    for (int j = 0; j < kHeadDim / 2; ++j)
      inv_freq[j] = 1.0f / std::pow(1000000.0f, (2.0f * j) / kHeadDim);
    for (int p = 0; p < 512; ++p) {
      for (int j = 0; j < kHeadDim / 2; ++j) {
        float a = p * inv_freq[j];
        float c = std::cos(a), s = std::sin(a);
        rope_cos_[p * kHeadDim + j] = rope_cos_[p * kHeadDim + kHeadDim / 2 + j] = c;
        rope_sin_[p * kHeadDim + j] = rope_sin_[p * kHeadDim + kHeadDim / 2 + j] = s;
      }
    }

    // 1. Stateless GPU OpenCL FP16 prefill model (prefill_192, prefill_256).
    {
      Blob b = files("llm_prefill_gpu.tflite");
      CV_CHECK(LiteRtCreateModelFromFd(env_.env, b.fd, b.offset, b.size, &gpu_model_));
      LiteRtOptions opts = nullptr;
      CV_CHECK(LiteRtCreateOptions(&opts));
      CV_CHECK(LiteRtSetOptionsHardwareAccelerators(opts, kLiteRtHwAcceleratorGpu | kLiteRtHwAcceleratorCpu));
      std::string toml =
          "enable_constant_tensors_sharing = true\n"
          "enable_infinite_float_capping = true\n"
          "allow_src_quantized_fc_conv_ops = true\n"
          "precision = 1\n"
          "prefer_texture_weights = true\n"
          "hint_fully_delegated_to_single_delegate = true\n"
          "madvise_original_shared_tensors = true\n"
          "convert_weights_on_gpu = true";
      if (!cache.empty()) {
        toml += "\nserialization_dir = \"" + cache + "\"\nmodel_cache_key = \"llm_prefill_gpu\"\nserialize_program_cache = true";
      }
      add_opaque(opts, "gpu_options", toml);
      auto st = LiteRtCreateCompiledModel(env_.env, gpu_model_, opts, &gpu_compiled_);
      LiteRtDestroyOptions(opts);
      check(st, "Llm GPU CreateCompiledModel");
    }

    // 2. Single-signature CPU XNNPACK decode model, pinned to Cortex-A715 cores.
    {
      KeepAffinity keep;
      cpu_set_t s;
      CPU_ZERO(&s);
      for (int i = 0; i < config_.threads; ++i) CPU_SET(kCores[i], &s);
      sched_setaffinity(0, sizeof s, &s);

      Blob b = files("llm_decode_cpu.tflite");
      CV_CHECK(LiteRtCreateModelFromFd(env_.env, b.fd, b.offset, b.size, &cpu_model_));
      LiteRtOptions opts = nullptr;
      CV_CHECK(LiteRtCreateOptions(&opts));
      CV_CHECK(LiteRtSetOptionsHardwareAccelerators(opts, kLiteRtHwAcceleratorCpu));
      // flags = 75: QS8 | QU8 | DYNAMIC_FULLY_CONNECTED | ENABLE_LATEST_OPERATORS
      add_opaque(opts, "xnnpack", "num_threads = " + std::to_string(config_.threads) + "\nflags = 75");
      auto st = LiteRtCreateCompiledModel(env_.env, cpu_model_, opts, &cpu_compiled_);
      LiteRtDestroyOptions(opts);
      check(st, "Llm CPU CreateCompiledModel");
    }

    // Bind GPU prefill signatures and pre-fill constant RoPE + causal mask buffers.
    LiteRtParamIndex num_pf = 0;
    CV_CHECK(LiteRtGetNumModelSignatures(gpu_model_, &num_pf));
    for (LiteRtParamIndex s = 0; s < num_pf; ++s) {
      LiteRtSignature sig;
      CV_CHECK(LiteRtGetModelSignature(gpu_model_, s, &sig));
      PrefillSig p;
      p.idx = s;
      LiteRtParamIndex ni = 0, no = 0;
      CV_CHECK(LiteRtGetNumSignatureInputs(sig, &ni));
      CV_CHECK(LiteRtGetNumSignatureOutputs(sig, &no));
      p.in_bufs.resize(ni);
      for (LiteRtParamIndex i = 0; i < ni; ++i) {
        const char* name;
        LiteRtTensor t;
        CV_CHECK(LiteRtGetSignatureInputName(sig, i, &name));
        CV_CHECK(LiteRtGetSignatureInputTensorByIndex(sig, i, &t));
        LiteRtRankedTensorType type;
        CV_CHECK(LiteRtGetRankedTensorType(t, &type));
        std::string nm(name);
        if (nm == "embeddings") { p.idx_emb = i; p.seq_len = type.layout.dimensions[1]; }
        else if (nm == "cos") p.idx_cos = i;
        else if (nm == "sin") p.idx_sin = i;
        else if (nm == "mask") p.idx_mask = i;
        p.in_bufs[i] = alloc_buf(gpu_model_, gpu_compiled_, s, i, true);
      }
      p.out_bufs.resize(no);
      for (LiteRtParamIndex i = 0; i < no; ++i) {
        const char* name;
        CV_CHECK(LiteRtGetSignatureOutputName(sig, i, &name));
        std::string nm(name);
        if (nm.rfind("k_", 0) == 0) p.out_k[std::stoi(nm.substr(2))] = i;
        else if (nm.rfind("v_", 0) == 0) p.out_v[std::stoi(nm.substr(2))] = i;
        p.out_bufs[i] = alloc_buf(gpu_model_, gpu_compiled_, s, i, false);
      }
      if (p.seq_len <= 0 || p.seq_len > 512) throw std::runtime_error("unexpected prefill seq_len");
      write_buf(p.in_bufs[p.idx_cos], rope_cos_.data(), static_cast<size_t>(p.seq_len) * kHeadDim * 4);
      write_buf(p.in_bufs[p.idx_sin], rope_sin_.data(), static_cast<size_t>(p.seq_len) * kHeadDim * 4);
      std::vector<float> cmask(static_cast<size_t>(p.seq_len) * p.seq_len, -10000.f);
      for (int r = 0; r < p.seq_len; ++r)
        for (int c = 0; c <= r; ++c) cmask[static_cast<size_t>(r) * p.seq_len + c] = 0.f;
      write_buf(p.in_bufs[p.idx_mask], cmask.data(), cmask.size() * 4);
      pf_sigs_.push_back(std::move(p));
    }
    if (pf_sigs_.empty()) throw std::runtime_error("no prefill signatures in llm_prefill_gpu.tflite");
    std::sort(pf_sigs_.begin(), pf_sigs_.end(), [](const PrefillSig& a, const PrefillSig& b) { return a.seq_len < b.seq_len; });

    // Bind CPU decode signature and zero KV cache buffers so masked slots stay finite.
    LiteRtParamIndex num_cs = 0;
    CV_CHECK(LiteRtGetNumModelSignatures(cpu_model_, &num_cs));
    bool found_decode = false;
    for (LiteRtParamIndex s = 0; s < num_cs; ++s) {
      LiteRtSignature sig;
      CV_CHECK(LiteRtGetModelSignature(cpu_model_, s, &sig));
      const char* key = nullptr;
      CV_CHECK(LiteRtGetSignatureKey(sig, &key));
      if (std::string(key) != "decode") continue;
      found_decode = true;
      dec_.idx = s;
      LiteRtParamIndex ni = 0, no = 0;
      CV_CHECK(LiteRtGetNumSignatureInputs(sig, &ni));
      CV_CHECK(LiteRtGetNumSignatureOutputs(sig, &no));
      dec_.in_bufs.resize(ni);
      for (LiteRtParamIndex i = 0; i < ni; ++i) {
        const char* name;
        LiteRtTensor t;
        CV_CHECK(LiteRtGetSignatureInputName(sig, i, &name));
        CV_CHECK(LiteRtGetSignatureInputTensorByIndex(sig, i, &t));
        LiteRtRankedTensorType type;
        CV_CHECK(LiteRtGetRankedTensorType(t, &type));
        std::string nm(name);
        dec_.in_bufs[i] = alloc_buf(cpu_model_, cpu_compiled_, s, i, true);
        if (nm == "embeddings") dec_.idx_emb = i;
        else if (nm == "input_pos") dec_.idx_pos = i;
        else if (nm == "mask") { dec_.idx_mask = i; dec_.cache_len = type.layout.dimensions[3]; }
        else if (nm.rfind("kv_cache_k_", 0) == 0) {
          dec_.kv_k[std::stoi(nm.substr(11))] = dec_.in_bufs[i];
          zero_buf(dec_.in_bufs[i], static_cast<size_t>(kKvHeads) * dec_.cache_len * kHeadDim * 4);
        } else if (nm.rfind("kv_cache_v_", 0) == 0) {
          dec_.kv_v[std::stoi(nm.substr(11))] = dec_.in_bufs[i];
          zero_buf(dec_.in_bufs[i], static_cast<size_t>(kKvHeads) * kHeadDim * dec_.cache_len * 4);
        }
      }
      dec_.out_bufs.resize(no);
      for (LiteRtParamIndex i = 0; i < no; ++i) {
        const char* name;
        CV_CHECK(LiteRtGetSignatureOutputName(sig, i, &name));
        std::string nm(name);
        if (nm.rfind("kv_cache_k_", 0) == 0) dec_.out_bufs[i] = dec_.kv_k[std::stoi(nm.substr(11))];
        else if (nm.rfind("kv_cache_v_", 0) == 0) dec_.out_bufs[i] = dec_.kv_v[std::stoi(nm.substr(11))];
        else {
          dec_.out_bufs[i] = alloc_buf(cpu_model_, cpu_compiled_, s, i, false);
          if (nm == "logits") dec_.idx_logits = i;
        }
      }
    }
    if (!found_decode) throw std::runtime_error("missing decode signature in llm_decode_cpu.tflite");
  }

  ~Llm() {
    for (auto& p : pf_sigs_) {
      for (auto b : p.in_bufs) if (b) LiteRtDestroyTensorBuffer(b);
      for (auto b : p.out_bufs) if (b) LiteRtDestroyTensorBuffer(b);
    }
    for (auto b : dec_.in_bufs) if (b) LiteRtDestroyTensorBuffer(b);
    if (dec_.idx_logits >= 0 && dec_.out_bufs[dec_.idx_logits]) LiteRtDestroyTensorBuffer(dec_.out_bufs[dec_.idx_logits]);
    if (cpu_compiled_) LiteRtDestroyCompiledModel(cpu_compiled_);
    if (cpu_model_) LiteRtDestroyModel(cpu_model_);
    if (gpu_compiled_) LiteRtDestroyCompiledModel(gpu_compiled_);
    if (gpu_model_) LiteRtDestroyModel(gpu_model_);
  }
  Llm(const Llm&) = delete;

  // Keeps the calling thread on the A715 cluster alongside the XNNPACK worker threads.
  void enter() { pin(kCores[config_.threads - 1]); }

  // Calls sink for every speech token until the end of speech or until sink returns false.
  // Returns whether the model itself ended the speech.
  bool generate(const std::vector<int>& text, const std::vector<int>& prompt_speech, const Params& p,
                const std::function<bool(int)>& sink) {
    // [sos] text [task] prompt speech
    std::vector<int> ids;  // >= 0: speech table, < 0: text -1 - id
    ids.push_back(kSos);
    for (int t : text) ids.push_back(-1 - t);
    ids.push_back(kTask);
    ids.insert(ids.end(), prompt_speech.begin(), prompt_speech.end());
    const int n = static_cast<int>(ids.size());
    if (n + 8 > dec_.cache_len) throw std::runtime_error("the text is too long");

    const int pf_len = n - 1;
    PrefillSig* pf = &pf_sigs_.back();
    for (auto& s : pf_sigs_) {
      if (s.seq_len >= pf_len) { pf = &s; break; }
    }
    const int gpu_n = std::min(pf_len, pf->seq_len);
    std::vector<float> emb(static_cast<size_t>(pf->seq_len) * kDim, 0.f);
    for (int j = 0; j < gpu_n; ++j) get_emb(ids[j], emb.data() + static_cast<size_t>(j) * kDim);

    {
      std::lock_guard<std::mutex> lock(env_.gpu_mutex);
      write_buf(pf->in_bufs[pf->idx_emb], emb.data(), emb.size() * 4);
      CV_CHECK(LiteRtRunCompiledModel(gpu_compiled_, pf->idx, pf->in_bufs.size(), pf->in_bufs.data(),
                                      pf->out_bufs.size(), pf->out_bufs.data()));
      const int T = pf->seq_len;
      for (int l = 0; l < kLayers; ++l) {
        void *gk = nullptr, *ck = nullptr;
        CV_CHECK(LiteRtLockTensorBuffer(pf->out_bufs[pf->out_k[l]], &gk, kLiteRtTensorBufferLockModeRead));
        CV_CHECK(LiteRtLockTensorBuffer(dec_.kv_k[l], &ck, kLiteRtTensorBufferLockModeWrite));
        const float* gfk = static_cast<const float*>(gk);
        float* cfk = static_cast<float*>(ck);
        for (int h = 0; h < kKvHeads; ++h) {
          memcpy(cfk + static_cast<size_t>(h) * dec_.cache_len * kHeadDim,
                 gfk + static_cast<size_t>(h) * T * kHeadDim,
                 static_cast<size_t>(gpu_n) * kHeadDim * sizeof(float));
        }
        CV_CHECK(LiteRtUnlockTensorBuffer(dec_.kv_k[l]));
        CV_CHECK(LiteRtUnlockTensorBuffer(pf->out_bufs[pf->out_k[l]]));

        void *gv = nullptr, *cv = nullptr;
        CV_CHECK(LiteRtLockTensorBuffer(pf->out_bufs[pf->out_v[l]], &gv, kLiteRtTensorBufferLockModeRead));
        CV_CHECK(LiteRtLockTensorBuffer(dec_.kv_v[l], &cv, kLiteRtTensorBufferLockModeWrite));
        const float* gfv = static_cast<const float*>(gv);
        float* cfv = static_cast<float*>(cv);
        for (int hd = 0; hd < kKvHeads * kHeadDim; ++hd) {
          memcpy(cfv + static_cast<size_t>(hd) * dec_.cache_len,
                 gfv + static_cast<size_t>(hd) * T,
                 static_cast<size_t>(gpu_n) * sizeof(float));
        }
        CV_CHECK(LiteRtUnlockTensorBuffer(dec_.kv_v[l]));
        CV_CHECK(LiteRtUnlockTensorBuffer(pf->out_bufs[pf->out_v[l]]));
      }
    }

    std::vector<float> logits(kVocab);
    std::vector<float> mask(dec_.cache_len, -10000.f);
    auto decode_step = [&](int token_id, int at) {
      float e[kDim];
      get_emb(token_id, e);
      int32_t ip = at;
      write_buf(dec_.in_bufs[dec_.idx_emb], e, sizeof(e));
      write_buf(dec_.in_bufs[dec_.idx_pos], &ip, sizeof(ip));
      std::fill(mask.begin(), mask.begin() + at + 1, 0.f);
      std::fill(mask.begin() + at + 1, mask.end(), -10000.f);
      write_buf(dec_.in_bufs[dec_.idx_mask], mask.data(), mask.size() * 4);
      CV_CHECK(LiteRtRunCompiledModel(cpu_compiled_, dec_.idx, dec_.in_bufs.size(), dec_.in_bufs.data(),
                                      dec_.out_bufs.size(), dec_.out_bufs.data()));
      read_buf(dec_.out_bufs[dec_.idx_logits], logits.data(), logits.size() * 4);
    };

    // Any overflow prompt tokens beyond pf->seq_len plus the final prompt token (n-1) run on CPU decode.
    for (int pos = gpu_n; pos < n; ++pos) decode_step(ids[pos], pos);
    int pos = n;

    std::mt19937 rng(p.seed);
    std::vector<int> out;
    const int limit = std::min(p.max_tokens, dec_.cache_len - n - 1);
    for (int i = 0; i < limit; ++i) {
      int t = sample(logits.data(), out, p, i < p.min_tokens, rng);
      if (t >= kSpeech) return true;
      out.push_back(t);
      if (!sink(t)) return false;
      if (i + 1 < limit) decode_step(t, pos++);
    }
    return false;
  }

 private:
  struct PrefillSig {
    LiteRtParamIndex idx = 0;
    int seq_len = 0;
    std::vector<LiteRtTensorBuffer> in_bufs, out_bufs;
    int idx_emb = -1, idx_cos = -1, idx_sin = -1, idx_mask = -1;
    int out_k[kLayers], out_v[kLayers];
  };
  struct DecodeSig {
    LiteRtParamIndex idx = 0;
    int cache_len = 1024;
    std::vector<LiteRtTensorBuffer> in_bufs, out_bufs;
    int idx_emb = -1, idx_pos = -1, idx_mask = -1, idx_logits = -1;
    LiteRtTensorBuffer kv_k[kLayers]{}, kv_v[kLayers]{};
  };

  static void add_opaque(LiteRtOptions opts, const char* id, const std::string& toml) {
    LiteRtOpaqueOptions o;
    CV_CHECK(LiteRtCreateOpaqueOptions(id, strdup(toml.c_str()), free, &o));
    CV_CHECK(LiteRtAddOpaqueOptions(opts, o));
  }
  LiteRtTensorBuffer alloc_buf(LiteRtModel model, LiteRtCompiledModel compiled,
                               LiteRtParamIndex sig_idx, LiteRtParamIndex idx, bool is_in) {
    LiteRtSignature sig;
    CV_CHECK(LiteRtGetModelSignature(model, sig_idx, &sig));
    LiteRtTensor t;
    LiteRtTensorBufferRequirements r = nullptr;
    if (is_in) {
      CV_CHECK(LiteRtGetSignatureInputTensorByIndex(sig, idx, &t));
      CV_CHECK(LiteRtGetCompiledModelInputBufferRequirements(compiled, sig_idx, idx, &r));
    } else {
      CV_CHECK(LiteRtGetSignatureOutputTensorByIndex(sig, idx, &t));
      CV_CHECK(LiteRtGetCompiledModelOutputBufferRequirements(compiled, sig_idx, idx, &r));
    }
    LiteRtRankedTensorType type;
    CV_CHECK(LiteRtGetRankedTensorType(t, &type));
    LiteRtTensorBuffer buf;
    CV_CHECK(LiteRtCreateManagedTensorBufferFromRequirements(env_.env, &type, r, &buf));
    return buf;
  }
  static void write_buf(LiteRtTensorBuffer buf, const void* data, size_t bytes) {
    void* p;
    CV_CHECK(LiteRtLockTensorBuffer(buf, &p, kLiteRtTensorBufferLockModeWrite));
    memcpy(p, data, bytes);
    CV_CHECK(LiteRtUnlockTensorBuffer(buf));
  }
  static void zero_buf(LiteRtTensorBuffer buf, size_t bytes) {
    void* p;
    CV_CHECK(LiteRtLockTensorBuffer(buf, &p, kLiteRtTensorBufferLockModeWrite));
    memset(p, 0, bytes);
    CV_CHECK(LiteRtUnlockTensorBuffer(buf));
  }
  static void read_buf(LiteRtTensorBuffer buf, void* data, size_t bytes) {
    void* p;
    CV_CHECK(LiteRtLockTensorBuffer(buf, &p, kLiteRtTensorBufferLockModeRead));
    memcpy(data, p, bytes);
    CV_CHECK(LiteRtUnlockTensorBuffer(buf));
  }
  void get_emb(int id, float* out) const {
    if (id >= 0) {
      memcpy(out, speech_.at<float>(static_cast<size_t>(id) * kDim * 4), kDim * sizeof(float));
    } else {
      int tid = -1 - id;
      if (tid < 0 || tid >= rows_) throw std::runtime_error("text token " + std::to_string(tid));
      float scale = text_.at<float>(8)[tid];
      const int8_t* row = text_.at<int8_t>(8 + 4 * static_cast<size_t>(rows_) + static_cast<size_t>(tid) * kDim);
      for (int i = 0; i < kDim; ++i) out[i] = scale * row[i];
    }
  }
  static int draw(const std::vector<std::pair<float, int>>& p, float total, std::mt19937& rng) {
    float r = std::uniform_real_distribution<float>(0, total)(rng);
    for (auto& [q, i] : p)
      if ((r -= q) < 0) return i;
    return p.back().second;
  }

  // Repetition aware sampling (cosyvoice/utils/common.py: ras_sampling): nucleus sampling, but a token seen
  // among the last 10 is excluded and the draw repeated from the whole distribution.
  static int sample(const float* logits, const std::vector<int>& past, const Params& p, bool no_end, std::mt19937& rng) {
    std::vector<std::pair<float, int>> d(kVocab);
    float top = *std::max_element(logits, logits + kVocab), sum = 0;
    for (int i = 0; i < kVocab; ++i) sum += d[i].first = std::exp(logits[i] - top), d[i].second = i;
    for (int tries = 0; tries < 100; ++tries) {
      auto best = d;
      std::partial_sort(best.begin(), best.begin() + p.top_k, best.end(), std::greater<>());
      float acc = 0;
      size_t n = 0;
      while (n < static_cast<size_t>(p.top_k) && acc < p.top_p * sum) acc += best[n++].first;
      best.resize(n);
      int t = draw(best, acc, rng);
      if (std::find(past.end() - std::min<size_t>(10, past.size()), past.end(), t) != past.end()) {
        auto rest = d;
        float s = sum - rest[t].first;
        rest[t].first = 0;
        t = draw(rest, s, rng);
      }
      if (!no_end || t < kSpeech) return t;
    }
    // the end is all but certain
    return static_cast<int>(std::max_element(logits, logits + kSpeech) - logits);
  }

  Env& env_;
  Config config_;
  int rows_ = 0;
  Mapped text_, speech_;
  std::vector<float> rope_cos_, rope_sin_;
  LiteRtModel gpu_model_ = nullptr, cpu_model_ = nullptr;
  LiteRtCompiledModel gpu_compiled_ = nullptr, cpu_compiled_ = nullptr;
  std::vector<PrefillSig> pf_sigs_;
  DecodeSig dec_;
};

}  // namespace cv
