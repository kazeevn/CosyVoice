// The language model: text and voice prompt -> speech tokens (25 per second), on the CPU with llama.cpp.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
#include <memory>
#include <random>
#include <vector>

#include "affinity.h"
#include "blob.h"
#include "ggml-cpu.h"
#include "llama.h"

namespace cv {

class Llm {
 public:
  static constexpr int kSpeech = 6561, kVocab = 6761;           // tokens >= kSpeech end the speech
  static constexpr int kSos = kSpeech, kTask = kSpeech + 2;     // CosyVoice3LM
  static constexpr int kContext = 2048;
  // The Tensor G3's Cortex-A715 cores. The X3 is faster until the phone is warm, but takes 40 % more energy
  // per token; the other stages get it, and the A510s, so that they don't hold up these threads (affinity.h).
  static constexpr int kCores[] = {4, 5, 6, 7}, kThreads = 4;

  struct Config {
    int threads = kThreads, poll = 50;
    bool cache = true;
  };

  explicit Llm(const Files& files) : Llm(files, Config{}) {}
  Llm(const Files& files, Config config) : config_(config), text_(files("text_emb.bin")) {
    if (config.threads < 2 || config.threads > kThreads || config.poll < 0 || config.poll > 100)
      throw std::invalid_argument("invalid CPU configuration");
    llama_log_set([](ggml_log_level l, const char* s, void*) {
      if (l >= GGML_LOG_LEVEL_WARN && l != GGML_LOG_LEVEL_CONT) fputs(s, stderr);
    }, nullptr);
    Blob b = files("llm.gguf");
    std::unique_ptr<FILE, int (*)(FILE*)> f(fdopen(dup(b.fd), "rb"), fclose);
    if (!f || fseeko(f.get(), b.offset, SEEK_SET)) throw std::runtime_error("llm.gguf");
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.load_mode = LLAMA_LOAD_MODE_NONE;  // the weights are rearranged for i8mm: a mapping would only be read once
    model_.reset(llama_model_load_from_file_ptr(f.get(), mp));
    if (!model_) throw std::runtime_error("cannot load llm.gguf");
    auto cp = llama_context_default_params();
    cp.n_ctx = kContext;
    cp.n_batch = cp.n_ubatch = 512;
    cp.n_threads = cp.n_threads_batch = config.threads;
    cp.no_perf = true;
    ctx_.reset(llama_init_from_model(model_.get(), cp));
    if (!ctx_) throw std::runtime_error("cannot create the LLM context");
    auto tp = ggml_threadpool_params_default(config.threads);
    tp.poll = config.poll;
    tp.strict_cpu = true;
    for (int i = 0; i < config.threads; ++i) tp.cpumask[kCores[i]] = true;
    {
      KeepAffinity keep;  // this thread counts as one of the pool and gets the last core
      pool_.reset(ggml_threadpool_new(&tp));
    }
    llama_attach_threadpool(ctx_.get(), pool_.get(), pool_.get());
    batch_.reset(llama_batch_ext_init(ctx_.get()));
    dim_ = llama_model_n_embd(model_.get());
    rows_ = text_.at<int32_t>(0)[0];
  }

  struct Params {
    float top_p = 0.8f;
    int top_k = 25;
    uint32_t seed = 0;
    int prefix = 0;  // number of text tokens before the sentence
    int min_tokens = 0, max_tokens = 1500;
  };

  // To be called by the thread that is going to call generate(): it is the pool's last thread.
  // On any other core of the pool it would fight with the thread that spins there.
  void enter() { pin(kCores[config_.threads - 1]); }

  // Calls sink for every speech token until the end of speech or until sink returns false.
  // Returns whether the model itself ended the speech.
  bool generate(const std::vector<int>& text, const std::vector<int>& prompt_speech, const Params& p,
                const std::function<bool(int)>& sink) {
    // [sos] text [task] prompt speech
    std::vector<float> x;
    std::vector<int> ids;  // >= 0: speech table, < 0: text -1 - id
    ids.push_back(kSos);
    for (int t : text) ids.push_back(-1 - t);
    ids.push_back(kTask);
    ids.insert(ids.end(), prompt_speech.begin(), prompt_speech.end());
    const int n = static_cast<int>(ids.size());
    if (n + 8 > kContext) throw std::runtime_error("the text is too long");

    // Only [sos], the instruction and the transcript precede the variable
    // sentence. The recording's speech tokens depend on that sentence.
    const int prefix = config_.cache ? 1 + std::clamp(p.prefix, 0, int(text.size())) : 0;
    int pos = 0;
    while (pos < prefix && pos < int(prefix_.size()) && ids[pos] == prefix_[pos]) ++pos;
    auto memory = llama_get_memory(ctx_.get());
    prefix_.clear();  // a failed prefill must not advertise a reusable prefix
    if (!pos || !llama_memory_seq_rm(memory, 0, pos, -1)) {
      llama_memory_clear(memory, false);
      pos = 0;
    }
    x.resize(dim_);
    for (int i = pos; i < n;) {
      llama_batch_ext_clear(batch_.get());
      for (int k = 0; k < 512 && i < n; ++k, ++i) {
        int32_t at;
        if (ids[i] >= 0) {
          at = llama_batch_ext_add_token(batch_.get(), 0, ids[i]);
        } else {
          text_embedding(-1 - ids[i], x.data());
          at = llama_batch_ext_add_embd(batch_.get(), 0, {x.data(), 1, static_cast<size_t>(dim_)});
        }
        put(at, pos++, i + 1 == n);
      }
      process();
    }
    prefix_.assign(ids.begin(), ids.begin() + prefix);
    std::mt19937 rng(p.seed);
    std::vector<int> out;
    const int limit = std::min(p.max_tokens, kContext - n - 1);
    for (int i = 0; i < limit; ++i) {
      int t = sample(llama_get_logits_ith(ctx_.get(), -1), out, p, i < p.min_tokens, rng);
      if (t >= kSpeech) return true;
      out.push_back(t);
      if (!sink(t)) return false;
      llama_batch_ext_clear(batch_.get());
      put(llama_batch_ext_add_token(batch_.get(), 0, t), pos++, true);
      process();
    }
    return false;
  }

 private:
  void put(int32_t at, llama_pos pos, bool output) {
    if (at < 0) throw std::runtime_error("llama batch: " + std::to_string(at));
    if (!llama_batch_ext_set_pos(batch_.get(), at, &pos) || !llama_batch_ext_set_output_logits(batch_.get(), at, output))
      throw std::runtime_error("llama batch");
  }
  void process() {
    if (int r = llama_process(ctx_.get(), LLAMA_PROCESS_TYPE_DECODE, batch_.get()))
      throw std::runtime_error("llama_process: " + std::to_string(r));
  }
  void text_embedding(int id, float* out) const {
    if (id < 0 || id >= rows_) throw std::runtime_error("text token " + std::to_string(id));
    float scale = text_.at<float>(8)[id];
    const int8_t* row = text_.at<int8_t>(8 + 4 * static_cast<size_t>(rows_) + static_cast<size_t>(id) * dim_);
    for (int i = 0; i < dim_; ++i) out[i] = scale * row[i];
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

  template <auto F>
  struct Free {
    template <class T>
    void operator()(T* t) const { F(t); }
  };
  Config config_;
  std::vector<int> prefix_;
  Mapped text_;
  std::unique_ptr<llama_model, Free<llama_model_free>> model_;
  std::unique_ptr<ggml_threadpool, Free<ggml_threadpool_free>> pool_;
  std::unique_ptr<llama_context, Free<llama_free>> ctx_;
  std::unique_ptr<llama_batch_ext, Free<llama_batch_ext_free>> batch_;
  int dim_ = 0, rows_ = 0;
};

}  // namespace cv
