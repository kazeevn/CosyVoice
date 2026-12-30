// Speech tokens -> mel spectrogram: conditional flow matching with a diffusion transformer on the TPU.
#pragma once

#include <map>

#include "graph.h"

namespace cv {

struct Voice {
  std::vector<int> text;     // tokens of the transcript
  std::vector<int> speech;   // speech tokens of the recording
  std::vector<float> mel;    // [2 * speech][80]
  std::vector<float> spk;    // speaker embedding [192]
};

class Flow {
 public:
  static constexpr int kMel = 80, kDim = 1024, kBlocks = 22, kLookahead = 3, kCodes = 6561;
  static constexpr int kBlockMod = kBlocks * 6 * kDim, kHeadMod = 2 * kDim;
  static constexpr float kMasked = -5e4f, kGuidance = 0.7f;

  Flow(Env& env, const Files& files) : table_(files("flow.bin")), dit_(env, files("dit_full.tflite"), Device::kTpu) {
    const int32_t* h = table_.at<int32_t>(0);
    frames_ = h[0];
    if (dit_.in.size() != 4 || dit_.in[1].bytes != kBlockMod * sizeof(float) || dit_.in[3].bytes != kHeadMod * sizeof(float) ||
        dit_.out.size() != 1 || dit_.out[0].bytes != frames_ * kMel * sizeof(float))
      throw std::runtime_error("flow.bin and dit_full.tflite do not match");
    const float* p = table_.at<float>(4 * (2 + h[1]));
    auto take = [&p](size_t n) { auto q = p; p += n; return q; };
    emb_ = take(kCodes * kMel);
    // [out][in][k] -> [k][out][in]
    auto split = [](const float* w, int out, int in, int k) {
      std::vector<float> v(static_cast<size_t>(out) * in * k);
      for (size_t i = 0; i < v.size(); ++i) v[i % k * out * in + i / k] = w[i];
      return v;
    };
    c1w_ = split(take(kDim * kMel * 4), kDim, kMel, 4), c1b_ = take(kDim);
    c2w_ = split(take(kMel * kDim * 3), kMel, kDim, 3), c2b_ = take(kMel);
    spkw_ = take(kMel * 192), spkb_ = take(kMel);
    noise_ = take(frames_ * kMel);
    for (int i = 0; i < h[1]; ++i) {
      int n = h[2 + i];
      Schedule s;
      s.t = take(n + 1);
      s.blocks = take(static_cast<size_t>(n) * kBlockMod);
      s.head = take(static_cast<size_t>(n) * kHeadMod);
      schedules_[n] = s;
    }
  }

  int frames() const { return frames_; }
  double spent[3] = {};  // ms: write, DiT, read
  int nearest_steps(int n) const {
    // Three-step FSU uses every other point of the exported six-step cosine grid.
    if (n == 3 && schedules_.count(6)) return 3;
    auto i = schedules_.lower_bound(n);
    return i == schedules_.end() ? schedules_.rbegin()->first : i->first;
  }

  // tokens: those of the known mel, those to synthesize and up to kLookahead following ones (`ahead`).
  // known: mel of the first tokens (2 frames each). Returns the mel of the others, [frames][80].
  std::vector<float> run(const std::vector<int>& tokens, int ahead, const std::vector<float>& known,
                         const std::vector<float>& spk, int steps, const std::function<bool()>& cancelled) {
    const int n = 2 * (static_cast<int>(tokens.size()) - ahead), k = static_cast<int>(known.size()) / kMel;
    if (n > frames_ || k >= n) throw std::runtime_error("flow: " + std::to_string(n) + " frames, " + std::to_string(k) + " known");
    // First-step unguided sampling (arXiv:2611.11179, section IV). Only the first of the
    // three steps starts below t=0.1. Skip the unconditional pass and use the conditional velocity directly.
    const bool fsu = steps == 3;
    const int stride = fsu ? 2 : 1;
    const Schedule& s = schedules_.at(steps * stride);
    // columns of the transformer's input: x, known mel, tokens, speaker
    constexpr int w = 4 * kMel;
    std::vector<float> cond(static_cast<size_t>(frames_) * w), none(cond.size()), x(noise_, noise_ + n * kMel);
    auto mu = encode(tokens);
    float norm = 0, e[kMel];
    for (float v : spk) norm += v * v;
    norm = 1 / std::max(std::sqrt(norm), 1e-12f);
    for (int i = 0; i < kMel; ++i) {
      e[i] = spkb_[i];
      for (int j = 0; j < 192; ++j) e[i] += spkw_[i * 192 + j] * spk[j] * norm;
    }
    for (int f = 0; f < n; ++f) {
      float* row = &cond[static_cast<size_t>(f) * w];
      if (f < k) memcpy(row + kMel, &known[f * kMel], kMel * 4);
      memcpy(row + 2 * kMel, &mu[f / 2 * kMel], kMel * 4);
      memcpy(row + 3 * kMel, e, kMel * 4);
    }
    std::vector<float> mask(frames_, 0.f);
    std::fill(mask.begin() + n, mask.end(), kMasked);
    dit_.write(2, mask);
    std::vector<float> v[2];
    for (int i = 0; i < steps * stride; i += stride) {
      const bool guided = !fsu || i != 0;
      dit_.write(1, s.blocks + i * kBlockMod, kBlockMod * sizeof(float));
      dit_.write(3, s.head + i * kHeadMod, kHeadMod * sizeof(float));
      for (int pass = 0; pass < (guided ? 2 : 1); ++pass) {
        if (cancelled()) return {};
        auto& in = pass ? none : cond;
        for (int f = 0; f < n; ++f) memcpy(&in[static_cast<size_t>(f) * w], &x[f * kMel], kMel * 4);
        double t0 = now_ms();
        dit_.write(0, in);
        double t1 = now_ms();
        dit_.run();
        double t2 = now_ms();
        v[pass] = dit_.read(0);
        spent[0] += t1 - t0, spent[1] += t2 - t1, spent[2] += now_ms() - t2;
      }
      float dt = s.t[i + stride] - s.t[i];
      if (!guided) {
        for (size_t j = 0; j < x.size(); ++j) x[j] += dt * v[0][j];
        continue;
      }
      for (size_t j = 0; j < x.size(); ++j) x[j] += dt * ((1 + kGuidance) * v[0][j] - kGuidance * v[1][j]);
    }
    return {x.begin() + k * kMel, x.end()};
  }

 private:
  struct Schedule {
    const float *t, *blocks, *head;
  };

  static float dot(const float* a, const float* b, int n) {
    float s = 0;
    for (int i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
  }

  // The token embeddings and PreLookaheadLayer, [tokens][80].
  std::vector<float> encode(const std::vector<int>& tokens) const {
    const int n = static_cast<int>(tokens.size());
    std::vector<float> h(static_cast<size_t>(n) * kDim), out(static_cast<size_t>(n) * kMel);
    for (int i = 0; i < n; ++i)
      for (int c = 0; c < kDim; ++c) {
        float s = c1b_[c];
        for (int k = 0; k < 4 && i + k < n; ++k)
          s += dot(&c1w_[(static_cast<size_t>(k) * kDim + c) * kMel], emb_ + static_cast<size_t>(tokens[i + k]) * kMel, kMel);
        h[static_cast<size_t>(i) * kDim + c] = s > 0 ? s : 0.01f * s;
      }
    for (int i = 0; i < n; ++i)
      for (int c = 0; c < kMel; ++c) {
        float s = c2b_[c] + emb_[static_cast<size_t>(tokens[i]) * kMel + c];
        for (int k = std::max(0, 2 - i); k < 3; ++k)
          s += dot(&c2w_[(static_cast<size_t>(k) * kMel + c) * kDim], &h[static_cast<size_t>(i - 2 + k) * kDim], kDim);
        out[static_cast<size_t>(i) * kMel + c] = s;
      }
    return out;
  }

  Mapped table_;
  Graph dit_;
  int frames_;
  std::vector<float> c1w_, c2w_;
  const float *emb_, *c1b_, *c2b_, *spkw_, *spkb_, *noise_;
  std::map<int, Schedule> schedules_;
};

}  // namespace cv
