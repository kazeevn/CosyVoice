// Mel spectrogram -> 24 kHz audio: CausalHiFTGenerator in windows, on the GPU.
#pragma once

#include <cmath>
#include <random>

#include "graph.h"

namespace cv {

class Vocoder {
 public:
  // kLeft: frames of context that reproduce the whole utterance (convert/check_windows.py)
  static constexpr int kMel = 80, kLeft = 28, kF0Ahead = 3, kAhead = 4;
  static constexpr int kHop = 480, kFft = 16, kStep = 4, kBins = 9, kPerFrame = kHop / kStep;

  Vocoder(Env& env, const Files& files, Device device, const std::string& cache = "")
      : lin_(files("hift.bin")), f0_(env, files("f0.tflite"), Device::kCpu, 2),
        net_(env, files("hift_mixed.tflite"), device, 4, cache),
        window_(static_cast<int>(net_.in.at(0).bytes / (sizeof(float) * kMel))) {
    if (window_ <= kLeft + kAhead || net_.in.at(0).bytes != f0_.in.at(0).bytes)
      throw std::runtime_error("incompatible vocoder windows");
    for (int i = 0; i < kFft; ++i) win_[i] = 0.5f - 0.5f * std::cos(2 * float(M_PI) * i / kFft);
    for (int k = 0; k < kBins; ++k)
      for (int i = 0; i < kFft; ++i) {
        cos_[k][i] = std::cos(2 * float(M_PI) * k * i / kFft);
        sin_[k][i] = std::sin(2 * float(M_PI) * k * i / kFft);
      }
  }

  void start() {
    mel_.clear();
    source_.clear();
    std::fill(phase_, phase_ + kBins, 0.0);
    done_ = f0_done_ = 0;
    tail_.assign(kFft, 0.f);
    norm_.assign(kFft, 0.f);
    rng_.seed(1);
  }

  // Adds frames ([n][80]) and passes on the audio that is ready.
  void push(const std::vector<float>& mel, bool last, const std::function<bool(const float*, int)>& sink) {
    mel_.insert(mel_.end(), mel.begin(), mel.end());
    const int total = static_cast<int>(mel_.size()) / kMel;
    while (done_ < total) {
      const int from = std::max(0, done_ - kLeft), have = std::min(total - from, window_);
      const bool end = last && from + have == total;
      const int upto = end ? total : from + have - kAhead;
      // don't spend a window on a few frames unless they are the last
      if (!end && have < window_ && upto - done_ < kMinimum) return;
      std::vector<float> m(kMel * window_, 0.f);
      for (int f = 0; f < have; ++f)
        for (int c = 0; c < kMel; ++c) m[c * window_ + f] = mel_[static_cast<size_t>(from + f) * kMel + c];
      f0_.write(0, m);
      f0_.run();
      excite(f0_.read(0), from, end ? total : from + have - kF0Ahead);
      net_.write(0, m);
      net_.write(1, stft(from, end));
      net_.run();
      if (!synthesize(net_.read(0), from, upto, end, sink)) return;
      done_ = upto;
    }
  }

 private:
  static constexpr int kMinimum = 20;

  // Sine waves at the harmonics of f0 plus noise, mixed by a learned layer. As in the original, the
  // phase is constant within a frame (nearest neighbour interpolation) and the noise is uniform in [0, 1).
  void excite(const std::vector<float>& f0, int from, int upto) {
    const float* w = lin_.at<float>(0);
    std::uniform_real_distribution<float> u(0, 1);
    for (int f = f0_done_; f < upto; ++f) {
      float hz = f0[f - from], sines = 0, amp = hz > 10 ? 0.003f : 0.1f / 3;
      for (int h = 0; h < kBins; ++h) {
        double r = std::fmod(double(hz) * (h + 1) / 24000, 1.0);
        phase_[h] = std::fmod(phase_[h] + r * kHop, 1.0);
        if (hz > 10) sines += w[h] * 0.1f * static_cast<float>(std::sin(2 * M_PI * phase_[h]));
      }
      for (int i = 0; i < kHop; ++i) {
        float s = sines + w[kBins];
        for (int h = 0; h < kBins; ++h) s += w[h] * amp * u(rng_);
        source_.push_back(std::tanh(s));
      }
    }
    f0_done_ = std::max(f0_done_, upto);
  }

  std::vector<float> stft(int from, bool end) const {
    const int n = kPerFrame * window_ + 1;
    std::vector<float> s(2 * kBins * n);
    const int size = static_cast<int>(source_.size());
    for (int j = 0; j < n; ++j) {
      float x[kFft];
      int at = from * kHop + j * kStep - kFft / 2;
      if (at >= size + kFft / 2) break;
      for (int i = 0; i < kFft; ++i) {
        int t = at + i;
        if (t < 0) t = -t;  // reflection padding
        if (t >= size && end) t = 2 * (size - 1) - t;
        x[i] = t >= 0 && t < size ? source_[t] * win_[i] : 0;
      }
      if (end && at + kFft / 2 > size) break;
      for (int k = 0; k < kBins; ++k) {
        float re = 0, im = 0;
        for (int i = 0; i < kFft; ++i) re += x[i] * cos_[k][i], im -= x[i] * sin_[k][i];
        s[k * n + j] = re;
        s[(kBins + k) * n + j] = im;
      }
    }
    return s;
  }

  // Overlap-adds the spectra of frames [done_, upto).
  bool synthesize(const std::vector<float>& y, int from, int upto, bool end, const std::function<bool(const float*, int)>& sink) {
    const int n = kPerFrame * window_ + 1;
    const int a = (done_ - from) * kPerFrame, b = (upto - from) * kPerFrame + (end ? 1 : 0);
    std::vector<float> pcm;
    pcm.reserve(static_cast<size_t>(b - a) * kStep);
    for (int j = a; j < b; ++j) {
      float x[kFft] = {};
      for (int k = 0; k < kBins; ++k) {
        float mag = std::min(std::exp(y[k * n + j]), 100.f), ph = std::sin(y[(kBins + k) * n + j]);
        float re = mag * std::cos(ph), im = k == 0 || k == kBins - 1 ? 0 : mag * std::sin(ph);
        float g = (k == 0 || k == kBins - 1 ? 1.f : 2.f) / kFft;
        for (int i = 0; i < kFft; ++i) x[i] += g * (re * cos_[k][i] - im * sin_[k][i]);
      }
      for (int i = 0; i < kFft; ++i) tail_[i] += x[i] * win_[i], norm_[i] += win_[i] * win_[i];
      // samples 4j - 8 ... are complete; the first 8 are padding
      if (from * kPerFrame + j >= 2) emit(pcm, kStep);
      else shift();
    }
    if (end) emit(pcm, kStep), emit(pcm, kStep);
    const size_t want = static_cast<size_t>(upto - done_) * kHop + (done_ == 0 ? 0 : 8) - (end ? 0 : 8);
    pcm.resize(want);
    return sink(pcm.data(), static_cast<int>(pcm.size()));
  }
  void emit(std::vector<float>& pcm, int count) {
    for (int i = 0; i < count; ++i) pcm.push_back(std::clamp(tail_[i] / std::max(norm_[i], 1e-8f), -0.99f, 0.99f));
    shift();
  }
  void shift() {
    for (auto* v : {&tail_, &norm_}) {
      std::copy(v->begin() + kStep, v->end(), v->begin());
      std::fill(v->end() - kStep, v->end(), 0.f);
    }
  }

  Mapped lin_;
  Graph f0_, net_;
  const int window_;
  float win_[kFft], cos_[kBins][kFft], sin_[kBins][kFft];
  std::vector<float> mel_, source_, tail_, norm_;
  double phase_[kBins];
  int done_ = 0, f0_done_ = 0;  // frames
  std::mt19937 rng_;
};

}  // namespace cv
