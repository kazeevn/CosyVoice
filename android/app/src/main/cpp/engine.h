// The pipeline: three stages that run concurrently, each on its own processor.
//   LLM (GPU prefill + CPU decode) -> speech tokens -> flow matching (TPU) -> mel -> vocoder (GPU) -> audio
#pragma once

#include <atomic>
#include <condition_variable>
#include <deque>
#include <exception>
#include <mutex>
#include <optional>
#include <thread>

#include "affinity.h"
#include "flow.h"
#include "llm.h"
#include "vocoder.h"

namespace cv {

struct Params {
  int steps = 3;              // diffusion steps (3 with FSU, 4, 6 or 10 with guidance throughout)
  uint32_t seed = 0;
  bool prompt_llm = true;     // false: the voice only conditions the flow ("cross-lingual" and instruct modes)
  float speed = 1;
  bool whole = false;         // the audio is only of use once complete: fill the windows instead of starting early
};

struct Stats {
  double first_audio_ms = 0, total_ms = 0, llm_ms = 0, flow_ms = 0, vocoder_ms = 0;
  int tokens = 0, windows = 0;
  double audio_ms = 0;
};

class Engine {
 public:
  static constexpr int kContext = 25;     // tokens of the preceding speech in a window
  static inline int kPromptMax = 75;     // tokens of the voice in a window

  // cache: a directory for the compiled GPU programs, or ""
  Engine(const std::string& lib_dir, const Files& files, const std::string& cache, Llm::Config config = {Llm::kThreads})
      : env_(lib_dir), llm_(env_, files, cache, config), flow_(env_, files), vocoder_(env_, files, Device::kGpu, cache) {
    off_.reset();
  }

  Llm& llm() { return llm_; }
  Flow& flow() { return flow_; }
  Vocoder& vocoder() { return vocoder_; }

  // Ends the running speak() or render().
  void cancel() { cancelled_ = true; }

  // Speaks the segments (text tokens, including the instruction prefix `system`) one after another.
  // sink gets the audio in order, on the calling thread; it returns false to stop.
  Stats speak(const std::vector<int>& system, const std::vector<std::vector<int>>& segments, const Voice& voice,
              const Params& p, const std::function<bool(const float*, int)>& sink) {
    return sound(voice, p, sink, [&](Channel<Tokens>& tokens, Stats& st) {
      run_llm(system, segments, voice, p, [&](int token) {
        ++st.tokens;
        return !cancelled_ && tokens.push({token});
      }, st);
    });
  }

  // The two halves of speak(). Different texts can be in each at the same time: generate() only takes the language
  // model, render() the rest. Each of them, and speak(), may only run once at a time.
  // generate() returns the speech tokens; it stops when go(), called on this thread for every token, returns false.
  std::vector<int> generate(const std::vector<int>& system, const std::vector<std::vector<int>>& segments, const Voice& voice,
                            const Params& p, const std::function<bool()>& go) {
    KeepAffinity keep;
    std::vector<int> out;
    Stats st;
    run_llm(system, segments, voice, p, [&](int token) {
      out.push_back(token);
      return go();
    }, st);
    return out;
  }

  Stats render(const std::vector<int>& speech, const Voice& voice, const Params& p, const std::function<bool(const float*, int)>& sink) {
    return sound(voice, p, sink, [&](Channel<Tokens>& tokens, Stats& st) {
      st.tokens = static_cast<int>(speech.size());
      for (int t : speech)
        if (!tokens.push({t})) return;
    });
  }

 private:
  struct Tokens;
  template <class T>
  class Channel;

  // Turns the tokens that `feed` makes, on a thread of its own, into audio.
  template <class Feed>
  Stats sound(const Voice& voice, const Params& p, const std::function<bool(const float*, int)>& sink, Feed feed) {
    cancelled_ = false;
    error_ = nullptr;
    playing_since_ = 0;
    Stats st;
    const double t0 = now_ms();
    Channel<Tokens> tokens;
    Channel<Mel> mels(2);
    std::thread source([&] { guard([&] { feed(tokens, st); }, tokens, mels); tokens.finish(); });
    Avoid off(Llm::kCores);  // this thread and the next
    std::thread flow([&] { guard([&] { run_flow(voice, flow_.nearest_steps(p.steps), p, tokens, mels, st); }, tokens, mels); mels.finish(); });
    guard([&] {
      Mel m;
      bool fresh = true;
      while (mels.pop(m)) {
        double t = now_ms();
        if (fresh) vocoder_.start();
        fresh = m.last;
        double in_sink = 0;
        vocoder_.push(m.frames, m.last, [&](const float* x, int n) {
          double a = now_ms();
          if (st.audio_ms == 0) st.first_audio_ms = a - t0, playing_since_ = a;
          st.audio_ms += n / 24.0;
          if (!cancelled_ && !sink(x, n)) cancelled_ = true;
          in_sink += now_ms() - a;
          return !cancelled_;
        });
        st.vocoder_ms += now_ms() - t - in_sink;
        if (cancelled_) break;
      }
    }, tokens, mels);
    tokens.close();
    mels.close();
    source.join();
    flow.join();
    st.total_ms = now_ms() - t0;
    if (error_) std::rethrow_exception(error_);
    return st;
  }

  struct Tokens {
    int token;
  };
  struct Mel {
    std::vector<float> frames;
    bool last;
  };

  template <class T>
  class Channel {
   public:
    explicit Channel(size_t capacity = SIZE_MAX) : capacity_(capacity) {}
    bool push(T t) {
      std::unique_lock l(m_);
      cv_.wait(l, [&] { return closed_ || q_.size() < capacity_; });
      if (closed_) return false;
      q_.push_back(std::move(t));
      cv_.notify_all();
      return true;
    }
    bool pop(T& t) {
      std::unique_lock l(m_);
      cv_.wait(l, [&] { return closed_ || finished_ || !q_.empty(); });
      if (closed_ || q_.empty()) return false;
      t = std::move(q_.front());
      q_.pop_front();
      cv_.notify_all();
      return true;
    }
    // Waits until now_ms() == deadline at most.
    bool pop_until(T& t, double deadline) {
      std::unique_lock l(m_);
      cv_.wait_for(l, std::chrono::duration<double, std::milli>(deadline - now_ms()), [&] { return closed_ || finished_ || !q_.empty(); });
      if (closed_ || q_.empty()) return false;
      t = std::move(q_.front());
      q_.pop_front();
      cv_.notify_all();
      return true;
    }
    bool drained() { std::lock_guard l(m_); return closed_ || (finished_ && q_.empty()); }
    void finish() { std::lock_guard l(m_); finished_ = true; cv_.notify_all(); }  // no more pushes: always, or the reader waits forever
    void close() { std::lock_guard l(m_); closed_ = true; cv_.notify_all(); }     // give up

   private:
    std::mutex m_;
    std::condition_variable cv_;
    std::deque<T> q_;
    size_t capacity_;
    bool finished_ = false, closed_ = false;
  };

  template <class F, class A, class B>
  void guard(F f, A& a, B& b) {
    try {
      f();
    } catch (...) {
      {
        std::lock_guard l(error_mutex_);
        if (!error_) error_ = std::current_exception();
      }
      cancelled_ = true;
      a.close();
      b.close();
    }
  }

  void run_llm(const std::vector<int>& system, const std::vector<std::vector<int>>& segments, const Voice& voice,
               const Params& p, const std::function<bool(int)>& sink, Stats& st) {
    llm_.enter();
    bool more = true;
    for (size_t i = 0; i < segments.size() && more; ++i) {
      double t = now_ms();
      std::vector<int> text = system;
      if (p.prompt_llm) text.insert(text.end(), voice.text.begin(), voice.text.end());
      text.insert(text.end(), segments[i].begin(), segments[i].end());
      Llm::Params lp;
      lp.seed = p.seed + static_cast<uint32_t>(i);
      lp.min_tokens = 2 * static_cast<int>(segments[i].size());
      lp.max_tokens = 20 * static_cast<int>(segments[i].size());
      llm_.generate(text, p.prompt_llm ? voice.speech : std::vector<int>(), lp, [&](int token) { return more = sink(token); });
      st.llm_ms += now_ms() - t;
    }
  }

  static bool silent(int t) {  // CosyVoice3Model.silent_tokens
    for (int s : {1, 2, 28, 29, 55, 248, 494, 2241, 2242, 2322, 2323})
      if (t == s) return true;
    return false;
  }

  // The segments' tokens form one stream. A window takes the TPU the same time however much of it is
  // new, so windows are filled as far as playback allows; only the first one is cut short (not if p.whole).
  void run_flow(const Voice& voice, int steps, const Params& p, Channel<Tokens>& in, Channel<Mel>& out, Stats& st) {
    // the end of the recording is what the speech continues
    const int prompt = std::min<int>(kPromptMax, voice.speech.size());
    const std::vector<int> vt(voice.speech.end() - prompt, voice.speech.end());
    const std::vector<float> vm(voice.mel.end() - 2 * prompt * Flow::kMel, voice.mel.end());
    const int room = flow_.frames() / 2 - prompt;
    constexpr double kToken = 40, kAfter = 500;  // ms: length of a token; vocoder and margin
    double& window = window_ms_[steps];
    if (window == 0) window = (steps == 3 ? 5 : 2 * steps) * 102.5;  // estimated ms per DiT call
    std::vector<int> t;
    std::vector<float> recent;  // mel of the last kContext tokens
    int done = 0;
    bool ended = false;
    double made = 0;  // ms of audio
    while (true) {
      const int context = std::min(done, kContext), most = room - context;
      // at least what lasts until the next window is ready, or playback could never catch up
      const int least = std::min(most, static_cast<int>((window + kAfter) / kToken * p.speed) + 1);
      Tokens x;
      while (!ended) {
        const int have = static_cast<int>(t.size()) - done - Flow::kLookahead;
        if (have >= (done || p.whole ? most : least)) break;
        if (have >= least && !p.whole) {
          double since = playing_since_, deadline = (since > 0 ? since : now_ms()) + made - window - kAfter;
          if (deadline <= now_ms()) break;
          if (in.pop_until(x, deadline)) t.push_back(x.token);
          else ended = in.drained();
        } else if (in.pop(x)) {
          t.push_back(x.token);
        } else {
          ended = true;
        }
      }
      if (cancelled_) return;
      const int left = static_cast<int>(t.size()) - done;
      if (left == 0) break;
      int n = std::min(most, ended ? left : left - Flow::kLookahead);
      if (n < left) n = cut(t, done, n);
      const bool last = ended && n == left;
      const int ahead = std::min(Flow::kLookahead, left - n);
      std::vector<int> w = vt;
      w.insert(w.end(), t.begin() + done - context, t.begin() + done + n + ahead);
      std::vector<float> known = vm;
      known.insert(known.end(), recent.begin(), recent.end());
      double a = now_ms();
      auto mel = flow_.run(w, ahead, known, voice.spk, steps, [&] { return cancelled_.load(); });
      if (cancelled_) return;
      a = now_ms() - a;
      window = 0.5 * (window + a);
      st.flow_ms += a;
      ++st.windows;
      made += n * kToken / p.speed;
      recent.insert(recent.end(), mel.begin(), mel.end());
      done += n;
      const size_t keep = static_cast<size_t>(std::min(done, kContext)) * 2 * Flow::kMel;
      recent.erase(recent.begin(), recent.end() - keep);
      if (!out.push({p.speed == 1 ? std::move(mel) : stretch(mel, p.speed), last})) return;
      if (last) break;
    }
  }

  // Up to n tokens from `done`: ends in the middle of the last pause of the second half, if there is one.
  static int cut(const std::vector<int>& t, int done, int n) {
    for (int i = n; i > n / 2; --i)
      if (silent(t[done + i - 1])) {
        int j = i;
        while (j > n / 2 && silent(t[done + j - 1])) --j;
        return std::max(1, (i + j + 1) / 2);
      }
    return n;
  }

  // As CosyVoice3Model.token2wav: linear interpolation of the frames.
  static std::vector<float> stretch(const std::vector<float>& m, float speed) {
    const int n = static_cast<int>(m.size()) / Flow::kMel, k = std::max(1, static_cast<int>(n / speed));
    std::vector<float> o(static_cast<size_t>(k) * Flow::kMel);
    for (int i = 0; i < k; ++i) {
      float at = std::clamp((i + 0.5f) * n / k - 0.5f, 0.f, n - 1.f);
      int a = static_cast<int>(at), b = std::min(a + 1, n - 1);
      for (int c = 0; c < Flow::kMel; ++c)
        o[i * Flow::kMel + c] = m[a * Flow::kMel + c] * (1 - at + a) + m[b * Flow::kMel + c] * (at - a);
    }
    return o;
  }

  std::map<int, double> window_ms_;  // measured duration of a window by number of steps
  std::optional<Avoid> off_{std::in_place, Llm::kCores};  // while the members below are made
  Env env_;
  Llm llm_;
  Flow flow_;
  Vocoder vocoder_;
  std::atomic<bool> cancelled_{false};
  std::atomic<double> playing_since_{0};  // when the first audio was handed over, 0: not yet
  std::mutex error_mutex_;
  std::exception_ptr error_;
};

}  // namespace cv
