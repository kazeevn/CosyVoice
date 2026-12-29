// adb test tool.
// cv_cli LIB_DIR MODEL_DIR speak VOICE.voice OUT.wav STEPS SEED TOKENS...       (TOKENS: 1,2,3 per segment; the first is the system prefix)
// cv_cli LIB_DIR MODEL_DIR batch LIST     lines "VOICE OUT STEPS SEED TOKENS|TOKENS..."; one load for all
// cv_cli LIB_DIR MODEL_DIR flow VOICE.voice OUT.mel STEPS SPEECH_TOKENS                 (one window)
// cv_cli LIB_DIR MODEL_DIR vocode IN.mel OUT.pcm CHUNK                                  (float32 frames x 80)
#include <fcntl.h>
#include <sys/stat.h>

#include <fstream>
#include <iterator>
#include <sstream>

#include "engine.h"
#include "voice_file.h"

static std::vector<int> ints(const std::string& s) {
  std::vector<int> v;
  std::stringstream ss(s);
  for (std::string x; std::getline(ss, x, ',');) v.push_back(std::stoi(x));
  return v;
}
static std::string slurp(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + p);
  return {std::istreambuf_iterator<char>(f), {}};
}
static void wav(const std::string& path, const std::vector<float>& x) {
  std::ofstream f(path, std::ios::binary);
  uint32_t n = x.size() * 2, h[] = {0x46464952, 36 + n, 0x45564157, 0x20746d66, 16, 0x00010001, 24000, 48000, 0x00100002, 0x61746164, n};
  f.write(reinterpret_cast<char*>(h), 44);
  for (float v : x) {
    auto s = static_cast<int16_t>(std::lround(std::clamp(v, -1.f, 1.f) * 32767));
    f.write(reinterpret_cast<char*>(&s), 2);
  }
}

int main(int argc, char** argv) try {
  if (argc < 5) return 2;
  std::string dir = argv[2], cmd = argv[3];
  cv::Files files = [dir](const std::string& n) {
    cv::Blob b{open((dir + "/" + n).c_str(), O_RDONLY), 0, 0};
    struct stat s;
    if (b.fd < 0 || fstat(b.fd, &s)) throw std::runtime_error("missing " + n);
    b.size = s.st_size;
    return b;
  };
  auto voice = [](const std::string& p) { auto s = slurp(p); return cv::parse_voice(s.data(), s.size()); };
  if (getenv("PROMPT")) cv::Engine::kPromptMax = atoi(getenv("PROMPT"));
  double t0 = cv::now_ms();
  if (cmd == "speak" || cmd == "batch") {
    cv::Engine e(argv[1], files, "/data/local/tmp/cv3/cache");
    printf("\nload %.0f ms\n", cv::now_ms() - t0);
    auto one = [&](const std::string& v, const std::string& out, int steps, int seed, const std::vector<std::vector<int>>& seg) {
      std::vector<float> pcm;
      cv::Params p;
      p.steps = steps, p.seed = seed, p.prompt_llm = !getenv("STYLE");
      double start = cv::now_ms(), play = 0, gap = 0;
      auto st = e.speak(seg[0], {seg.begin() + 1, seg.end()}, voice(v), p, [&](const float* x, int n) {
        double now = cv::now_ms() - start;
        if (play && now > play) gap += now - play;
        play = std::max(play, now) + n / 24.0;
        pcm.insert(pcm.end(), x, x + n);
        return true;
      });
      wav(out, pcm);
      printf("DONE %s steps %d: audio %.2f s, first %.2f s, total %.2f s, rtf %.2f | llm %.2f s (%.0f tok/s) flow %.2f s / %d vocoder %.2f s | underrun %.2f s\n",
             out.c_str(), steps, st.audio_ms / 1e3, st.first_audio_ms / 1e3, st.total_ms / 1e3, st.total_ms / st.audio_ms, st.llm_ms / 1e3,
             st.tokens / st.llm_ms * 1e3, st.flow_ms / 1e3, st.windows, st.vocoder_ms / 1e3, gap / 1e3);
      fflush(stdout);
    };
    if (cmd == "speak") {
      std::vector<std::vector<int>> seg;
      for (int i = 8; i < argc; ++i) seg.push_back(ints(argv[i]));
      one(argv[4], argv[5], atoi(argv[6]), atoi(argv[7]), seg);
    } else {
      std::ifstream l(argv[4]);
      std::string v, o, t;
      int steps, seed;
      while (l >> v >> o >> steps >> seed >> t) {
        std::vector<std::vector<int>> seg;
        std::stringstream ss(t);
        for (std::string x; std::getline(ss, x, '|');) seg.push_back(ints(x));
        one(v, o, steps, seed, seg);
      }
    }
  } else if (cmd == "cancel") {  // VOICE SYSTEM TEXT: stops at all kinds of moments
    cv::Engine e(argv[1], files, "/data/local/tmp/cv3/cache");
    auto v = voice(argv[4]);
    for (int ms : {0, 5, 200, 700, 1300, 2000, 2600, 3200, 4000, 5000, 6000}) {
      std::thread t([&] { usleep(ms * 1000); e.cancel(); });
      double a = cv::now_ms();
      auto st = e.speak(ints(argv[5]), {ints(argv[6])}, v, {}, [](const float*, int) { return true; });
      double b = cv::now_ms() - a;
      t.join();
      printf("\nDONE cancelled at %d ms: returned after %.0f ms, %.1f s of audio\n", ms, b, st.audio_ms / 1e3);
    }
  } else if (cmd == "llm") {  // VOICE SYSTEM TEXT [1]: tokens per second, alone
    cv::Env env(argv[1]);
    cv::Llm l(env, files, "/data/local/tmp/cv3/cache");
    l.enter();
    auto v = voice(argv[4]);
    auto t = ints(argv[5]), u = ints(argv[6]);
    t.insert(t.end(), v.text.begin(), v.text.end());
    t.insert(t.end(), u.begin(), u.end());
    for (int seed = 0; seed < 3; ++seed) {
      double a = cv::now_ms(), first = 0;
      int n = 0;
      std::string all;
      l.generate(t, v.speech, {.seed = static_cast<uint32_t>(seed), .max_tokens = 150}, [&](int x) {
        if (!n++) first = cv::now_ms();
        all += std::to_string(x) + ",";
        return true;
      });
      printf("\nDONE llm: prompt %zu in %.0f ms, %.1f tok/s\n", t.size() + v.speech.size() + 2, first - a, (n - 1) / (cv::now_ms() - first) * 1e3);
      if (argc > 7) printf("TOKENS %s\n", all.c_str());
    }
  } else if (cmd == "flow") {
    cv::Env env(argv[1]);
    cv::Flow f(env, files);
    auto v = voice(argv[4]);
    auto t = v.speech, n = ints(argv[7]);
    t.insert(t.end(), n.begin(), n.end());
    double a = cv::now_ms();
    auto m = f.run(t, 0, v.mel, v.spk, atoi(argv[6]), [] { return false; });
    printf("\nDONE flow %.0f ms: write %.0f, a %.0f, hand over %.0f, b %.0f, read %.0f\n", cv::now_ms() - a, f.spent[0], f.spent[1], f.spent[2], f.spent[3], f.spent[4]);
    std::ofstream(argv[5], std::ios::binary).write(reinterpret_cast<char*>(m.data()), m.size() * 4);
  } else if (cmd == "vocode") {
    cv::Env env(argv[1]);
    cv::Vocoder voc(env, files, cv::Device::kGpu, "/data/local/tmp/cv3/cache");
    auto s = slurp(argv[4]);
    std::vector<float> m(s.size() / 4), pcm;
    memcpy(m.data(), s.data(), s.size());
    size_t chunk = static_cast<size_t>(atoi(argv[6])) * 80;
    double a = cv::now_ms();
    voc.start();
    for (size_t i = 0; i < m.size(); i += chunk)
      voc.push({m.begin() + i, m.begin() + std::min(m.size(), i + chunk)}, i + chunk >= m.size(), [&](const float* x, int n) {
        pcm.insert(pcm.end(), x, x + n);
        return true;
      });
    printf("\nDONE vocoder %.0f ms for %.2f s\n", cv::now_ms() - a, pcm.size() / 24000.);
    std::ofstream(argv[5], std::ios::binary).write(reinterpret_cast<char*>(pcm.data()), pcm.size() * 4);
  }
  fflush(stdout);
  _exit(0);
} catch (const std::exception& e) {
  printf("\nFAILED %s\n", e.what());
  fflush(stdout);
  _exit(1);
}
