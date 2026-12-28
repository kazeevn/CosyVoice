// Voices: "CV3V", int32 counts of text tokens and speech tokens, both token lists (int32),
// speaker embedding (192 floats), mel ([2 * speech tokens][80] floats).
#pragma once

#include <cstring>

#include "flow.h"

namespace cv {

inline Voice parse_voice(const char* p, size_t size) {
  Voice v;
  const char* end = p + size;
  auto take = [&](void* to, size_t n) {
    if (n > static_cast<size_t>(end - p)) throw std::runtime_error("damaged voice file");
    memcpy(to, p, n);
    p += n;
  };
  char magic[4];
  int32_t n[2];
  take(magic, 4);
  take(n, 8);
  if (memcmp(magic, "CV3V", 4) || n[0] < 0 || n[1] < 1 || n[0] > 4096 || n[1] > 4096) throw std::runtime_error("not a voice file");
  v.text.resize(n[0]);
  v.speech.resize(n[1]);
  v.spk.resize(192);
  v.mel.resize(static_cast<size_t>(n[1]) * 2 * Flow::kMel);
  take(v.text.data(), v.text.size() * 4);
  take(v.speech.data(), v.speech.size() * 4);
  take(v.spk.data(), v.spk.size() * 4);
  take(v.mel.data(), v.mel.size() * 4);
  for (int t : v.speech)
    if (t < 0 || t >= Flow::kCodes) throw std::runtime_error("damaged voice file");
  return v;
}

}  // namespace cv
