#include <android/log.h>
#include <jni.h>

#include "engine.h"
#include "voice_file.h"

static void raise(JNIEnv* env, const char* message) {
  if (!env->ExceptionCheck()) env->ThrowNew(env->FindClass("java/lang/IllegalStateException"), message);
}
static std::string str(JNIEnv* env, jstring s) {
  const char* c = env->GetStringUTFChars(s, nullptr);
  std::string r = c;
  env->ReleaseStringUTFChars(s, c);
  return r;
}
static std::vector<int> ints(JNIEnv* env, jintArray a) {
  std::vector<int> v(env->GetArrayLength(a));
  env->GetIntArrayRegion(a, 0, v.size(), v.data());
  return v;
}

extern "C" {

// The file descriptors only have to stay open during the call.
JNIEXPORT jlong JNICALL Java_io_github_kazeevn_cosyvoice_Native_create(JNIEnv* env, jobject, jstring lib_dir, jstring cache_dir,
                                                                       jobjectArray names, jintArray fds, jlongArray offsets,
                                                                       jlongArray sizes) try {
  std::map<std::string, cv::Blob> blobs;
  auto fd = ints(env, fds);
  std::vector<jlong> at(fd.size()), size(fd.size());
  env->GetLongArrayRegion(offsets, 0, at.size(), at.data());
  env->GetLongArrayRegion(sizes, 0, size.size(), size.data());
  for (size_t i = 0; i < fd.size(); ++i)
    blobs[str(env, static_cast<jstring>(env->GetObjectArrayElement(names, i)))] = {fd[i], at[i], static_cast<size_t>(size[i])};
  return reinterpret_cast<jlong>(new cv::Engine(
      str(env, lib_dir),
      [&](const std::string& n) {
        auto i = blobs.find(n);
        if (i == blobs.end()) throw std::runtime_error("missing " + n);
        return i->second;
      },
      str(env, cache_dir)));
} catch (const std::exception& e) {
  raise(env, e.what());
  return 0;
}

JNIEXPORT void JNICALL Java_io_github_kazeevn_cosyvoice_Native_destroy(JNIEnv*, jobject, jlong h) { delete reinterpret_cast<cv::Engine*>(h); }

JNIEXPORT void JNICALL Java_io_github_kazeevn_cosyvoice_Native_cancel(JNIEnv*, jobject, jlong h) { reinterpret_cast<cv::Engine*>(h)->cancel(); }

// Returns {first audio, total, LLM, flow, vocoder, audio: ms; speech tokens; flow windows}.
JNIEXPORT jdoubleArray JNICALL Java_io_github_kazeevn_cosyvoice_Native_speak(JNIEnv* env, jobject, jlong h, jintArray system, jobjectArray segments,
                                                                             jbyteArray voice, jint steps, jint seed, jboolean prompt_llm,
                                                                             jfloat speed, jobject sink) try {
  std::vector<std::vector<int>> text(env->GetArrayLength(segments));
  for (size_t i = 0; i < text.size(); ++i) {
    auto a = static_cast<jintArray>(env->GetObjectArrayElement(segments, i));
    text[i] = ints(env, a);
    env->DeleteLocalRef(a);
  }
  std::vector<char> bytes(env->GetArrayLength(voice));
  env->GetByteArrayRegion(voice, 0, bytes.size(), reinterpret_cast<jbyte*>(bytes.data()));
  cv::Voice v = cv::parse_voice(bytes.data(), bytes.size());
  cv::Params p;
  p.steps = steps, p.seed = static_cast<uint32_t>(seed), p.prompt_llm = prompt_llm && !v.text.empty(), p.speed = speed;
  jmethodID audio = env->GetMethodID(env->GetObjectClass(sink), "audio", "([S)Z");
  std::vector<jshort> pcm;
  auto st = reinterpret_cast<cv::Engine*>(h)->speak(ints(env, system), text, v, p, [&](const float* x, int n) {
    pcm.resize(n);
    for (int i = 0; i < n; ++i) pcm[i] = static_cast<jshort>(std::lround(x[i] * 32767));
    jshortArray a = env->NewShortArray(n);
    if (!a) return false;
    env->SetShortArrayRegion(a, 0, n, pcm.data());
    bool more = env->CallBooleanMethod(sink, audio, a);
    env->DeleteLocalRef(a);
    return more && !env->ExceptionCheck();
  });
  if (env->ExceptionCheck()) return nullptr;
  double r[] = {st.first_audio_ms, st.total_ms, st.llm_ms, st.flow_ms, st.vocoder_ms, st.audio_ms, double(st.tokens), double(st.windows)};
  jdoubleArray a = env->NewDoubleArray(8);
  env->SetDoubleArrayRegion(a, 0, 8, r);
  return a;
} catch (const std::exception& e) {
  __android_log_print(ANDROID_LOG_ERROR, "CosyVoice", "speak: %s", e.what());
  raise(env, e.what());
  return nullptr;
}

}  // extern "C"
