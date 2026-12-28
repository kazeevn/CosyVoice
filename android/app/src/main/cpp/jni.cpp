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

static std::vector<std::vector<int>> lists(JNIEnv* env, jobjectArray x) {
  std::vector<std::vector<int>> v(env->GetArrayLength(x));
  for (size_t i = 0; i < v.size(); ++i) {
    auto a = static_cast<jintArray>(env->GetObjectArrayElement(x, i));
    v[i] = ints(env, a);
    env->DeleteLocalRef(a);
  }
  return v;
}
static cv::Voice voice_of(JNIEnv* env, jbyteArray a) {
  std::vector<char> bytes(env->GetArrayLength(a));
  env->GetByteArrayRegion(a, 0, bytes.size(), reinterpret_cast<jbyte*>(bytes.data()));
  return cv::parse_voice(bytes.data(), bytes.size());
}
// Hands audio to a Native.Sink.
static std::function<bool(const float*, int)> to(JNIEnv* env, jobject sink) {
  jmethodID audio = env->GetMethodID(env->GetObjectClass(sink), "audio", "([S)Z");
  return [=, pcm = std::vector<jshort>()](const float* x, int n) mutable {
    pcm.resize(n);
    for (int i = 0; i < n; ++i) pcm[i] = static_cast<jshort>(std::lround(x[i] * 32767));
    jshortArray a = env->NewShortArray(n);
    if (!a) return false;
    env->SetShortArrayRegion(a, 0, n, pcm.data());
    bool more = env->CallBooleanMethod(sink, audio, a);
    env->DeleteLocalRef(a);
    return more && !env->ExceptionCheck();
  };
}
static jdoubleArray array(JNIEnv* env, const cv::Stats& st) {
  if (env->ExceptionCheck()) return nullptr;
  double r[] = {st.first_audio_ms, st.total_ms, st.llm_ms, st.flow_ms, st.vocoder_ms, st.audio_ms, double(st.tokens), double(st.windows)};
  jdoubleArray a = env->NewDoubleArray(8);
  env->SetDoubleArrayRegion(a, 0, 8, r);
  return a;
}

extern "C" {

// The file descriptors only have to stay open during the call.
JNIEXPORT jlong JNICALL Java_io_github_kazeevn_cosyvoice_Native_create(JNIEnv* env, jobject, jstring lib_dir, jstring cache_dir,
                                                                       jobjectArray names, jintArray fds, jlongArray offsets,
                                                                       jlongArray sizes, jint threads, jint poll,
                                                                       jboolean prefix) try {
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
      str(env, cache_dir), {threads, poll, bool(prefix)}));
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
  cv::Voice v = voice_of(env, voice);
  cv::Params p;
  p.steps = steps, p.seed = static_cast<uint32_t>(seed), p.prompt_llm = prompt_llm && !v.text.empty(), p.speed = speed;
  return array(env, reinterpret_cast<cv::Engine*>(h)->speak(ints(env, system), lists(env, segments), v, p, to(env, sink)));
} catch (const std::exception& e) {
  __android_log_print(ANDROID_LOG_ERROR, "CosyVoice", "speak: %s", e.what());
  raise(env, e.what());
  return nullptr;
}

// Returns the speech tokens.
JNIEXPORT jintArray JNICALL Java_io_github_kazeevn_cosyvoice_Native_generate(JNIEnv* env, jobject, jlong h, jintArray system, jobjectArray segments,
                                                                             jbyteArray voice, jint seed, jboolean prompt_llm, jobject check) try {
  cv::Voice v = voice_of(env, voice);
  cv::Params p;
  p.seed = static_cast<uint32_t>(seed), p.prompt_llm = prompt_llm && !v.text.empty();
  jmethodID go = env->GetMethodID(env->GetObjectClass(check), "go", "()Z");
  double start = cv::now_ms(), first = 0;
  auto t = reinterpret_cast<cv::Engine*>(h)->generate(ints(env, system), lists(env, segments), v, p, [&] {
    if (first == 0) first = cv::now_ms();
    bool more = env->CallBooleanMethod(check, go);
    return more && !env->ExceptionCheck();
  });
  if (env->ExceptionCheck()) return nullptr;
  if (first) __android_log_print(ANDROID_LOG_INFO, "CosyBench", "prefill=%.1f decode=%.1f tokens=%zu", first - start, cv::now_ms() - first, t.size());
  jintArray a = env->NewIntArray(t.size());
  env->SetIntArrayRegion(a, 0, t.size(), t.data());
  return a;
} catch (const std::exception& e) {
  __android_log_print(ANDROID_LOG_ERROR, "CosyVoice", "generate: %s", e.what());
  raise(env, e.what());
  return nullptr;
}

// Returns the same as speak.
JNIEXPORT jdoubleArray JNICALL Java_io_github_kazeevn_cosyvoice_Native_render(JNIEnv* env, jobject, jlong h, jintArray tokens, jbyteArray voice,
                                                                              jint steps, jobject sink) try {
  cv::Params p;
  p.steps = steps, p.whole = true;
  return array(env, reinterpret_cast<cv::Engine*>(h)->render(ints(env, tokens), voice_of(env, voice), p, to(env, sink)));
} catch (const std::exception& e) {
  __android_log_print(ANDROID_LOG_ERROR, "CosyVoice", "render: %s", e.what());
  raise(env, e.what());
  return nullptr;
}

}  // extern "C"
