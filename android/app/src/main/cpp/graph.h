// A LiteRT graph (first signature of a .tflite file) on the TPU, GPU or CPU.
#pragma once

#include <android/log.h>

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "blob.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_compiled_model.h"
#include "litert/c/litert_environment.h"
#include "litert/c/litert_model.h"
#include "litert/c/litert_opaque_options.h"
#include "litert/c/litert_options.h"
#include "litert/c/litert_tensor_buffer.h"
#include "litert/c/litert_tensor_buffer_requirements.h"
#include "litert/c/options/litert_google_tensor_options_type.h"

#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, "CosyVoice", __VA_ARGS__)

namespace cv {

inline double now_ms() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

inline void check(LiteRtStatus s, const char* what) {
  if (s != kLiteRtStatusOk) throw std::runtime_error(std::string(what) + ": LiteRT error " + std::to_string(s));
}
#define CV_CHECK(x) ::cv::check((x), #x)

enum class Device { kTpu, kGpu, kCpu };

class Env {
 public:
  // lib_dir: where the dispatch library and the GPU accelerator are
  explicit Env(const std::string& lib_dir) : dir_(lib_dir) {
    std::vector<LiteRtEnvOption> o;
    for (auto tag : {kLiteRtEnvOptionTagDispatchLibraryDir, kLiteRtEnvOptionTagRuntimeLibraryDir}) {
      LiteRtEnvOption e{};
      e.tag = tag;
      e.value.type = kLiteRtAnyTypeString;
      e.value.str_value = dir_.c_str();
      o.push_back(e);
    }
    CV_CHECK(LiteRtCreateEnvironment(static_cast<int>(o.size()), o.data(), &env));
  }
  ~Env() { LiteRtDestroyEnvironment(env); }
  Env(const Env&) = delete;
  LiteRtEnvironment env = nullptr;
  std::mutex gpu_mutex;

 private:
  std::string dir_;
};

class Graph {
 public:
  struct Tensor {
    std::string name;
    LiteRtTensorBuffer buffer = nullptr;
    size_t bytes = 0;  // packed size
  };

  // threads: of the CPU; cache: directory for compiled GPU programs
  Graph(Env& env, const Blob& file, Device device, int threads = 4, const std::string& cache = "")
      : env_(&env), device_(device) {
    CV_CHECK(LiteRtCreateModelFromFd(env.env, file.fd, file.offset, file.size, &model_));
    LiteRtOptions options;
    CV_CHECK(LiteRtCreateOptions(&options));
    CV_CHECK(LiteRtSetOptionsHardwareAccelerators(
        options, device == Device::kTpu   ? kLiteRtHwAcceleratorNpu
                 : device == Device::kGpu ? kLiteRtHwAcceleratorGpu
                                          : kLiteRtHwAcceleratorCpu));
    if (device == Device::kCpu) {
      add(options, "xnnpack", "num_threads = " + std::to_string(threads));
    } else if (device == Device::kTpu) {
      add(options, "google_tensor",
          "performance_mode = " + std::to_string(kLiteRtGoogleTensorOptionsPerformanceModeSustainedPerformance));
    } else if (device == Device::kGpu) {
      add(options, "gpu_options", gpu_options +
                                      (cache.empty() ? "" : "\nserialization_dir = \"" + cache +
                                       "\"\nmodel_cache_key = \"hift\"\nserialize_program_cache = true"));
    }
    auto s = LiteRtCreateCompiledModel(env.env, model_, options, &compiled_);
    LiteRtDestroyOptions(options);
    check(s, "LiteRtCreateCompiledModel");

    LiteRtSignature sig;
    CV_CHECK(LiteRtGetModelSignature(model_, 0, &sig));
    LiteRtParamIndex n;
    CV_CHECK(LiteRtGetNumSignatureInputs(sig, &n));
    for (LiteRtParamIndex i = 0; i < n; ++i) {
      const char* name;
      LiteRtTensor t;
      LiteRtTensorBufferRequirements r;
      CV_CHECK(LiteRtGetSignatureInputName(sig, i, &name));
      CV_CHECK(LiteRtGetSignatureInputTensorByIndex(sig, i, &t));
      CV_CHECK(LiteRtGetCompiledModelInputBufferRequirements(compiled_, 0, i, &r));
      in.push_back(make(env, name, t, r));
      in_raw_.push_back(in.back().buffer);
    }
    CV_CHECK(LiteRtGetNumSignatureOutputs(sig, &n));
    for (LiteRtParamIndex i = 0; i < n; ++i) {
      const char* name;
      LiteRtTensor t;
      LiteRtTensorBufferRequirements r;
      CV_CHECK(LiteRtGetSignatureOutputName(sig, i, &name));
      CV_CHECK(LiteRtGetSignatureOutputTensorByIndex(sig, i, &t));
      CV_CHECK(LiteRtGetCompiledModelOutputBufferRequirements(compiled_, 0, i, &r));
      out.push_back(make(env, name, t, r));
      out_raw_.push_back(out.back().buffer);
    }
  }
  ~Graph() {
    for (auto& t : in) LiteRtDestroyTensorBuffer(t.buffer);
    for (auto& t : out) LiteRtDestroyTensorBuffer(t.buffer);
    if (compiled_) LiteRtDestroyCompiledModel(compiled_);
    if (model_) LiteRtDestroyModel(model_);
  }
  Graph(const Graph&) = delete;

  void write(size_t i, const void* data, size_t bytes, size_t offset = 0) {
    std::unique_lock<std::mutex> lock;
    if (device_ == Device::kGpu) lock = std::unique_lock<std::mutex>(env_->gpu_mutex);
    void* p;
    CV_CHECK(LiteRtLockTensorBuffer(in.at(i).buffer, &p, kLiteRtTensorBufferLockModeWrite));
    memcpy(static_cast<char*>(p) + offset, data, bytes);
    CV_CHECK(LiteRtUnlockTensorBuffer(in[i].buffer));
  }
  void write(size_t i, const std::vector<float>& v) {
    if (v.size() * 4 != in.at(i).bytes) throw std::runtime_error("size of input " + in[i].name);
    write(i, v.data(), v.size() * 4);
  }
  void read(size_t i, void* data, size_t bytes, size_t offset = 0) {
    std::unique_lock<std::mutex> lock;
    if (device_ == Device::kGpu) lock = std::unique_lock<std::mutex>(env_->gpu_mutex);
    void* p;
    CV_CHECK(LiteRtLockTensorBuffer(out.at(i).buffer, &p, kLiteRtTensorBufferLockModeRead));
    memcpy(data, static_cast<char*>(p) + offset, bytes);
    CV_CHECK(LiteRtUnlockTensorBuffer(out[i].buffer));
  }
  std::vector<float> read(size_t i) {
    std::vector<float> v(out.at(i).bytes / 4);
    read(i, v.data(), v.size() * 4);
    return v;
  }
  // Input i becomes output o of another graph: no copy (reading device memory on the CPU is slow, about 40 MB/s).
  void connect(size_t i, Graph& from, size_t o) {
    if (in.at(i).bytes != from.out.at(o).bytes) throw std::runtime_error("connect: sizes differ");
    LiteRtDestroyTensorBuffer(in[i].buffer);
    in[i].buffer = in_raw_[i] = from.out[o].buffer;
    CV_CHECK(LiteRtDuplicateTensorBuffer(in[i].buffer));
  }
  void run() {
    std::unique_lock<std::mutex> lock;
    if (device_ == Device::kGpu) lock = std::unique_lock<std::mutex>(env_->gpu_mutex);
    CV_CHECK(LiteRtRunCompiledModel(compiled_, 0, in_raw_.size(), in_raw_.data(), out_raw_.size(), out_raw_.data()));
  }

  std::vector<Tensor> in, out;
  static inline std::string gpu_options = "precision = 2";  // fp32: the vocoder overflows fp16 (1 / alpha of its Snake activations)

 private:
  // LiteRT's option builders (Lrt*Options) aren't exported by libLiteRt.so; what they pass on is TOML
  static void add(LiteRtOptions options, const char* id, const std::string& toml) {
    LiteRtOpaqueOptions o;
    CV_CHECK(LiteRtCreateOpaqueOptions(id, strdup(toml.c_str()), free, &o));
    CV_CHECK(LiteRtAddOpaqueOptions(options, o));
  }
  static Tensor make(Env& env, const char* name, LiteRtTensor t, LiteRtTensorBufferRequirements r) {
    Tensor x;
    x.name = name;
    LiteRtRankedTensorType type;
    CV_CHECK(LiteRtGetRankedTensorType(t, &type));
    CV_CHECK(LiteRtCreateManagedTensorBufferFromRequirements(env.env, &type, r, &x.buffer));
    CV_CHECK(LiteRtGetTensorBufferPackedSize(x.buffer, &x.bytes));
    return x;
  }

  Env* env_ = nullptr;
  Device device_ = Device::kCpu;
  LiteRtModel model_ = nullptr;
  LiteRtCompiledModel compiled_ = nullptr;
  std::vector<LiteRtTensorBuffer> in_raw_, out_raw_;
};

}  // namespace cv
