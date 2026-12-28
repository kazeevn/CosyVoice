// adb tool: graph_bench LIB_DIR tpu|gpu|cpu MODEL.tflite [RUNS] [THREADS] [IO_DIR]
// With IO_DIR: inputs from IO_DIR/in<i>.bin, outputs to IO_DIR/out<i>.bin.
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <iterator>

#include "graph.h"

int main(int argc, char** argv) try {
  if (argc < 4) return 2;
  std::string d = argv[2], io = argc > 6 ? argv[6] : "";
  int runs = argc > 4 ? atoi(argv[4]) : 10, threads = argc > 5 ? atoi(argv[5]) : 4;
  if (const char* o = getenv("GPU_OPTIONS")) {  // TOML lines separated by ;
    cv::Graph::gpu_options = o;
    for (char& c : cv::Graph::gpu_options) c = c == ';' ? '\n' : c;
  }
  double t0 = cv::now_ms();
  cv::Env env(argv[1]);
  cv::Blob file{open(argv[3], O_RDONLY), 0, 0};
  struct stat st;
  if (file.fd < 0 || fstat(file.fd, &st)) throw std::runtime_error("cannot open");
  file.size = st.st_size;
  cv::Graph g(env, file, d == "tpu" ? cv::Device::kTpu : d == "gpu" ? cv::Device::kGpu : cv::Device::kCpu, threads);
  double load = cv::now_ms() - t0;
  for (size_t i = 0; i < g.in.size(); ++i) {
    std::vector<char> v(g.in[i].bytes);
    if (!io.empty()) {
      std::ifstream f(io + "/in" + std::to_string(i) + ".bin", std::ios::binary);
      v.assign(std::istreambuf_iterator<char>(f), {});
      if (v.size() != g.in[i].bytes) throw std::runtime_error(g.in[i].name + ": " + std::to_string(v.size()) + " B given, " + std::to_string(g.in[i].bytes) + " needed");
    } else {
      auto* f = reinterpret_cast<float*>(v.data());
      for (size_t k = 0; k < v.size() / 4; ++k) f[k] = 0.1f * static_cast<float>(static_cast<int>(k * 7919 % 21) - 10);
    }
    g.write(i, v.data(), v.size());
  }
  std::vector<double> t;
  for (int r = 0; r < runs; ++r) {
    double a = cv::now_ms();
    g.run();
    g.read(0);
    t.push_back(cv::now_ms() - a);
  }
  if (!io.empty())
    for (size_t i = 0; i < g.out.size(); ++i) {
      auto v = g.read(i);
      std::ofstream(io + "/out" + std::to_string(i) + ".bin", std::ios::binary).write(reinterpret_cast<char*>(v.data()), v.size() * 4);
    }
  double first = t[0];
  std::sort(t.begin(), t.end());
  printf("\n%s %s: load %.0f ms, first %.1f, median %.1f, min %.1f ms\n", d.c_str(), strrchr(argv[3], '/') + 1, load, first, t[t.size() / 2], t[0]);
  fflush(stdout);
  _exit(0);
} catch (const std::exception& e) {
  printf("FAILED %s: %s\n", argv[3], e.what());
  fflush(stdout);
  _exit(1);
}
