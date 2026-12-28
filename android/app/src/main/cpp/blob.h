// Model files: a directory (tests) or uncompressed assets inside the APK, never copied.
#pragma once

#include <sys/mman.h>
#include <unistd.h>

#include <functional>
#include <stdexcept>
#include <string>

namespace cv {

struct Blob {
  int fd = -1;
  off_t offset = 0;
  size_t size = 0;
};
using Files = std::function<Blob(const std::string&)>;  // throws if missing; the fd stays open

class Mapped {
 public:
  explicit Mapped(const Blob& b) {
    off_t page = sysconf(_SC_PAGESIZE), start = b.offset / page * page;
    skip_ = b.offset - start;
    length_ = b.size + skip_;
    base_ = static_cast<char*>(mmap(nullptr, length_, PROT_READ, MAP_PRIVATE, b.fd, start));
    if (base_ == MAP_FAILED) throw std::runtime_error("mmap");
    size = b.size;
  }
  ~Mapped() { munmap(base_, length_); }
  Mapped(const Mapped&) = delete;
  template <class T>
  const T* at(size_t byte) const {
    return reinterpret_cast<const T*>(base_ + skip_ + byte);
  }
  size_t size;

 private:
  char* base_;
  size_t skip_, length_;
};

}  // namespace cv
