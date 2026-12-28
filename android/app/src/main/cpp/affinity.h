// Which cores threads run on.
#pragma once

#include <sched.h>

namespace cv {

inline void pin(int core) {
  cpu_set_t s;
  CPU_ZERO(&s);
  CPU_SET(core, &s);
  sched_setaffinity(0, sizeof s, &s);
}

// Restores the current thread's cores at the end of the scope.
class KeepAffinity {
 public:
  KeepAffinity() { sched_getaffinity(0, sizeof before_, &before_); }
  ~KeepAffinity() { sched_setaffinity(0, sizeof before_, &before_); }
  KeepAffinity(const KeepAffinity&) = delete;

 protected:
  cpu_set_t before_;
};

// Keeps this thread, and the threads it starts, off the given cores until the end of the scope. Without
// effect where the system doesn't allow it (apps in the background).
class Avoid : KeepAffinity {
 public:
  template <class Cores>
  explicit Avoid(const Cores& cores) {
    cpu_set_t s = before_;
    for (int c : cores) CPU_CLR(c, &s);
    sched_setaffinity(0, sizeof s, &s);
  }
};

}  // namespace cv
