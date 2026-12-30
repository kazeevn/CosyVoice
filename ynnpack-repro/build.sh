#!/usr/bin/env bash
# Cross-compiles bench.cpp for Android arm64-v8a against work/litert.
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -f work/litert/lib/libLiteRt.so ]; then
  echo "Run ./setup.sh first." >&2
  exit 1
fi

find_ndk() {
  for candidate in \
    "${ANDROID_NDK_HOME:-}" \
    "${ANDROID_NDK_ROOT:-}" \
    /Android/Sdk/ndk/* \
    "$HOME/Android/Sdk/ndk"/*; do
    if [ -n "$candidate" ] && [ -d "$candidate/toolchains/llvm/prebuilt" ]; then
      echo "$candidate"
    fi
  done | sort -V | tail -n 1
}

NDK="${NDK:-$(find_ndk)}"
if [ -z "$NDK" ]; then
  echo "Android NDK not found. Set ANDROID_NDK_HOME." >&2
  exit 1
fi

API="${ANDROID_API:-35}"
CXX="$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android${API}-clang++"
if [ ! -x "$CXX" ]; then
  echo "Compiler not found: $CXX" >&2
  exit 1
fi

mkdir -p work/bin
"$CXX" -std=c++20 -O3 -static-libstdc++ \
  -Iwork/litert/include \
  bench.cpp -o work/bin/ynnpack_bench \
  -Lwork/litert/lib -lLiteRt -llog -landroid

echo "Built work/bin/ynnpack_bench with $CXX"
