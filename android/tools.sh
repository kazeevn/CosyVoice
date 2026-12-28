#!/bin/bash
# Builds the test tools and pushes them to the phone (/data/local/tmp/cv3/lib).
set -euo pipefail
export ANDROID_SERIAL=${ANDROID_SERIAL:-$(adb devices -l | awk "/model:Pixel_8a/{print \$1; exit}")}
cd "$(dirname "$0")"
SDK=${ANDROID_HOME:-$HOME/Android/Sdk}
CMAKE=$(ls -d "$SDK"/cmake/*/bin | sort -V | tail -1); NDK=$(ls -d "$SDK"/ndk/* | sort -V | tail -1)
"$CMAKE/cmake" -S app/src/main/cpp -B work/tools -G Ninja -DCMAKE_MAKE_PROGRAM="$CMAKE/ninja" -DCV_TOOLS=ON -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake" -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=latest > work/tools.cfg.log 2>&1 || { tail -20 work/tools.cfg.log; exit 1; }
nice ninja -j8 -C work/tools cv_cli graph_bench 2>&1 | grep -E 'error|warning: unused|FAILED|undefined|note:' | head -40 || true
"$NDK"/toolchains/llvm/prebuilt/linux-x86_64/bin/llvm-strip work/tools/cv_cli work/tools/graph_bench
adb shell mkdir -p /data/local/tmp/cv3/lib /data/local/tmp/cv3/cache
adb push -q work/tools/cv_cli work/tools/graph_bench third_party/litert/lib/libLiteRt.so /data/local/tmp/cv3/lib/
