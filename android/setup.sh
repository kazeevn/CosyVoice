#!/bin/bash
# Fetches the pinned native dependencies into android/third_party.
set -euo pipefail
cd "$(dirname "$0")"
LLAMA=v1.2.0
LITERT=2.5.0
mkdir -p third_party && cd third_party
if [ ! -d llama.cpp ]; then
  git clone -q --depth 1 -b $LLAMA -c advice.detachedHead=false https://github.com/ggml-org/llama.cpp
fi
if [ ! -d litert ]; then
  tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
  curl -sSfL -o "$tmp/sdk.zip" https://github.com/google-ai-edge/LiteRT/releases/download/v$LITERT/litert_cc_sdk.zip
  curl -sSfL -o "$tmp/litert.aar" https://dl.google.com/dl/android/maven2/com/google/ai/edge/litert/litert/$LITERT/litert-$LITERT.aar
  unzip -q "$tmp/sdk.zip" -d "$tmp/sdk" && unzip -q "$tmp/litert.aar" 'jni/arm64-v8a/*' -d "$tmp/aar"
  # only the C headers and the library to link against; the APK gets its libraries from Maven
  mkdir -p "$tmp/out/include/litert/build_common" "$tmp/out/lib"
  (cd "$tmp/sdk/litert_cc_sdk" && find litert/c -name '*.h' -exec cp --parents {} "$tmp/out/include" \;)
  printf '#pragma once\n' > "$tmp/out/include/litert/build_common/build_config.h"
  cp "$tmp/aar/jni/arm64-v8a/libLiteRt.so" "$tmp/out/lib/"
  mv "$tmp/out" litert
fi
echo "third_party: llama.cpp $LLAMA, LiteRT $LITERT"
