#!/usr/bin/env bash
# Fetches LiteRT 2.5.0 (with YNNPACK linked) and the LiteRT C SDK headers into work/litert/.
set -euo pipefail
cd "$(dirname "$0")"

LITERT_VERSION="${LITERT_VERSION:-2.5.0}"
OUT="work/litert"
if [ -f "$OUT/lib/libLiteRt.so" ] && [ -f "$OUT/include/litert/c/litert_compiled_model.h" ]; then
  echo "LiteRT $LITERT_VERSION already present in $OUT"
  exit 0
fi

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

echo "Downloading LiteRT C SDK v$LITERT_VERSION..."
curl -sSfL -o "$tmp/sdk.zip" \
  "https://github.com/google-ai-edge/LiteRT/releases/download/v${LITERT_VERSION}/litert_cc_sdk.zip"

echo "Downloading litert-ynnpack-$LITERT_VERSION.aar..."
curl -sSfL -o "$tmp/litert-ynnpack.aar" \
  "https://dl.google.com/dl/android/maven2/com/google/ai/edge/litert/litert-ynnpack/${LITERT_VERSION}/litert-ynnpack-${LITERT_VERSION}.aar"

unzip -q "$tmp/sdk.zip" -d "$tmp/sdk"
unzip -q "$tmp/litert-ynnpack.aar" 'jni/arm64-v8a/*' -d "$tmp/aar"

mkdir -p "$tmp/out/include/litert/build_common" "$tmp/out/lib"
(cd "$tmp/sdk/litert_cc_sdk" && find litert/c -name '*.h' -exec cp --parents {} "$tmp/out/include" \;)
cat <<'EOF' > "$tmp/out/include/litert/build_common/build_config.h"
#pragma once
#define LITERT_BUILD_CONFIG_DISABLE_GPU 0
#define LITERT_BUILD_CONFIG_DISABLE_NPU 0
EOF
cp "$tmp/aar/jni/arm64-v8a/libLiteRt.so" "$tmp/out/lib/"

mkdir -p work
rm -rf "$OUT"
mv "$tmp/out" "$OUT"
echo "Ready: $OUT (LiteRT $LITERT_VERSION with YNNPACK)"
