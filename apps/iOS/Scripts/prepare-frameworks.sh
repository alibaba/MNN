#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 1 || ! -f "$1" ]]; then
    echo "Usage: $0 /path/to/arm64-device/sherpa-mnn.a" >&2
    exit 1
fi
speech_lib="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
root="$(cd "$(dirname "$0")/../../.." && pwd)"
core="$root/apps/iOS/MNNChatCore"
vendor="$core/Vendor"
build="$vendor/build"
includes="$core/Sources/CMNNInference/provisioned-include"
speech_header="$root/apps/frameworks/sherpa-mnn/sherpa-mnn/c-api/c-api.h"

cmake -S "$root" -B "$build" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_TOOLCHAIN_FILE="$root/cmake/ios.toolchain.cmake" \
    -DARCHS=arm64 -DENABLE_BITCODE=0 -DMNN_AAPL_FMWK=ON -DMNN_SEP_BUILD=OFF \
    -DMNN_BUILD_SHARED_LIBS=OFF -DMNN_USE_THREAD_POOL=OFF -DMNN_ARM82=ON \
    -DMNN_LOW_MEMORY=ON -DMNN_SUPPORT_TRANSFORMER_FUSE=ON -DMNN_BUILD_LLM=ON \
    -DMNN_EXPERT_STREAMING=ON \
    -DMNN_METAL=ON -DMNN_BUILD_DIFFUSION=ON -DMNN_OPENCL=OFF -DLLM_SUPPORT_AUDIO=ON \
    -DMNN_BUILD_AUDIO=ON -DLLM_SUPPORT_VISION=ON -DMNN_BUILD_OPENCV=ON \
    -DMNN_IMGCODECS=ON -DMNN_BUILD_LLM_OMNI=ON -DMNN_BUILD_TOOLS=OFF -DMNN_LLM_BUILD_DEMO=OFF
cmake --build "$build" --config Release --target MNN --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-$(sysctl -n hw.logicalcpu)}"

mkdir -p "$vendor/public" "$vendor/shared" "$includes/MNN" "$includes/sherpa-mnn/c-api"
staging="$(mktemp -d "$vendor/.stage.XXXXXX")"
trap 'rm -rf "$staging"' EXIT
xcodebuild -create-xcframework -framework "$build/MNN.framework" -output "$staging/MNN.xcframework"
xcodebuild -create-xcframework -library "$speech_lib" -output "$staging/SherpaMNN.xcframework"
rsync -a --delete "$staging/MNN.xcframework/" "$vendor/public/MNN.xcframework/"
rsync -a --delete "$staging/SherpaMNN.xcframework/" "$vendor/shared/SherpaMNN.xcframework/"
rsync -a --delete "$build/MNN.framework/Headers/" "$includes/MNN/"
cp "$speech_header" "$includes/sherpa-mnn/c-api/"
