#!/bin/bash
# 编译引擎：需要 Xcode 命令行工具和 `brew install llama.cpp`
set -euo pipefail
cd "$(dirname "$0")"; P=$(brew --prefix)
clang++ -std=c++17 -O3 -fobjc-arc -mcpu=native engine.mm -Ithird_party -isystem "$P/include" -L"$P/lib" \
  -lllama -lggml -lggml-base -Wl,-rpath,"$P/lib" \
  -framework Foundation -framework CoreML -framework CoreVideo -framework Security -framework CoreFoundation -framework CFNetwork \
  -o "${1:-translate-engine}"
