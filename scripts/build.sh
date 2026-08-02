#!/usr/bin/env bash
# 构建。能连上 GPU 时按第一张卡的 compute capability 编译；
# 连不上时用 all-major（无 GPU 也能编译，产物可在任何 sm_75+ 卡上运行）。
set -euo pipefail
cd "$(dirname "$0")/.."

BUILD_DIR=${BUILD_DIR:-build}

if command -v nvidia-smi >/dev/null && nvidia-smi -L >/dev/null 2>&1; then
  CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '. ')
  echo "[build] 检测到 compute capability ${CC}（取第一张卡；多卡异构请手动指定）"
  ARCH_FLAG="-DCMAKE_CUDA_ARCHITECTURES=${CC}"
else
  echo "[build] nvidia-smi 不可用，使用 all-major 编译（仅编译，不能运行）"
  ARCH_FLAG="-DCMAKE_CUDA_ARCHITECTURES=all-major"
fi

cmake -S . -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release $ARCH_FLAG
cmake --build "$BUILD_DIR" -j"$(nproc)"
echo "[build] 完成，可执行文件在 $BUILD_DIR/<topic>/ 下"
