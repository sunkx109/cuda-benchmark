#!/usr/bin/env bash
# 锁定 GPU 时钟到最大值（microbenchmark 前必做，否则 boost 波动污染数据）。
# 用法: scripts/lock_clocks.sh [--reset]
set -euo pipefail

if [[ "${1:-}" == "--reset" ]]; then
  echo "[lock] 恢复时钟到默认策略"
  sudo nvidia-smi -rgc
  sudo nvidia-smi -rmc || true
  exit 0
fi

if ! nvidia-smi -L >/dev/null 2>&1; then
  echo "[lock] nvidia-smi 无法连接驱动，先跑 scripts/check_env.sh 排查" >&2
  exit 1
fi

SM_MAX=$(nvidia-smi --query-gpu=clocks.max.sm --format=csv,noheader,nounits | head -1 | tr -d ' ')
MEM_MAX=$(nvidia-smi --query-gpu=clocks.max.mem --format=csv,noheader,nounits | head -1 | tr -d ' ')

echo "[lock] 锁定 SM 时钟到 ${SM_MAX} MHz，显存时钟到 ${MEM_MAX} MHz（需要 sudo）"
sudo nvidia-smi -pm 1
sudo nvidia-smi -lgc "${SM_MAX},${SM_MAX}"
sudo nvidia-smi -lmc "${MEM_MAX},${MEM_MAX}" \
  || echo "[lock] 显存时钟锁定不支持/失败（一般可忽略，MEM 时钟通常恒定）"
echo "[lock] 完成。恢复默认: scripts/lock_clocks.sh --reset"
