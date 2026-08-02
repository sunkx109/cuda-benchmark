#!/usr/bin/env bash
# 环境检查：跑任何 microbenchmark 之前先过一遍。
set -uo pipefail

ok()   { printf "  [\033[32mOK\033[0m] %s\n" "$1"; }
warn() { printf "  [\033[33mWARN\033[0m] %s\n" "$1"; }
err()  { printf "  [\033[31mFAIL\033[0m] %s\n" "$1"; }

echo "== 1. driver / GPU 可达性 =="
if ! out=$(nvidia-smi -L 2>&1); then
  err "nvidia-smi 无法连接驱动："
  echo "$out" | sed 's/^/      /'
  cat <<'EOF'
      排查建议：
        - 物理机：lsmod | grep nvidia；sudo dmesg | grep -i nvrm；必要时重新加载驱动
        - 容器：确认启动参数含 --gpus all（或等价 device 透传），
          且 NVIDIA_DRIVER_CAPABILITIES 包含 compute,utility
        - WSL：确认 Windows 侧驱动正常
EOF
  exit 1
fi
echo "$out" | sed 's/^/  /'

echo "== 2. GPU 基本信息 =="
nvidia-smi --query-gpu=index,name,compute_cap,driver_version,memory.total,persistence_mode,ecc.mode.current,mig.mode.current \
  --format=csv | sed 's/^/  /'

echo "== 3. 时钟状态（microbenchmark 的关键） =="
cur=$(nvidia-smi --query-gpu=clocks.sm --format=csv,noheader,nounits | head -1 | tr -d ' ')
max=$(nvidia-smi --query-gpu=clocks.max.sm --format=csv,noheader,nounits | head -1 | tr -d ' ')
mem=$(nvidia-smi --query-gpu=clocks.mem --format=csv,noheader,nounits | head -1 | tr -d ' ')
memmax=$(nvidia-smi --query-gpu=clocks.max.mem --format=csv,noheader,nounits | head -1 | tr -d ' ')
echo "  SM  clock: ${cur} MHz (max ${max}) | MEM clock: ${mem} MHz (max ${memmax})"
if [[ "$cur" != "$max" ]]; then
  warn "SM 时钟不在最大值，boost 波动会污染数据 → 跑 scripts/lock_clocks.sh"
else
  ok "SM 时钟处于最大值（仍建议锁定防波动）"
fi

if nvidia-smi -q -d PERFORMANCE 2>/dev/null | grep -q "Clocks Event Reasons"; then
  reasons=$(nvidia-smi -q -d PERFORMANCE | sed -n '/Clocks Event Reasons/,/^$/p' \
            | grep -E ':\s+Active' || true)
  if [[ -n "$reasons" ]]; then
    warn "存在降速原因："
    echo "$reasons" | sed 's/^/      /'
  else
    ok "无降速（throttle）原因"
  fi
fi

echo "== 4. 干扰源 =="
if nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null | grep -q .; then
  warn "有其他进程在用 GPU："
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader | sed 's/^/      /'
else
  ok "GPU 无其他计算进程"
fi

echo "== 5. 工具链 =="
printf "  nvcc      : %s\n" "$(nvcc --version 2>/dev/null | grep release || echo '未找到')"
printf "  cmake     : %s\n" "$(cmake --version 2>/dev/null | head -1 || echo '未找到')"
printf "  cuobjdump : %s\n" "$(command -v cuobjdump || echo '未找到')"
