#!/usr/bin/env bash
# 归档所有实验可执行文件的 SASS 到 sass/（入 git，便于跨架构/跨版本对比）。
# 对 latency_pointer_chase 额外做 cache-op 检查：
# 确认编译器没有把 ld.global.ca / ld.global.cg 改成默认 LDG。
set -uo pipefail
cd "$(dirname "$0")/.." || exit

BUILD_DIR="${1:-build}"
mkdir -p sass
found=0

while IFS= read -r -d '' exe; do
  name=$(basename "$exe")
  out="sass/${name}.sass"
  if cuobjdump -sass "$exe" > "$out" 2>/dev/null; then
    found=1
    echo "[sass] $out ($(wc -l < "$out") 行)"
    if [[ "$name" == "latency_pointer_chase" ]]; then
      echo "  LDG cache-op 统计（应只有 CA 与 CG 变体，没有裸 LDG.E）："
      grep -oE 'LDG\.[A-Z0-9.]*' "$out" | sort | uniq -c | sed 's/^/    /' \
        || echo "    (没找到 LDG —— 依赖链可能被优化掉了？)"
      if grep -qE 'LDG\.E[[:space:]]' "$out"; then
        printf "  \033[33m[WARN]\033[0m 发现默认 LDG.E —— cache-op 可能被编译器改掉，结论不可信\n"
      fi
    fi
  fi
done < <(find "$BUILD_DIR" -maxdepth 2 -mindepth 2 -type f -executable -print0 2>/dev/null)

if [[ "$found" == 0 ]]; then
  echo "[sass] $BUILD_DIR 下没有可执行文件，先运行 scripts/build.sh" >&2
  exit 1
fi
echo "[sass] 完成。查看 chase 主循环: grep -B2 -A20 'LDG' sass/latency_pointer_chase.sass | less"
