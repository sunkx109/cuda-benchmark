# CLAUDE.md

GPU microbenchmark 学习项目：通过可控实验逆向/验证 NVIDIA GPU 微架构细节（超越 whitepaper 级别）。
学习路线与方法论的完整版在 `docs/roadmap.md`（新增实验主题前先看它的实验地图）。

## 结构

- `common/harness.cuh` — 公共基础设施（CUDA_CHECK、DeviceInfo、EventTimer、CsvWriter、DeviceBuffer）
- `<topic>/` — 每个主题目录放实验 `.cu` + 自己的 `NOTES.md`（预测 vs 实测）
- `scripts/` — check_env / lock_clocks / build / dump_sass / plot
- `sass/` 归档 SASS（入 git）；`results/` 数据（gitignore）

## 构建与运行

- 构建：`scripts/build.sh`（自动检测 compute capability；无 GPU 时回退 all-major）
- 运行任何实验**之前**：`scripts/lock_clocks.sh`；运行**之后**：`scripts/dump_sass.sh`

## 实验编写纪律（新增实验时必须遵守）

1. 关键指令序列用 inline PTX 或 intrinsic 固定；计算结果必须经 sink/假依赖"消费"，防死代码消除。
2. 每个实验配 NOTES.md：先写预测值（含出处），实测后对比，差异即学习点。
3. 延迟实验 = 依赖链 + 最少 warp；吞吐实验 = 大量独立操作 + 足够并发。两者不可混测。
4. 计时同时给 cycles（clock64）与 ns（CUDA event），用有效频率交叉验证锁频是否生效。
5. 新增可执行文件加到对应目录的 CMakeLists.txt；SASS 归档到 `sass/` 入 git。
