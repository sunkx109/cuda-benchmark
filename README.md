# cuda-benchmark

通过 microbenchmark 逆向/验证 GPU 微架构细节的学习项目。
Whitepaper 只给"声明级"信息；这里的每个实验都按 **先预测、再实测、差异即学习点** 的方式组织。

> **学习路线总纲见 [`docs/roadmap.md`](docs/roadmap.md)** —— 方法论、实验地图、分阶段路线（含验收标准）、资源清单。
> **Microbenchmark 参考手册见 [`docs/microbenchmark-reference.md`](docs/microbenchmark-reference.md)** —— 测什么/影响什么/怎么测（按 GPU 代际 + 微架构子系统组织）。

## 目录结构

```
common/        公共 harness（CUDA_CHECK / 设备信息 / event 计时 / CSV）
memory/        内存层次：延迟、带宽、TLB、cache 结构（已含 pointer-chase 延迟实验）
sm/            SM 微架构：指令延迟/吞吐、scheduler、寄存器文件（规划中）
smem/          shared memory：bank conflict、cp.async、TMA/DSMEM（规划中）
tensor_core/   tensor core：吞吐曲线、fragment layout、数值行为（规划中）
scheduling/    占用/调度：barrier、launch 开销、原子（规划中）
scripts/       环境检查、锁频、构建、SASS 归档、画图
sass/          归档的 SASS 反汇编（入 git，便于跨架构对比）
results/       CSV 与图（git 忽略）
```

## Quickstart

```bash
# 0. 环境检查（GPU 可达性、时钟、降速原因、干扰进程）
scripts/check_env.sh
# 1. 锁频（需要 sudo；恢复用 --reset）
scripts/lock_clocks.sh
# 2. 构建（自动检测 compute capability；无 GPU 时用 all-major 也能编译）
scripts/build.sh
# 3. 第一个实验：内存层次延迟曲线（一次扫描同时暴露 L1/L2/DRAM 延迟与容量）
build/memory/latency_pointer_chase --out results/latency.csv
# 4. 画图
python3 scripts/plot_latency.py results/latency.csv
# 5. 归档并检查 SASS（每个实验的必经步骤！）
scripts/dump_sass.sh
```

然后打开 `memory/NOTES.md`，把实测值填进"预测 vs 实测"表格。

## 方法学三原则

1. **永远核对 SASS** —— 编译器会死代码消除/常量折叠/改 cache-op；没查 SASS 的结论不可信。
2. **锁频率** —— boost 波动直接污染延迟/吞吐数据（实验会用 clock64 与 wall clock 交叉验证）。
3. **延迟与吞吐分开测** —— 延迟用依赖链 + 最少 warp；吞吐用大量独立操作 + 足够并发（Little's law：带宽 = 并发度 / 延迟）。

## 参考文献

- Mei & Chu, *Dissecting GPU Memory Hierarchy through Microbenchmarking*, TPDS 2017
- Jia et al., *Dissecting the NVIDIA Volta/Turing GPU Architecture via Microbenchmarking*, 2018/2019
- Sun et al., *Demystifying the Nvidia Ampere Architecture through Microbenchmarking and Instruction-level Analysis*, 2022
- Luo et al., *Benchmarking and Dissecting the Nvidia Hopper GPU Architecture*, 2024
- Fasi et al., *Numerical behavior of NVIDIA tensor cores*, 2021
