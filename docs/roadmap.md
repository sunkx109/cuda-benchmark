# GPU 微架构学习路线图

> 定位：超越 whitepaper 的"声明级"知识，通过 microbenchmark 实证地理解 NVIDIA GPU 微架构。
> 用法：按 Phase 顺序推进；每个实验遵循 **先预测 → 再实测 → 差异即学习点** 的闭环。

---

## 0. 总纲：为什么是 microbenchmark，以及它的边界

NVIDIA whitepaper 只告诉你"有什么"（有 L2、有 tensor core），从不公开延迟数值、
缓存替换策略、调度器行为、bank 结构、发射宽度、数据通路。这些**微架构细节只能靠实测反推**，
而学术界逆向 GPU 架构的标准方法就是 microbenchmark，有一条完整的论文谱系：

| 工作 | 贡献 |
|---|---|
| Wong et al. 2010 | 谱系起点，逆向 GT200 内存层次 |
| **Mei & Chu, TPDS 2017** | pointer-chase 测 cache/TLB 结构的标准方法，**方法学起点，精读** |
| Jia et al. 2018/2019 | Volta / Turing 逐代逆向范本（L1/smem 统一、sector 行为） |
| Sun et al. 2022 | Ampere 指令级分析（instruction-level analysis）范本 |
| Luo et al. 2024 | Hopper 逆向：TMA、DSMEM、wgmma |
| Fasi et al. 2021 | tensor core 数值行为（累加精度、截断时机）测试方法 |
| Markidis et al. 2018 | tensor core 可编程性与精度的早期工作 |

### 边界：microbenchmark 告诉你 what，不告诉你 why

测出来的数是**观测**，机制是**推断**，同一个观测可能有多种机制解释。所以必须形成闭环：

| 手段 | 角色 |
|---|---|
| microbenchmark | 实验物理：产生观测 |
| whitepaper / PTX ISA | 教科书：给出"官方声明了什么" |
| SASS（cuobjdump/nvdisasm） | 验证编译产物与实验假设一致（第一原则） |
| CUTLASS 源码（`include/cute/arch/`） | mma/copy atom 即硬件数据布局的规范描述 |
| NVIDIA 专利 | 调度器、tensor core 布局等机制细节大量藏在专利里 |
| Nsight Compute counters | 交叉验证：counter 是官方想让你看的，实测是你真实观测的，对上才算确认 |
| Accel-Sim / GPGPU-Sim | 终极手段：把推断的机制建模，看能否复现观测 |

---

## 1. 方法学：测量纪律（动手前先内化）

1. **永远核对 SASS。** 编译器会死代码消除、常量折叠、改变 cache-op、重排指令。
   关键指令序列用 inline PTX 固定；结果必须经 sink/假依赖"消费"。
   没查 SASS 的结论一律不可信。（`scripts/dump_sass.sh`）
2. **锁频率。** boost 波动直接污染数据（`scripts/lock_clocks.sh`）。
   实验内用 clock64 的 cycles 对 CUDA event 的 ns 反推有效频率，交叉验证锁频是否生效。
3. **延迟与吞吐是两种实验，不可混测。**
   - 延迟：dependent chain + 最少 warp（排除排队效应）
   - 吞吐：大量独立操作 + 足够并发
   - 桥梁是 Little's law：**带宽 = 并发度 / 延迟**。两类实验的数据必须能互相解释。
4. **预热。** 首次访问包含 TLB miss、lazy allocation、icache miss、时钟爬升。
   至少 warm-up 一遍再计时。
5. **控制干扰源。** 其他计算进程、MPS、MIG、vGPU、ECC 都会改变观测（`scripts/check_env.sh`）。
6. **统计学意识。** 多次重复、看分布而不是单次值；对意外好/坏的数据保持怀疑。

> 已知待办：`dump_sass.sh` 的 cache-op 检查逻辑是按老格式（`LDG.E.CA/CG`）写的，
> 新架构 SASS 打印为 `LDG.E.STRONG.GPU` + `desc[UR]` 策略描述符编码，检查规则需要重写。
> （首次上机时先人工核对一次 chase kernel 的两种实例化是否产生了不同的 load 指令/描述符。）

---

## 2. 实验地图

每个主题对应仓库一个目录。条目格式：`实验 → 能揭示什么`。

### 2.1 内存层次（`memory/`）— 最成熟，先从这里入手

- [x] pointer-chase 延迟曲线（已实现 `latency_pointer_chase.cu`，待上机）→ 一次扫描暴露 L1/L2/DRAM 的**延迟**（平台）与**容量**（拐点）；CA/CG 对比暴露 L1 存在性
- [ ] stride 扫描（32B/64B/128B/256B）→ cache line 大小、sector 结构（128B line = 4×32B sector 的实证）
- [ ] 带宽扫描（独立 load + 足量 warp）→ 各级带宽；与延迟数据用 Little's law 闭环
- [ ] 相联度与替换策略（Mei & Chu 的 stride×size 方阵法）→ cache 组织方式、LRU/FIFO 倾向
- [ ] TLB 实验（超大 buffer + 大 stride）→ TLB 级数、各级容量、页大小（cudaMalloc 大块通常 2MB 大页）
- [ ] L2 分区（A100/H100）→ 近/远分区延迟差，两个台阶即分区证据；分区感知的数据放置
- [ ] carveout 对比（`cudaFuncAttributePreferredSharedMemoryCarveout`）→ 统一 L1/smem 缓存的划分策略
- [ ] persisting L2 / access policy window（Ampere+）→ L2 预留机制的实际效果
- [ ] `ld.global.nc`（只读路径）→ 纹理/LRO 路径与普通路径的行为差异

### 2.2 SM 微架构（`sm/`）

- [ ] 指令延迟/吞吐表（FFMA/IMAD/FADD/FMUL/LOP3/SHF/MUFU/I2F/F2I…）→ 各执行 pipe 的数量与发射率；对照 Programming Guide 的 arithmetic throughput 表
- [ ] scheduler 验证 → 4 scheduler/SM、每 cycle 单发射、IPC 上限；理解 Volta+ 为什么取消 dual issue
- [ ] ILP↔TLP 互换实验（1 warp×4 ILP vs 4 warp×1 ILP）→ 调度端口与发射限制
- [ ] 寄存器文件 bank conflict（3 操作数同 bank 的 FFMA 序列）→ Volta+ 移除 .reuse cache 后的寄存器端口结构
- [ ] stall 归因（long_scoreboard/short_scoreboard/wait/not_selected…）→ 与 Nsight Compute warp state 逐项对照
- [ ] 分支开销与重构收敛（divergence + reconvergence，SASS 中 SSY/BSSY 可观察）

### 2.3 Shared Memory（`smem/`）

- [ ] bank conflict 曲线（stride=1..32 扫吞吐）→ 32 bank × 4B 结构；冲突倍数
- [ ] 64/128-bit 访问 → 多相（multi-phase）访问与 broadcast 行为
- [ ] smem 延迟 vs L1 延迟（pointer-chase 的 smem 版）→ 统一缓存下两者是否同速？
- [ ] cp.async（sm_80+）→ async copy 吞吐、commit_group/wait_group 开销、对寄存器压力的影响
- [ ] TMA / mbarrier / DSMEM（sm_90+，需 Hopper）→ bulk copy 吞吐、cluster 内远程 smem 延迟/带宽

### 2.4 Tensor Core（`tensor_core/`）— 算子工程师收益最大的一块

- [ ] mma.sync 吞吐曲线（fp16/bf16/tf32/int8/fp8，各 shape）→ 打满 tensor core 所需的 ILP 与 warp 数
- [ ] fragment layout 逆向（特殊值输入/输出反推 寄存器↔矩阵元素 映射）→ 与 PTX 文档对照验证
- [ ] 数值行为（Fasi et al. 方法）→ 累加是否真 fp32？分块累加？RZ vs RN？TF32 截断时机？
- [ ] ldmatrix 吞吐（x1/x2/x4、转置模式）
- [ ] wgmma（sm_90a）→ async 语义、smem descriptor 与 swizzle 模式、与 mma.sync 吞吐差
- [ ] sparse mma（2:4）→ 稀疏加速是否真翻倍

### 2.5 调度与并发（`scheduling/`）

- [ ] 空 kernel launch 延迟 + grid 大小扫描 → launch 开销、GigaThread 引擎的 block 分发吞吐
- [ ] barrier 开销（__syncthreads / named barrier / cluster barrier）→ 同步成本随规模的变化
- [ ] 全局原子（同地址 vs 不同地址 red.global.add）→ L2 原子单元吞吐、竞争串行化曲线
- [ ] occupancy 与延迟隐藏（固定计算量扫 resident warps）→ "打满带宽/算力需要多少并发"的定量答案
- [ ] 功耗墙行为（长时间大 kernel 监测时钟）→ 锁频之外的真实世界

---

## 3. 分阶段路线（含验收标准）

| Phase | 内容 | 验收标准（能不看资料做到） |
|---|---|---|
| **P0** | 环境 + harness | `check_env.sh` 全绿、锁频生效、harness 编译运行 |
| **P1** | 内存层次 | 画出自己卡的延迟-容量曲线，标出所有平台/拐点并逐个解释；带宽与延迟数据符合 Little's law |
| **P2** | SM 微架构 | 产出自己卡的指令延迟/吞吐表；解释 IPC 上限与 stall 分布 |
| **P3** | shared memory | 画出 bank conflict 曲线并解释多相行为；cp.async 数据能指导 pipeline 设计 |
| **P4** | tensor core | 产出 mma 吞吐曲线 + fragment layout 图 + 数值行为结论 |
| **P5** | 调度与并发 | launch/barrier/原子/occupancy 四组数据齐全 |
| **P6** | 综合大考 | 按 Simon Boehm 路线把 GEMM 从 naive 优化到 ≥80% cuBLAS，每一步优化都能归因到具体架构特性 |

P6 是毕业设计：它强迫你把 P1–P5 的所有知识用起来，是"以战代练"的最终检验。

---

## 4. 资源清单

**论文**：见第 0 节谱系表。阅读顺序建议：Mei & Chu → Jia (Volta) → Luo (Hopper) →
Sun (指令级) → Fasi (数值)。每读一篇，用本仓库复现其中 1–2 个关键实验。

**工具/代码**
- `cuobjdump` / `nvdisasm` — SASS 反汇编（配 `-lineinfo` 对照源码行号）
- Nsight Compute — counter 交叉验证（warp state、memory workload analysis）
- CUTLASS（尤其 `include/cute/arch/`）— 当硬件布局文档读
- NVBit — SASS 级动态插桩，做指令级分析
- Accel-Sim — 模拟器，验证机制推断

**博客/社区**
- Simon Boehm, *How to Write a Fast Matrix Multiplication*（siboehm.com）— P6 的教材
- CUDA MODE (gpu-mode) lecture 系列
- 中文社区（知乎 reed 的 GEMM 系列等）可作参考，质量参差，一切以英文原始论文与自己的实测为准

**其他**
- NVIDIA 专利 — tensor core 布局、scheduler 等机制细节的重要来源
- PTX ISA 文档 — cache-op、mma 语义的权威定义（"官方声明"的那一层）

---

## 5. 本仓库的实验闭环流程

```
预测（写进 <topic>/NOTES.md，含出处）
  → scripts/check_env.sh + lock_clocks.sh
  → 写实验（inline PTX 固定指令 + sink 防 DCE）
  → scripts/build.sh && 运行（结果到 results/）
  → scripts/dump_sass.sh（核对 SASS，归档到 sass/）
  → 填 NOTES.md 的"预测 vs 实测"表，解释差异
  → 差异无法解释？→ 查专利/论文/Nsight counter，或设计新实验
```

编写纪律详见根目录 `CLAUDE.md`。
