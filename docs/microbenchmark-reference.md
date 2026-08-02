# GPU Microbenchmark 测量清单与方法论

> 综合 8 篇核心论文 + 本仓库实验地图，回答三个问题：
> 1. **测什么** —— 按 GPU 代际与微架构子系统组织的参数清单
> 2. **影响什么** —— 每个参数与 kernel 性能优化的因果关系
> 3. **怎么测** —— 通用方法论工具箱，每种技术的适用场景与陷阱
>
> 与 `roadmap.md` 的关系：roadmap 按学习阶段组织，本文按"参数→影响→方法"纵向组织，可互为交叉索引。

---

## 1. 测量清单：按微架构子系统

### 1.1 内存层次（Memory Hierarchy）

这是 microbenchmark 最成熟的方向，也是 P1 的起点。

| 参数 | 含义 | 论文来源 | 影响什么 |
|------|------|----------|----------|
| **L1 缓存容量** | 每 SM 的 L1 数据缓存大小 | [Wong], [Mei], [Jia-V], [Jia-T] | 决定 tile/fragment 能否驻留 L1；决定 register spill 的代价 |
| **L1 缓存延迟** | L1 hit 的时钟周期 | 同上 | 计算 occupancy 与 ILP 的盈亏平衡点 |
| **L1 缓存行大小** | 一次 L1 load 带回多少字节 | [Mei], [Jia-V] | 影响 stride access 的带宽效率；决定 coalescing 边界 |
| **L1 sector 结构** | 缓存行是否分 sector（如 128B = 4×32B） | [Jia-V], [Jia-T] | 部分命中/缺失的粒度；未合并访问的浪费程度 |
| **L1 相联度** | 每个 cache set 有多少 way | [Mei], [Wong] | 决定 conflict miss 的触发条件；影响 tiling 策略的 stride 选择 |
| **L1 替换策略** | LRU / FIFO / 非 LRU 的概率行为 | [Mei] (Fermi 非 LRU!) | 非 LRU 时 warm cache 行为不可按传统模型预测 |
| **L1 带宽** | 每 SM 每 cycle 可完成的 load 数 | [Jia-V], [Jia-T] | 计算 bound 类型（memory-bound vs compute-bound） |
| **L2 缓存容量** | 芯片级共享 L2 的大小 | 所有论文 | 决定 problem size 分段阈值；block 级数据复用窗口 |
| **L2 缓存延迟** | L2 hit 的时钟周期 | 同上 | 评估 L2-resident 数据访问是否值得（vs recompute） |
| **L2 相联度/替换策略** | L2 的组织方式 | [Mei], [Wong] | 大数组 streaming access 的 cache pollution 程度 |
| **L2 分区（slice）** | L2 是否分区、近/远分区延迟差 | [Luo] (A100/H100) | 数据放置对延迟有 ~数十 cycle 的影响；NUMA 式优化 |
| **L2 persisting / access policy** | Ampere+ 可编程预留 L2 窗口 | [Luo] | 决定 persistent kernel 的 L2 驻留策略 |
| **DRAM 延迟** | 绕过所有缓存的全局内存访问延迟 | 所有论文 | baseline 延迟；决定 latency hiding 需要的最小并发度 |
| **DRAM 带宽** | 设备级 peak bandwidth | 所有论文 | 任何 memory-bound kernel 的性能天花板 |
| **L1 TLB 容量/相联度** | 虚拟→物理地址翻译的第一级缓存 | [Wong], [Mei], [Jia-V] | 大 page table walk 的代价；影响 sparse access 性能 |
| **L2 TLB 容量/相联度** | TLB 的第二级 | [Wong], [Mei] | TLB miss 导致 ~100+ cycle 的 page table walk |
| **大页支持** | cudaMalloc 是否默认 2MB 大页 | [Mei] | 大页减少 TLB miss；小问题可能无感，大问题关键 |
| **纹理/L1 缓存路径差异** | `ld.global.nc` / texture fetch 是否走不同缓存 | [Wong], [Mei] | 只读数据走纹理路径可绕过 L1 污染 |
| **统一 L1/smem 划分** | carveout 如何切分 L1 与 shared memory | [Jia-V], [Luo] | 决定 smem-heavy kernel 与 L1-heavy kernel 的取舍 |

#### 各代 GPU 内存层次关键参数速查

| 参数 | Fermi (GF100) | Kepler (GK104) | Maxwell (GM204) | Pascal (GP104) | Volta (GV100) | Turing (TU104) | Ampere (GA100) | Hopper (GH100) |
|------|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| L1 缓存 | 16/48 KB¹ | 16/32/48 KB¹ | 24 KB¹ (tex) | 24 KB¹ (tex) | 32 KB¹ (统一) | 32 KB¹ (统一) | 192 KB¹ (统一) | 256 KB¹ (统一) |
| L1 延迟 | ~24 cyc | ~28 cyc | ~26 cyc | — | ~28 cyc | ~28 cyc | ~30 cyc | — |
| L1 缓存行 | 128B | 128B | 32B(tex) | 32B(tex) | 32B (sector) | 32B (sector) | 32B (sector) | 32B (sector) |
| L2 缓存 | 768 KB | 1.5 MB | 2 MB | 4 MB | 6 MB | 5.5 MB | 40 MB | 50 MB |
| L2 延迟 | ~150 cyc | — | ~160 cyc | — | ~190 cyc | ~200 cyc | ~230 cyc | ~260 cyc |
| L2 分区 | 否 | 否 | 否 | 否 | 否 | 否 | 是（2分区）| 是 |
| DRAM 延迟 | 436 cyc | ~400 cyc | 426 cyc | — | ~450 cyc | ~450 cyc | ~405 cyc | ~400 cyc |
| L1 TLB | — | 16 KB / 4-way | — | — | 64-entry/4-way | 64-entry/4-way | — | — |
| L2 TLB | — | 非均匀集合 | — | — | — | — | — | — |

> ¹ Fermi L1 与 smem 共享 64KB 可配（16/48 或 48/16）；Kepler 同；Maxwell/Pascal 的 L1 仅服务于纹理/只读路径；Volta+ 重新统一 L1 数据缓存与 smem，但容量配比由 carveout 控制。标 "—" 表示论文中未直接测量，需自行实验补全。


### 1.2 SM 微架构（Streaming Multiprocessor Core）

| 参数 | 含义 | 论文来源 | 影响什么 |
|------|------|----------|----------|
| **指令延迟表** | 每条指令（FFMA/IMAD/FADD/LOP3/MUFU…）的执行周期数 | [Wong], [Jia-V], [Jia-T], [Sun] | 决定 ILP 需求：指令延迟 ÷ issue rate = 隐藏延迟需并发的指令数 |
| **指令吞吐表** | 每条指令每 SM 每 cycle 的发射数 | 同上 | 决定计算 bound kernel 的理论上限；往往与 Programming Guide 有出入 |
| **warp scheduler 数量** | 每 SM 几个 scheduler、每 cycle 能发射几条指令 | [Wong], [Jia-V] | 决定 IPC 上限；Volta+ 每 scheduler 单发射 |
| **dispatch unit 宽度** | 每 scheduler 每 cycle 可发射几个 warp | [Jia-V] | Kepler 双发射 → Volta 单发射的演变原因 |
| **寄存器文件容量** | 每 SM 的寄存器文件总大小（KB） | [Wong], [Jia-V], [Jia-T] | 决定 occupancy 上限；spilling 的阈值 |
| **寄存器文件 bank 结构** | 寄存器访问是否有 bank conflict | [Wong], [Jia-V], [Jia-T] | 3 操作数指令（FFMA）可能触发 bank conflict，增加延迟 |
| **warp 发射顺序** | 调度器如何选择下一个 warp（round-robin / greedy / age-based） | [Wong] | 决定 latency hiding 的效率；starvation 风险 |
| **分支发散代价** | warp 内线程 diverge 时的串行化开销 | [Wong] | 决定 data-dependent branch 的优化策略（如用 predication 替代） |
| **reconvergence 机制** | 发散 warp 如何重新汇合（stack / SIMT stack） | [Wong] | 发散后代码的 warp 利用率 |
| **SSY/BSSY 行为** | Volta+ 的分支 reconvergence 指令 | [Jia-V] | 理解复杂控制流的实际执行路径 |
| **stall 原因分布** | long_scoreboard / short_scoreboard / wait / not_selected | [Jia-V] (Nsight 对照) | 精确定位 kernel 瓶颈所在 |
| **dual issue 行为** | 单 cycle 是否可发射 2 条独立指令（Kepler 特性，Volta+ 取消） | [Jia-V] | 理解 ILP 上限的演变 |

#### 各代 GPU SM 关键参数

| 参数 | Fermi | Kepler | Maxwell | Pascal | Volta | Turing | Ampere | Hopper |
|------|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| SP/核 per SM | 32 | 192 | 128 | 128 | 64 (FP32) | 64 (FP32) | 64 (FP32) | 128 (FP32) |
| warp scheduler | 2 | 4 | 4 | 4 | 4 | 4 | 4 | 4 |
| dispatch/Scheduler | 2 (dual) | 2 (dual) | 2 (dual) | 2 (dual) | 1 | 1 | 1 | 1 |
| Reg File per SM | 128 KB | 256 KB | 256 KB | 256 KB | 256 KB | 256 KB | 256 KB | 256 KB |
| FFMA 延迟 | 24 cyc | — | — | — | 16 cyc | 16 cyc | 16 cyc | — |
| FFMA 吞吐/SM | 32/cyc | 192/cyc | 128/cyc | 128/cyc | 64/cyc | 64/cyc | 64/cyc | 128/cyc |
| SFU 延迟 | 28 cyc | — | — | — | 16 cyc | 16 cyc | 16 cyc | — |
| DP 延迟 | 48 cyc | — | — | — | 64 cyc | — | 32 cyc | — |
| 分支代价 | 18 cyc | — | — | — | — | — | — | — |

> 注意：PFMA（单精度 FMA）延迟在 Volta+ 系列维持在 16 cycles，但 Ampere 将 FP32 pipe 翻倍。Hopper 进一步增加 FP32 单元至 128/SM。
> FFMA 吞吐 = SP cores × 1 FMA/cycle (FMA 计为 2 ops)。


### 1.3 Shared Memory

| 参数 | 含义 | 论文来源 | 影响什么 |
|------|------|----------|----------|
| **bank 数量** | 每 SM 的 smem bank 数 | [Mei], [Jia-V] | 现代 GPU 均为 32 bank × 4B |
| **bank conflict 曲线** | stride=1..32 时的吞吐下降倍数 | [Mei] | 决定 smem 数据布局（padding、swizzle） |
| **64/128-bit 访问行为** | 宽访问时的 multi-phase / broadcast | [Mei], [Jia-V] | 128-bit 访问可减少 bank conflict |
| **smem 延迟** | 无冲突时的 smem 访问延迟 | [Wong], [Jia-V] | Fermi 38 cyc，Volta+ ~20 cyc（与 L1 统一后加速） |
| **smem 带宽** | 每 SM 每 cycle 的 smem 吞吐 | [Jia-V], [Mei] | 决定 smem-resident kernel 的性能上限 |
| **smem vs L1 延迟对比** | 统一缓存架构下两者延迟相同？ | [Jia-T] (Turing 不同!) | 影响 register spill vs smem spill 的取舍 |
| **cp.async 吞吐** | sm_80+ 异步拷贝的带宽与延迟 | [Luo] | 决定 async pipeline 设计的最优 stage 数 |
| **commit_group/wait_group 开销** | cp.async 同步原语的周期数 | [Luo] | async pipeline 的 latency overhead |
| **TMA (Tensor Memory Accelerator)** | sm_90+ 硬件 bulk copy 的带宽/延迟 | [Luo] | 替代 cp.async 的场景；与 cluster 协同 |
| **DSMEM (Distributed Shared Memory)** | SM-to-SM 直接访问远程 smem | [Luo] | cluster 内跨 SM 数据共享的延迟/带宽；直方图等 reduction 类算法加速 |
| **mbarrier** | sm_90+ named barrier 的创建/等待开销 | [Luo] | TMA 异步操作的同步策略 |

#### Maxwell Bank Conflict 特例

[Mei] 发现 Maxwell 在 bank conflict 下的延迟**显著优于** Kepler/Fermi——相同 stride 下 Maxwell 延迟低得多。这可能是 Maxwell 重新设计了 SMEM 访问调度，但原因未被 NVIDIA 公开确认。


### 1.4 Tensor Core

| 参数 | 含义 | 论文来源 | 影响什么 |
|------|------|----------|----------|
| **mma.sync 吞吐曲线** | 各 shape × 各 dtype 的 GFLOPS | [Sun], [Luo], [Markidis] | 决定矩阵分块大小（tile size）的选择 |
| **打满 TC 所需的 warp 数** | 峰值吞吐需要驻留多少 warp | [Sun] | 决定是否需要同时跑多个 CTA 来喂饱 TC |
| **fragment layout** | 寄存器↔矩阵元素的映射方式 | [Jia-V] (反向工程) | 影响寄存器内数据重排（shuffle/permute）策略 |
| **累加器精度** | mma 累加是 fp32 还是 fp16? | [Fasi] | 决定混合精度训练的数值稳定性 |
| **舍入模式** | RN (round-to-nearest-even) vs RZ (round-toward-zero) | [Fasi] | 影响数值收敛行为；Fasi 发现 FP16 mma 用 RN，TF32 用 RZ |
| **次正规数 (subnormal) 支持** | TC 是否支持次正规数、flush-to-zero? | [Fasi] | 小梯度可能被 flush 为零，影响训练 |
| **内部精度与截断** | 累加中间结果是否非规格化？乘法截断时机？ | [Fasi] | 不同代的 TC 数值行为不同（Volta/Turing/Ampere） |
| **非单调性问题** | 多操作数加法不归一化时可能违反单调性 | [Fasi] | 特殊场景下的数学正确性 |
| **TF32 行为** | Ampere TF32 的截断位置与精度 | [Fasi], [Sun] | TF32 是 fp32 的截断版，19-bit 尾数 vs 23-bit |
| **FP8 吞吐 (wgmma)** | Hopper FP8 wgmma 的吞吐与 shape 覆盖 | [Luo] | FP8 训练/推理的性能天花板 |
| **wgmma vs mma 吞吐对比** | warp-group mma vs warp mma | [Luo] | 理解 async wgmma 的 overhead 与 benefit |
| **sparse mma (2:4)** | 稀疏 TC 加速是否接近 2×? | [Sun], [Luo] (提及) | Ampere+ 2:4 结构化稀疏的实际收益 |
| **ldmatrix 吞吐** | 从 smem → 寄存器的矩阵加载吞吐 | [Jia-T] | 影响 TC kernel 的 data feeding pipeline |
| **Transformer Engine FP8 overhead** | FP8 cast/quantize 的时间占比 | [Luo] | 小矩阵 FP8 可能不如 FP16（量化开销 > 计算节省） |

#### 各代 Tensor Core 关键差异

| 特性 | Volta (sm_70) | Turing (sm_75) | Ampere (sm_80) | Hopper (sm_90) |
|------|:---:|:---:|:---:|:---:|
| 支持 dtype | fp16 | fp16, int8, int4, int1 | fp16, bf16, tf32, int8, int4, int1 | + fp8 (E4M3, E5M2) |
| mma shape | m8n8k4 (fp16) | + m8n8k16 | + m16n8k8, m16n8k16 | + wgmma 多种 shape |
| 累加精度 | fp16→fp32 | 同左 | 同左 + TF32→fp32 | 同左 + FP8→fp32 |
| 舍入模式 | RN (fp16) | RN | RN (fp16/bf16), RZ (tf32) | — |
| warp-group mma | 否 | 否 | 否 | 是 (wgmma) |
| 稀疏 (2:4) | 否 | 否 | 是 | 是 |
| 每 SM 峰值 (fp16) | 64 TFLOPS | 64 TFLOPS | 256 TFLOPS | 512 TFLOPS |

> [Fasi] 的关键发现：不同架构的 tensor core 数值行为**不一样**——Volta 和 Turing 用 RN 舍入，Ampere 的 TF32 用 RZ 舍入；内部累加器的待机额外位（guard bits）和归一化行为也不同。跨代迁移模型时不能假设数值结果一致。


### 1.5 指令集与编码

| 参数 | 含义 | 论文来源 | 影响什么 |
|------|------|----------|----------|
| **控制信息（control code）** | 每条 SASS 指令的 stall/predicate/reuse 等控制位 | [Jia-V], [Jia-T] | 理解调度器如何管理依赖与 stall |
| **指令编码格式** | SASS 指令的 bit 布局 | [Jia-V], [Jia-T] | 理解编译器/汇编器的约束；某些优化的指令级原因 |
| **reuse cache (.reuse flag)** | Kepler/Maxwell 的寄存器缓存机制 | [Jia-V] | Volta 移除此特性后的行为变化 |
| **uniform datapath** | Volta+ 的统一寄存器-谓词数据通路 | [Jia-V] | 谓词操作不再有独立寄存器 |
| **DPX 指令性能** | Hopper 动态规划指令的延迟/吞吐 | [Luo] | DP 算法（Smith-Waterman, Needleman-Wunsch 等）的加速评估 |
| **新操作码对照** | 每代新增 SASS 操作码列表 | [Jia-V], [Jia-T], [Luo] | 编译器优化策略的代际差异 |


### 1.6 调度与并发

| 参数 | 含义 | 论文来源 | 影响什么 |
|------|------|----------|----------|
| **空 kernel launch 延迟** | 最小 kernel 从 host launch 到执行的时间 | (待测) | CUDA Graph / 动态并行的粒度选择 |
| **GigaThread 分发吞吐** | grid 中 block 分发到 SM 的速率 | (待测) | 大量小 block 的 launch bound |
| **__syncthreads() 开销** | block 内 barrier 的周期数 | [Wong] | 细粒度同步的频率上限 |
| **warp-level barrier 行为** | `__syncwarp()` 是否有真同步？ | [Jia-V] (讨论) | Volta+ warp 内线程可独立调度，syncwarp 必须显式使用 |
| **原子操作延迟/吞吐** | 同地址 vs 不同地址的 `atomicAdd` | [Jia-V] | 高竞争原子操作的串行化代价 |
| **L2 原子单元** | 全局原子是否在 L2 完成？ | [Jia-V] | 决定原子竞争的扩展瓶颈 |
| **occupancy ↔ 延迟隐藏** | 固定计算量扫描 resident warp 数 | [Wong], [Jia-V] | 找到"打满算力/带宽到底需要多少 warp"的定量答案 |
| **功耗墙** | 长时间大 kernel 的时钟下降 | [Jia-T] (T4 降频) | 锁频只是 baseline；真实世界中功耗/温度限制更关键 |


### 1.7 代际特殊特性

| 代际 | 新增特性 | 拟测方法 | 论文 |
|------|----------|----------|------|
| **Fermi** | 可配 L1/smem 划分 (16/48 或 48/16) | carveout 对比测试 | [Mei] |
| **Kepler** | dual issue, warp shuffle, 纹理 L1 只读路径 | ILP 扫描, CA vs CG | [Mei], [Jia-V] |
| **Maxwell** | smem bank conflict 性能跃升, 独立 smem | stride 扫描 × 各代 | [Mei] |
| **Pascal** | HBM2, unified memory, 计算抢占 | 带宽基准, page fault 延迟 | [Jia-V, opcode附录] |
| **Volta** | 独立线程调度, Tensor Core, L1/smem 统一 | 每线程 PC 测试, mma throughput | [Jia-V], [Fasi], [Markidis] |
| **Turing** | RT Core, INT8/INT4/INT1 TC, 统一 L1/smem 延迟差异 | TC 多精度扫描 | [Jia-T], [Fasi] |
| **Ampere** | TF32, bf16, 2:4 sparse, L2 persisting, L2 分区, 新 TC shape | 数值行为测试, 稀疏吞吐, 近远分区延迟 | [Sun], [Fasi], [Luo] |
| **Ada** | FP8 (仅推理? ), 大 L2 | 同 Hopper 方法 | [Luo] |
| **Hopper** | FP8 wgmma, TMA, DSMEM, DPX, cluster, Transformer Engine | wgmma vs mma 吞吐, SM-to-SM 带宽 | [Luo] |

---

## 2. 测量项目 → 性能影响：因果链

### 2.1 延迟类参数

```
指令延迟 / 缓存延迟 / TLB 延迟
    ↓
需要隐藏的总延迟（以 cycles 计）
    ↓
最小并发度 = 总延迟 ÷ 每 cycle 发射率   (Little's Law)
    ↓
所需 resident warp 数（保持 SM 流水线满载）
    ↓
occupancy 需求 → 寄存器/smem 分割 → kernel 设计空间
```

**关键结论**：延迟数据单独无意义，必须与发射率（issue rate）组合才能得出并发度需求。

### 2.2 吞吐类参数

```
指令吞吐 / 缓存带宽 / DRAM 带宽
    ↓
每 SM 每 cycle 可完成的 ops / bytes
    ↓
kernel 是 compute-bound 还是 memory-bound?
    ↓
若 compute-bound → 优化算法（减少指令、换低精度）
若 memory-bound → 优化访存（tiling、coalescing、数据复用）
```

**关键结论**：吞吐数据必须用足够并发度测得（否则测到的是并发不足的瓶颈，不是硬件上限）。

### 2.3 容量类参数

```
缓存容量 / TLB 容量 / 寄存器文件容量 / smem 容量
    ↓
tile / block / 数据集能多大才不溢出当前层次的缓存
    ↓
溢出即跳变到下一层的延迟/带宽
    ↓
性能 cliff → tiling 策略必须适配容量拐点
```

**关键结论**：容量参数表现为延迟/吞吐曲线的**拐点**（knee point），而非孤立数字。

### 2.4 数值类参数

```
Tensor Core 累加器精度 / 舍入模式 / subnormal 支持
    ↓
不同 GPU 上相同 MMA 算出的数值是否一致？
    ↓
跨代部署模型 → 需要数值兼容性保证（或明确文档差异）
跨卡训练 → 需要统一的数值行为
```

**关键结论**：[Fasi] 的工作证明了不同代 TC 数值行为确实不同——不能假定"fp16 mma 到处都一样"。

---

## 3. 方法论工具箱

以下技术覆盖了论文谱系中 90% 的 microbenchmark 方法论。

### 3.1 Pointer Chase（指针追逐）

**用途**：测缓存延迟与容量、TLB 延迟与容量、缓存行大小、相联度、替换策略。

**原理**：
```
A[0] → A[next_0] → A[next_1] → ... → A[next_N-1]
```
每个元素存储下一个要访问的地址，强制 load 串行化。因为下一次 load 的地址依赖上一次 load 的结果，硬件无法预取或并行发射。

**标准实现**（Mei & Chu 方法）：
- 初始化：将数组随机打乱，构造链表。跳跃步长 stride = s × 元素大小
- 工作集大小 N = 数组元素个数 × 元素大小
- 每个元素只访问一次，记录每次 load 的 `clock64()` 值
- 结果：t_value(N, s) = 当工作集为 N、步长为 s 时的平均访问延迟

**细粒度 P-chase**（Mei & Chu 改进）：
- 用 smem 环形 buffer 记录每次 load 的时钟值（而非 CPU 端 post-process）
- 避免 CPU→GPU 数据传输瓶颈
- 可分辨单次访问级别的延迟差异

**信息提取**：
| 观察到的现象 | 揭示的参数 |
|-------------|-----------|
| 延迟曲线上的平台（plateau） | 缓存容量（平台结束的 N 值） |
| 延迟随 N 增加的跳变 | 缓存容量边界 |
| stride 增加导致延迟跳变的粒度 | 缓存行大小 |
| t_value-N 图的平台数 | 缓存相联度 |
| 内存访问模式是否有周期性 | 是否为 LRU 替换 |
| 超大 stride 下的延迟台阶 | TLB 容量与级数 |

**陷阱**：
- 编译器可能将 load 优化为 prefetch（查 SASS!）
- 必须用 `LDG.E.CA`（cache all）和 `LDG.E.CG`（cache global）分别实例化，对比确认 L1 存在性
- 预热不充分会导致首次访问包含 TLB/cache cold miss

**论文出处**：[Mei] §4, [Wong] §III

---

### 3.2 依赖链延迟测量（Dependent Chain Latency）

**用途**：测指令执行延迟（如 FFMA 是 16 还是 24 cycles）。

**原理**：
```cuda
// 串行依赖链：每条指令依赖上一条的结果
r0 = op(r0, x);  // 无法与下条并行
r0 = op(r0, x);  // 必须等上条完成
r0 = op(r0, x);
// ...
// 总时间 ÷ 链长度 = 单条指令延迟
```

**关键约束**：
- 最少 warp（1 个 warp），排除 warp 调度器轮流发射的排队效应
- 依赖链足够长（数百条指令），摊销 `clock64()` 读取开销
- 用 inline PTX 固定指令选择（防止编译器替换为不同延迟的等效指令）
- 结果必须被"消费"（sink）：写入全局内存或经假依赖传出

**线程数选择**：仅用 1 个线程（block=(1,1,1)），保证指令间存在 RAW 真依赖且无其他 warp 插入。

**论文出处**：[Sun] §IV-A, [Jia-V] §4.1, [Wong] §IV-B

---

### 3.3 吞吐测量（Throughput via Independent Operations）

**用途**：测硬件峰值指令/带宽吞吐。

**原理**：
```cuda
// 大量无依赖指令：硬件可并行发射
r0 = op(a0, b0);  // 独立
r1 = op(a1, b1);  // 独立
r2 = op(a2, b2);  // 独立
// ... (ILP 条)
// 总 ops ÷ 总时间 = 实际吞吐
```

**关键约束**：
- 足够大的 ILP（指令级并行），让硬件任意调度
- 足够多的活跃 warp，填满流水线
- 确认吞吐收敛（继续增加 warp 不再提升 = 已打满）
- 独立指令数量 >> FFMA pipe 深度 × pipe 数

**收敛判断**：吞吐 vs resident warps 曲线出现平台 = 硬件饱和。

**论文出处**：[Wong] §IV-B, [Sun] §V, [Luo] §IV

---

### 3.4 Stride 扫描

**用途**：测缓存行大小、sector 结构、bank conflict 模式。

**原理**：
- 以不同 stride 访问数组
- stride=1（连续访问）→ 带宽最大，延迟最低
- stride 增大 → 缓存行利用率下降 → 带宽降低
- stride 超过缓存行大小 → 每次访问都是 cache miss → 带宽骤降

**关键参数空间**：
- stride ∈ {4B, 8B, 16B, 32B, 64B, 128B, 256B, 512B, 1KB, 2KB, ...}
- 工作集大小从 L1 容量级到 DRAM 级
- 读/写分开测

**信息提取**：带宽骤降点的 stride = 缓存行大小（或 sector 粒度）。

**论文出处**：[Mei] §5, [Jia-V] §3.1

---

### 3.5 方阵法（Stride × Size Matrix / Mei & Chu 两阶段法）

**用途**：测缓存相联度、替换策略、内存地址映射方式。

**原理**（Mei & Chu 两阶段流程）：

**第一阶段**——暴力扫描找缓存大小 C：
- s=1 元素，N 从小扫到大
- 延迟跳变点 = C

**第二阶段**——逐步溢出找缓存行大小 b 和相联度 a：
- N = C + 1 元素（仅溢出 1 个缓存行大小）
- 扫描 s，导出 b
- N = C + b，继续溢出
- 重复直到所有访问都 cache miss
- 从台阶数导出相联度 a

**直觉**：以一个缓存行的量逐次溢出。每次溢出迫使一个 set 中的一行被替换。观察哪些访问变成 miss → 反推 set 映射和替换策略。

**论文出处**：[Mei] §4.2, §4.4

---

### 3.6 时钟锁定与交叉验证

**用途**：消除频率波动的测量噪声。

**操作**：
```bash
scripts/lock_clocks.sh    # 锁核心时钟与内存时钟
```

**交叉验证**（每个实验内部）：
```cuda
uint64_t start_cycle = clock64();       // GPU cycles
// ... 被测代码 ...
uint64_t end_cycle = clock64();

float time_ns;  // 从 CUDA event 获得
// 有效频率 = (end_cycle - start_cycle) / time_ns
// 若有效频率 ≈ 锁频目标频率 → 锁频生效
```

**论文出处**：[Mei] 明确要求锁频，[Wong] §IV-A 讨论了 clock 寄存器的行为

---

### 3.7 SASS 验证（第一原则）

**用途**：确认编译器没有改变你的实验意图。

**方法**：
```bash
cuobjdump -sass <executable>           # 或
nvdisasm -ndf <executable>             # 或
scripts/dump_sass.sh                   # 仓库脚本
```

**检查清单**：
- [ ] 预期的 load 指令（`LDG.E.CA` vs `LDG.E.CG`）是否生成？
- [ ] 依赖链是否被编译器打断/重排？
- [ ] 是否有死代码消除（DCE）导致指令被删？
- [ ] 循环是否展开？展开是否改变了依赖模式？
- [ ] cache operator（`.CA`, `.CG`, `.CS`, `.LU`）是否按预期编码？
- [ ] （新架构）`desc[UR]` 策略描述符是否正确？

**论文出处**：所有论文一致强调；[Jia-V]/[Jia-T] 整章讨论指令编码，[Sun] 明确用 PTX→SASS 对照验证

---

### 3.8 Little's Law 闭环

**用途**：验证延迟与带宽测量的一致性。

**公式**：
```
带宽 = 并发度 / 延迟
并发度 = 可同时进行的内存访问数（≈ 飞行中的 load 请求数）
延迟   = 单次访问从发射到完成的 cycles
```

**闭环验证**：
1. 从 pointer-chase 测出 DRAM 延迟 = 400 cycles
2. 从吞吐实验测出 DRAM 带宽 = 800 GB/s（= X bytes/cycle）
3. 反推需要的并发度 = 带宽 × 延迟 / 字节数
4. 若并发度合理（≈ L2 的 MSHR 数 × SM 数），则两组数据自洽
5. 若不吻合 → 某组数据有误（可能并发不够，或计时方法有 bug）

**论文出处**：[Mei] §5 隐含使用，[Jia-V] 多处验证

---

### 3.9 数值行为测试（Fasi 方法）

**用途**：测 TC 的内部精度、舍入模式、subnormal 支持、累加器行为。

**原理**：构造"临界"输入值，使不同精度/舍入模式下产生不同输出。

**关键测试**：
| 测试 | 方法 | 揭示 |
|------|------|------|
| 舍入模式 | 输入使得精确结果在两个可表示值正中间 | RN 取偶数 → 一种结果，RZ → 另一种 |
| 次正规数 | 输入渐进下溢到 subnormal 范围 | 若 flush-to-zero → 输出突然变 0 |
| 累加器宽度 | 大量项累加，观察是否出现精度损失 | 若 fp16 累加 vs fp32 累加 → 不同溢出点 |
| 归一化行为 | 和是否每步归一化 | 不归一化 → 大数+小数可能丢失 |
| 进位额外位 | 构造需要进位的累加 | 若有额外位→保留精度，若无→丢失 |
| 单调性 | 连续加正数是否单调不减 | 若不归一化→可能违反单调性 |

**论文出处**：[Fasi] §3 含完整的测试输入设计

---

### 3.10 Warp 级时间戳（Wong 方法）

**用途**：观察 warp 调度器的发射顺序、分支执行时间线。

**原理**：
- 用 `clock64()` 在每个 warp 的关键点打时间戳
- 将时间戳写入 per-warp 的 smem buffer
- kernel 结束后回传 CPU，绘制时间线

**揭示**：
- warp 调度是 round-robin 还是 greedy？
- 发散 warp 的各路径以什么顺序执行？
- barrier（`__syncthreads()`）是 warp 级还是 thread 级生效？

**论文出处**：[Wong] §IV-C, §IV-D

---

## 4. 测量流程 SOP

每个实验的标准操作流程，与 `CLAUDE.md` 和 `roadmap.md` §5 一致：

```
1. 预测
   在 <topic>/NOTES.md 写预测值 + 出处
   （e.g., "Volta FFMA = 16 cycles，来源：Jia 2018 Table 4.1"）

2. 环境锁定
   scripts/check_env.sh          # 检查 GPU、频率、干扰进程
   scripts/lock_clocks.sh        # 锁核心 + 内存时钟

3. 实验编写
   - 关键指令用 inline PTX 固定
   - 延迟实验：依赖链 + 最少 warp
   - 吞吐实验：独立操作 + 足量并发
   - 结果 sink 防 DCE

4. 构建 + 运行
   scripts/build.sh
   build/<topic>/<experiment> --out results/<name>.csv

5. SASS 核对（不可跳过！）
   scripts/dump_sass.sh
   → 检查是否生成了预期的 load 指令、依赖链是否完整、是否有 DCE

6. 填表 + 分析
   - 填 NOTES.md "预测 vs 实测" 表
   - 用 clock64 cycles 与 CUDA event ns 交叉验证频率
   - 延迟与带宽数据用 Little's Law 闭环

7. 差异无法解释？
   → 查专利 / 查论文 / Nsight Compute counter 对照
   → 或设计新实验隔离变量
```

---

## 5. 各代 GPU 论文覆盖矩阵

| 测量项目 | Fermi | Kepler | Maxwell | Pascal | Volta | Turing | Ampere | Hopper | Ada |
|----------|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 内存延迟/容量/TLB | [W],[M] | [M] | [M] | — | [JV] | [JT] | [L] | [L] | [L] |
| 缓存结构（相联/行/替换） | [W],[M] | [M] | [M] | — | [JV] | [JT] | — | — | — |
| SM 指令延迟/吞吐 | [W] | — | — | — | [JV] | [JT] | [S] | — | — |
| warp scheduler | [W] | — | — | — | [JV] | [JT] | — | — | — |
| 寄存器文件 bank | [W] | — | — | — | [JV] | [JT] | — | — | — |
| Shared memory | [W],[M] | [M] | [M] | — | [JV] | [JT] | — | [L] | — |
| Tensor Core (mma) | — | — | — | — | [JV],[F],[MK] | [JT],[F] | [S],[F],[L] | [L] | [L] |
| Tensor Core (wgmma) | — | — | — | — | — | — | — | [L] | — |
| TC 数值行为 | — | — | — | — | [F] | [F] | [F] | — | — |
| TMA / DSMEM / DPX | — | — | — | — | — | — | — | [L] | — |
| 原子操作 | — | — | — | — | [JV] | — | — | — | — |
| 分支/控制流 | [W] | — | — | — | [JV] | — | — | — | — |
| Launch/调度开销 | — | — | — | — | — | — | — | — | — |

> [W]=Wong 2010, [M]=Mei&Chu 2017, [JV]=Jia Volta 2018, [JT]=Jia Turing 2019, [S]=Sun/Abdelkhalik 2022, [F]=Fasi 2021, [MK]=Markidis 2018, [L]=Luo 2024
>
> 标记 "—" 的表示论文未覆盖，**是本仓库可贡献原创数据的空白区域**。

---

## 6. 附录：论文快速索引

### 按"我想测 X，应该看哪篇论文"

| 我想测... | 首选论文 | 章节 |
|-----------|---------|------|
| 缓存延迟/容量/TLB 全套 | Mei & Chu 2017 | §4 |
| GT200 完整逆向方法 | Wong et al. 2010 | §IV |
| Volta 所有 cache 参数 | Jia Volta 2018 | §3 |
| Turing 所有 cache 参数 | Jia Turing 2019 | §3 |
| Ampere 指令延迟表 | Sun/Abdelkhalik 2022 | §V |
| Tensor Core 吞吐曲线 | Luo Hopper 2024 | §IV-B |
| Tensor Core 数值精度 | Fasi 2021 | §3 |
| Hopper TMA/DSMEM | Luo Hopper 2024 | §IV-D |
| smem bank conflict 方法 | Mei & Chu 2017 | §6 |
| warp 调度器/分支行为 | Wong et al. 2010 | §IV-C/D |
| 指令编码格式 | Jia Volta/Turing 2018/19 | §2 |
| Transformer Engine 分析 | Luo Hopper 2024 | §IV-C |

### 阅读顺序建议

```
Mei & Chu 2017  —— 方法学起点（pointer-chase，方阵法，cache/TLB）
    ↓
Jia Volta 2018  —— 完整架构逆向范本（内存+SASS+指令+TC）
    ↓
Luo Hopper 2024 —— 最新代际（TMA, DSMEM, wgmma, DPX）
    ↓
Sun/Abdelkhalik 2022 —— 指令级分析方法
    ↓
Fasi 2021      —— Tensor Core 数值行为
    ↓
Markidis 2018  —— Tensor Core 可编程性入门
    ↓
Wong 2010      —— 历史起点，理解 microbenchmark 思维方式的演化
Jia Turing 2019 —— Volta 的补充，Turing 特有特性
```
