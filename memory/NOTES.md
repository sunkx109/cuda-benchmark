# Pointer-chase 延迟实验：预测 vs 实测

> 原则：先把预测写下来，再跑。凡是实测与预测不符的地方，就是真正的学习点。

## 跑法

```bash
scripts/check_env.sh          # 确认 GPU 可达、无干扰进程
scripts/lock_clocks.sh        # 锁频（需要 sudo）
scripts/build.sh              # 构建

build/memory/latency_pointer_chase --out results/latency.csv
python3 scripts/plot_latency.py results/latency.csv
scripts/dump_sass.sh          # 必做：确认 SASS 中是 LDG.E.CA / LDG.E.CG
```

冒烟测试（几秒跑完）：`build/memory/latency_pointer_chase --quick`

## 预测（实测之前填）

公开文献的测量区间（Volta 之后，具体数值以论文为准）：

| 观测量 | 公开区间 | 出处 |
|---|---|---|
| L1 hit 延迟 | ~30–40 cy | Jia et al. 2018/2019; Luo et al. 2024 |
| L2 hit 延迟 | ~180–300 cy | 同上；A100/H100 常见近/远分区两个台阶 |
| DRAM 延迟 | ~350–700 cy | 随显存代际（GDDR6/HBM2e/HBM3）变化 |
| L1 拐点位置 | 每 SM 192–256 KiB 量级 | Ampere 192K / Hopper 256K 统一缓存，受 carveout 影响 |
| L2 拐点位置 | 卡的 L2 标称容量 | whitepaper 有标称值，验证是否"足额可用" |

我的预测（GPU 型号：________）：

| 观测量 | 预测 | 实测 | 差异与解释 |
|---|---|---|---|
| L1 延迟 (cy) | | | |
| L1 可用容量 (KiB) | | | |
| L2 延迟 (cy) | | | |
| L2 容量 (MiB) | | | |
| DRAM 延迟 (cy) | | | |
| 有效频率 (MHz) | | | （应 ≈ 锁定频率，验证锁频生效） |

实测记录（日期 / GPU / 驱动版本 / 锁定频率）：

```
（贴 stdout 表格或截图，写结论）
```

## 曲线读法与已知陷阱

- **平台 = 延迟，拐点 = 容量**。CA 与 CG 在小尺寸处的分叉 ≈ L1 是否存在。
- **carveout**：L1 与 smem 共享统一缓存，默认 carveout 可能只给你一部分做 L1。
  可用 `cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
  cudaSharedmemCarveoutMaxL1)` 后再测对比。
- **sector 效应**：128B line = 4 × 32B sector。stride=128B 时每个 line 只用到
  1 个 sector，但 tag 照样占满 → 拐点反映的是 **line 数**而不是字节容量。
  把 `--stride-bytes 32` 再跑一次，预期 L1 拐点对应的"字节数"变大。
- **L2 分区**：A100/H100 的 L2 物理上分为两片，按地址散列；远端片延迟更高。
  若 L2 段平台出现两个台阶，即为分区的直接证据。
- **TLB**：把 `--max-bytes` 加大（如 4G）可以看到 TLB 覆盖拐点
  （cudaMalloc 的大块分配通常走 2MB 大页）。
- **循环开销**：unroll 8 后每次 load 摊到的分支开销 < 1 cy，可忽略；
  若去掉 unroll，小尺寸平台会整体抬高几 cy —— 这本身可以作为一个验证实验。
- **clock64 vs wall**：cy/load（clock64）与 ns/load（CUDA event）相除得到有效频率，
  应 ≈ 锁定频率；偏差大说明时钟在漂（或 event 计时被 launch 开销污染——
  本实验 kernel 时长 >> launch 开销，可忽略）。
- **编译器**：dump_sass.sh 会统计 LDG 变体。若看到裸 `LDG.E` 而
  没有 `.CA`/`.CG` 后缀，说明 cache-op 被改掉了，结论不可信。

## TODO / 下一步

- [ ] `--random` 链模式（按 line 粒度 Fisher-Yates 打乱），验证 DRAM 段是否有 stride 预取
- [ ] stride 扫描（32B/64B/128B/256B）反推 line/sector 结构
- [ ] carveout 对比实验（默认 vs MaxL1）
- [ ] 加大 `--max-bytes` 测 TLB 拐点
- [ ] 带宽实验（独立 load + 足量 warp，用 Little's law 验证：带宽 = 并发度 / 延迟）
