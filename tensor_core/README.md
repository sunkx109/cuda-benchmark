# Tensor Core（规划中）

- [ ] 吞吐曲线：mma.sync 各 shape/精度（fp16/bf16/tf32/int8/fp8）打满 tensor core 所需的 ILP 与 warp 数
- [ ] fragment layout 逆向：mma 后对累加器写入特殊值，反推 寄存器↔矩阵元素 映射，与 PTX 文档对照
- [ ] 数值行为：Fasi et al. 的方法——特制输入探测累加精度（截断时机、RZ/RN、是否分块 fp32 累加）
- [ ] wgmma（sm_90a）：async 语义、smem 布局（K-major swizzle）、与 mma.sync 的吞吐差异
