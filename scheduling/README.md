# 调度与并发（规划中）

- [ ] launch 开销：空 kernel 的 launch latency 与 grid/block 大小的关系
- [ ] barrier 开销：__syncthreads / named barrier / cluster barrier（sm_90+）
- [ ] 全局原子：同地址/不同地址的 red.global.add 吞吐，L2 原子单元行为
- [ ] 占用与延迟隐藏：register/smem 限制下的 resident warp 数，与"打满带宽需要多少并发"的定量关系（Little's law）
