# Shared Memory（规划中）

- [ ] bank conflict：32 bank × 4B；stride=1/2/4/8/16/32 扫吞吐曲线；64/128-bit 访问的 broadcast/多相（multi-phase）行为
- [ ] smem load/store 延迟（pointer-chase 的 smem 版，和 L1 延迟对比——统一缓存下是否同速？）
- [ ] cp.async（sm_80+）：async copy 吞吐、commit_group/wait_group 开销、对寄存器压力的影响
- [ ] TMA / DSMEM / mbarrier（sm_90+，需要 Hopper 卡）
