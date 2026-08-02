# SM 微架构（规划中）

- [ ] 指令延迟/吞吐表：dependent chain vs independent ops，逐指令（FFMA/IMAD/LOP3/SHF/MUFU/I2F/F2I…）反推各 pipe 的发射率；对照 Programming Guide 的 throughput 表
- [ ] scheduler 验证：Volta+ 每 SM 4 个 scheduler、每 cycle 单发射；构造不同 ILP 的 kernel 测 IPC 上限，验证"为什么没有 dual issue"
- [ ] 寄存器文件：操作数 bank conflict（Volta+ 移除了 .reuse cache，构造 3 操作数同 bank 的 FFMA 序列看是否 stall）
- [ ] 发射停顿归因：构造各类 stall（long_scoreboard / wait / not_selected…），对照 Nsight Compute 的 warp state 统计
