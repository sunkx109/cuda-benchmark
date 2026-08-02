# NVIDIA Hopper GPU 架构的性能基准测试与深度剖析

> **原文标题**: Benchmarking and Dissecting the Nvidia Hopper GPU Architecture
> **作者**: Weile Luo, Ruibo Fan, Zeyu Li, Dayou Du, Qiang Wang, Xiaowen Chu
> **机构**: 香港科技大学（广州），哈尔滨工业大学（深圳）
> **发表**: IEEE IPDPS 2024, arXiv:2402.13499
> **翻译日期**: 2026-08-01

---

## 摘要

图形处理器（GPU）持续演进以满足当代通用计算工作负载的需求，尤其是那些由深度学习技术驱动的人工智能（AI）工作负载。已有大量研究致力于剖析不同 GPU 世代的微架构特征，这有助于研究者理解硬件细节并利用这些认知来优化 GPU 程序。然而，最新的 Hopper GPU 呈现出一系列新颖特性，包括支持 FP8 的新张量核心、DPX 指令以及分布式共享内存。这些特性在性能和操作细节方面仍然充满未知。在本研究中，我们对 Hopper GPU 进行了全面的性能基准测试，目标是通过审视 NVIDIA GPU 的新指令集架构（ISA）和新的 CUDA API 来揭示其微架构的内在机理。我们的方法包括两个主要方面：首先，我们在最新的三种 GPU 架构（Hopper、Ada 和 Ampere）上进行了常规的延迟和吞吐量对比基准测试；其次，我们深入讨论并测试了 Hopper 的最新特性，包括 Hopper DPX 动态规划指令集、分布式共享内存以及 FP8 张量核心的可用性。我们呈现的微基准测试结果提供了对 Hopper 架构所引入的新型 GPU AI 功能单元和编程特性的更深层次理解。这一新发现有望极大地促进 GPU 架构的软件优化和建模工作。据我们所知，本研究首次尝试对 Hopper GPU 独有的张量核心性能和编程指令集进行了揭秘。

**关键词**: 指令延迟，张量核心，PTX，Hopper，DPX，异步执行，分布式共享内存

---

## I. 引言

图形处理器（GPU）在加速从神经网络到科学计算等广泛应用方面的能力经历了显著的飞跃。大语言模型（LLM）的出现尤为推动了这一增长，例如拥有超过 1500 亿参数的 GPT-3 便是典型代表[1]。诸如 Ampere、Ada 和 Hopper 等现代 GPU 架构体现了诸如张量核心和高带宽内存等尖端特性，这些特性被精心设计以提升人工智能应用。这些 GPU 现已稳固确立为高性能集群中计算基础设施的基石。

NVIDIA 每两年持续推出新的 GPU 架构，融入先进功能。然而，关于这些特性的详细微架构信息通常十分有限，使得精确量化变得极具挑战性。为理解这些进步对应用性能的影响，深度研究日益成为必需。张量核心（TC）单元最初随 Volta 架构引入，专注于通过 FP16 和 FP32 精度运算加速深度神经网络。随后的 Ampere 架构将 TC 的能力扩展到包括稀疏性和更广泛的数据精度范围，如 INT8、INT4、FP64、BF16 和 TF32。Hopper 架构进一步扩展，引入了对 FP8 精度的支持，显著增强了 LLM 训练和推理的加速能力。尽管最近的一项研究[2]讨论了 Hopper 上的 TC 可编程性，但汇编代码分析和微基准测试仍然在 Ampere 和 Turing 上进行，这突显了专门针对 Hopper 张量核心进行进一步研究的必要性。

除了新的张量核心，如图 1 所示，Hopper 还引入了创新特性：动态规划 X（DPX）指令、分布式共享内存（DSM），以及针对多种场景的增强异步执行机制（张量内存加速器，TMA）。DPX 指令可加速广泛的动态规划算法，这些算法通常涉及大量用于比较先前计算解的最小值/最大值操作。DSM 支持 SM 到 SM 的直接通信，包括跨多个 SM 共享内存块的加载、存储和原子操作。Hopper 支持集群内线程块之间的异步拷贝，从而提升效率。然而，详细的实现和性能细节在现有文献中仍未公开。揭示这些技术细节对于程序员有效优化 AI 应用并充分利用现代 GPU 的新特性至关重要。

在本研究中，我们对最新的 GPU 架构（Ampere、Ada 和 Hopper）进行了全面的基准测试，重点关注张量核心和异步操作等关键特性。据我们所知，我们的研究呈现了对 Hopper 架构特有新编程接口的开创性分析，并提供了这些尖端 GPU 架构之间独特的横向性能对比。我们的许多发现是首次发表，具有新颖性，提供了宝贵的见解。我们将本文贡献总结如下：

*   我们对三代不同架构 GPU 的内存架构和张量核心进行了详细的指令级测试与分析。我们的分析突显了 Hopper 架构的独特优势和潜力。
*   我们比较了最近几代 GPU 的 AI 性能，涵盖指令级的张量核心延迟与吞吐量、库级的 Transformer Engine 以及应用级的实际 LLM 文本生成。这一全面的分析为 AI 系统和应用的设计与优化提供了宝贵的见解，有助于研究者、开发者和制造商为下一代 AI 解决方案做出明智决策。
*   我们的研究首次探索了 Hopper 架构的独特特性，包括 DPX、异步内存操作和分布式共享内存。这些创新在增强 GPU 编程方法论方面具有巨大潜力。我们的研究通过评估这些特性的性能，为动态规划和科学计算领域的性能建模与算法设计做出了贡献。这一贡献可能充分释放 GPU 的性能潜力，推动该领域的进步。

---

## II. 相关工作

分析 GPU 微架构和指令级性能对于 GPU 性能和功耗建模[3]–[10]、创建 GPU 模拟器[11]–[13]以及优化 GPU 应用程序[12], [14], [15]至关重要。早期的研究[16]–[20]广泛剖析了未公开的 GPU 微架构特性，特别是较老的架构如 Fermi、Kepler 和 Maxwell。Jia 等人[19], [20]进一步评估了 Volta 和 Turing GPU 架构，为新的张量核心增加了一些特殊的测量。

融合矩阵乘法累加（MMA）是 AI 中的关键操作，自 Volta 架构以来主要由 NVIDIA GPU 中的张量核心（TC）加速。为了充分利用 TC 的潜力，大量研究对 Volta、Turing 和 Ampere 架构的 TC 进行了剖析，重点关注计算吞吐量和寄存器映射。早期研究[21], [22]考察了 Volta GPU 上的第一代张量核心，侧重于传统的 wmma API 以及使用供应商 CUBLAS 和 CUTLASS 库进行的基准测试。Jia 等人[19], [20]的后续工作将此分析扩展到 Turing 架构，提供了 TC wmma API 的初步汇编代码分析。然而，缺少能充分利用 TC 性能和数值行为的全面指令级微基准测试。Yan 等人和 Md Aamir 等人[15], [23], [24]深入研究了汇编代码（SASS 级别）基准测试，揭开了 Volta 和 Turing TC 的面纱。他们的重点在于矩阵乘法性能的汇编级优化。此外，他们还优化了 TC 上的半精度矩阵乘法。Fasi 等人的研究[25]审视了 TC 的数值行为，探索了 TF32、BF16 和 FP16 数据类型的舍入模式和次正规行为。然而值得注意的是，wmma API 在操作数形状方面存在限制，且无法充分利用 Ampere 和 Hopper GPU 上的稀疏矩阵乘法新特性。

相反，自 Turing 架构以来，新的 mma 编程接口被提出，并已演进到在 Ampere 及以上架构中支持稀疏矩阵乘法（mma.sp）。Sun 等人[2]对当前 mma API（ldmatrix、mma 和 mma.sp）而非传统的 wmma API 进行了全面的指令级微基准测试研究，探索了张量核心的全部性能、低精度浮点数的计算数值行为，以及 Turing 和 Ampere GPU 的稀疏矩阵乘法新特性。至于最新的 Hopper，wgmma 和 mma 的 SASS 代码可以更加多样化以支持广泛的计算精度。其用法和性能仍未被揭示。

除性能外，能效也是一个经常被讨论的因素。除了上述对 GPU 功耗进行建模的文献外，一些工作还在应用级进行了基准测试。[26]通过实验研究了 GPU 动态电压频率调节（DVFS）对深度学习期间能耗和性能的影响，测试了各种 GPU 架构、DVFS 设置和 DNN 配置。[27]在训练 DNN 时，对不同供应商的不同 AI 加速器的性能和能效进行了实证比较。

尽管张量核心和人工智能备受欢迎，但另一个趋势是对 DPX、异步操作支持和分布式共享内存的关注。为此，对现代 GPU 架构的性能细节进行基准测试和剖析是必要的且正在兴起。揭示这些细节有助于程序员探索更多的优化机会。

---

## III. 方法论

### A. 内存单元访问延迟与吞吐量

在本小节中，我们重点关注两个内存性能指标：延迟和吞吐量。本小节的内存测试使用了类似于 P-chase 微基准测试的方法，该方法最初在[28] [29]中提出。下面我们将介绍如何测试这两个指标。

#### 1) L1 缓存
对于延迟测试，我们首先使用 `ca` 修饰符将数据从全局内存加载到 L1 缓存中。然后使用一个线程来访问此 L1 缓存以获取延迟。对于吞吐量测试，我们同样首先使用 `ca` 修饰符将数据加载到 L1 缓存中。由于 L1 缓存是 SM 独占的，我们只启动一个包含 1024 个线程的 block 来重复访问 L1 缓存。我们记录所消耗的时间和访问的数据量，以计算 L1 缓存的带宽。

#### 2) 共享内存
测试共享内存类似于测试 L1 缓存。唯一的区别在于无需指定修饰符来显式预热共享内存。我们可以直接通过声明共享内存进行测试。由于共享内存只能在 block 内访问（本小节不考虑分布式共享内存），我们使用一个线程来测试延迟，使用一个包含 1024 个线程的 block 来测试带宽，与 L1 缓存的测试方式相同。

#### 3) L2 缓存
对于延迟测试，我们使用与 L1 缓存测试相同的方法。唯一的区别是使用 `cg` 修饰符代替 `ca`，确保我们加载的缓存是 L2。对于吞吐量测试，我们首先使用 `cg` 修饰符将数据加载到 L2 缓存中。由于 L2 缓存由所有 SM 共享，我们使用大量 block 来访问 L2 缓存。然后根据访问的数据量和所消耗的时间，计算 L2 缓存的带宽。

#### 4) 全局内存
对于延迟测试，我们首先分配一个超过 L2 大小的全局内存以避免 L2 预取，然后初始化全局内存。初始化有两个目的：其一是使测试能够以固定的步长执行；其二是预热 TLB，以避免发生冷缺失。当我们启动测试时，连续启动四个线程，每个线程负责读取 8 字节，从而形成一个 32 字节的内存读取事务。最终我们可以计算每个线程的内存访问延迟。对于吞吐量测试，我们分配一个远大于 L2 的内存空间。我们设置每个线程使用向量化内存访问读取 `float4`。每个线程读取 5 次并写入 1 次。最后，根据消耗的时间和访问的数据量计算内存带宽。

### B. 张量核心延迟与吞吐量

#### 1) 张量核心的演进
表 I 展示了 TC 的演进历程，包括精度、操作数形状、编程模式和执行模式的增强。在最初的 Volta 架构中，第一代 TC 仅支持 FP16 作为输入数据类型。后续架构，包括 Ampere、Ada 和 Hopper，引入了对更广泛数据类型的支持，如 BF16、TF32、FP64、INT8、INT4、Binary 等。TC 的编程也在持续改进。Ampere 和 Ada Lovelace GPU 为用户提供了使用传统 C 级 wmma API 或 PTX 级 mma 指令的灵活性。值得注意的是，wmma API 在充分利用 TC 能力方面存在限制，而 mma 指令可以利用自 Ampere 以来引入的先进稀疏矩阵乘法能力。在 Hopper GPU 中，引入了新的 warp-group 级 wgmma 指令。Hopper 仍然支持 wmma 和 mma API，但我们发现 Hopper TC 的全部潜力只能通过 wgmma 指令来实现。

图 2 提供了 mma 和 wgmma 指令的示例，展示了混合精度能力。一个 mma 指令计算 D(m x n) = A(m x k) x B(k x n) + C(m x n)，并由一个 CUDA warp（即 32 个线程）同步执行。相比之下，Hopper 的 wgmma 计算 D(m x n) = A(m x k) x B(k x n) + D(m x n)，并由一个 CUDA warp-group（即四个 CUDA warp）异步执行。mma 指令的矩阵形状可以是 m16n8k16 或 m16n8k8，而 wgmma 支持 m64nNk16，其中 N 可以是 16、32、64、128、256 等，完整的有效范围见[30]。值得注意的是，wgmma 的优势在于可以直接从共享内存加载矩阵 A 和 B，而不像 mma 需要在执行前将所有矩阵存储在寄存器文件中。我们使用术语 "SS" 来表示从共享内存加载 A 和 B 的 wgmma 指令，而 "RS" 用于表示从寄存器文件加载 A 的指令。此外，wgmma 还支持某些 mma 不需要的有用参数。更多详情见[30]。

**表 I: 最新几代张量核心的特性**

| 架构 | 精度 | 可编程性 | 执行模式 |
|------|------|----------|----------|
| Ampere | FP16, BF16, TF32, FP64, INT8, INT4, Binary | C: wmma / PTX: mma, mma.sp | 同步 |
| Ada | FP16, BF16, FP8, TF32, FP64, INT8, INT4, Binary | C: wmma / PTX: mma, mma.sp | 同步 |
| Hopper | FP16, BF16, FP8, TF32, FP64, INT8, Binary | C: wmma / PTX: mma, mma.sp / PTX: wgmma, wgmma.sp | 同步 / 异步 |

#### 2) 基准测试层级与性能指标
我们在 PTX 级别对 TC 进行微基准测试，因为它在粒度和复杂性之间取得了适当的平衡。此外，我们将 PTX 指令反汇编为 SASS 代码，以更深入地理解操作。我们重点评估两个关键指标：延迟和吞吐量。延迟表示从指令发出到执行流水线、直至结果可用于后续使用的耗时，以时钟周期衡量。此测量专门标记为"完成延迟"。进一步说明：我们使用每个 SM 一个 CUDA warp 发出单条同步 TC 指令（即 mma），而对异步 TC 指令（即 wgmma），则在一个 SM 上使用四个 CUDA warp（组成一个 warp-group）发出。在 CUDA kernel 内执行该指令 1024 次。吞吐量量化为 T_otal OP S / Duration_，其中 OP S 表示乘法或加法操作。需要重点强调的是，与[2]中描述的方法不同，由于执行不同 TC 指令时 GPU 频率可能发生变化，我们不使用总时钟周期来计算吞吐量。

### C. Transformer Engine

Transformer Engine（TE）[31]是随 Hopper 架构的推出而专门设计用于加速 Transformer 模型[32]的库。它能够利用 Hopper 和 Ada 架构提供的 FP8 精度。特别是，它提供了多种经过优化的 Transformer 层模块，可用于广泛使用的深度学习框架 PyTorch [33]。在本小节中，我们描述了关于不同模块的 Transformer Engine 的基准测试细节，以及 FP8 在大语言模型中的推理性能。

#### 1) 线性层
在 Transformer 架构中，大部分计算开销来自于线性层，特别是矩阵乘法，而 Transformer Engine 提供了 `te.Linear` 实现，可在 FP8 张量核心上以更高的吞吐量执行矩阵乘法。当使用 Transformer Engine 的 `te.Linear` 进行 FP8 精度矩阵乘法时，TE 将线性层中的输入和权重都转换为 FP8。此转换过程涉及数据转换和量化操作。例如，由于 FP8 的动态范围可能无法涵盖输入张量的最大值，TE 将输入数据的最大绝对值识别为缩放因子。然后使用 in_fp8 = in_fp16 / scale 将输入数据调整以适应 FP8 的表示范围，随后在 FP8 张量核心中进行矩阵乘法 out_fp8 = in_fp8 x w_fp8。最后，用 out_fp16 = out_fp8 x scale 对结果进行缩放。此操作会引入一些开销。

如图 3 所示，当执行相对较小矩阵尺寸的矩阵乘法时，归因于转换的开销比例显著大于 FP8 张量核心中 GEMM 计算所产生的开销比例。为了评估和研究 TE 对线性层的支持和优化，我们测量了两个相同矩阵 D(n x n) = A(n x n) x B(n x n) 的 `te.Linear` 吞吐量（GFLOPS）。

*（图 3: 使用 te.Linear 执行 FP8 矩阵乘法时，不同操作的执行时间占比。矩阵大小 N=4096: Kernel 29.4%, Memcpy 0.4%, CPU Exec 25.3%, Other 44.9%。矩阵大小 N=16384: Kernel 84.7%, Memcpy 8.2%, CPU Exec 7.1%, Other ~0%）*

![图 3](figures/luo2024_hopper/page-04.png)


#### 2) TransformerLayer
Transformer Engine（TE）通过针对 Transformer 层结构的特定算子融合优化来利用 FP8 提供的效率提升。例如，`te.LayerNormMLP` 结合了 Transformer 结构中的 layernorm 和 MLP，允许 layernorm 和后续 MLP 层之间的数据传输采用 FP8 格式。这种方法不仅消除了数据格式转换开销，还有效利用了 FP8 内存传输的优势。

TE 提供了 `te.TransformerLayer` 模块，该模块涵盖了 Transformer 层结构的所有算子优化，便于通过调整参数来实现各种大语言模型（LLM）结构。然而，一些算子，如 Softmax 和 GeLU，尚未被 TE 量化到 FP8，导致显著的数据格式转换开销。此外，DotProductAttention 算子使用 flash-attention [34]而非 FP8 张量核心。

Transformer 层的线性层的计算开销主要取决于隐藏层大小，这引发了一个问题：与 FP16 相比，哪个隐藏状态（嵌入的维度）将使 TE 的 FP8 获得更好的性能。我们通过检查开源 LLM Llama [35], [36]来研究此问题，将激活函数修改为 SwiGLU [37]，并将归一化修改为 RMSNorm [38]。我们根据隐藏状态的大小设置层结构参数，隐藏状态 4096、5120 和 8192 分别对应于 Llama 配置 7b、13b 和 70b。

**表 II: 不同 hidden_size 值下 te.TransformerLayer 的参数设置**

| hidden_size | ffn hidden_size | num attention heads |
|-------------|-----------------|---------------------|
| 1024 | 2816 | 8 |
| 2048 | 5632 | 16 |
| 4096 | 11008 | 32 |
| 5120 | 13824 | 40 |
| 8192 | 22016 | 64 |

我们将输入固定为 (4, 512, hidden_size)，其中 4 是 batch size，512 是序列长度，注意力掩码设为 None。然后计算编码单层一次所需的延迟（ms），重点关注单层的编码任务。

#### 3) LLM 文本生成
目前，Transformer Engine 尚未为主流的 decode-only 因果语言模型提供最佳支持。为了测试 Transformer Engine 在诸如 Llama [35]这类模型上的推理性能，我们将原始模型结构中的 nn.Linear 和 RMSNorm 分别替换为 te.Linear 和 te.RMSNorm，以确保模型中的大多数模块使用 Transformer Engine。

为评估 TE 在 Llama 文本生成中的有效性，我们遵循[39]的方法，使用 ShareGPT 数据集作为 LLM 的输入。ShareGPT 数据集包含用户与 ChatGPT [40]之间的对话，这些对话由用户分享。我们对该数据集进行分词处理，并根据其输入和输出长度生成合成的客户端请求。

为了测试并确保与不同硬件架构（不同内存容量）的兼容性，我们将最大输入长度设置为 128，最大文本生成长度设置为 128。此外，为满足 Te.Linear 的维度要求，我们将 batch size 设置为 8。我们使用吞吐量作为评估指标，表示每秒可以处理的总文本长度：Throughput = (input_len + output_len) / time。

### D. 新的 CUDA 编程特性

#### 1) DPX（动态规划指令）
NVIDIA 从 CUDA 12 开始提供 DPX 函数¹来加速动态规划代码，提升了编程的便利性。在最新的 Hopper 架构上，这些函数通过硬件加速。我们对 DPX 函数的测试侧重于指令延迟和吞吐量。对于延迟评估，我们使用一个线程迭代发出 DPX 函数，计算其平均延迟。在吞吐量测试中，我们使用一个 block 重复发出 DPX 函数，确定每个 SM 的 DPX 指令吞吐量。为了定位 DPX 加速硬件的位置，我们改变启动的 block 数量，观察 DPX 吞吐量与启动 block 数量之间的关系。

> ¹ https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#dpx

#### 2) 异步数据移动
异步执行的引入是 Ampere 架构的亮点。此特性允许使用 cuda::memcpy_async 在 GPU 全局内存和共享内存之间进行非阻塞数据传输，避免在数据移动期间占用线程。它有助于计算与数据传输的重叠，有效减少整体执行时间。在 Ampere 异步拷贝的基础上，Hopper 架构通过更先进的张量内存加速器（TMA）增强了这一特性，用于复杂的异步拷贝。

为了评估此特性的效率，我们使用官方 CUDA samples² 中的 globalToShmemAsyncCopy 应用进行实证研究。该应用实现了矩阵乘法，并利用从全局内存到共享内存的异步数据拷贝（适用于计算能力 8.0 或更高版本的设备）。我们比较了两种实现："SyncShare"，采用传统的分块矩阵乘法中的同步拷贝到共享内存方式；"AsyncPipe"，通过异步数据移动增强分块处理。异步版本使用两级流水线并加倍共享内存缓冲区大小，使得不同执行流之间的计算和数据拷贝能够重叠。矩阵 A 的宽度和矩阵 B 的高度设为 2048，决定了每个线程的计算工作量。我们改变 block 大小（从 8x8 到 32x32），以评估异步操作对 warp 并发性的影响。此外，我们通过调整矩阵 A 的高度和矩阵 B 的宽度来对不同 block 数量进行基准测试，以优化计算吞吐量。

> ² https://github.com/NVIDIA/cuda-samples/Samples/3_CUDA_Features/globalToShmemAsyncCopy

#### 3) 分布式共享内存
Hopper 架构在集群内提供了直接的 SM-to-SM 通信网络，使得一个线程块中的线程能够访问另一个块的共享内存，这被称为分布式共享内存（DSM）。根据官方文档，该网络可以在不同 SM 上的块之间将数据传输开销减少高达 7 倍。此外，对于共享内存需求限制了 SM 上活跃 block 数量的情况，DSM 可以在同一集群内分区数据，从而减轻每个 block 的共享内存需求。

DSM 的可编程性通过 CUDA C 函数 `cluster.map_shared_rank(SMEM, DST_BLOCK_RANK)` 实现，该函数返回目标块的共享内存地址。其中，SMEM 表示共享内存指针，DST_BLOCK_RANK 是目标块在集群中的 rank。这会被编译为 PTX 代码 `mapa`，映射目标块中共享变量的地址。

我们使用三个基准测试来评估 DSM：
1.  **延迟测量**: 为了测量 SM 间数据传输延迟，我们启动两个 block，每个 block 一个线程。使用 `clock()` 函数，记录将第一个 block 的寄存器值加到第二个 block 的延迟。我们利用 `mov.u32 %0, %%smid` PTX 代码记录每个 block 的 SM ID，确保它们运行在不同的 SM 上。
2.  **基于环形拷贝（RBC）的吞吐量测量**: 针对 DSM 数据通信吞吐量，我们提出基于环形拷贝（ring-based copy, RBC）的方案。我们在每个 SM 上启动一个 block，并将它们聚集到集群中。在每个集群中，排列每个 block 中的线程，rank 为 R 的线程将其寄存器值加到 rank 为 (R + 1) % CS 的 block 的寄存器值，其中 CS 指集群大小。采用指令级并行（ILP）以最大化带宽。我们调整集群大小、block 大小和 ILP，测量它们对 DSM 吞吐量的影响。
3.  **使用 DSM 的直方图应用**: 我们重新设计了 histogram³ 应用，使用 DSM 将 bin 分布在同一集群中的 block 上。在通过共享内存进行直方图统计期间，每个线程加载元素并确定目标 bin 的 DSM 地址，然后执行原子加操作。我们调整集群大小、block 大小和 bin 数量，测量元素处理吞吐量。

> ³ https://github.com/NVIDIA/cuda-samples/Samples/2_Concepts_and_Techniques/histogram

---

## IV. 实验结果

在本节中，我们首先介绍本研究中使用的 GPU。然后，我们介绍并分析内存、张量核心、AI 以及新的 CUDA 特性的性能。由于篇幅限制，我们在此呈现最有意义的发现。完整的实验结果可以在公开的预印本版本中找到，或在审稿过程结束后通过开源代码重现。

### A. 实验设置

在本工作中，我们选择了 Ampere、Ada Lovelace 和 Hopper 架构中最具代表性的 GPU，分别为 A100 PCIe、RTX4090 和 H800 PCIe。它们的基本硬件特性如表 III 所示。在 RTX4090 上，我们使用的驱动程序版本为 530.30.02，CUDA 版本为 12.1。在 A100 和 H800 上，驱动程序版本为 535.104.05，CUDA 版本为 12.2。

**表 III: Ampere、Ada Lovelace 和 Hopper 设备属性对比**

| 属性 | A100 PCIe (8.0 Ampere) | RTX4090 (8.9 Ada Lovelace) | H800 PCIe (9.0 Hopper) |
|------|------------------------|----------------------------|------------------------|
| SM数 x 核心数/SM | 108 x 64 | 128 x 128 | 114 x 128 |
| 最大时钟频率 | 1410 MHz | 2520 MHz | 1755 MHz |
| 显存大小 | 40GB | 24GB | 80GB |
| 显存类型 | HBM2e | GDDR6X | HBM2e |
| 显存时钟频率 | 1215 MHz | 10501 MHz | 1593 MHz |
| 显存位宽 | 5120-bit | 384-bit | 5120-bit |
| 显存带宽 | 1555 GB/s | 1008 GB/s | 2039 GB/s |
| 张量核心 | 432 (第3代) | 512 (第4代) | 456 (第4代) |
| DPX 硬件 | 否 | 否 | 是 |
| 分布式共享内存 | 否 | 否 | 是 |

### B. 内存延迟与吞吐量

表 IV 显示了不同内存层级的访问延迟。我们可以观察到，不同架构的设备上内存访问延迟接近，表明内存层级相似。但我们可以发现，使用 HBM2e 的 A100 和 H800 的全局内存延迟略低于 RTX4090。在比较不同内存层级的延迟时，可以观察到在三台设备上，L2 缓存的平均延迟是 L1 缓存的 6.5 倍，全局内存的平均延迟是 L2 缓存的 1.9 倍。

**表 IV: 不同内存范围的延迟（时钟周期）**

| 类型 | RTX4090 | A100 | H800 |
|------|---------|------|------|
| L1 缓存 | 43.4 | 37.9 | 40.7 |
| 共享内存 | 30.1 | 29.0 | 29.0 |
| L2 缓存 | 273.0 | 261.5 | 263.0 |
| 全局内存 | 541.5 | 466.3 | 478.8 |

表 V 显示了不同内存层级的访问吞吐量。在缓存吞吐量测试中，我们使用不同的数据类型进行内存访问。我们可以观察到，使用向量化内存访问（FP32.v4，相当于 CUDA 的 float4）始终能获得更好的性能。值得注意的是，在 FP64 缓存访问中，RTX4090 和 H800 的吞吐量远低于正常值。这是因为我们在访问内存后需要进行计算，以避免编译器消除我们的内存访问指令。然而，我们测得的 RTX4090 和 H800 的 FP64 加法吞吐量均为 16 byte/clk/SM。因此，此处的内存访问测试瓶颈在于 FP64 计算单元，这并不代表缓存内存的实际吞吐量。

三台设备 L1 缓存和共享内存的最大吞吐量相似。然而，对于 L2 缓存的吞吐量，H800 分别是 RTX4090 和 A100 的 2.6 倍和 2.2 倍⁴。在内存吞吐量测试中，我们的结果分别在 RTX4090、A100 和 H800 上达到理论性能的 92%、90% 和 91%。在 L2 与全局内存的对比中，RTX4090、A100 和 H800 的 L2 缓存吞吐量分别是全局内存吞吐量的 4.67 倍、2.01 倍和 4.23 倍。

> ⁴ 注：对于 L1 缓存，它们每时钟周期传输的数据量几乎相同。然而，由于时钟频率从高到低的顺序是 RTX4090、H800 和 A100，因此每单位时间的吞吐量从高到低的顺序也是 RTX4090、H800 和 A100。同样的计算方法也适用于 L2 缓存。

**表 V: 不同内存层级的吞吐量**

| 类型 | RTX4090 (FP32) | RTX4090 (FP64) | RTX4090 (FP32.v4) | A100 (FP32) | A100 (FP64) | A100 (FP32.v4) | H800 (FP32) | H800 (FP64) | H800 (FP32.v4) |
|------|----------------|----------------|-------------------|-------------|-------------|----------------|-------------|-------------|-----------------|
| L1 Cache (byte/clk/SM) | 63.7 | 13.3 | 121.2 | 99.5 | 120.0 | 106.8 | 125.8 | 16.0 | 124.1 |
| L2 Cache (byte/clk) | 1622.2 | 1500.8 | 1708.0 | 1853.7 | 1990.4 | 2007.9 | 4472.3 | 1817.3 | 3942.4 |
| Shared Memory (byte/clk/SM) | 127.9 | - | 929.8 | 128.0 | - | 1407.2 | 127.9 | - | 1861.5 |
| Global Memory (GB/s) | - | - | - | - | - | - | - | - | - |
| L2 vs. Global | 4.67x | - | - | 2.01x | - | - | 4.23x | - | - |

### C. 张量核心延迟与吞吐量

#### SASS 分析
我们专门对 Hopper 张量核心的 mma 和 wgmma 指令进行了反汇编，结果如表 VI 所示。mma 指令被编译为 SASS 指令，命名约定遵循既定模式：HMMA（用于浮点类型）、IMMA（用于整数类型）和 BMMA（用于 Binary 类型）。值得注意的是，mma 中存在两种特殊类型：INT4 和 FP8。

对于 INT4，在 Ampere 和 Ada 张量核心上，mma 指令被编译为 IMMA.16832.S4.S4 指令。然而在 Hopper 上出现了一个值得注意的偏差：INT4 mma 指令被编译为一系列 IMAD 指令，这些指令最终在 CUDA 核心上运行。这种偏差导致性能可能低于使用张量核心可以达到的预期性能水平。此外，FP8（Ada 中引入的新数据类型）没有可用的 mma 指令。

最新的 wgmma 指令目前是 Hopper 张量核心独有的，尽管 NVIDIA 声称 Ada 和 Hopper 都配备了第 4 代张量核心。与 mma 不同，wgmma 指令被编译为新的 GMMA SASS 指令。用户可以使用 wgmma 编程两种变体的 FP8（E5M2 和 E4M3）张量核心。需要注意的是，wgmma 不提供对 INT4 张量核心的支持。

**表 VI: 不同 Hopper 张量核心 PTX 指令的 SASS 指令**

| A/B 类型 | C/D 类型 | mma SASS | wgmma SASS |
|----------|----------|----------|------------|
| FP16 | FP16 | HMMA.16816.F16 | HGMMA.64x256x16.F16 |
| FP16 | FP32 | HMMA.16816.F32 | HGMMA.64x256x16.F32 |
| TF32 | FP32 | HMMA.1688.F32.TF32 | HGMMA.64x256x8.F32.TF32 |
| FP8 | FP16 | x (无) | QGMMA.64x256x32.F16.E5M2.E5M2 / QGMMA.64x256x32.F16.E4M3.E4M3 |
| FP8 | FP32 | x (无) | QGMMA.64x256x32.F32.E4M3.E4M3 / QGMMA.64x256x32.F32.E5M2.E5M2 |
| INT8 | INT32 | IMMA.16832.S8.S8 | IGMMA.64x256x32.S8.S8 |
| INT4 | INT32 | IMAD.MOV.U32 | x (无) |
| Binary | INT32 | BMMA.168256.AND.POPC | BGMMA.64x256x256.AND.POPC |

#### mma 结果
表 VII 概述了 A100、RTX4090 和 H800 张量核心 GPU 上 mma 指令的延迟和吞吐量测量结果。注意，表中的稀疏形状表示压缩形状。换句话说，实际指令修饰符的 k 值是表中值的两倍。

对于 A100 和 H800，相同精度但形状更大的 mma 指令通常能获得更好的吞吐量。但这一现象在 RTX4090 上消失了。稀疏和密集 mma 指令表现出相同的延迟，稀疏 mma 指令获得更高的吞吐量。在 RTX4090 上，稀疏 mma 指令可以达到其对应密集指令的两倍吞吐量，这与供应商文档中所述的加速声明一致。然而对于 A100，只有形状更大的稀疏 mma 指令才能实现理论加速。在 H800 的情况下，稀疏 mma 指令相比密集指令仅能达到平均 1.42 倍的加速。这突显了在 Hopper 张量核心上，稀疏 mma 指令可能无法充分利用稀疏张量核心的能力。

A100 上达到的吞吐量超过其理论峰值性能的 95%。RTX4090 达到的吞吐量高于官方理论峰值性能。这是因为我们发现我们的 RTX4090 运行频率高于官方公布的 Boost 频率。然而在 Hopper 张量核心上，mma 指令仅能达到理论峰值性能平均值的 62.9%。在开发针对 Hopper GPU 的高性能应用（如矩阵乘法和卷积）时，用户在使用 mma 指令时应谨慎。

**表 VII: A100、RTX4090 和 H800 张量核心上不同密集和稀疏 mma 指令的延迟(LAT, 时钟周期)与吞吐量(TFLOPS/TOPS/s)**

*(注: 峰值性能 A100: FP16 312 TFLOPS, TF32 156 TFLOPS, INT8 624 TOPS; RTX4090: FP16 330.3 TFLOPS, TF32 82.6 TFLOPS, INT8 660.6 TOPS; H800: FP16 756.5 TFLOPS, TF32 378 TFLOPS, INT8 1513 TOPS)*

| A/B | C/D | Shape | A100 Dense LAT/Thr | A100 Sparse LAT/Thr | RTX4090 Dense LAT/Thr | RTX4090 Sparse LAT/Thr | H800 Dense LAT/Thr | H800 Sparse LAT/Thr |
|-----|-----|-------|--------------------|---------------------|----------------------|-----------------------|--------------------|--------------------|
| FP16 | FP16 | m16n8k8 | 17.7 / 310.0 | 17.3 / 408.4 | 17.7 / 355.3 | 17.3 / 713.2 | 16.0 / 368.6 | 16.0 / 493.8 |
| FP16 | FP16 | m16n8k16 | 24.6 / 310.6 | 24.5 / 622.8 | 24.6 / 357.6 | 24.5 / 711.8 | 24.1 / 494.4 | 24.0 / 722.8 |
| FP16 | FP32 | m16n8k8 | 17.5 / 299.6 | 18.0 / 394.1 | 18.8 / 177.8 | 18.8 / 357.4 | 16.0 / 363.7 | 16.0 / 488.7 |
| FP16 | FP32 | m16n8k16 | 26.0 / 303.4 | 24.5 / 603.3 | 33.0 / 178.9 | 33.0 / 356.0 | 24.1 / 490.7 | 24.0 / 721.8 |
| TF32 | FP32 | m16n8k4 | 17.8 / 149.5 | 18.2 / 196.8 | 19.2 / 89.0 | 19.0 / 178.0 | 16.5 / 180.6 | 16.4 / 240.7 |
| TF32 | FP32 | m16n8k8 | 26.3 / 151.5 | 26.7 / 301.5 | 33.4 / 89.0 | 33.3 / 178.7 | 24.5 / 246.4 | 24.4 / 363.3 |
| INT8 | INT32 | m16n8k16 | 17.6 / 594.8 | 18.0 / 788.5 | 17.3 / 707.6 | 17.3 / 1412 | 16.1 / 730.3 | 16.1 / 970.0 |
| INT8 | INT32 | m16n8k32 | 26.0 / 607.6 | 26.6 / 1210 | 24.5 / 711.7 | 24.6 / 1423 | 24.0 / 977.9 | 24.2 / 1435 |

#### wgmma 结果
作为专为 Hopper GPU 设计的 warp-group 级张量核心指令集，wgmma 指令是首批异步执行的指令。表 VIII 和表 IX 分别显示了密集和稀疏 wgmma 指令的测量延迟和吞吐量。当使用零值初始化矩阵时，我们获得了超过理论峰值性能 95% 的吞吐量。我们观察到，当使用随机值初始化矩阵时张量核心性能下降，尤其在使用 FP16 作为计算类型且 FP32 用于累加时尤为明显。这一现象主要归因于功耗接近 H800-PCIe 的 350W 功耗限制，随后导致频率降低。在 H800-PCIe GPU 上使用张量核心的用户在执行计算时应充分考虑功耗约束。

在密集 wgmma 情况下，当 N 设为 128 时，我们观察到所有数据类型的指令对应延迟均为 128.0。有趣的是，在 "RS" 和 "SS" 两种模式下，相同指令的延迟和吞吐量保持相对一致。我们将此现象归因于巨大的计算工作量和异步特性有效地掩盖了共享内存访问延迟。

在稀疏 wgmma 指令方面，"RS" 和 "SS" 模式的延迟分别为 128.0 和 144.0。此外，我们观察到 "SS" 模式下达到的吞吐量低于 "RS" 模式，这与密集 wgmma 明显不同。我们发现，在稀疏 wgmma 中，"SS" 模式从大小为 m x k 的共享内存中检索数据，并在执行稀疏 wgmma 指令期间基于元数据执行 2:4 稀疏剪枝。相比之下，"RS" 模式直接访问来自大小为 m x k/2 的已剪枝寄存器文件的数据。高共享内存访问需求（两倍之多）可能导致延迟无法被张量核心计算有效掩盖，导致 "SS" 模式下的稀疏 wgmma 指令无法达到预期的峰值性能。

**表 VIII: H800 张量核心上不同密集 wgmma 指令的延迟与吞吐量**
*(峰值吞吐量: FP16 756.5, TF32 373, FP8 1513, INT8 1513 TFLOPS/TOPS; "Zero"=零值初始化, "Rand"=随机值初始化; "SS"=A和B均在共享内存, "RS"=A在寄存器文件, B在共享内存)*

| A/B | C/D | Instruction | LAT/Thr (SS,Zero) | LAT/Thr (RS,Zero) | Thr (SS,Rand) | Thr (RS,Rand) |
|-----|-----|-------------|-------------------|-------------------|---------------|---------------|
| FP16 | FP16 | m64n256k16 | 128.0 / 729.3 | 128.0 / 729.2 | 704.5 | 703.7 |
| FP16 | FP32 | m64n256k16 | 128.0 / 728.5 | 128.0 / 731.9 | 665.4 | 667.5 |
| TF32 | FP32 | m64n256k8 | 128.0 / 364.4 | 128.0 / 364.6 | 357.1 | 357.3 |
| FP8 | FP16 | m64n256k32 | 128.0 / 1448.4 | 128.0 / 1448.0 | 1439.2 | 1440.3 |
| FP8 | FP32 | m64n256k32 | 128.0 / 1447.5 | 128.0 / 1455.0 | 1417.2 | 1419.8 |
| INT8 | INT32 | m64n256k32 | 128.0 / 1448.7 | 128.0 / 1447.9 | 1442.3 | 1442.2 |

**表 IX: H800 张量核心上不同稀疏 wgmma 指令的延迟与吞吐量**

| A/B | C/D | Sparse Instruction | LAT/Thr (SS,Zero) | LAT/Thr (RS,Zero) | Thr (SS,Rand) | Thr (RS,Rand) |
|-----|-----|-------------------|-------------------|-------------------|---------------|---------------|
| FP16 | FP16 | sp.m64n256k32 | 144.0 / 1308.0 | 128.0 / 1472.0 | 1257.8 | 1362.3 |
| FP16 | FP32 | sp.m64n256k32 | 144.0 / 1312.3 | 128.0 / 1476.2 | 1194.3 | 1277.5 |
| TF32 | FP32 | sp.m64n256k16 | 144.0 / 656.8 | 128.0 / 735.4 | 644.9 | 721.7 |
| FP8 | FP16 | sp.m64n256k64 | 144.0 / 2619.9 | 128.0 / 2945.0 | 2588.6 | 2782.4 |
| FP8 | FP32 | sp.m64n256k64 | 144.0 / 2622.8 | 128.0 / 2931.0 | 2588.7 | 2722.3 |
| INT8 | INT32 | sp.m64n256k64 | 144.0 / 2612.4 | 128.0 / 2933.0 | 2593.9 | 2898.3 |

#### 不同 N 值下的 wgmma 结果
我们以 wgmma.m64nNk16.f32.f16.f16 为例，改变 N 值进行测试，结果如表 X 所示。当 N 大于或等于 64 时，所有 wgmma 指令都能达到接近峰值性能的吞吐量。然而当 N 小于 64 时，达到的吞吐量下降，且指令的 "SS" 模式比 "RS" 模式表现出更高的延迟，同时达到的吞吐量低于 "RS" 模式。随着 N 减小，wgmma 指令的计算密度逐渐降低，使得隐藏共享内存访问延迟变得困难，导致上述现象。因此，在利用 wgmma 指令时，尽可能选择较大的 N 值（>= 64）以获得更优性能是可取的做法。

**表 X: H800 张量核心上不同 N 值的 wgmma 指令的延迟与吞吐量**
*(以 wgmma.m64nNk16.f32.f16.f16 为例)*

| N | Dense LAT/Thr (SS,Zero) | Dense LAT/Thr (RS,Zero) | Dense Thr (SS,Rand) | Dense Thr (RS,Rand) | Sparse LAT/Thr (SS,Zero) | Sparse LAT/Thr (RS,Zero) | Sparse Thr (SS,Rand) | Sparse Thr (RS,Rand) |
|---|--------------------------|--------------------------|--------------------|--------------------|--------------------------|--------------------------|---------------------|--------------------|
| 256 | 128.0 / 728.5 | 128.0 / 731.9 | 665.4 | 667.5 | 144.0 / 1312.3 | 128.0 / 1476.2 | 1194.3 | 1277.5 |
| 128 | 64.0 / 728.5 | 64.0 / 725.4 | 659.8 | 661.7 | 80.0 / 1176.4 | 64.0 / 1463.3 | 1109.6 | 1270.5 |
| 64 | 32.0 / 719.6 | 32.0 / 719.7 | 648.3 | 649.9 | 48.0 / 977.4 | 32.0 / 1450.1 | 969.9 | 1263.4 |
| 32 | 24.0 / 477.3 | 16.0 / 710.3 | 471.5 | 634.4 | 32.0 / 727.1 | 18.0 / 1272.4 | 723.4 | 1135.7 |
| 16 | 20.0 / 287.0 | 13.0 / 434.2 | 283.5 | 426.2 | 24.0 / 482.3 | 18.0 / 638.6 | 479.8 | 636.3 |
| 8 | 18.0 / 158.2 | 13.0 / 216.7 | 157.6 | 215.2 | 20.0 / 289.0 | 16.0 / 359.4 | 286.1 | 356.7 |

#### 能效分析
尽管张量核心拥有令人瞩目的性能，其能效也值得关注。出色的能耗比将在经济和环境两方面带来收益。我们选择 mma 进行能耗测试，因为 mma 是当前兼容的指令，且之前的代码可以直接在最新的 Hopper 架构上运行。我们测试了表 VII 中最大的运算形状。mma 指令的能效如表 XI 所示。在密集指令方面，H800 的平均能效分别是 A100 和 RTX4090 的 1.60 倍和 1.69 倍。在稀疏指令方面，H800 的平均能效分别是 A100 和 RTX4090 的 1.33 倍和 1.39 倍。我们可以发现 H800 具有显著更高的能效。

**表 XI: mma 指令下最大形状的功耗与能效**
*(T=类型, D=密集, S=稀疏; P=功耗(瓦特), E=效率(TFLOPS/瓦特))*

| A/B | C/D | T | A100 P(W) | A100 E | H800 P(W) | H800 E | 4090 P(W) | 4090 E |
|-----|-----|---|-----------|--------|-----------|--------|-----------|--------|
| FP16 | FP16 | D | 173.4 | 1.79 | 188.6 | 2.62 | 189.1 | 1.89 |
| FP16 | FP16 | S | 198.8 | 3.13 | 187.2 | 3.86 | 214.0 | 3.33 |
| FP16 | FP32 | D | 188.5 | 1.61 | 196.7 | 2.49 | 154.1 | 1.16 |
| FP16 | FP32 | S | 216.1 | 2.79 | 194.9 | 3.70 | 165.9 | 2.15 |
| TF32 | FP32 | D | 214.7 | 0.71 | 254.9 | 0.97 | 174.3 | 0.51 |
| TF32 | FP32 | S | 235.7 | 1.28 | 232.5 | 1.56 | 187.9 | 0.95 |
| INT8 | INT32 | D | 178.4 | 3.41 | 165.3 | 5.92 | 201.4 | 3.53 |
| INT8 | INT32 | S | 193.9 | 6.24 | 163.3 | 8.79 | 219.8 | 6.47 |

### D. Transformer Engine 性能

#### Te.Linear 分析
我们广泛评估了不同形状、数据类型和硬件设置下的线性层性能（图 4）。利用 Transformer Engine，我们使用 FP8 张量核心为线性层加速矩阵乘法。我们的发现表明，GPU 利用率和吞吐量随矩阵尺寸增大而提高。FP8 性能受到来自数据格式转换和量化算子开销的影响。对于较小的矩阵尺寸，FP8 的吞吐量低于 FP16 或 FP32。然而当 N=8192 时，FP8 的性能优势开始显现。当 N=16384 时，使用 FP8 的 H800 和 4090 几乎达到了 FP16 两倍的吞吐量。这凸显了 FP8 的高吞吐量潜力，但也表明需要特定条件才能实现最佳的计算密度。

*（图 4: 使用 te.Linear 在不同硬件配置和数据类型下对两个相同大小矩阵 D(NxN)=A(NxN)xB(NxN) 进行矩阵乘法的吞吐量对比。横轴: N (1024, 2048, 4096, 8192, 16384); 纵轴: 吞吐量 GFLOPS）*

![图 4](figures/luo2024_hopper/page-08.png)


#### Te.TransformerLayer 分析
Transformer Engine 将整个 Transformer 层结构浓缩为 `te.TransformerLayer`。图 5 展示了相同输入文本下的延迟，提供了使用 `te.TransformerLayer` 时不同硬件设置和数据类型之间的性能对比。随着计算密度的增加，H800 在计算方面的优势变得明显。值得注意的是，FP16 相比 FP32 几乎有两倍的速度。在 hidden_size > 4096 时，FP8 优于 FP16，但并未达到 FP16 性能的两倍。这是因为 Transformer 层中的一些模块仍未使用 FP8 精度进行计算和数据移动。

*（图 5: 使用 te.TransformerLayer 在不同硬件配置和数据类型下对相同输入文本的延迟对比。横轴: Hidden Size (1024, 2048, 4096, 5120, 8192); 纵轴: 延迟 ms）*

![图 5](figures/luo2024_hopper/page-08.png)


#### LLM 推理吞吐量结果
我们测试了最先进的 decode-only 模型在不同数据类型下的推理性能，如表 XII 所示。我们将输入长度和文本生成长度设置得相对较短，且 decode-only 模型在推理期间是内存受限的，因此 FP8 张量核心的计算优势并不显著。此外，由于当前 Transformer Engine 未提供全面的支持，模块间的数据传输仍然以 FP16/FP32 进行，没有算子融合。当模型大小和输入数据长度增加，并且具备良好的算子融合支持时，有可能实现一定程度的提升。

**表 XII: 不同模型尺寸在不同 GPU 和不同数据类型下的推理吞吐量 (Tokens/s)**

| GPU | 模型 | FP32 | BF16 | FP8 |
|-----|------|------|------|-----|
| 4090 | llama-3B | 414.08 | 425.19 | 429.31 |
| 4090 | llama-2-7B | OOM | 350.69 | OOM |
| A100 | llama-3B | 674.50 | 670.87 | 537.92 |
| A100 | llama-2-7B | 400.88 | 548.57 | 474.42 |
| A100 | llama-2-13B | OOM | 420.81 | 356.11 |
| H800 | llama-3B | 679.45 | 624.10 | - |
| H800 | llama-2-7B | 568.91 | 502.65 | - |
| H800 | llama-2-13B | 357.57 | 399.38 | - |

### E. Hopper 的新特性

#### DPX（动态规划指令）
图 6 和图 7 显示了在三台被测 GPU 上 DPX 函数的延迟和吞吐量。由于 RTX4090 和 A100 的 DPX 是软件模拟实现的，它们的性能几乎相同。可以观察到的是，对于 relu 指令，H800 的性能显著优于其他二者。对于 16 位操作，H800 也有显著的加速，最高可达 13 倍。

然而，并非所有函数在 Hopper 上都有加速效果。对于某些简单操作（例如 `__viaddmax_s32`，接受三个有符号整数 (s1, s2, s3) 并返回 max(s1+s2, s3)），我们发现三台设备的性能接近。实际上，通过观察 SASS 代码，我们发现 Hopper 上使用了新指令（VIMNMX）。与之前的 IMNMX 相比，性能似乎没有显著提高。但总体而言，具备 DPX 硬件加速的 Hopper 架构比前代架构具有更好的性能。

此外，`__vibmax_s32` 的数据在 RTX4090 和 A100 上不可用。原因是编译优化将此函数优化为一条 max 指令。如果我们想要阻止这种优化，吞吐量测量将受到很大影响。

另一个发现是，在 H800 上，当启动的 block 数量小于 SM 数量时，DPX 函数的吞吐量与 block 数量成正比。当 block 数量恰好超过 SM 数量的整数倍时，吞吐量急剧下降，并随着 block 数量增加逐渐恢复到最大水平。当 block 数量是 SM 数量的整数倍时达到最大吞吐量。因此，我们有充分的理由推断 DPX 加速单元位于 SM 级别。

*（图 6: 不同设备上 DPX 函数的延迟，时钟周期。展示 _lu, _s3, _u3, _re, x_s3, 16x, 6x2 等各类 DPX 函数的延迟对比）*

![图 6](figures/luo2024_hopper/page-09.png)


*（图 7: 不同设备上 DPX 函数的吞吐量，ops/clk/SM。展示各类 DPX 函数的吞吐量对比）*

![图 7](figures/luo2024_hopper/page-09.png)


#### 异步数据移动
表 XIII 和表 XIV 分别展示了 H800 和 A100 上 AsyncPipe 与 SyncShare 实现的吞吐量对比。值得注意的是，在较小的 block 大小（如 8x8 和 16x16）下，AsyncPipe 通常在两种 GPU 上都优于 SyncShare。例如，在 block 大小为 8x8 时，AsyncPipe 在 H800 上平均性能提升 39.5%，在 A100 上平均提升 19.6%。原因是在小 block 大小下，不足的 warp 数量阻碍了隐藏同步共享内存复制延迟的能力。相反，AsyncPipe 中的两级流水线允许不同阶段同时进行数据移动和计算。然而，随着 block 大小增加，收益逐渐减少。在 H800 上即使 block 大小为 32x32，AsyncPipe 的吞吐量往往不及 SyncShare。较大的 block 大小导致高 warp 并发性，有效掩盖了共享内存复制的延迟。

**表 XIII: H800 上 globalToShmemAsyncCopy 的基准测试结果（计算吞吐量，GFlops/s）**

| block 大小: 8x8 | Blocks/SM: 1 | 2 | 4 | 8 | 16 | 32 | 性能提升 |
|-----------------|--------------|----|----|----|----|----|---------|
| AsyncPipe | 516.69 | 998.45 | 1808.5 | 2931.29 | 3315.38 | 3615.99 | **39.5%** |
| SyncShare | 327.86 | 646.58 | 1191.48 | 2117.56 | 2736.06 | 2861.75 | |

| block 大小: 16x16 | Blocks/SM: 1 | 2 | 4 | 8 | 16 | 32 | 性能提升 |
|-------------------|--------------|----|----|----|----|----|---------|
| AsyncPipe | 2650.06 | 4531.02 | 5038.26 | 5510.76 | 5728.71 | 5929.61 | **9.7%** |
| SyncShare | 2372.41 | 3821.71 | 4713.84 | 5147.53 | 5309.23 | 5512.41 | |

| block 大小: 32x32 | Blocks/SM: 1 | 2 | 4 | 8 | 16 | 32 | 性能提升 |
|-------------------|--------------|----|----|----|----|----|---------|
| AsyncPipe | 5570.17 | 6112.92 | 6372.73 | 6496.21 | 6592.66 | 6592.87 | **-1.8%** |
| SyncShare | 5782.03 | 6280.8 | 6465.53 | 6600.58 | 6649.46 | 6631.11 | |

**表 XIV: A100 上 globalToShmemAsyncCopy 的基准测试结果（计算吞吐量，GFlops/s）**

| block 大小: 8x8 | Blocks/SM: 1 | 2 | 4 | 8 | 16 | 32 | 性能提升 |
|-----------------|--------------|----|----|----|----|----|---------|
| AsyncPipe | 379.03 | 798.5 | 1544.15 | 2429.93 | 2825.64 | 2888.84 | **19.6%** |
| SyncShare | 379.03 | 742.93 | 1325.88 | 1982.38 | 2112.6 | 2256.17 | |

| block 大小: 16x16 | Blocks/SM: 1 | 2 | 4 | 8 | 16 | 32 | 性能提升 |
|-------------------|--------------|----|----|----|----|----|---------|
| AsyncPipe | 2198.21 | 2566.83 | 3821.09 | 4205.72 | 4413.69 | 4527.82 | **4.9%** |
| SyncShare | 1754.73 | 2974.9 | 3724.42 | 4015.96 | 4207.57 | 4316.63 | |

| block 大小: 32x32 | Blocks/SM: 1 | 2 | 4 | 8 | 16 | 32 | 性能提升 |
|-------------------|--------------|----|----|----|----|----|---------|
| AsyncPipe | 4453.52 | 4863.73 | 5020.21 | 5106.74 | 5150.78 | 5129.68 | **1.7%** |
| SyncShare | 4428.55 | 4917.25 | 5024.77 | 5025.45 | 4996.66 | 5028.47 | |

#### 分布式共享内存
SM-to-SM 网络延迟为 180 个时钟周期，相比 L2 缓存降低了 32%。这验证了该网络的优势，有助于实现从生产者到消费者的高效数据交换。

在图 8 中，针对不同的集群和 block 大小展示了 SM-to-SM 吞吐量。正如类似基准测试中通常观察到的，更大的 block 大小和更多可并行化的指令会带来更高的吞吐量。在集群大小为 2 时观察到接近 3.27 TB/s 的峰值吞吐量，在集群大小为 4 时降至 2.65 TB/s。有趣的是，随着集群中更多 block 竞争 SM-to-SM 带宽，总体吞吐量越来越低。虽然更大的集群大小可以为更多 block 减少数据移动延迟，但会加剧吞吐量竞争。通过选择最佳的 block 和集群大小来平衡这一权衡，是一个重要的探索方向。

*（图 8: SM-to-SM 网络的数据通信吞吐量。"ILP" 指可并行化的数据移动指令数量。横轴: Block Size (64, 128, 256, 512, 1024); 纵轴: 吞吐量 TB/s; 左图: cluster size=2, 右图: cluster size=4, 四条曲线 ILP=1,2,4,8）*

![图 8](figures/luo2024_hopper/page-10.png)


图 9 展示了使用分布式共享内存的直方图吞吐量。首先，最佳集群大小因 block 大小而异（block 大小 128 时 CS=4，block 大小 512 时 CS=2）。增加 block 和集群大小会使 SM-to-SM 网络利用率饱和，可能因资源争用而降低整体性能。其次，当 CS=1 时，Nbins 从 1024 到 2048 出现显著的性能下降。更大的 Nbins 需求更多的共享内存空间，并限制 SM 上的活跃 block 数量。利用集群机制在同一集群内分配 Nbins 可增强 block 并发性，从而缓解此问题。最后，尽管在 block 大小=512 时共享内存不是活跃 block 数量的限制因素，但选择适当的集群大小可通过利用 SM-to-SM 网络资源减轻片上共享内存流量压力，最终提升整体性能。

*（图 9: 使用分布式共享内存的直方图应用性能。横轴: Nbins (256, 512, 1024, 2048); 纵轴: 吞吐量 (元素处理数/秒); 左图: block size=128, 四条曲线 CS=1,2,4,8; 右图: block size=512, 四条曲线 CS=1,2,4,8）*

![图 9](figures/luo2024_hopper/page-10.png)


---

## V. 结论

本文通过指令级基准测试深入研究了最新三代 NVIDIA GPU 架构的内存层次和张量核心性能。我们发现 Hopper 架构在内存带宽和张量核心方面展现出的优势与官方声明一致。值得注意的是，在张量核心方面，我们需要使用最新的 wgmma 指令才能充分发挥第四代张量核心的全部性能。我们分析了不同架构在库级和应用级的 AI 性能，强调了不同精度的影响。实验表明，当运算规模相对较大时，低精度数据类型将展现出更大的优势。此外，我们探索了 Hopper 架构的关键特性：DPX、异步数据移动和分布式共享内存。我们的研究增强了对最新架构特性和性能的理解，有助于优化算法设计和提升应用性能。

---

## 致谢

本研究还得到了国家自然科学基金（No. 62302126）、深圳市科技计划项目（No. RCBS20221008093125065、No. JCYJ20220818102414030、No. JSGGKQTD20221101115655027）、香港研究资助局 RIF 资助（合同号 R6021-20）以及香港研究资助局 CRF 资助（合同号 C7004-22G 和 C1029-22G）的支持。

---

## 参考文献

[1] L. Floridi and M. Chiriatti, "Gpt-3: Its nature, scope, limits, and consequences," *Minds and Machines*, vol. 30, no. 4, pp. 681–694, 2020.

[2] W. Sun, A. Li, T. Geng, S. Stuijk, and H. Corporaal, "Dissecting tensor cores via microbenchmarks: Latency, throughput and numeric behaviors," *IEEE Transactions on Parallel and Distributed Systems*, vol. 34, no. 1, pp. 246–261, 2023.

[3] S. Hong and H. Kim, "An integrated GPU power and performance model," in *International Symposium on Computer Architecture (ISCA)*, 2010.

[4] L. Braun, S. Nikas, C. Song, V. Heuveline, and H. Froning, "A simple model for portable and fast prediction of execution time and power consumption of GPU kernels," *ACM Transactions Architecture and Code Optimization*, vol. 18, no. 1, dec 2021.

[5] X. Wang, K. Huang, A. Knoll, and X. Qian, "A hybrid framework for fast and accurate GPU performance estimation through source-level analysis and trace-based simulation," in *2019 IEEE International Symposium on High Performance Computer Architecture (HPCA)*, 2019, pp. 506–518.

[6] Q. Wang and X. Chu, "GPGPU performance estimation with core and memory frequency scaling," *IEEE Transactions on Parallel and Distributed Systems*, vol. 31, no. 12, pp. 2865–2881, 2020.

[7] X. Mei, Q. Wang, and X. Chu, "A survey and measurement study of gpu dvfs on energy conservation," *Digital Communications and Networks*, vol. 3, no. 2, pp. 89–100, 2017.

[8] Y. Arafa, A. ElWazir, A. ElKanishy, Y. Aly, A. Elsayed, A.-H. Badawy, G. Chennupati, S. Eidenbenz, and N. Santhi, "Verified instruction-level energy consumption measurement for nvidia gpus," in *Proceedings of the 17th ACM International Conference on Computing Frontiers*, 2020, pp. 60–70.

[9] R. van Stigt, S. N. Swatman, and A.-L. Varbanescu, "Isolating gpu architectural features using parallelism-aware microbenchmarks," in *Proceedings of the 2022 ACM/SPEC on International Conference on Performance Engineering*, 2022, pp. 77–88.

[10] Y. Arafa, A.-H. A. Badawy, G. Chennupati, N. Santhi, and S. Eidenbenz, "Low overhead instruction latency characterization for nvidia gpgpus," in *2019 IEEE High Performance Extreme Computing Conference (HPEC)*. IEEE, 2019, pp. 1–8.

[11] M. Khairy, Z. Shen, T. M. Aamodt, and T. G. Rogers, "Accel-sim: An extensible simulation framework for validated GPU modeling," in *2020 ACM/IEEE 47th Annual International Symposium on Computer Architecture (ISCA)*, 2020, pp. 473–486.

[12] A. Bakhoda, G. L. Yuan, W. W. Fung, H. Wong, and T. M. Aamodt, "Analyzing cuda workloads using a detailed gpu simulator," in *2009 IEEE international symposium on performance analysis of systems and software*. IEEE, 2009, pp. 163–174.

[13] J. Leng, T. Hetherington, A. ElTantawy, S. Gilani, N. S. Kim, T. M. Aamodt, and V. J. Reddi, "GPUWattch: Enabling energy optimizations in GPGPUs," in *Proceedings of the 40th Annual International Symposium on Computer Architecture*, ser. ISCA '13, 2013, p. 487–498.

[14] N.-M. Ho and W.-F. Wong, "Exploiting half precision arithmetic in nvidia gpus," in *2017 IEEE High Performance Extreme Computing Conference (HPEC)*. IEEE, 2017, pp. 1–7.

[15] D. Yan, W. Wang, and X. Chu, "Optimizing batched Winograd convolution on GPUs," in *Proceedings of the 25th ACM SIGPLAN Symposium on Principles and Practice of Parallel Programming*, ser. PPoPP '20, 2020, p. 32–44.

[16] H. Wong, M.-M. Papadopoulou, M. Sadooghi-Alvandi, and A. Moshovos, "Demystifying gpu microarchitecture through microbenchmarking," in *2010 IEEE International Symposium on Performance Analysis of Systems & Software (ISPASS)*. IEEE, 2010, pp. 235–246.

[17] X. Mei, K. Zhao, C. Liu, and X. Chu, "Benchmarking the memory hierarchy of modern gpus," in *Network and Parallel Computing: 11th IFIP WG 10.3 International Conference, NPC 2014, Ilan, Taiwan, September 18-20, 2014. Proceedings 11*. Springer, 2014, pp. 144–156.

[18] X. Mei and X. Chu, "Dissecting GPU memory hierarchy through microbenchmarking," *IEEE Transactions on Parallel and Distributed Systems*, vol. 28, no. 1, pp. 72–86, 2017.

[19] Z. Jia, M. Maggioni, B. Staiger, and D. P. Scarpazza, "Dissecting the NVIDIA Volta GPU architecture via microbenchmarking," *arXiv preprint arXiv:1804.06826*, 2018.

[20] Z. Jia, M. Maggioni, J. Smith, and D. P. Scarpazza, "Dissecting the NVidia Turing T4 GPU via microbenchmarking," *arXiv preprint arXiv:1903.07486*, 2019.

[21] S. Markidis, S. W. D. Chien, E. Laure, I. B. Peng, and J. S. Vetter, "NVIDIA tensor core programmability, performance & precision," in *2018 IEEE International Parallel and Distributed Processing Symposium Workshops (IPDPSW)*, 2018, pp. 522–531.

[22] M. Martineau, P. Atkinson, and S. McIntosh-Smith, "Benchmarking the NVIDIA V100 GPU and tensor cores," in *Euro-Par 2018: Parallel Processing Workshops*. Cham: Springer International Publishing, 2019, pp. 444–455.

[23] D. Yan, W. Wang, and X. Chu, "Demystifying tensor cores to optimize half-precision matrix multiply," in *2020 IEEE International Parallel and Distributed Processing Symposium (IPDPS)*, 2020, pp. 634–643.

[24] M. A. Raihan, N. Goli, and T. M. Aamodt, "Modeling deep learning accelerator enabled GPUs," in *2019 IEEE International Symposium on Performance Analysis of Systems and Software (ISPASS)*, 2019, pp. 79–92.

[25] M. Fasi, N. J. Higham, M. Mikaitis, and S. Pranesh, "Numerical behavior of NVIDIA tensor cores," *PeerJ Computer Science*, vol. 7, p. e330, 2021.

[26] Z. Tang, Y. Wang, Q. Wang, and X. Chu, "The impact of gpu dvfs on the energy and performance of deep learning: An empirical study," in *Proceedings of the Tenth ACM International Conference on Future Energy Systems*, 2019, pp. 315–325.

[27] Y. Wang, Q. Wang, S. Shi, X. He, Z. Tang, K. Zhao, and X. Chu, "Benchmarking the performance and energy efficiency of ai accelerators for ai training," in *2020 20th IEEE/ACM International Symposium on Cluster, Cloud and Internet Computing (CCGRID)*. IEEE, 2020, pp. 744–751.

[28] R. Saavedra and A. Smith, "Measuring cache and TLB performance and their effect on benchmark runtimes," *IEEE Transactions on Computers*, vol. 44, no. 10, p. 1223–1235, Jan 1995. [Online]. Available: http://dx.doi.org/10.1109/12.467697

[29] R. Saavedra-Barrera, "CPU performance evaluation and execution time prediction using narrow spectrum benchmarking," Jan 1992.

[30] NVIDIA Corporation. (2023) CUDA documentation: Parallel thread execution. [Online]. Available: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html

[31] NVIDIA. (2022) Transformerengine. [Online]. Available: https://github.com/NVIDIA/TransformerEngine

[32] A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, L. Kaiser, and I. Polosukhin, "Attention is all you need," *Advances in neural information processing systems*, vol. 30, 2017.

[33] A. Paszke, S. Gross, F. Massa, A. Lerer, J. Bradbury, G. Chanan, T. Killeen, Z. Lin, N. Gimelshein, L. Antiga et al., "Pytorch: An imperative style, high-performance deep learning library," *Advances in neural information processing systems*, vol. 32, 2019.

[34] T. Dao, D. Fu, S. Ermon, A. Rudra, and C. Re, "Flashattention: Fast and memory-efficient exact attention with IO-awareness," *Advances in Neural Information Processing Systems*, vol. 35, pp. 16 344–16 359, 2022.

[35] H. Touvron, T. Lavril, G. Izacard, X. Martinet, M.-A. Lachaux, T. Lacroix, B. Roziere, N. Goyal, E. Hambro, F. Azhar et al., "Llama: Open and efficient foundation language models," *arXiv preprint arXiv:2302.13971*, 2023.

[36] H. Touvron, L. Martin, K. Stone, P. Albert, A. Almahairi, Y. Babaei, N. Bashlykov, S. Batra, P. Bhargava, S. Bhosale et al., "Llama 2: Open foundation and fine-tuned chat models," *arXiv preprint arXiv:2307.09288*, 2023.

[37] N. Shazeer, "GLU variants improve transformer." *arXiv: Learning*, Feb 2020.

[38] B. Zhang and R. Sennrich, "Root mean square layer normalization," *Neural Information Processing Systems*, Dec 2019.

[39] W. Kwon, Z. Li, S. Zhuang, Y. Sheng, L. Zheng, C. H. Yu, J. E. Gonzalez, H. Zhang, and I. Stoica, "Efficient memory management for large language model serving with pagedattention," in *Proceedings of the ACM SIGOPS 29th Symposium on Operating Systems Principles*, 2023.

[40] OpenAI. Introducing ChatGPT. [Online]. Available: https://openai.com/blog/chatgpt
