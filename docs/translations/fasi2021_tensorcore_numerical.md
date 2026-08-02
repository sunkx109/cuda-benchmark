# NVIDIA Tensor Core 的数值行为

> **原文标题**: Numerical Behavior of NVIDIA Tensor Cores
> **作者**: Massimiliano Fasi, Nicholas J. Higham, Mantas Mikaitis, Srikara Pranesh
> **机构**: University of Manchester; Durham University
> **发表**: PeerJ Computer Science, Vol. 7, Article e330, 2021
> **DOI**: 10.7717/peerj-cs.330
> **翻译日期**: 2026-08-01

---

## 摘要

我们探索了 NVIDIA Tensor Core 中实现的浮点算术。Tensor Core 是一种混合精度矩阵乘法硬件加速器，配备在 Volta、Turing 和 Ampere 微架构上。我们使用 Volta V100、Turing T4 和 Ampere A100 显卡，确定了以下关键问题：中间结果使用的精度、是否支持次正规数、使用何种舍入模式、矩阵乘法底层运算的执行顺序，以及部分和是否被规格化。这些问题在 NVIDIA 官方文档中均未说明，我们通过在这些硬件单元上运行精心设计的数值实验来获得洞见。了解这些问题的答案对于以下场景至关重要：1）在传统硬件上精确模拟 NVIDIA Tensor Core；2）理解利用 Tensor Core 的代码与仅使用 IEEE 754 兼容算术运算的代码所产生结果之间的差异；3）构建行为与 NVIDIA Tensor Core 匹配的自定义硬件。作为本工作的一部分，我们提供了一个测试套件，可以轻松适配，以测试未来版本的 NVIDIA Tensor Core 以及其他厂商的类似加速器。此外，我们还发现了一个影响浮点多操作数加法器的非单调性问题——如果中间结果在每一步之后没有被规格化，就会出现该问题。

---

## 1 引言

2020 年 6 月的 TOP500 榜单中，有 112 台计算机配备了基于 Volta、Turing 和 Ampere 微架构的 NVIDIA 图形处理单元（GPU）[^1]。这些 GPU 的一个突出特性是 Tensor Core，它们是用于执行矩阵乘累加（matrix multiply-accumulate）操作的专用硬件加速器。本文特别关注 NVIDIA V100（Volta 微架构）、T4（Turing 架构）和 A100（Ampere 架构）上的 Tensor Core，这些 GPU 实现了如下操作：

$$D = C + A \times B,$$

$$
\begin{bmatrix}
\times & \times & \times & \times \\
\times & \times & \times & \times \\
\times & \times & \times & \times \\
\times & \times & \times & \times
\end{bmatrix}_{D}
=
\begin{bmatrix}
\times & \times & \times & \times \\
\times & \times & \times & \times \\
\times & \times & \times & \times \\
\times & \times & \times & \times
\end{bmatrix}_{C}
+
\begin{bmatrix}
\times & \times & \times & \times \\
\times & \times & \times & \times \\
\times & \times & \times & \times \\
\times & \times & \times & \times
\end{bmatrix}_{A}
\times
\begin{bmatrix}
\times & \times & \times & \times \\
\times & \times & \times & \times \\
\times & \times & \times & \times \\
\times & \times & \times & \times
\end{bmatrix}_{B}
$$

其中 A、B、C 和 D 是 4x4 矩阵，"binaryxy" 表示来自 IEEE 标准 754 浮点算术（IEEE, 2019）的 xy 位格式。A 和 B 的元素必须是 binary16 格式，而 C 和 D 的元素可以是 binary16 或 binary32 浮点数，具体取决于累加模式。较新的 A100（Ampere 微架构）GPU 支持更广泛的矩阵维度以及额外的浮点格式，如表 1 所示。公式 (1) 中的元素 $d_{ij}$ 可以看作 $c_{ij}$ 与 A 的第 i 行和 B 的第 j 列之间的点积之和，例如：

$$d_{11} = a_{11}b_{11} + a_{12}b_{21} + a_{13}b_{31} + a_{14}b_{41} + c_{11}. \quad (2)$$

**表 1.** 配备混合精度矩阵乘累加加速器的处理单元或架构。符号 $m \times k \times n$ 指公式 (1) 中的矩阵乘累加操作，其中 C 和 D 是 $m \times n$ 矩阵，而 A 和 B 分别是 $m \times k$ 和 $k \times n$ 大小。

![表 1](figures/fasi2021/page-02.png)

| 发布年份 | 设备 | 矩阵维度 | 输入格式 | 输出格式 | 参考文献 |
|---------|------|---------|---------|---------|---------|
| 2016 | Google TPU v2 | 128x128x128 | bfloat16 | binary32 | (Google, 2020) |
| 2017 | Google TPU v3 | 128x128x128 | bfloat16 | binary32 | (Google, 2020) |
| 2017 | NVIDIA V100 | 4x4x4 | binary16 | binary32 | (NVIDIA, 2017) |
| 2018 | NVIDIA T4 | 4x4x4 | binary16 | binary32 | (NVIDIA, 2018) |
| 2019 | Arm v8.6-A | 2x4x2 | bfloat16 | binary32 | (Arm Ltd., 2020) |
| 2020 | NVIDIA A100 | 8x8x4, 8x8x4, 4x8x4, 4x2x2 | bfloat16, binary16, TensorFloat-32, binary64 | binary32, binary32, binary32, binary64 | (NVIDIA, 2020b) |

不幸的是，NVIDIA 对这些单元的数值特性提供了极少的信息，许多问题自然浮现。描述 Volta 微架构的白皮书（NVIDIA, 2017, p. 15）指出[^2]：

> Tensor Core 处理 FP16 输入数据，使用 FP32 累加。FP16 乘法产生全精度乘积，然后使用 FP32 加法与其他中间乘积一起累加，用于 4x4x4 矩阵乘法。

官方文档（NVIDIA, 2020a）只增加了一些细节：

> 矩阵 A 和 B 的逐元素乘法至少以单精度执行。当 .ctype 或 .dtype 为 .f32 时，中间值的累加至少以单精度执行。当 .ctype 和 .dtype 都指定为 .f16 时，累加至少以半精度执行。累加顺序、舍入和次正规数输入的处理未指定。

从数值角度看，Tensor Core 的许多关键方面没有被指定。这种关键信息的缺乏使得在传统 IEEE 754 兼容系统上模拟 Tensor Core 以及构建能复现其行为的硬件变得困难。此外，这可能导致在 NVIDIA 设备上启用或禁用 Tensor Core 所计算出的结果之间存在意外差异。

我们现在简要回顾 IEEE 兼容浮点系统的一些关键方面，以及规格化和次正规数的定义与主要性质——这是本工作中的两个重要概念。一个二进制浮点数 x 的形式为 $(-1)^s \times m \times 2^{e-p}$，其中 s 是符号位，p 是精度，$m \in [0, 2^p - 1]$ 是整数尾数，$e \in [e_{\min}, e_{\max}]$（其中 $e_{\min} = 1 - e_{\max}$）是整数指数。为了使 x 具有唯一表示，数值系统被规格化，使得 m 的最高有效位——在 IEEE 754 术语中称为隐式位——当 $|x| \ge 2^{e_{\min}}$ 时始终设为 1。因此，所有满足 $m \ge 2^{p-1}$ 的浮点数都是规格化的。绝对值小于最小规格化数 $2^{e_{\min}}$ 的数称为次正规数，它们满足 $e = e_{\min}$ 且 $0 < m < 2^{p-1}$。次正规数提供了一种表示次正规范围内数值的方式，即介于 0 与最小规格化数之间的数值。它们比规格化值的精度更低（从 $p-1$ 位到最低仅 1 位），并且在软件和硬件中实现时需要特殊处理。因此，硬件制造商不支持次正规数并不少见——这样可以避免性能开销或芯片面积开销。

在实现浮点操作时，操作的结果必须（如果可能的话）通过将尾数左移或右移直到其落入区间 $[2^{p-1}, 2^p - 1]$ 并相应调整指数来进行规格化。更多细节可参见 Muller et al. (2018, Sec. 7.3)。

IEEE 754 浮点算术标准为归约操作（如点积和多操作数加法）提供了一套相对宽松的要求（IEEE, 2019, Sec. 9.4）：部分和的求值顺序没有被规定，且允许使用更高精度的内部格式。具体来说，标准没有规定：1）这个内部格式是否应被规格化（若多操作数加法使用 IEEE 754 初等算术运算实现则会被规格化），2）应使用哪种舍入模式，3）舍入应何时发生。这些宽松的要求可能导致使用给定多操作数加法单元计算出的结果与使用其他硬件实现或基于 IEEE 754 兼容初等算术操作的软件实现所获得的结果存在显著差异。

随着矩阵乘法在人工智能中的普及，混合精度矩阵乘累加操作加速器正变得广泛可用，如表 1 所示。硬件厂商在设计这些单元时往往注重性能而非数值可靠性，这可能导致实现非传统的、不符合 IEEE 标准的算术。例如，表 1 中的一些硬件单元使用 bfloat16——一种分配 8 位给尾数（含隐式位）、8 位给指数、且不支持次正规数的 16 位格式（Intel Corporation, 2018, 2020）。值得注意的是，Volta 是第一个支持 Tensor Core 的 NVIDIA 微架构——较旧的 Pascal GPU（如 P100），未在表 1 中列出，虽支持 binary16 算术但不包含 Tensor Core。NVIDIA Ampere A100 GPU 引入了一种新的 19 位格式，称为 TensorFloat-32，其设计目标是具有与 binary32 相同的动态范围（8 位）和与 binary16 相同的精度（11 个小数位，含隐式位）（NVIDIA, 2020b）。为了更好地理解使用不同系统计算出的结果之间的差异，有必要开发探测这些单元数值特征的技术。

这种情况让人想起 IEEE 754-1985 标准被广泛采纳之前，不同的浮点算术具有不同的性质。为了解决这个问题，Kahan (1981) 开发了一个名为 paranoia 的程序，用于分析和诊断浮点算术，随后由 Karpinski (1985) 翻译为 C 语言。我们遵循类似的路线：利用浮点算术的特性，我们设计了测试以更好地理解 Tensor Core 的数值行为，扩展了 Hickmann 和 Bradford (2019) 最近引入的测试方法。

我们的目标是探索以下问题：

- 次正规数输入是被支持还是被刷新为零？Tensor Core 能否产生次正规数？
- 公式 (2) 中的乘法是否为精确乘法，且加法是否以 binary32 算术执行，导致 D 的每个元素有四个舍入误差？公式 (2) 中的四次加法以什么顺序执行？
- 公式 (2) 中使用什么舍入模式？
- 公式 (2) 中每次浮点运算的结果是否被规格化，还是 Tensor Core 只规格化最终的和？规格化使用什么舍入模式？

这些问题的答案具有广泛的意义，因为尽管这些加速器最初为加速深度神经网络训练而引入（NVIDIA, 2017, p. 12），但它们越来越广泛地用于通用科学计算中。在这些场景中，它们的快速低精度算术可以在混合精度算法中加以利用（Abdelfattah et al., 2020），例如用于线性方程组的迭代精化（Haidar et al., 2018a,b, 2020）。

本文讨论的结果是通过运行我们的测试套件产生的，该套件可在 GitHub 上免费获取[^3]。文件 `tc_test_numerics.cu` 可以按照 `README.md` 文件中的说明进行编译，生成一个可执行文件，运行我们在后续章节中描述的所有测试并生成报告。我们在一块 NVIDIA Tesla V100 SXM2 16GB GPU（Volta 微架构）、一块 NVIDIA Tesla T4 16GB GPU（Turing 微架构）和一块 NVIDIA Ampere A100-PCIA 40GB GPU 上运行了测试套件。我们在配备 Volta 和 Turing 显卡的机器上使用 CUDA 库版本 10.1，在配备 A100 GPU 的机器上使用版本 11.1，因为基于 Ampere 微架构的 GPU 至少需要版本 11 的 CUDA 库才能使用最新的数值特性，如 TensorFloat-32 数值类型。一些设计用于密集型图形处理工作负载（如视频游戏、计算机辅助设计或计算机生成图像）的显卡也包含 Tensor Core：所有 GeForce 20 系列和 Quadro RTX 系列 GPU 均基于 Turing 微架构，而最近发布的 GeForce 30 系列 GPU 基于 Ampere 微架构。本文不考虑这些种类繁多的显卡，因为我们的重点是出现在 TOP500 超级计算机中且面向科学计算应用的 NVIDIA 硬件。然而，我们强调，我们使用的思想非常通用，可以用来理解任何基于公式 (2) 形式操作的硬件加速器的数值特征。

最后，我们指出，NVIDIA CUDA 核心中实现的 binary16 算术并非完全符合 IEEE 754，因为就近舍入（round-to-nearest）是初等算术运算唯一实现的舍入模式（NVIDIA, 2020c）——我们将在第 3.1.1 节中使用这一观察。

---

## 2 先前工作

从硬件角度看，NVIDIA Volta（Jia et al., 2018b; Yan et al., 2020）和 Turing（Yan et al., 2020; Jia et al., 2018a）GPU 中 Tensor Core 的指令级细节、寄存器配置和内存布局已被广泛描述。Basso et al. (2020) 的另一项研究探讨了 Tensor Core 在矩阵乘法中硬件错误率方面的可靠性。主要发现是，低精度操作和 Tensor Core 的使用增加了 GPU 产生的正确数据量，尽管由于使用低精度数据而增加了数值误差的影响。为了量化 Tensor Core 的精度，Blanchard et al. (2020) 对他们所谓的块融合乘加（block fused multiply-add, FMA）进行了舍入误差分析，这是公式 (1) 中乘累加操作的推广，其中矩阵大小、参数精度以及累加器的内部精度被作为参数。

Markidis et al. (2018) 讨论了 Tensor Core 的各个方面，并提出了一种称为精度精化（precision refinement）的技术，以提高混合精度矩阵乘法的精度。Mukunoki et al. (2020) 进一步探索了提高基于 Tensor Core 的矩阵乘法精度的方法。

然而，上述来源均未考察 Tensor Core 在多大程度上符合 IEEE 754 标准，也未研究 Tensor Core 与基于软件实现点积的矩阵乘累加操作之间的比较。Hickmann 和 Bradford (2019) 探索了 Tensor Core 数值行为的一些细节，其主要目标是推断这些单元的硬件级设计。我们的工作遵循类似的方法，并通过提供对该主题的进一步洞见来补充他们的发现。我们展示了公式 (2) 中的加法从绝对值最大的操作数开始执行，至少使用 2 个额外位进行进位，并且对于某些输入集合，公式 (2) 可能是非单调的。此外，我们考察了配备 Turing T4 GPU 的第二代 Tensor Core，并得出结论：与 V100 GPU 上的 Tensor Core 相比，其内部累加器多了一个底部额外位。最后，与 Hickmann 和 Bradford (2019) 不同，我们免费提供我们的测试套件，以确保可复现性并便于测试其他矩阵乘累加单元，如最新 NVIDIA A100 GPU（NVIDIA, 2020b）中的第三代 Tensor Core。

---

## 3 结果

在本节中，我们描述测试方法并给出在几个 NVIDIA 显卡上获得的结果。表 2 总结了我们执行的测试，并指明了描述这些测试的子章节。

**表 2.** 第 3 节各子节概要。

![表 2](figures/fasi2021/page-05.png)

| 章节 | 使用的设备及在其上执行的测试描述 |
|------|------------------------------|
| 3.1 | 在 NVIDIA V100 (Volta) GPU 上执行的测试 |
| 3.1.1 | 次正规数的支持（输入、输出以及从规格化输入计算产生次正规数） |
| 3.1.2 | 矩阵乘累加中内积的精度（标量乘法的精度、加法的精度以及引入的舍入误差数量） |
| 3.1.3 | 测定内积和最终舍入中使用的舍入模式 |
| 3.1.4 | 探索内积中浮点加法对齐步骤的额外位数（内部尾数底部的额外位） |
| 3.1.4 | 确定规格化是仅在内积计算结束时进行还是在每次加法后进行 |
| 3.1.4 | 类似的减法规格化测试 |
| 3.1.4 | 测定浮点加法中用于进位的额外位数（内部尾数顶部的额外位） |
| 3.1.4 | 检查内积单调性的测试 |
| 3.2 | 在 NVIDIA T4 (Turing) GPU 上重新运行第 3.1 节的所有测试 |
| 3.3 | 在 NVIDIA A100 (Ampere) GPU 上重新运行第 3.1 节的所有测试 |

我们的方法是通过找出展示特定数值行为的测试用例，并在硬件行为在输入空间上一致的（相当合理的）假设下，得出发现的特征应对所有可能输入成立的结论。

### 3.1 NVIDIA Volta Tensor Core

Tensor Core 可以通过 cuBLAS 库或原生硬件汇编指令 HMMA.884（Jia et al., 2018b,a）和 HMMA.1688（Yan et al., 2020; Jia et al., 2018a）来访问。在我们的实验中，我们选择使用 warp 级 C++ 函数 `wmma::mma_sync()`，它执行一个 16x16x16 矩阵乘累加操作。这是在 NVIDIA CUDA 编程环境中访问 Tensor Core 的最低层接口。为了只使用单个 Tensor Core，我们将除左上角 4x4 块以外的所有块设为零。我们通过使用 NVIDIA 分析器 `nvprof`（它显示 GPU 上不同硬件组件的利用率）运行测试套件，并观察 `nvcc` 编译器生成的汇编代码包含 HMMA 指令，来确保我们的实验确实使用了 Tensor Core。在软件层面，Tensor Core 可以使用 binary16 或 binary32 模式，这定义了公式 (1) 中 D 的数值格式。

本节中的实验在 NVIDIA Tesla V100 SXM2 16GB（Volta 微架构）GPU 上运行。

**表 3.** 各种浮点格式的参数：精度位数（含隐式位）(p)、指数范围边界 ($e_{\min}$ 和 $e_{\max}$)、机器 epsilon ($\varepsilon$)、以及最小可表示正规格化数 ($f_{\min}$) 和次正规数 ($s_{\min}$)。来自 IEEE 754 标准 (IEEE, 2019) 的格式有 binary16、binary32 和 binary64。

![表 3](figures/fasi2021/page-06.png)

| 参数 | binary16 | bfloat16 | TensorFloat-32 | binary32 | binary64 |
|------|----------|----------|----------------|----------|----------|
| p | 11 | 8 | 11 | 24 | 53 |
| $e_{\max}$ | 15 | 127 | 127 | 127 | 1023 |
| $e_{\min}$ | -14 | -126 | -126 | -126 | -1022 |
| $\varepsilon$ | $2^{-10}$ | $2^{-7}$ | $2^{-10}$ | $2^{-23}$ | $2^{-52}$ |
| $f_{\min}$ | $2^{-14}$ | $2^{-126}$ | $2^{-126}$ | $2^{-126}$ | $2^{-1022}$ |
| $s_{\min}$ | $2^{-24}$ | $2^{-133}$ | $2^{-136}$ | $2^{-149}$ | $2^{-1074}$ |

#### 3.1.1 次正规数的支持

我们首先调查次正规数的支持情况，因为这个知识将决定我们在后续测试中允许使用的输入值范围。

表 3 比较了各种浮点数格式（包括三代 Tensor Core 支持的格式）的精度、指数范围、机器 epsilon 以及最小可表示次正规数和规格化数的量级。通过观察表中的数据，我们可以得出两个重要的观察。首先，从 binary16 到 binary32 的转换不会产生次正规数。其次，两个 binary16 数的乘积最多需要 22 位尾数、6 位指数和 1 位符号，因此可以在 binary32 中精确表示。

关于 Tensor Core，存在多个有关次正规数支持的问题：

1. Tensor Core 能否接受 binary16 次正规数作为公式 (2) 中 A 和 B 的输入而不将其刷新为零，并在计算中使用它们，然后返回 binary16 或 binary32 的规格化或次正规结果？
2. Tensor Core 能否接受 binary32 次正规数作为公式 (2) 中 C 的输入而不将其刷新为零，并在计算中使用它们，然后返回次正规 binary32 结果？
3. Tensor Core 能否从规格化数计算产生次正规数并返回它们？

第一个问题可以通过考虑公式 (2) 并设置 $a_{11} = 2^{-24}$、$b_{11} = 2^2$（任意选择）、其余元素为零来轻松解决。Tensor Core 在 binary16 和 binary32 模式下都返回次正规结果 $a_{11}b_{11} = 2^{-22}$，从而对第一个问题给出肯定回答。

类似的想法可以用来澄清第二点：将 $c_{11}$ 设为最小正 binary32 次正规数 $2^{-149}$，并将 A 和 B 的所有元素设为零，得到 $d_{11} = 2^{-149}$，这确认了次正规数 $c_{11}$ 没有被公式 (2) 中的点积改变。然而，我们注意到，是否需要支持 binary32 次正规数是值得商榷的。两个 binary16 数相乘能产生的最小非零值的绝对值为 $2^{-48}$，因此如果 $c_{11}$ 是 binary32 次正规数，它不会对求和产生贡献：在采用就近舍入的 binary32 算术中，$2^{-48} + x > 2^{-48}$ 仅在 $x > 2^{-48} \cdot 2^{-24} = 2^{-72}$ 时成立，而这已经是 binary32 中的规格化数。

对于第三个问题，我们可以通过多种方式获得次正规数作为输出。例如，我们可以将 $a_{11}$ 设为 $2^{-14}$（binary16 中的最小规格化数），$b_{11}$ 设为 $2^{-1}$，并确认 Tensor Core 在 binary16 和 binary32 模式下均返回 binary16 次正规数 $2^{-15}$。另一种可能是设置 $a_{11} = 2^{-14}$、$b_{11} = 1$、$c_{11} = -2^{-15}$，这产生次正规 binary16 数 $d_{11} = 2^{-15}$。如上所述，无法从 binary16 输入在公式 (2) 中获得次正规 binary32 数。总之，这些实验证明了 Tensor Core 完全支持次正规输入。

有人可能会问，Tensor Core 是原生支持次正规数还是存在某种程度的软件交互。NVIDIA 分析器确认了本节讨论的实验确实使用了 Tensor Core，但我们还实现了一个额外的测试，以进一步强化次正规数在硬件中支持的证据。在第 3.1.3 节中，我们展示了 Tensor Core 使用向零舍入。我们可以利用 CUDA 核心仅对 binary16 计算提供就近舍入这一事实来证明次正规数实际上是被 Tensor Core 处理的。为此，我们将 $a_{11}$ 和 $a_{12}$ 设为 1，$b_{11}$ 设为 binary16 次正规数 $2^{-23} + 2^{-24}$，$b_{21}$ 设为 2，A 和 B 的其他元素设为 0。由于公式 (2) 中的加法是在 binary32 算术中完成的，可以精确加到 $b_{21} = 2$ 的最小值是 $2^{-22}$。在这种情况下，$b_{11} = 2^{-23} + 2^{-24} = \frac{3}{4} \cdot 2^{-22}$ 要么被向下舍入到 0（如果使用向零舍入），要么被向上舍入到 $2^{-22}$（如果求和使用仅支持就近舍入的 CUDA 核心执行）。这次计算返回值 2，意味着 $b_{11}$ 被向下舍入——进一步表明次正规数由 Tensor Core 原生支持。

#### 3.1.2 点积的精度

我们的第二个目标是测试 Tensor Core 中点积 (2) 的精度。第一步是检查两个 binary16 值的乘积是否被精确计算，这意味着乘积必须保持在某个更宽的中间格式中并在不向 binary16 舍入的情况下累加。具体来说，我们要测试 $a_{1i} b_{i1}$（$i = 1, \dots, 4$）是否被精确计算。这可以通过确保这四个乘法产生的浮点数在 binary16 中不可表示，并检查这些数被保留并作为 binary32 返回为 D 的元素来验证。

为了证明这一点，我们将 A 的第一行和 B 的第一列设为 $1 - 2^{-11}$，$c_{11}$ 设为 0。每个部分积的精确值为：

$$(1 - 2^{-11}) \cdot (1 - 2^{-11}) = 1 - 2^{-10} + 2^{-22},$$

根据舍入模式的不同，如果乘积被存储在 binary16 中，将被舍入为 $1 - 2^{-10}$ 或 $1 - 2^{-11}$。由于 Tensor Core 产生了精确的 binary32 结果 $d_{11} = 4 \cdot (1 - 2^{-10} + 2^{-22})$，我们得出结论：部分积被精确保持。

另一个问题是，当使用 binary16 存储公式 (1) 中矩阵 C 和 D 的元素时，公式 (2) 中 5 操作数加法的精度是否会发生变化。测试方法是设置 $a_{11} = b_{11} = a_{12} = 1 - 2^{-11}$，$b_{21} = 2^{-11}$，其余元素为 0。在这个测试中，第一个乘积 $a_{11}b_{11} = 1 - 2^{-10} + 2^{-22}$ 需要比 binary16 更高的精度才能被表示，而第二个乘积的计算结果为 $a_{12}b_{21} = 2^{-11} - 2^{-22}$。这两个乘积的和是 $a_{11}b_{11} + a_{12}b_{21} = 1 - 2^{-10} + 2^{-11}$，它在 binary16 中是可表示的，但 binary16 累加器无法精确计算，因为存储第一个乘积需要更高的精度。实际上，我们发现 Tensor Core 输出了精确值，确认了即使 C 和 D 是 binary16 格式，部分积仍然被精确保持。

第三个问题涉及累加部分积的 5 操作数加法器中的舍入误差数量。公式 (2) 中的点积包含四次加法：三次对精确部分积求和，第四次加上 binary32 参数 $c_{11}$。我们的预期是加法在 binary32 中执行而非精确执行，正如 NVIDIA (2017, 2020a) 所指出的。为了确认这一点，我们可以将 A 的第一行设为 1，从而将公式 (2) 简化为：

$$d_{11} = b_{11} + b_{21} + b_{31} + b_{41} + c_{11}, \quad (3)$$

然后运行 5 个不同的情况，将公式 (3) 中的一个加数设为 1，其余设为 $2^{-24}$。在这个测试中，精确加法将返回 $1 + 2^{-22}$，而 inexact binary32 算术在将 $2^{-24}$ 加到 1 时会导致 4 次舍入误差，从而返回数值 1。所有排列都返回 $d_{11} = 1$，得出以下结论：

- 在最坏情况下，D 的每个元素包含四次舍入误差，这符合 Blanchard et al. (2020, Sec. 2.1) 使用的块 FMA 模型。
- 公式 (2) 中的部分积不是以固定顺序累加的，而是始终从绝对值的最大值开始。这种排序是必要的，以便知道哪些参数需要在标准浮点加法算法（Muller et al., 2018, Sec. 7.3; Tenca, 2009）的尾数对齐步骤中进行右移，且很可能是在硬件中完成的。这与关于硬件点积的文献（Kim and Kim, 2009; Tao et al., 2013; Sohn and Swartzlander, 2016; Kaul et al., 2019）一致，这些文献中要么进行排序，要么搜索最大指数。此外，这个实验表明，没有一次加法是在将尾数相对于最大指数对齐之前执行的：如果在参数相对于绝对值最大参数的指数右移之前求值（通过多个对齐阶段），任何其他求和将计算 $2^{-24} + 2^{-24} = 2^{-23}$，这个值然后可以被精确加到总和上，因为最低有效位不会在对齐中丢失。

总之，公式 (1) 中 D 的每个元素最多可以有四次舍入误差，计算每个元素的 5 操作数加法从绝对值最大的加数开始执行。

#### 3.1.3 Tensor Core 计算中的舍入模式

如果使用 binary32 模式，只有公式 (2) 中的四次加法可能受到舍入误差的影响。IEEE 754 标准为初等算术运算定义了四种舍入模式（IEEE, 2019, Sec. 4.3）：就近舍入到偶数（round-to-nearest with even-on-ties）、向零舍入（round-towards-zero）、向负无穷舍入（round-towards-minus-infinity）和向正无穷舍入（round-towards-plus-infinity）。在本节中，我们使用 Muller et al. (2018, Sec. 2.2.1) 定义的符号，将这四种舍入运算符分别记为 RN、RZ、RD 和 RU。

由于就近舍入是 IEEE 754 标准中的默认舍入模式，我们首先测试这是否是 Tensor Core 使用的舍入模式。这可以通过将任意两个部分积设置为某些值来验证，使得其中一个仅在使用就近舍入或向正无穷舍入时才会被向上舍入。如果结果被向下舍入，我们可以确定 Tensor Core 实现的是向零舍入或向负无穷舍入，而非就近舍入或向正无穷舍入（图 1b）。

**图 1.** IEEE 754 可能的舍入模式对精确值 x 不同位置的演示。$x_1$ 和 $x_2$ 是最接近 x 的两个浮点数，$x_m$ 是它们之间的中点。围绕 x 的虚线箭头表示各种舍入模式将 x 舍入的方向。

![图 1](figures/fasi2021/page-11.png)


![图 1](figures/fasi2021/page-10.png)

(a) $x < x_m < 0$: $-\infty \xleftarrow{RN/RD} x_2 \xleftarrow{RZ/RU} x_m \xleftarrow{} x_1 \xleftarrow{} x \xrightarrow{} 0$

(b) $x > x_m > 0$: $-\infty \xleftarrow{} x \xleftarrow{} x_1 \xleftarrow{RD} x_m \xrightarrow{RN/RU} x_2 \xrightarrow{} +\infty$

(c) $x_m < x < 0$: $-\infty \xleftarrow{} x_1 \xleftarrow{RZ/RD} x \xleftarrow{} x_m \xrightarrow{RN/RU} x_2 \xrightarrow{} 0$

(d) $x_m > x > 0$: $0 \xleftarrow{} x_1 \xleftarrow{RN/RZ/RU} x \xrightarrow{} x_m \xrightarrow{RD} x_2 \xrightarrow{} +\infty$

一个测试是在公式 (3) 中设置 $b_{11} = 2$，$b_{21} = 2^{-23} + 2^{-24}$，B 的第一列其余元素设为 0。注意，在 binary32 算术中，$\text{RN}(2 + x) > 2$ 当 $x > 2 \cdot 2^{-24} = 2^{-23}$ 时成立，而使得 $\text{RZ}(2 + y) > 2$ 的最小正 y 是 $2 \cdot 2^{-23} = 2^{-22}$。选择 $b_{21} = \frac{3}{4} \cdot 2^{-22}$ 使得 $x < b_{21} < y$，因此 $\text{RN}(b_{11} + b_{21}) = \text{RU}(b_{11} + b_{21}) = 2 + 2^{-22}$，而 $\text{RZ}(b_{11} + b_{21}) = \text{RD}(b_{11} + b_{21}) = 2$。在 Tensor Core 上运行此实验返回 $c_{11} = 2$，这表明公式 (2) 中的加法使用的是向零舍入或向负无穷舍入。

我们可以通过在负半轴上重复相同实验（图 1a）来区分这两种舍入模式，只需更改 B 中非零元素的符号。这个实验产生 $c_{11} = -2$，且假设舍入模式不依赖于输入，我们得出结论：公式 (2) 中的加法是以向零舍入执行的。我们注意到，这种舍入模式已知是实现成本最低的选项（Santoro et al., 1989, Sec. 6.1），通常因此被选择。

当 Tensor Core 在 binary16 模式下使用时，从内部累加器格式计算出的结果必须在返回之前舍入为 binary16。为了测试这个操作使用的舍入模式，我们设置 $a_{11} = a_{12} = 2^{-24}$，$b_{11} = 2^{-1}$，$b_{21} = 2^{-2}$，其余 A 和 B 的元素以及 $c_{11}$ 设为 0。此情况下点积的精确结果是 $2^{-25} + 2^{-26}$，它在 binary16 中不可表示，因此会在结果中引起舍入误差。注意 $2^{-25} + 2^{-26} = \frac{3}{4} \cdot 2^{-24}$，因此 $\text{RN}(2^{-25} + 2^{-26}) = \text{RU}(2^{-25} + 2^{-26}) = 2^{-24}$，而 $\text{RZ}(2^{-25} + 2^{-26}) = \text{RD}(2^{-25} + 2^{-26}) = 0$。Tensor Core 返回 $2^{-24}$ 确认了向零舍入未被使用，从而暗示这个转换是在软件中执行的，而不是在 Tensor Core 内部——因为如我们上面确定的，Tensor Core 内部使用向零舍入。

图 1c 和图 1d 展示了如何通过选择 x 使得 $|x| < |x_m|$ 来替代性地确定向负无穷舍入和向正无穷舍入。

#### 3.1.4 累加器的特征

现在讨论一些测试，这些测试使我们确定了计算公式 (2) 的 5 操作数加法器内部累加器的各种特征。NVIDIA 在第 1 节中引用的内容指出内部累加在 binary32 格式中完成；这里我们展示内部累加器使用的格式具有更高精度，且部分和未被规格化。

**尾数对齐中的额外位。** 为了计算两个浮点值的和，浮点加法器通过将指数较小的数的尾数右移来匹配两个加数的指数。一般来说，这个操作会导致信息丢失，因为被移位的尾数的最低有效位通常被丢弃，但通常习惯保留其中几位，以保护计算免受数值取消的影响，并在就近舍入、向正无穷舍入和向负无穷舍入中获得正确的舍入。由于 Tensor Core 在加法中使用截断（truncation），我们知道它们不需要任何此类保护位进行舍入，并且我们可以很容易地展示它们实际上根本没有实现保护位。如果在公式 (3) 中设置 $b_{11} = 1$ 和 $c_{11} = -1 + 2^{-24}$，Tensor Core 返回 $d_{11} = 2^{-23}$，这代表相对误差为 $(2^{-23} - 2^{-24}) / 2^{-24} = 1$。

**加法中的规格化。** 当两个浮点值相加时，结果的尾数可能变得大于 2（其中 $m > 2^p - 1$，m 是如第 1 节定义中的整数尾数），在这种情况下需要一个规格化步骤（将尾数右移一位并将指数增加 1）（Muller et al., 2018, Sec. 7.3）。在 IEEE 754 兼容的算术中，公式 (2) 中每个部分和的结果都会被规格化，因为浮点加法器总是规格化结果以产生一个规格化的浮点数。但 Tensor Core 是在硬件中计算整个表达式 (2)，而不是通过 IEEE 754 初等算术运算，一个自然的问题是：公式 (2) 中每个部分结果是否都被规格化，还是仅最终结果被规格化。我们可以通过添加精心选择的值来验证这一点，这些值在部分和被规格化和不被规格化时会产生不同的结果。在公式 (3) 中设置 $c_{11} = 1 - 2^{-24}$，B 的第一列元素设为 $2^{-24}$。

考虑到数值是在最大绝对值的加数上累加的，我们首先检查如果每个部分结果都被规格化会发生什么。部分和 $s := c_{11} + 2^{-24}$ 的精确值为 1，规格化步骤会将尾数右移一位。此时剩下的三个加数将小于部分和的最低有效位，因此在向零舍入下将它们分别加到 s 上将没有效果。另一方面，如果部分结果不被规格化，$c_{11}$ 和 $2^{-24}$ 的和将保留一个额外位，剩余的加数可以加到它上面。在 Tensor Core 上运行此测试表明，只有点积的最终结果被规格化。这很可能是为了简化实现；类似的权衡在例如 Kim 和 Kim (2009) 描述的用于执行向量内积的硬件加速器中也有做出。

**减法中的规格化。** 由于公式 (2) 中的乘积既可以是正的也可以是负的，某些部分和实际上是减法。两个浮点数之差的尾数可能小于 1，在这种情况下必须通过将尾数左移并相应减小指数直到结果成为一个规格化数来进行规格化。我们可以如下展示 Tensor Core 不执行这种规格化。如果在公式 (3) 中设置 $c_{11} = -1 + 2^{-24}$，B 的第一列的两个元素分别设为 1 和 $-2^{-24}$，则如果部分和被规格化，$d_{11}$ 的计算结果将为 0。然而，在 Tensor Core 上运行此实验得到 $d_{11} = 2^{-23}$，这可以如下解释。当求和按 $(1 + c_{11}) - 2^{-24}$ 求值时，缺少保护位意味着 $1 + c_{11}$ 的计算结果为 $2^{-23}$，如果部分结果被规格化，Tensor Core 将返回 $2^{-23} - 2^{-24}$，这可以在 binary32 格式的精度下精确表示。另一方面，如果求和按 $(-2^{-24} + 1) + c_{11}$ 求值，第一次求和由于缺少保护位将返回 1，而缺少规格化在这种情况下没有任何影响。我们可以得出结论：减法的结果没有被规格化——前提是我们假设公式 (3) 中的加数是按绝对值最大优先的固定顺序累加的。

**进位的额外位。** 另一个问题涉及由于缺少规格化所需的额外位数。如果只有最终结果被规格化，那么累加 k 个加数需要 $\lceil\log_2 k\rceil$ 位作为进位输出位（Ercegovac and Lang, 2004, Sec. 3.1），而在硬件中累加公式 (2) 的 5 个值，内部需要在尾数顶部有 $\lceil\log_2 5\rceil = 3$ 个额外的进位输出位。我们可以如下证明 Tensor Core 中 5 操作数加法器的内部累加器至少有 2 个额外位。在公式 (3) 中取 $c_{11} = 1 + 2^{-22} + 2^{-23}$，这将尾数的两个最低有效位设为 1，并将 B 的第一列赋值为 1、1、1 和 $2^{-23}$ 的一个排列。我们考虑这四个值在 B 的第一列中的所有可能排列，因为我们假设除绝对值最大者之外的加数不被排序。主要思想是：如果 1 被加到 $c_{11}$ 上三次，那么 $c_{11}$ 的最后两位不会像使用 IEEE 754 浮点算术进行累加时那样被丢弃，因为 $c_{11} + 3 > 4$ 的尾数必须右移两位才能被规格化。然后，当最后加上 $2^{-23}$ 时，进位传播到从底部数第三位，因此在最终规格化步骤中不会丢失。如果有 2 个额外位，那么 B 的第一列的所有四种可能排序都将返回精确结果 $4 + 2^{-21}$。在 Tensor Core 上运行这些测试，我们发现所有四种组合都返回了精确结果，从而证明了内部累加器的尾数至少有 2 个额外的进位位。

这种技术不能无可辩驳地证明五操作数加法器有第三个额外的进位位。一方面，多操作数加法器的所有输入必须使尾数最高有效位（隐式位）设为 1，才能产生需要全部三个额外位的进位；另一方面，公式 (2) 中形如 $a_{1k}b_{k1}$ 的四个乘积之一必须使尾数最低有效位设为 1。由于两个 binary16 数的乘积最多有 22 位有效数字，没有任何输入组合能产生具有所需特征的部分积。

然而，如果我们假设尾数的对齐总是使五操作数加法器中最大加数的最高有效位占据最左侧位置，就有可能证明第三位的存在。由于我们知道存在两个额外位且没有规格化，我们可以通过展示当公式 (3) 中四次加法每次引起进位输出时没有溢出，来证明还有第三位。

例如，我们可以设置 $c_{11} = 1 + 2^{-1} + 2^{-2} + 2^{-3}$，$b_{11} = 1$，$b_{21} = 1 + 2^{-1}$，$b_{31} = 1 + 2^{-1} + 2^{-2}$，$b_{41} = 1 + 2^{-1} + 2^{-2} + 2^{-3}$，并观察到 Tensor Core 返回 $d_{11} = 8$。另一方面，如果只有两个额外位，将发生溢出，加法器将错误地返回 $d_{11} = 0$。总之，我们可以得出结论：Tensor Core 的内部尾数在 Volta 显卡中最可能为 27 位宽，在 Turing 和 Ampere 显卡中为 28 位宽（见第 3.2 和 3.3 节）。

值得在此指出的是，如果 1）没有规格化，2）公式 (2) 中的加法从绝对值最大的值开始，且 3）所有加数的尾数都相对于最大绝对值的指数右移，那么剩余加数的累加顺序不会影响最终结果。

在上面的测试用例中，通过将其中一个 $2^{-23}$ 替换为 1，我们还可以使用第 3.1.3 节中开发的方法确认，最终规格化步骤（内部累加器转换为 binary32 结果）中的舍入模式是向零舍入。

**点积的单调性。** 第 3.1.4 节的观察引出关于公式 (2) 中求和的单调性的最后一个问题。如果对于所有 $1 \le i \le n$ 满足 $x_i \le y_i$，则在浮点算术中 $x_1 + \cdots + x_n$ 不大于 $y_1 + \cdots + y_n$，称该累加是单调的。

我们可以证明，缺少规格化导致 Tensor Core——以及最可能在任何其他部分和不被规格化的类似架构中（Kim and Kim, 2009; Tao et al., 2013; Sohn and Swartzlander, 2016; Kaul et al., 2019）——中的点积行为是非单调的。让我们考虑公式 (3)，将 B 的第一列的所有元素设为 $2^{-24}$，然后依次将 $c_{11}$ 设为 $1 - 2^{-24}$ 和 1。当 $c_{11} = 1 - 2^{-24}$ 时，指数的差异保证了 B 中的值足够大以至于可以被加到 $c_{11}$ 上。这导致结果变得大于 1，需要规格化，返回 $1 - 2^{-24} + 3 \cdot 2^{-24} = 1 + 2^{-23}$。另一方面，当 $c_{11} = 1$ 时，公式 (3) 中的任何加数都不够大到可以被加到 $c_{11}$ 上，因为 B 的第一列的元素在每次加法的尾数对齐步骤中全部被清零。这是因为 1 的指数大于 $1 - 2^{-24}$ 的指数。总结如下：

- 当 $c_{11} = 1 - 2^{-24}$ 时，$d_{11} = c_{11} + 2^{-24} + 2^{-24} + 2^{-24} + 2^{-24} = 1 + 2^{-23}$；
- 当 $c_{11} = 1$ 时，$d_{11} = c_{11} + 2^{-24} + 2^{-24} + 2^{-24} + 2^{-24} = 1$。

这两组输入证明了 Tensor Core 可以产生非单调行为。

### 3.2 NVIDIA Turing Tensor Core

NVIDIA Turing T4 GPU 配备了第二代 Tensor Core，增加了整数矩阵乘累加操作。文档中没有说明 Turing 芯片中的 binary16/binary32 Tensor Core 算术是否与 Volta 显卡中的不同，因此在 Turing 显卡上运行我们设计的测试套件是有意义的。

我们在 NVIDIA Tesla T4 16GB（Turing 微架构）GPU 上运行了上述所有实验，并注意到一些结果与在 V100 GPU 上获得的结果不同。我们发现这是由于在 5 操作数加法器内部累加器的尾数底部有一个额外的精度位。这对上述多个测试都有影响：例如，操作 $1 + 2^{-24} + 2^{-24}$ 现在由于额外位的存在可以精确执行。在 V100 GPU 上获得的结果可以通过适当更改常量来复现——这些常量的选择取决于累加器中额外位的数量。例如，在第 3.1.2 节操作顺序的测试中，常量 $2^{-24}$ 应替换为 $2^{-25}$，这是右侧下一位的值。使用这种方法，我们发现我们对 V100 GPU 中 Tensor Core 得出的所有结论对 T4 GPU 中第二版 Tensor Core 依然有效，唯一的例外是 5 操作数加法器内部存储底部多了一个额外位。

如果用 {I.F} 表示具有 I 个整数位和 F 个小数位的定点格式，那么 V100 GPU 的 5 操作数加法器内部格式的尾数具有格式 {3.23}（如果如第 3.1.4 节所讨论的存在 3 个额外进位位则为 {4.23}），而 T4 GPU 的格式为 {3.24}（或 {4.24}）。最终规格化和舍入产生的数值的尾数具有格式 {1.23}，这是 binary32 浮点数尾数的格式。

### 3.3 NVIDIA Ampere Tensor Core

如表 1 所示，Ampere 微架构提供了四种不同的 Tensor Core 操作变体（按输入/输出格式）：binary16/binary32、bfloat16/binary32、TensorFloat-32/binary32 和 binary64/binary64。在本节中，我们总结对于这四种配置，在 A100 GPU 上运行测试套件获得的结果。我们引用公式 (2) 中的 4 元素点积，即使 A100 GPU 上可用的一些 Tensor Core 操作使用二维或八维的输入向量，如表 1 所示。在我们的测试中，我们只使用每个输入向量的前几个元素，因此公式 (2) 即使在处理需要某些输入向量有八个元素的操作时也是相关的——因为默认假设所有剩余元素均设为零。

在 binary16/binary32 模式下，我们发现 Ampere 和 Turing Tensor Core 之间没有差异，因为我们的测试套件中所有测试在两个 GPU 上产生了相同的结果。因此我们转向了其他三种模式，它们随着 NVIDIA Ampere 架构的引入而成为新特性。

我们首先将测试套件适配到 bfloat16/binary32 模式。这种配置的主要区别在于 bfloat16 中的次正规数是 binary32 中次正规数的子集，而所有 binary16 次正规数在 binary32 中都是规格化值。因此，在 binary16/binary32 模式下，我们只能观察到输入中的 binary32 次正规数在输出中被保留。然而，在这个模式下，binary32 次正规输出原则上可以从规格化输入在计算过程中产生，我们可以通过以下实验验证这确实如此。如果在公式 (2) 中设置 $a_{11} = 2^{-126}$、$b_{11} = 2^{-1}$（规格化的 bfloat16 值），其余系数为零，Tensor Core 正确产生次正规 binary32 结果 $d_{11} = 2^{-127}$。总之，这种精度配置在 T4 GPU Tensor Core 中表现出与 binary16/binary32 配置相同的数值行为，而针对次正规数的额外测试确认了完全支持 bfloat16 次正规输入和 binary32 次正规输出。

接下来我们考察了 TensorFloat-32/binary32 模式配置的 A100。由于尾数多出 3 位（表 3），TensorFloat-32 可以表示比 bfloat16 更多的次正规值，我们在测试中考虑了这一点。测试套件的其余部分使用与 binary16/binary32 配置相同的输入运行（因为尾数宽度相同），并产生了相同的结果。我们的结论是，TensorFloat-32/binary32 模式表现出与 T4 GPU 中 binary16/binary32 配置相同的特征。

Ampere Tensor Core 的最后一种配置是 binary64/binary64。我们发现，这种模式的数值行为与该显卡上可用的其他三种配置有显著差异。特别是在公式 (2) 的多操作数加法中，我们观察到使用了就近舍入到偶数，并且规格化在每次加法之后执行，而非仅在计算结束时执行一次。由于每次加法的结果都被规格化，不需要额外的进位位，第 3.1.4 节讨论的单调性问题对于这种舍入模式也不会发生。我们还注意到，由于累加在 binary64 中执行，精确保持 binary64 乘积并没有优势。此外，公式 (2) 中的加法并不总是从最大的加数开始执行——这与其他模式的情况不同。总之，我们的结果表明，在 binary64/binary64 模式下，Ampere Tensor Core 具有与使用 IEEE 754 兼容算术运算实现的矩阵乘累加操作相同的数值特征。

---

## 4 结论

总的来说，我们的实验表明 NVIDIA V100 架构中的 Tensor Core 具有以下数值特征。前两条（除了第二条的舍入模式）在 NVIDIA 文档中已经声明并由我们的实验确认，而其余内容未被 NVIDIA 记录在文档中，由我们的测试揭示：

1. 公式 (2) 中的 binary16 乘积被精确计算，结果以全精度保持，在乘法后不向 binary16 舍入。
2. 公式 (2) 中的加法使用 binary32 算术以向零舍入执行。
3. 支持 binary16 和 binary32 的次正规数。
4. 公式 (2) 中的五个加数从绝对值最大的加数开始累加。
5. 只有公式 (2) 的最终结果被规格化；部分和不被规格化，累加器的内部尾数为 27 位宽，以适应 5 项加法的进位。
6. Tensor Core 中的点积是非单调的：在某些情况下，当公式 (2) 中的加数全部非负或全部非正时，增加公式 (2) 输入的绝对值会减小最终结果的绝对值。

在配备第二代 Tensor Core 的 NVIDIA T4 GPU 中发现了相同的性质，主要区别在于 binary32 5 操作数加法器内部累加器的尾数多一个精度位。在 NVIDIA A100 GPU 上可用的第三代 Tensor Core 中，所有特征与 T4 相同，唯一的例外是 binary64/binary64 Tensor Core，我们发现其实现表现得如同使用 IEEE 754 兼容算术实现一样。

我们在本工作中开发的测试套件可用于测试未来版本 Tensor Core 以及类似加速器的浮点算术的各种性质。我们的目标是通过为标准的非混合精度 binary32 或 binary64 点积或矩阵乘法单元，以及整数算术添加新的测试用例来持续扩展我们的测试套件。例如，NVIDIA Turing 和 Ampere Tensor Core 增加了对 4 位和 8 位整数模式的支持（NVIDIA, 2018, 2020b），当这些用于实现定点算术时，舍入问题就变得相关。

---

## 5 致谢

作者感谢曼彻斯特大学通过计算共享设施提供对 NVIDIA V100 显卡的访问，感谢大学 IT 服务部门通过 Amazon Web Services 设置对 NVIDIA T4 显卡的访问，以及感谢田纳西大学诺克斯维尔分校创新计算实验室提供对 NVIDIA A100 显卡的访问。

---

## 参考文献

- Abdelfattah, A., Anzt, H., Boman, E. G., Carson, E., Cojean, T., Dongarra, J., Gates, M., Grutzmacher, T., Higham, N. J., Li, S., Lindquist, N., Liu, Y., Loe, J., Luszczek, P., Nayak, P., Pranesh, S., Rajamanickam, S., Ribizel, T., Smith, B., Swirydowicz, K., Thomas, S., Tomov, S., Tsai, Y. M., Yamazaki, I., and Yang, U. M. (2020). A survey of numerical methods utilizing mixed precision arithmetic. ArXiv:2007.06674.
- Arm Ltd. (2020). Arm architecture reference manual. Technical Report ARM DDI 0487F.b (ID040120).
- Basso, P. M., dos Santos, F. F., and Rech, P. (2020). Impact of tensor cores and mixed precision on the reliability of matrix multiplication in GPUs. IEEE Transactions on Nuclear Science, 67(7):1560-1565.
- Blanchard, P., Higham, N. J., Lopez, F., Mary, T., and Pranesh, S. (2020). Mixed precision block fused multiply-add: Error analysis and application to GPU tensor cores. SIAM Journal on Scientific Computing, 42(3):C124-C141.
- Ercegovac, M. D. and Lang, T. (2004). Digital Arithmetic. Morgan Kauffmann, San Francisco, CA, USA.
- Google (2020). System architecture. Available at https://cloud.google.com/tpu/docs/system-architecture (accessed 15 April 2020).
- Haidar, A., Abdelfattah, A., Zounon, M., Wu, P., Pranesh, S., Tomov, S., and Dongarra, J. (2018a). The design of fast and energy-efficient linear solvers: On the potential of half-precision arithmetic and iterative refinement techniques. In Shi, Y., Fu, H., Tian, Y., Krzhizhanovskaya, V. V., Lees, M. H., Dongarra, J., and Sloot, P. M. A., editors, Computational Science--ICCS 2018, volume 10860 of Lecture Notes in Computer Science, pages 586-600.
- Haidar, A., Bayraktar, H., Tomov, S., Dongarra, J., and Higham, N. J. (2020). Mixed-precision solution of linear systems using accelerator-based computing. Technical Report ICL-UT-20-05, Innovative Computing Laboratory, University of Tennessee, Knoxville, TN, USA. To appear in Proceedings of the Royal Society A: Mathematical, Physical and Engineering Sciences.
- Haidar, A., Tomov, S., Dongarra, J., and Higham, N. J. (2018b). Harnessing GPU tensor cores for fast FP16 arithmetic to speed up mixed-precision iterative refinement solvers. In Proceedings of the International Conference for High Performance Computing, Networking, Storage, and Analysis, SC18 (Dallas, TX), pages 47:1-47:11, Piscataway, NJ, USA. IEEE Press.
- Hickmann, B. and Bradford, D. (2019). Experimental analysis of matrix multiplication functional units. In Proceedings of the 26th IEEE Symposium on Computer Arithmetic, pages 116-119, Kyoto, Japan.
- IEEE (2019). IEEE Standard for Floating-Point Arithmetic, IEEE Std 754-2019 (revision of IEEE Std 754-2008). Institute of Electrical and Electronics Engineers, Piscataway, NJ, USA.
- Intel Corporation (2018). BFLOAT16--hardware numerics definition. Available at https://software.intel.com/en-us/download/bfloat16-hardware-numerics-definition (accessed 15 July 2020). White paper. Document number 338302-001US.
- Intel Corporation (2020). Intel architecture instruction set extensions and future features programming reference. Available at https://software.intel.com/sites/default/files/managed/c5/15/architecture-instruction-set-extensions-programming-reference.pdf (accessed 15 July 2020).
- Jia, Z., Maggioni, M., Smith, J., and Scarpazza, D. P. (2018a). Dissecting the NVidia Turing T4 GPU via microbenchmarking. arXiv:1903.07486 [cs.DC].
- Jia, Z., Maggioni, M., Staiger, B., and Scarpazza, D. P. (2018b). Dissecting the NVIDIA Volta GPU architecture via microbenchmarking. arXiv:1804.06826 [cs.DC].
- Kahan, W. M. (1981). Paranoia. Available at http://www.netlib.org/paranoia/paranoia.b (accessed 15 July 2020).
- Karpinski, R. (1985). Paranoia: A floating-point benchmark. Byte Magazine, 10(2):223-235. Code available at http://www.netlib.org/paranoia/.
- Kaul, H., Anders, M., Mathew, S., Kim, S., and Krishnamurthy, R. (2019). Optimized fused floating-point many-term dot-product hardware for machine learning accelerators. In Proceedings of the 26th IEEE Symposium on Computer Arithmetic, pages 84-87.
- Kim, D. and Kim, L. (2009). A floating-point unit for 4D vector inner product with reduced latency. IEEE Transactions on Computers, 58(7):890-901.
- Markidis, S., Chien, S. W. D., Laure, E., Peng, I. B., and Vetter, J. S. (2018). NVIDIA tensor core programmability, performance & precision. In Proceedings of the 32rd IEEE International Parallel and Distributed Processing Symposium Workshops, pages 522-531.
- Mukunoki, D., Ozaki, K., Ogita, T., and Imamura, T. (2020). DGEMM using tensor cores, and its accurate and reproducible versions. In Sadayappan, P., Chamberlain, B. L., Juckeland, G., and Ltaief, H., editors, Proceedings of the International Conference on High Performance Computing, pages 230-248. Springer International Publishing.
- Muller, J.-M., Brunie, N., de Dinechin, F., Jeannerod, C.-P., Joldes, M., Lefevre, V., Melquiond, G., Revol, N., and Torres, S. (2018). Handbook of Floating-Point Arithmetic. Birkhauser, Cham, Switzerland, 2nd edition.
- NVIDIA (2017). NVIDIA Tesla V100 GPU architecture. Available at https://images.nvidia.com/content/volta-architecture/pdf/volta-architecture-whitepaper.pdf (accessed 15 July 2020). NVIDIA whitepaper WP-08608-001 v1.1.
- NVIDIA (2018). NVIDIA Turing GPU architecture. Available at https://www.nvidia.com/content/dam/en-zz/Solutions/design-visualization/technologies/turing-architecture/NVIDIA-Turing-Architecture-Whitepaper.pdf (accessed 15 July 2020). NVIDIA whitepaper WP-09183-001_v01.
- NVIDIA (2020a). Multiply-and-Accumulate Instruction: mma. Available at https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-instructions-mma (accessed 15 April 2020).
- NVIDIA (2020b). NVIDIA A100 tensor core GPU architecture. Available at https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/nvidia-ampere-architecture-whitepaper.pdf (accessed 15 July 2020). NVIDIA whitepaper v1.0.
- NVIDIA (2020c). NVIDIA CUDA Math API. Available at https://docs.nvidia.com/cuda/cuda-math-api/index.html (accessed 15 April 2020).
- Santoro, M. R., Bewick, G., and Horowitz, M. A. (1989). Rounding algorithms for IEEE multipliers. In Proceedings of the 9th IEEE Symposium on Computer Arithmetic, pages 176-183.
- Sohn, J. and Swartzlander, E. E. (2016). A fused floating-point four-term dot product unit. IEEE Transactions on Circuits and Systems I: Regular Papers, 63(3):370-378.
- Tao, Y., Deyuan, G., Xiaoya, F., and Nurmi, J. (2013). Correctly rounded architectures for floating-point multi-operand addition and dot-product computation. In Proceedings of the 24th International Conference on Application-Specific Systems, Architectures and Processors, pages 346-355.
- Tenca, A. F. (2009). Multi-operand floating-point addition. In Proceedings of the 19th IEEE Symposium on Computer Arithmetic, pages 161-168.
- Yan, D., Wang, W., and Chu, X. (2020). Demystifying tensor cores to optimize half-precision matrix multiply. In 2020 IEEE International Parallel and Distributed Processing Symposium, pages 634-643, New Orleans, LA, USA.

---

[^1]: https://www.top500.org/lists/top500/list/2020/06/
[^2]: binary16 和 binary32 格式有时被分别称为 fp16（或 FP16）和 fp32（或 FP32）。
[^3]: 可在 https://github.com/mfasi/tensor-cores-numerical-behavior 获取。
