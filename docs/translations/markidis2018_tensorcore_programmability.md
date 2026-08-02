# NVIDIA Tensor Core 的可编程性、性能与精度

> **原文标题**: NVIDIA Tensor Core Programmability, Performance & Precision
> **作者**: Stefano Markidis, Steven Wei Der Chien, Erwin Laure, Ivy Bo Peng, Jeffrey S. Vetter
> **发表**: IEEE IPDPSW 2018, arXiv:1803.04014
> **翻译日期**: 2026-08-01

---

## 摘要

NVIDIA Volta GPU 微架构引入了一种称为 Tensor Core 的专用单元，每个时钟周期可对一个 4x4 矩阵执行一次矩阵乘法累加操作。NVIDIA Tesla V100 加速器采用 Volta 微架构，提供 640 个 Tensor Core，在混合精度下理论峰值性能可达 125 Tflops/s。本文研究当前 NVIDIA Tensor Core 的编程方式、性能表现以及混合精度计算带来的精度损失。

目前，NVIDIA 提供了三种在 Tensor Core 上执行矩阵乘法累加的不同方式：CUDA Warp Matrix Multiply Accumulate (WMMA) API、基于 WMMA 的模板库 CUTLASS，以及 cuBLAS GEMM。经过对不同编程方式的实验，我们发现 NVIDIA Tensor Core 在 Tesla V100 GPU 上的混合精度性能可达 83 Tflops/s，分别是单精度和半精度的七倍和三倍。基于 WMMA 实现的批量 GEMM 性能达到 4 Tflops/s。虽然半精度输入导致的矩阵乘法精度损失可能在许多 HPC 应用中至关重要，但可以通过增加计算量来显著降低精度损失。我们的结果表明，使用矩阵乘法的 HPC 应用可以从 NVIDIA Tensor Core 中获得显著收益。

## 关键词

NVIDIA Tensor Core；GPU 编程；混合精度；GEMM

---

## I. 引言

基于 AI 的数据分析和深度学习应用市场（如自动驾驶软件）的兴起，促使多家公司开发专用硬件以提升大规模密集矩阵（张量）计算的性能。这对于深度学习应用的训练和推理都至关重要 [1]。例如，Google 设计了专门用于张量计算的张量处理单元（Tensor Processing Unit）[2]。最近，NVIDIA 发布了 Volta 微架构，其特点在于配备了称为 Tensor Core 的专用计算单元。

一个 NVIDIA Tensor Core 能够在一个 GPU 时钟周期内对 4x4 矩阵执行一次矩阵乘法累加操作。在混合精度模式下，Tensor Core 接收半精度浮点格式的输入数据，在半精度下执行矩阵乘法，并以单精度进行累加。

NVIDIA Tesla V100 GPU 总共提供 640 个 Tensor Core，理论峰值性能可达 125 Tflops/s。因此，像 NVIDIA DGX-1 这样集成了八块 Tesla V100 GPU 的系统，在混合精度下理论峰值性能可达 1 Pflops/s。即将到来的 pre-exascale 系统，如 Summit 超级计算机，每个计算节点配备六块通过高速 NVLink 互联的 Tesla V100 GPU，总计 4,600 个节点，将提供近 1,800 万个 Tensor Core！

虽然大型深度神经网络应用很可能从 NVIDIA Tensor Core 的使用中受益，但传统 HPC 应用如何利用 Tensor Core 仍不明确。我们预见三个挑战。第一是确定适合 Tensor Core 的编程模型。在本文中，我们试图理解哪种编程接口能够提供丰富的表达能力并同时实现最大性能。第二是量化使用 Tensor Core 在不同问题规模和工作负载下的性能提升。第三是量化使用混合精度操作时的精度损失，并设计提高精度的技术。我们预见这些挑战对于 HPC 社区至关重要，因为即将到来的超级计算机（如 Sierra 和 Summit）将配备 NVIDIA Tesla V100 GPU。在这些系统上运行的 HPC 应用需要利用 NVIDIA Tensor Core 才能达到最大性能。

本文的目标是通过对 NVIDIA Tensor Core 的最新研究来评估这三个挑战。我们特别关注 HPC 应用背景下的可编程性、性能和精度损失。主要贡献总结如下：

- 我们调研了当前在 NVIDIA Tensor Core 上执行张量操作的编程接口。
- 我们对 NVIDIA Tensor Core 在大规模矩阵乘法和批量矩阵乘法中的性能进行了表征，并将其与 CUDA Core 上相同操作的性能进行对比，以量化性能提升。
- 我们量化了不同矩阵规模下半精度矩阵输入导致的矩阵乘法精度损失。
- 我们提出了一种以增加计算量为代价来降低 Tensor Core 矩阵乘法精度损失的技术。

本文的组织结构如下：第二节首先介绍与张量架构相关的先前工作。第三节简要描述 NVIDIA Volta 微架构。第四节介绍当前编程 NVIDIA Tensor Core 的方法。第五节重点讨论 NVIDIA Tensor Core 混合精度带来的精度损失及降低精度损失的可能方法。第六节描述实验设置，第七节展示性能结果。最后，第八节讨论本文的主要结果并得出结论。

---

## II. 相关工作

近年来，基于 AI 的数据分析和深度神经网络应用变得越来越重要。这些应用推动了高效表达和支持张量操作的软硬件快速发展，张量操作是深度神经网络应用的基础。TensorFlow 是最流行的开源编程框架之一，它使用计算图，其中张量操作作为图的节点 [3]。Caffe、Torch 和 Microsoft CNTK 是其他流行的深度神经网络开发编程框架 [1]。

Krizhevsky 等人的开创性论文 [4] 确立了 GPU 作为训练深度神经网络的主力，并引发了深度学习应用的复兴。除本文讨论的 NVIDIA Tensor Core [5] 外，多家公司也在使用和开发用于高性能推理的专用硬件。Microsoft 部署了使用 FPGA 的 Catapult 系统 [6]。Movidius 开发了 Myriad 2 视觉处理单元 [7]。Google 设计并开发了专门用于推理工作负载的张量处理单元 (TPU)。TPU 的主要引擎是一个 MAC 矩阵乘法单元，包含 256x256 个 MAC，每个可在有符号或无符号整数上执行 8 位乘法加法。2017 年 12 月，Intel 宣布发布神经网络处理器 (NPP) [8]，它实现了一种新的张量操作内存架构。NPP 没有标准缓存，数据移动可通过软件编程。此外，神经形态硬件，如 IBM TrueNorth [9] 和 SpiNNaker [10] 芯片，模仿脉冲神经网络的功能。虽然它们的原始设计目的是模拟大脑，但也可能在 AI 应用中找到用途。

与传统 HPC 系统中使用的通用处理器相比，这些新架构通常具有更低的功耗和能耗。功耗降低主要来自通过使用更少比特数进行表示而降低的计算精度。在深度神经网络中，浮点数通过量化转换为窄精度。例如，TPU 在 8 位整数上操作。NVIDIA Tensor Core 遵循 IEEE 754 标准 [11]，使用混合浮点精度，即矩阵乘法输入为半精度，累加为单精度。Intel NPP 引入了一种新格式，称为 Flexpoint [12]。Flexpoint 使用定点乘法并共享一个指数以允许较大的动态范围。

虽然多项研究表明深度神经网络对低精度计算具有容忍性 [13], [14], [15]，但这类研究在 HPC 领域仍处于起步阶段。混合单双精度计算已经在 HPC 背景下进行了研究 [16], [17]。然而，这些新兴架构使用的精度相当窄，比单精度更小，该课题仍有待详细研究。

---

## III. NVIDIA Volta 架构

2017 年 5 月，NVIDIA 发布了 Volta GV100 GPU 架构和 Tesla V100 加速器，以加速 AI 和 HPC 应用。作为最大的硅芯片之一，Volta GPU 在 815 mm² 的芯片面积上集成了 211 亿个晶体管。

完整的 GV100 GPU 包含六个 GPU 处理集群 (GPC)。每个 GPC 包含七个纹理处理集群 (TPC) 和 14 个流多处理器 (SM)。同一封装中嵌入了 16 GB HBM2 内存，通过四个内存栈中的八个内存控制器连接。图 1 的简化示意图展示了 GV100 GPU 的架构。

Volta 微架构采用了全新的流多处理器 (SM) 设计 [18]（图 2）。每个 SM 被划分为四个处理块。每个块包含两个 Tensor Core、8 个 FP64 核心、16 个 FP32 核心、16 个 INT32 核心和一个特殊功能单元 (SFU)。Volta SM 设计的一个主要变化是 L1 数据缓存与共享内存子系统的整合。其每 SM 128 KB 的组合容量是 Volta 前代 GP100 GPU 数据缓存的 7 倍。此外，纹理单元和 SM 可以共享这个合并的 L1 缓存/共享内存，并可配置多达每 SM 96 KB 的共享内存。Tesla V100 加速器使用 80 个 SM，总计 2,560 个 FP64 核心、5,120 个 FP32 核心和 640 个 Tensor Core。

Volta SM 的一个新特性是使用 Tensor Core 进行混合精度操作。在每个周期中，一个 Tensor Core 可以执行 64 次浮点融合乘加 (FMA) 操作 [5]。FMA 操作以半精度接收输入值，而输出值可以是半精度 (FP16) 或全精度 (FP32)，如图 3 所示。FMA 的优点是只使用一次舍入操作而非两次，从而得到更精确的输出 [11]。

总体而言，Tesla V100 加速器每个周期最多可执行 40,960 次 FMA 操作，即 81,920 次浮点操作。Tesla V100 加速器基础时钟频率为 1.3 GHz，可提升至 1.53 GHz。理论最大性能半精度可达 31.4 Tflops/s，单精度 15.7 Tflops/s，双精度 7.8 Tflops/s，而 Tensor Core 可提供 125 Tflops/s。

Tensor Core 中的半精度数据和指令是高吞吐量的主要贡献因素。与单精度相比，半精度数据仅需要一半的内存带宽和存储空间，从而加快了数据传输速度。

---

## IV. 编程 NVIDIA Tensor Core

NVIDIA Tensor Core 基本上只执行一种操作：对 4x4 矩阵进行矩阵乘法累加。因此，NVIDIA Tensor Core 的编程接口只需能够表达 BLAS GEMM（通用矩阵乘法）操作即可。GEMM 操作包括两个矩阵 A 和 B 的乘法，并将结果累加到第三个矩阵 C 中，即 C = αAB + βC。下面我们介绍 Tensor Core 的不同编程接口，以展示其在不同抽象层次上的可编程性。

目前，编程 NVIDIA Tensor Core 的最低层接口是 CUDA 9 Warp Matrix Multiply and Accumulation (WMMA) API。CUDA 9 WMMA 是一个 CUDA 预览特性，未来版本可能会有所修改，且不保证向后兼容性。我们简要介绍它，因为目前它是唯一直接编程 Tensor Core 的方式，且未来的 API 可能基于 CUDA 9 WMMA 开发。

CUDA 9 允许我们编程对 16x16 矩阵执行基本的矩阵乘法累加。最近的 CUDA 9 版本（如 CUDA 9.1）也支持不同大小的非方阵乘法。需要注意的是，虽然 NVIDIA Tensor Core 在硬件层面实现了 4x4 矩阵乘法，但 CUDA 9 WMMA 只允许我们计算更大规模的矩阵乘法。这与 CUDA 的理念一致——运行远多于硬件计算单元的线程数（问题过度分解），以隐藏指令和内存延迟。

**代码片段 1**: CUDA 9 WMMA 提供了一种使用 CUDA Warp（32 线程）计算 16x16 矩阵乘法累加的直接方式。

```cuda
// 使用 NVIDIA Tensor Core 计算 AB
// 由 1 个 Warp（32 线程）执行的内核
__global__ void tensorOp(float *D, half *A, half *B) {
    // 1. 声明片段
    wmma::fragment<wmma::matrix_a, M, N, K, half, wmma::col_major> Amat;
    wmma::fragment<wmma::matrix_b, M, N, K, half, wmma::col_major> Bmat;
    wmma::fragment<wmma::accumulator, M, N, K, float, void> Cmat;
    // 2. 将输出初始化为零
    wmma::fill_fragment(Cmat, 0.0f);
    // 3. 将输入加载到片段中
    wmma::load_matrix_sync(Amat, A, M);
    wmma::load_matrix_sync(Bmat, B, K);
    // 4. 执行矩阵乘法
    wmma::mma_sync(Cmat, Amat, Bmat, Cmat);
    // 5. 将结果从片段存储到全局内存
    wmma::store_matrix_sync(D, Cmat, M, wmma::mem_col_major);
}
```

代码片段 1 展示了一个 CUDA 内核，它使用一个 CUDA Warp（32 线程）执行两个 16x16 矩阵的乘法。内核包含五个部分。第一，声明 WMMA 片段（用于存储输入矩阵的 GPU 寄存器内存）Amat、Bmat 和 Cmat。第二，将用于存储矩阵乘法结果的累加器片段 Cmat 设为零。第三，使用 `wmma::load_matrix_sync()` 将输入矩阵加载到片段 Amat、Bmat 中。第四，通过调用 `wmma::mma_sync()` 执行乘法。最后，将结果从片段 Cmat 移动到 GPU 全局内存中的 D。每个矩阵乘法累加应由一个 CUDA Warp（32 线程）执行。如果内核 tensorOp 以少于 32 线程启动，矩阵乘法结果是不确定的。另一方面，使用多于一个 Warp 的线程仍然会得到正确结果。

一个重要的问题是，二维张量以一维数组的形式提供。因此，我们需要声明一维数组应按行主序还是列主序解释。

### A. 矩阵乘法

虽然 CUDA 9 WMMA 提供了一种仅对固定大小矩阵执行 GEMM 的直接方式，但可以使用以下三种其他方法来计算任意大小的矩阵乘法：

- **使用 CUDA 9 WMMA 的分块矩阵乘法**。采用这种技术，结果矩阵 C 被分割成固定大小的分块（子矩阵），即 16x16，每个 C 分块的值可以通过对 A 和 B 分块乘法的结果求和来计算。这种用于矩阵乘法的分块技术在 GPU 编程中被广泛使用，以利用共享 GPU 内存。通常每个分块使用一个线程块 [19]，而在 CUDA 9 WMMA 的情况下，每个分块分配一个 Warp。

- **NVIDIA CUTLASS**（CUDA Templates for Linear Algebra Subroutines）是一个 CUDA C++ 模板化纯头文件库，用于在不同精度下执行 GEMM 操作（dgemm、sgemm 和 hgemm）[20]。它也支持 CUDA 9 WMMA 实现（wgemm）。该库支持不同的分块策略，并利用软件流水线来隐藏 GPU 内存延迟。

- **NVIDIA cuBLAS** 是一个实现了标准基本线性代数子程序 (BLAS) 的 NVIDIA 库 [21]。该库为 Tensor Core 提供了 GEMM 例程。为了在 NVIDIA Tensor Core 上执行 GEMM，需要使用 `cublasSetMathMode()` 函数将 cuBLAS 数学模式设置为 `CUBLAS_TENSOR_OP_MATH`。然后可以使用 `cublasGemmEx()` 或 `cublasSgemm()` 在 NVIDIA Tensor Core 上执行 GEMM。

### B. 批量矩阵乘法

许多 HPC 应用依赖于并行求解多个小规模矩阵乘法 [22]。一个例子是 Nek5000 CFD 应用，它为半谱离散化得到的每个谱元素使用小规模矩阵乘法 [23], [24]。在这种情况下，矩阵大小取决于每个方向上谱元素的阶数。另一个应用是快速多极方法加速的快速傅里叶变换 (FFT)，同样需要许多小规模矩阵乘法 [25]。BLAS GEMM 例程针对求解大规模矩阵乘法进行了优化，在求解小规模矩阵乘法时表现并非最优。像 LIBXSMM [26] 和 Intel MKL 这样的库提供了高性能的小规模矩阵乘法。

在 GPU 上并行求解多个小规模矩阵乘法最便捷的方式是通过 NVIDIA cuBLAS。NVIDIA cuBLAS 库为单精度矩阵乘法提供了批量 sgemm API，称为 `cublasSgemmBatched()`。然而，NVIDIA Tensor Core 不支持批量 GEMM（在本文完成之后，cuBLAS 9.1.128 等优化版本中发布了 Tensor Core 的批量 GEMM API [27]）。在本文中，我们基于代码片段 1 实现了一个简单的批量 GEMM，以评估使用 NVIDIA Tensor Core 求解批量 GEMM 可能带来的性能收益。

---

## V. 精度损失

每个 Tensor Core 对两个半精度浮点矩阵执行乘法，并将结果累加到单精度累加器中（见图 3）。混合精度计算可能导致较大的舍入误差，影响模拟精度。

半精度矩阵乘法的一个动机是，神经网络中相乘的矩阵元素相对于上一次迭代的值较小。因此，乘法的结果仍然较小。然而，结果被累加到另一个可能大得多的值上。为了避免精度损失或使用额外计算（如 Kahan 求和 [28]），累加以单精度进行。

此外，深度神经网络训练对精度损失有一定的容忍度 [13], [14], [15]。因此，高精度计算对于许多深度神经网络训练的完成并非关键。另一方面，绝大多数传统 HPC 应用（可能蒙特卡罗代码除外）对使用窄精度引起的舍入误差要敏感得多。因此，表征混合精度计算对广泛使用的 HPC 计算内核（如 GEMM）的影响非常重要。窄精度矩阵乘法可能严重影响 NVIDIA Tensor Core 在 HPC 应用中使用的可能性。半精度浮点表示使用 16 位：1 位符号、5 位指数和 10 位有效数（或小数部分或尾数），如图 4 所示。

浮点数表示中有限的位数引入了两个限制：

- **有限范围**。只有 5 位指数，半精度可表示的最大数为 65,504，半精度浮点数的范围为 ±65,504。当将值从单精度舍入到半精度时，如果浮点数大于 65,504，它将被设为半精度无穷大。半精度浮点数的机器精度为 2^-10。任何太小而无法表示为半精度的浮点数将被设为零。

- **数值范围区间增大时精度下降**。使用半精度最显著的特征是大数值时的极端精度损失。事实上，使用半精度时，对于每个 2 的幂次区间，我们只有 1,024 个值。例如，1 (2^0) 和 2 (2^1) 之间有 1,024 个可表示的数。在 1,024 (2^10) 和 2,048 (2^11) 之间也只有 1,024 个值，因此对于大于 1,024 的数值，所有小数精度都将丢失。出于同样的原因，在 32,768 (2^15) 和 65,536 (2^16) 之间，精度仅为 ±32。

从这段简要讨论可以清楚地看出，精度在很大程度上取决于模拟中所用数值的范围：将相对较大的数从单精度舍入到半精度会导致相当大的精度损失。

虽然半精度输入对大型 HPC 应用的影响需要深入的研究 [29]，但我们发现可以通过一种简单的技术，以增加计算量和内存消耗为代价来降低矩阵乘法 C = AB 中的精度损失。

我们定义半精度残差矩阵 R 为矩阵从单精度舍入到半精度前后的差值，其中 A_single 和 A_half 分别表示舍入前后的矩阵（矩阵 B 的表示类似）：

```
R_A = A_single - A_half                                                  (1)
```

我们对 A_single B_half 进行变换，利用矩阵乘法和加法的分配律在 Tensor Core 上计算：

```
A_single B_half = (A_single - A_half + A_half) B_half = (R_A + A_half) B_half = R_A B_half + A_half B_half    (2)
```

上述等式使我们能够通过在 NVIDIA Tensor Core 上增加一次矩阵乘法以及存储 R_A 的额外内存，来考虑矩阵 A 从单精度到半精度的舍入误差。我们将这种简单技术称为精度精化（precision refinement），因为它类似于其他文献中用于线性系统求解的类似方法，称为迭代精度精化 [29]。

由于 B_half 仍然直接从 B_single 舍入，精度损失仅被部分消除。可以通过对矩阵 B 再次应用相同技术，定义 R_B = B_single - B_half，并应用矩阵乘法和加法的分配律来进一步恢复精度：

```
A_single B_single = (R_A + A_half)(R_B + B_half) = R_A R_B + A_half R_B + R_A B_half + A_half B_half    (3)
```

在这种情况下，我们可以通过在 NVIDIA Tensor Core 上执行四次矩阵乘法并额外存储 R_A 和 R_B 来降低精度损失。

我们的方法基于以下假设：转换引起的精度损失源于 16 位无法完全表示 32 位中的所有值。因此，我们将值中无法表示的部分（残差）分配到另一个 16 位数中。由于值最初是 32 位的，它可以通过两个 16 位数完全表示，但存在分配误差。换句话说，我们通过在转换过程中记录的残差值进行额外操作来恢复因输入转换造成的精度损失。通过这种方案，根据应用的精度需求，开发者可以选择对一个或两个矩阵进行精化，代价是额外的计算时间和内存。

---

## VI. 实验设置

我们使用连接到 Intel E5-2690v3 Haswell 主机的 Tesla V100 加速器对 NVIDIA Tensor Core 进行测试。操作系统为 CentOS Linux 版本 7.4.1708。使用 CUDA 驱动/运行时版本 9.0，CUDA 计算能力 7.0。用于编译主机代码的 GNU 编译器版本为 4.8.5。nvcc 编译标志为 `-O3 -Xptxas -v -std=c++11 -gencode arch=compute_70,code=sm_70 -gencode arch=compute_70,code=compute_70`。被测 Tesla V100 支持默认基础 GPU 时钟频率 1.245 GHz 和加速 GPU 时钟频率 1.38 GHz。本文报告的结果使用加速 GPU 时钟频率 1.38 GHz。我们注意到系统中 GPU 加速频率比参考文献 [18] 中报告的 GPU 加速频率低 10%。GPU 时钟频率为 1.38 GHz 时，Tensor Core 的理论峰值性能为 112.7 Tflops/s。

我们使用 GEMM 操作 C = αAB + βC（其中 α = 1.0，β = 1.0）来测量 Tensor Core 的性能。A、B 和 C 的值以单精度浮点初始化。在 Tensor Core 上计算 GEMM 时，A 和 B 的值首先被舍入到半精度。计时整体执行时间时不考虑完成舍入所需的时间。

我们报告使用 N 维方阵的结果。以 Tflops/s 作为性能的主要评价指标。为了对运行在 GPU 上的 CUDA 内核执行计时，我们使用分辨率约为半微秒的 CUDA events。操作数基于假设矩阵乘法使用朴素算法（需要 O(N^3) 次操作）来计算。我们注意到 cuBLAS GEMM 矩阵乘法可能使用其他矩阵乘法算法，如 Strassen 算法。在这种情况下，cuBLAS 的性能也可能受所使用的算法影响。

我们运行 5 到 100 次测试，并在图中展示 flops/s 的调和平均值。如果以执行时间作为性能评价指标，则报告执行时间的算术平均值。当误差小于 1% 时，我们不显示误差条。

为了比较，我们还报告了使用 CUDA 9 WMMA 的无任何优化朴素实现（见代码片段 1）的性能，例如未使用 CUDA 共享内存和软件流水线。CUTLASS 利用这些技术来提供 CUDA 9 WMMA 的优化使用。在测量 CUTLASS 的性能时，我们测试了不同的分块技术和不同的执行配置；对给定的 N，报告性能较高的配置的计时。

由于 NVIDIA 尚未提供 Tensor Core 的批量 GEMM（在本文完成之后已发布），我们编写了一个用于测试目的的简单实现，扩展了代码片段 1 的代码。对于批量 GEMM，我们只使用 16x16 方阵。在这种情况下，CUDA 执行配置由每块 512 线程组成。由于一个 16x16 矩阵乘法由一个 Warp（32 线程）执行，每个线程块执行 16 次矩阵乘法。

为了量化混合精度计算导致的精度损失，我们首先计算误差矩阵 e = C_half - C_single，其中 C_half 是半精度输入矩阵乘法的结果，C_single 是单精度输入的结果。然后我们应用最大范数 ||e||_Max = max(|e_i,j|)。我们选择最大范数来量化误差，因为它提供了每个矩阵元素的最大误差上界。我们用从 [-1,1] 范围内取的单精度随机数初始化两个大小为 N 的方阵 A 和 B。然后将矩阵值转换为半精度。我们改变矩阵大小 N，以研究操作总数如何影响整体精度损失。

此外，我们实现了公式 (2)（使用 R_A 的精度精化）和公式 (3)（同时使用 R_A 和 R_B 的精度精化），以评估降低精度损失技术的计算代价。图 5 中的示意图展示了使用四次流水线 GEMM 在 Tensor Core 上实现公式 (3) 的矩阵乘法。在这种情况下，我们使用基于四次 cuBLAS 函数调用的快速实现，使得一次 GEMM 的结果作为下一次 GEMM 的半精度输入。我们注意到，这些技术的优化版本是可能的。我们提供了一个简单的实现，用于快速比较和评估降低精度损失的计算代价。

---

## VII. 结果

在本节中，我们展示并讨论实验结果。我们的结果表明，使用 NVIDIA Tensor Core 计算 GEMM 可以带来显著的性能提升。图 6 展示了使用和不使用 Tensor Core 的 GEMM 性能。白色柱状图显示在 CUDA Core 上全单精度和半精度下的 GEMM 性能。灰色柱状图分别显示使用 CUDA 9 WMMA 朴素实现、CUTLASS 和 cuBLAS 在 Tensor Core 上的 GEMM 性能。此外，图中叠加了一条 112.7 Tflops/s（系统中 Tensor Core 的理论峰值）的线。

![图 6](figures/markidis2018/page-08.png)

### A. 性能

使用 cuBLAS GEMM，在 N = 8,192 时 NVIDIA Tensor Core 上达到了 83 Tflops/s 的最大性能。混合精度下测得的峰值性能约为 NVIDIA Tensor Core 理论性能的 74%，大约是单精度和半精度 GEMM 性能的 6 倍和 3 倍。对于 N = 16,384，CUTLASS 在 Tensor Core 上的性能优于 cuBLAS GEMM。这可能是因为 CUTLASS 可以测试不同的分块配置以选择性能最佳的设置。

朴素的 CUDA 9 WMMA 实现相对于 CUDA Core 上的 sgemm 没有提供任何性能改进。此外，它的性能不如半精度 hgemm。如果使用 CUDA 9 WMMA 的 GEMM 实现也包含 CUDA 共享内存的使用，则性能（未在图中显示）在 N = 8,192 时大约是朴素实现的五倍。这表明在编程 NVIDIA Tensor Core 时，使用 CUDA 共享内存以减少内存流量是至关重要的 [19]。

我们还评估了在 Tensor Core 上运行批量 GEMM 的潜在性能改进。我们将 cuBLAS 批量 sgemm 在 CUDA Core 上的单精度性能与使用 CUDA 9 WMMA 在 Tensor Core 上批量 GEMM 简单实现的性能进行了比较。图 7 显示了分别在不使用和使用 Tensor Core 情况下的批量 GEMM 性能箱线图。x 轴表示 16x16 矩阵乘法的数量（即批量大小），y 轴表示以 Tflops/s 为单位的性能。在 Tensor Core 上使用半精度输入的 262,144 次矩阵乘法测得的峰值性能为 4 Tflops/s。增加 16x16 矩阵乘法的数量会提高使用和不使用 Tensor Core 的 GEMM 性能。当使用 cuBLAS 批量 sgemm 且批量大小大于 131,072 时，系统内存耗尽。因此，图中未报告批量大小大于 131,072 的 cuBLAS 批量 sgemm 结果。我们使用半精度输入的朴素批量 GEMM 实现性能优于全单精度的 cuBLAS 批量 sgemm。批量 GEMM 的性能在不同批量大小下是 cuBLAS 批量 sgemm 的 2.5 倍到 12 倍。

![图 7](figures/markidis2018/page-08.png)

### B. 精度与精化

我们首先测量 Tensor Core 上半精度输入引起的精度损失。然后使用公式 (2) 和 (3) 量化精度损失的降低。图 8 显示了不同矩阵大小下 Tensor Core 乘法的误差 ||e||_Max（白色柱状图）。使用公式 (2)（浅灰色柱状图）和公式 (3)（深灰色柱状图）的技术可以降低精度损失。![图 8](figures/markidis2018/page-09.png)

从图 8 可以清楚看出，随着矩阵大小 N 的增加，舍入误差增加。这是因为计算一个矩阵元素所需的乘法和加法次数按 N^2 的比例增长。因此，误差随 N 二次增长。

从图 8 可以看出，使用公式 (2) 的效果仅部分有益：我们观察到 N = 8,192 时误差降低了 30%。这种较小的误差降低是因为两个矩阵的范数大致相同。使用公式 (3) 在降低精度方面更有效：N = 8,192 时误差降低了一个数量级。我们注意到精度损失强烈依赖于矩阵输入值。例如，如果 A 和 B 的值在 ±16 之间随机选择且 N = 4,096，对无精化的 AB 测得 ||e||_Max = 8.32，对使用 A 和 B 精化（公式 (3)）的 AB 测得 ||e||_Max = 0.24。在这种情况下，使用精化导致误差降低了 35 倍。

最后，我们量化了应用第五节讨论的精化技术来降低使用 NVIDIA Tensor Core 时精度损失的计算代价。图 9 展示了在 8,192x8,192 和 4,096x4,096 矩阵乘法下，执行时间与误差平面上的散点图。正方形符号表示 Tensor Core 上的直接计算，圆形符号表示使用 R_A 的精度精化，三角形符号表示同时使用 R_A 和 R_B。散点图在误差方向上分散，因为我们使用在 -1 到 1 之间均匀分布的随机输入值作为矩阵元素。另一方面，执行时间测量显示变化很小。除散点图外，我们添加了两条分别位于 10 ms 和 80 ms 处的线，代表 N = 4,096 和 N = 8,192 时全单精度矩阵乘法记录的平均执行时间，其误差 ||e||_Max 为零。

![图 9](figures/markidis2018/page-10.png)

从图 9 可以清楚地看出，随着计算代价（执行时间）的增加，误差减小。对于 N = 8,192，如果我们将计算代价增加到 2.25 倍，仅使用 R_A 的精度精化可以获得约 30% 的精度损失降低。同时使用 R_A 和 R_B 的精度精化使得误差约比初始误差小 10 倍，计算代价为 5 倍。使用 R_A 和 R_B 进行精度精化的计算代价仍然比不使用 Tensor Core 完成 GEMM 的代价低约 25%。我们注意到，图 5 所示的使用四次流水线 GEMM 在 Tensor Core 上实现精度精化的方式尚未优化，因为精度精化所花费的时间超过完成一次 GEMM 的四倍。因此，还有很大的性能改进空间。

---

## VIII. 讨论与结论

NVIDIA V100 GPU 将成为即将到来的超级计算机的重要资产，提供其整体计算能力的很大一部分。Volta 微架构首次引入了 Tensor Core，专门设计用于执行张量操作。我们展示了使用 NVIDIA Tensor Core 可以在大规模矩阵乘法时使 GEMM 性能提升 6 倍，在并行求解多个小规模矩阵乘法时提升 2.5 倍至 12 倍。

许多 HPC 应用基于大规模矩阵乘法或并行求解多个小规模矩阵乘法。因此，这些应用可以直接从 NVIDIA Tensor Core 中受益。另一方面，一些 HPC 应用（如基于粒子的代码）可能需要将算法重新表述为张量形式，以有效使用 Tensor Core。此外，需要更深入研究混合精度计算对大型 HPC 应用整体模拟精度的影响，以促进 HPC 应用对 NVIDIA Tensor Core 的接受。

在本文中，我们关注在 HPC 应用中使用 NVIDIA Tensor Core 的三个主要方面：可编程性、性能和精度损失。我们对每个方面的发现总结如下。

- **可编程性**。目前，有三种编程接口可用于开发在 NVIDIA Tensor Core 上使用矩阵乘法累加的应用。CUDA 9 WMMA API 提供对 CUDA Tensor Core 的直接访问，可以组合使用。然而，WMMA 是一个预览特性，在未来的版本中可能会被修改。编程 NVIDIA Tensor Core 的另外两种方式是通过 CUTLASS 和 cuBLAS 库。CUTLASS 实现基于 WMMA，并提供可用于性能调优的不同分块大小。NVIDIA cuBLAS 库通过将 cuBLAS 数学模式设置为 `CUBLAS_TENSOR_OP_MATH` 来使用 Tensor Core。在本文中，我们没有涵盖 NVIDIA cuDNN [30]（一个用于深度神经网络的基元库）对 Tensor Core 上卷积操作的支持，因为我们关注 Tensor Core 的 HPC 使用。然而，我们在本文中涵盖的许多概念也可以应用于 cuDNN。最后，我们从高层次的角度注意到，NVIDIA Tensor Core 可以被视为加速器中的加速器。Tensor Core 不仅带来了显著的算力性能提升（GEMM 提升七倍），还在低精度上工作，并拥有由片段组成的本地内存。在设计未来 NVIDIA Tensor Core 的接口时，一种可能性是将 Tensor Core 视为加速器中的加速器，并研究从主机直接向 NVIDIA Tensor Core 启动内核的使用。

- **性能**。在测试环境中，我们使用 cuBLAS GEMM 达到了 83 Tflops/s 的最大性能。使用 CUDA WMMA 的朴素 GEMM 实现未带来任何性能改进；然而，当使用 CUDA 共享内存的实现时，我们测得了相对于 CUDA Core 上 sgemm 性能 5 倍的提升（未在图中显示）。GEMM 达到最大性能的问题规模为 N = 8,192。我们还使用 CUDA 9 WMMA 为 Tensor Core 实现了批量 GEMM，以评估并行求解多个小规模矩阵乘法的潜在收益。虽然实现未优化，但 NVIDIA Tensor Core 仍然提供了相对于 cuBLAS 批量 sgemm 2.5 倍至 12 倍的性能提升。这表明 NVIDIA Tensor Core 也可以用于高效执行小规模矩阵乘法。在研究可能的性能优化时，我们注意到内存流量对矩阵乘法的整体性能仍有很大影响，尽管 Volta 整合了 L1 数据缓存和共享内存子系统。因此，面向 NVIDIA Tensor Core 的应用优化可能包括 GPU 内存子系统上数据放置的策略。另一项优化是并发使用 CUDA Core 和 Tensor Core。这可以通过使用 CUDA streams 结合 CUDA 9 WMMA 来实现。这也将允许更高级和优化的流水线混合精度精化方法和实现。

- **精度**。由于矩阵乘法输入为半精度，当从单精度舍入到半精度时会发生精度损失。特别是当使用较大的输入值时，精度损失相当大。当输入矩阵大小增加时，误差增大，因为计算矩阵乘法中一个矩阵元素需要 O(N^2) 次操作。我们展示了一种简单的方法，通过考虑从单精度到半精度转换时的舍入误差来降低精度损失。该方法以增加计算量为代价降低了精度损失。可以开发进一步提高精度的方法，可能利用在执行张量操作时空闲 CUDA Core 的单精度计算。

总之，尽管配备 Tensor Core 的 Volta 微架构最近才发布，但已经可以使用三种方式为 HPC 应用编程 Tensor Core，并以降低精度为代价获得显著的性能提升。我们预期 NVIDIA Tensor Core 的编程接口将不断发展，提供更强的表达能力和更高的性能。特别地，我们注意到测得的 Tensor Core 最大性能仍仅为理论峰值的 74%，仍有改进空间。虽然混合精度带来的精度损失可能是 HPC 领域接受 NVIDIA Tensor Core 的障碍，但我们证明了可以通过增加计算量来降低它。基于所有这些原因，HPC 应用很可能从 NVIDIA Tensor Core 的使用中受益匪浅。未来我们将专注于在实际 HPC 应用中测试 Tensor Core，如 Nek5000 [23], [24] 或快速多极方法加速的 FFT [25]。

---

## 致谢

本工作使用了 KTH PDC 高性能计算中心的计算资源。作者感谢 Daniel Ahlin 和 Gilbert Netzer 在使用 PDC Tesla V100 时提供的协助。本工作获得欧盟委员会 H2020 项目的资助，资助协议号 671500 (SAGE)。

---

## 参考文献

[1] I. Goodfellow, Y. Bengio, and A. Courville, *Deep learning*. MIT press, 2016.

[2] N. P. Jouppi, C. Young, N. Patil, D. Patterson, G. Agrawal, R. Bajwa, S. Bates, S. Bhatia, N. Boden, A. Borchers et al., "In-datacenter performance analysis of a tensor processing unit," in *Proceedings of the 44th Annual International Symposium on Computer Architecture*. ACM, 2017, pp. 1–12.

[3] M. Abadi, P. Barham, J. Chen, Z. Chen, A. Davis, J. Dean, M. Devin, S. Ghemawat, G. Irving, M. Isard et al., "TensorFlow: A system for large-scale machine learning," in *OSDI*, vol. 16, 2016, pp. 265–283.

[4] A. Krizhevsky, I. Sutskever, and G. E. Hinton, "ImageNet classification with deep convolutional neural networks," in *Advances in neural information processing systems*, 2012, pp. 1097–1105.

[5] NVIDIA, "NVIDIA Tesla V100 GPU architecture," 2017, accessed: 2018-01-27. [Online]. Available: http://images.nvidia.com/content/volta-architecture/pdf/volta-architecture-whitepaper.pdf

[6] A. Putnam, A. M. Caulfield, E. S. Chung, D. Chiou, K. Constantinides, J. Demme, H. Esmaeilzadeh, J. Fowers, G. P. Gopal, J. Gray et al., "A reconfigurable fabric for accelerating large-scale datacenter services," in *Computer Architecture (ISCA)*. IEEE, 2014, pp. 13–24.

[7] B. Barry, C. Brick, F. Connor, D. Donohoe, D. Moloney, R. Richmond, M. O'Riordan, and V. Toma, "Always-on vision processing unit for mobile applications," *IEEE Micro*, vol. 35, no. 2, pp. 56–66, 2015.

[8] K. Carey, "Intel Nervana Neural Network Processor: Architecture Update," 2017, accessed: 2017-01-27. [Online]. Available: https://ai.intel.com/intel-nervana-neural-network-processor-architecture-update/

[9] P. A. Merolla, J. V. Arthur, R. Alvarez-Icaza, A. S. Cassidy, J. Sawada, F. Akopyan, B. L. Jackson, N. Imam, C. Guo, Y. Nakamura et al., "A million spiking-neuron integrated circuit with a scalable communication network and interface," *Science*, vol. 345, no. 6197, pp. 668–673, 2014.

[10] M. M. Khan, D. R. Lester, L. A. Plana, A. Rast, X. Jin, E. Painkras, and S. B. Furber, "SpiNNaker: mapping neural networks onto a massively-parallel chip multiprocessor," in *Neural Networks, 2008*., 2008, pp. 2849–2856.

[11] N. Whitehead and A. Fit-Florea, "Precision & performance: Floating point and IEEE 754 compliance for NVIDIA GPUs," 2011, accessed: 2017-01-27. [Online]. Available: https://developer.download.nvidia.com/assets/cuda/files/NVIDIA-CUDA-Floating-Point.pdf

[12] U. Koster, T. Webb, X. Wang, M. Nassar, A. K. Bansal, W. Constable, O. Elibol, S. Hall, L. Hornof, A. Khosrowshahi et al., "Flexpoint: An adaptive numerical format for efficient training of deep neural networks," in *Advances in Neural Information Processing Systems*, 2017, pp. 1740–1750.

[13] P. Micikevicius, S. Narang, J. Alben, G. Diamos, E. Elsen, D. Garcia, B. Ginsburg, M. Houston, O. Kuchaev, G. Venkatesh et al., "Mixed precision training," *arXiv preprint arXiv:1710.03740*, 2017.

[14] S. Gupta, A. Agrawal, K. Gopalakrishnan, and P. Narayanan, "Deep learning with limited numerical precision," in *International Conference on Machine Learning*, 2015, pp. 1737–1746.

[15] M. Courbariaux, J.-P. David, and Y. Bengio, "Low precision storage for deep learning," *arXiv preprint arXiv:1412.7024*, 2014.

[16] A. Buttari, J. Dongarra, J. Langou, J. Langou, P. Luszczek, and J. Kurzak, "Mixed precision iterative refinement techniques for the solution of dense linear systems," *The International Journal of High Performance Computing Applications*, vol. 21, no. 4, pp. 457–466, 2007.

[17] A. Haidar, P. Wu, S. Tomov, and J. Dongarra, "Investigating half precision arithmetic to accelerate dense linear system solvers," in *Proceedings of the 8th Workshop on Latest Advances in Scalable Algorithms for Large-Scale Systems*. ACM, 2017, p. 10.

[18] L. Durant, O. Giroux, M. Harris, and N. Stam, "Inside Volta: The world's most advanced data center GPU," 2017, accessed: 2017-01-27. [Online]. Available: https://devblogs.nvidia.com/inside-volta/

[19] D. B. Kirk and W. H. Wen-Mei, *Programming massively parallel processors: a hands-on approach*. Morgan kaufmann, 2016.

[20] A. Kerr, D. Merrill, J. Demouth, and J. Tran, "CUTLASS: Fast linear algebra in CUDA C++," 2017, accessed: 2017-01-27. [Online]. Available: https://devblogs.nvidia.com/cutlass-linear-algebra-cuda/

[21] NVIDIA, "cuBLAS library," *NVIDIA Corporation, Santa Clara, California*, vol. 15, no. 27, p. 31, 2008.

[22] J. Dongarra, S. Hammarling, N. J. Higham, S. D. Relton, P. Valero-Lara, and M. Zounon, "The design and performance of batched BLAS on modern high-performance computing systems," *Procedia Computer Science*, vol. 108, pp. 495–504, 2017, International Conference on Computational Science, ICCS 2017.

[23] N. Offermans, O. Marin, M. Schanen, J. Gong, P. Fischer, P. Schlatter, A. Obabko, A. Peplinski, M. Hutchinson, and E. Merzari, "On the strong scaling of the spectral element solver Nek5000 on petascale systems," in *Proceedings of the Exascale Applications and Software Conference 2016*. ACM, 2016, p. 5.

[24] S. Markidis, J. Gong, M. Schliephake, E. Laure, A. Hart, D. Henty, K. Heisey, and P. Fischer, "OpenACC acceleration of the Nek5000 spectral element code," *The International Journal of High Performance Computing Applications*, vol. 29, no. 3, pp. 311–319, 2015.

[25] C. Cecka, "Low communication FMM-accelerated FFT on GPUs," in *Proceedings of the International Conference for High Performance Computing, Networking, Storage and Analysis*. ACM, 2017, p. 54.

[26] A. Heinecke, G. Henry, M. Hutchinson, and H. Pabst, "LIBXSMM: accelerating small matrix multiplications by runtime code generation," in *Proceedings of the International Conference for High Performance Computing, Networking, Storage and Analysis*, 2016, p. 84.

[27] "NVIDIA CUDA toolkit release notes," accessed: 2018-03-01. [Online]. Available: http://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html

[28] N. J. Higham, "The accuracy of floating point summation," *SIAM Journal on Scientific Computing*, vol. 14, no. 4, pp. 783–799, 1993.

[29] P. Luszczek, J. Kurzak, I. Yamazaki, and J. Dongarra, "Towards numerical benchmark for half-precision floating point arithmetic," in *High Performance Extreme Computing Conference (HPEC), 2017 IEEE*. IEEE, 2017, pp. 1–5.

[30] S. Chetlur, C. Woolley, P. Vandermersch, J. Cohen, J. Tran, B. Catanzaro, and E. Shelhamer, "cuDNN: Efficient primitives for deep learning," *arXiv preprint arXiv:1410.0759*, 2014.
