# 通过微基准测试剖析 GPU 内存层次结构

> **原文标题**: Dissecting GPU Memory Hierarchy Through Microbenchmarking
> **作者**: Xinxin Mei, Xiaowen Chu
> **机构**: Hong Kong Baptist University
> **发表**: IEEE Transactions on Parallel and Distributed Systems (TPDS), Vol. 28, No. 1, 2017
> **arXiv**: 1509.02308
> **DOI**: 10.1109/TPDS.2016.2549523
> **翻译日期**: 2026-08-01

---

## 摘要

内存访问效率是充分利用图形处理单元（GPU）计算能力的关键因素。然而，GPU 内存层次结构的许多细节并未被 GPU 厂商公开。本文提出了一种新颖的细粒度微基准测试方法，并将其应用于三代 NVIDIA GPU（即 Fermi、Kepler 和 Maxwell），以揭示其内存层次结构此前未知的特性。具体而言，我们研究了不同 GPU 缓存系统的结构，如数据缓存、纹理缓存和旁路转换缓冲（TLB）。我们还研究了 GPU 全局内存和共享内存的吞吐量与访问延迟。我们的微基准测试结果有助于更好地理解神秘的 GPU 内存层次结构，从而促进 GPU 架构的软件优化和建模。据我们所知，这是首项揭示 Kepler 和 Maxwell GPU 缓存特性的研究，也是首次验证 Maxwell 在共享内存 bank 冲突下性能的优越性。

**关键词**: GPU, CUDA, 内存层次结构, 缓存结构, 吞吐量

---

## 1. 引言

过去十年见证了通用图形处理单元（GPGPU）发展的繁荣。这些 GPU 在单一芯片上集成了数百到数千个算术处理单元，拥有巨大的计算能力。它们是最成功的众核并行硬件类型之一，被广泛应用于各种科学和商业应用中。更深入、更广泛的应用前景十分光明 [1], [2], [3], [4], [5], [6]。

然而，GPU 的实际性能往往受到处理器与 GPU 内存系统之间巨大的性能差距的限制。例如，NVIDIA GTX980 的原始计算能力为 4,612 GFlop/s，但其理论内存带宽仅为 224 GB/s [7]。实际内存吞吐量甚至更低。内存瓶颈仍然是这些并行计算芯片面临的重大挑战 [2], [3]。GPU 内存层次结构相当复杂，包括 GPU 独有的共享内存、纹理内存和常量内存。根据文献，合理利用 GPU 内存层次结构可以带来显著的性能提升 [4], [5], [6], [8]。例如，在 GTX780 上，内存受限的 G-BLASTN 通过协调使用 GPU 纹理和共享内存，相比顺序执行的 NCBI-BLAST 实现了整体 14.8 倍的加速 [4]。在 GTX980 上，未经内存优化的朴素计算受限矩阵乘法内核性能仅为 148 GFlop/s，巧妙应用共享内存的内核性能为 598 GFlop/s，而经过极致内存优化的内核性能高达 1,225 GFlop/s [9], [10]。因此，揭示、利用和优化 GPU 内存层次结构至关重要。

NVIDIA 自 2009 年以来已推出了三代 GPU，代号分别为 Fermi、Kepler 和 Maxwell，对应的计算能力分别为 2.x、3.x 和 5.x。与早期的 1.x 硬件相比，NVIDIA 投入了大量精力来改善 GPU 内存效率，但内存瓶颈仍然是主要限制 [7], [11], [12], [13], [14], [15], [16]。由于 NVIDIA 提供的 GPU 内存系统信息非常有限，许多细节对外界仍然未知。现有的关于揭示 GPU 内存层次结构的工作通常使用第三方基准测试进行 [17], [18], [19], [20], [21], [22]。其中大多数基于计算能力为 1.x 的设备 [17], [18], [19], [20]。近期对 Fermi 架构的探索仅关注内存系统的部分方面 [21], [22]。据我们所知，尚无针对最新的 Kepler 和 Maxwell 架构的前沿工作。此外，上述关于 GPU 缓存结构的基准测试研究基于一种为早期 CPU 平台开发的方法 [23], [24]，该方法假设内存层次结构较为简单。随着内存设计变得更加复杂，这种方法已经过时，不适用于当前几代 GPU 硬件 [25]。

在本文中，我们研究了三代近期 NVIDIA GPU——Fermi、Kepler 和 Maxwell——的 GPU 内存层次结构。我们使用一系列针对缓存机制、内存吞吐量和内存延迟的微基准测试进行了研究。特别地，我们提出了一种细粒度指针追逐（P-chase）微基准测试，揭示了 GPU 缓存的许多特性与 CPU 的不同。我们所有的实验结果都基于多轮实验并且是可复现的。我们的工作阐明了当前尚属神秘的 GPU 内存架构。此外，通过比较三代 GPU 内存层次结构的特性，我们可以清楚地看到 GPU 内存设计的演进。Kepler 设备的设计目标是通过积极整合许多新兴技术来最大化计算性能，而最新的 Maxwell 设备则更加保守，注重能效而非单纯的计算性能。

我们将本工作的贡献总结如下：

1. 我们提出了一种新颖的细粒度 P-chase 微基准测试来探索未知的 GPU 缓存参数。我们的结果表明，GPU 具有许多与传统 CPU 不同的特性。我们发现了 L2 旁路转换缓冲（TLB）的不等集合（unequal sets）、纹理 L1 缓存的面向二维空间局部性优化的组相联映射，以及 L1 数据缓存的非传统替换策略。
2. 我们定量地测量了 GPU 全局内存和共享内存的吞吐量与访问延迟。我们研究了影响内存吞吐量的各种因素，以及共享内存 bank 冲突对内存访问延迟的影响。我们首次验证了 Maxwell 在共享内存 bank 冲突下经过高度优化以避免长延迟。
3. 我们的工作提供了关于 GPU 内存层次结构的全面且最新的信息。我们的微基准测试覆盖了近期几代 GPU 的架构、吞吐量和延迟。据我们所知，本文是首个研究 Kepler 和 Maxwell GPU 新特性的工作。

本文的其余部分组织如下。第 2 节总结相关工作，第 3 节概述 GPU 内存层次结构。第 4 节介绍细粒度 P-chase 微基准测试以及我们如何应用它来剖析 GPU 缓存微架构。第 5 节介绍我们对不同访问模式下有效全局内存吞吐量和内存访问延迟的研究。第 6 节从延迟、吞吐量和 bank 冲突的影响等方面研究共享内存。我们在第 7 节总结研究结果。

---

## 2. 相关工作

许多研究关注 GPU 内存系统，其中一些已经确认许多 GPU 计算应用的性能受限于内存瓶颈 [2], [3], [6], [26]。通过特征化方法，一些研究将低内存吞吐量的原因定位到相对内存空间 [6], [26], [27]。一些研究设计了多种数据映射/内存管理算法，旨在提高内存访问效率 [27], [28], [29], [30], [31]。最近，Li 等人提出了一种局部性监控机制，以更好地利用 L1 数据缓存来获得更高性能 [32]。所有这些研究都为这一领域做出了贡献，并启发了我们的工作。

我们在表 1 中总结了相关的 GPU 微基准测试工作。大部分关于内存结构和访问延迟的工作基于 P-chase 微基准测试，该方法最早由 [23], [24] 引入（以下简称 Saavedra1992）。Saavedra1992 最初是为 CPU 硬件设计的，并且在各种 CPU 平台上取得了相当大的成功 [33]。Duchateau 等人开发了 P-ray，这是 P-chase 的多线程版本，用于探索多核 CPU 缓存架构 [34]。他们利用伪共享（false sharing）来快速确定缓存一致性协议的块大小。由于 GPU 上的多线程特性与 CPU 不同，我们无法直接将他们的方法应用于 GPU。Volkov 和 Demmel 对非常早期的 GPU 设备 Nvidia 8800GTX 使用了 P-chase，当时该设备的内存层次结构相对简单 [17]。Papadopoulou 等人应用 Saavedra1992 来探索全局内存 TLB 结构 [18]。他们还提出了一种新颖的足迹实验（footprint experiment，以下简称 Wong2010）来研究其他 GPU 缓存 [19]。Baghsorkhi 等人应用 Wong2010 对 Fermi GPU 进行了基准测试，揭示了其 L1/L2 数据缓存结构 [21]。与先前的研究不同，我们提出了一种新颖的细粒度 P-chase 方法，揭示了 Saavedra1992 和 Wong2010 都忽略的独特特性 [25]。我们的目标硬件包括三代近期 GPU 的缓存。

Meltzer 等人同时使用 Saavedra1992 和 Wong2010 来研究 Fermi 架构的 L1/L2 数据缓存 [22]。他们发现 L1 数据缓存不使用最近最少使用（LRU）替换策略，而这是传统 P-chase 的基本假设之一 [19]。他们还发现 L2 缓存相联度不是整数。我们的实验结果与他们的发现一致。此外，我们的细粒度 P-chase 微基准测试使我们能够获得 L1 缓存替换策略。

Zhang 和 Owens 从带宽角度定量地测量了全局/共享内存吞吐量 [20]。我们的工作也包括吞吐量研究，但我们更关注影响有效内存吞吐量的主要因素。此外，我们还包括了内存访问延迟的研究，这也是性能优化的重要因素。

> **表 1**: GPU 内存微基准测试研究总结
>
> ![表 1](figures/mei_chu2017/page-02.png)

---

## 3. GPU 内存层次结构概述

按照 CUDA 术语，GPU 内存空间有六种类型：寄存器、常量内存、共享内存、纹理内存、本地内存和全局内存。它们的特性在 [15], [16] 中有详细阐述。在本研究中，我们将范围限制在三种常见类型：全局内存、共享内存和纹理内存。具体来说，我们关注不同内存缓存的机制、全局/共享内存的吞吐量和延迟，以及 bank 冲突对共享内存访问延迟的影响。

表 2 列出了目标内存空间的一些显著特征。与 [19] 中研究的早期设备不同，在近期 GPU 中全局内存访问已经带有缓存。带缓存的全局/纹理内存使用两级缓存系统。L1 缓存位于每个流式多处理器（SM）内部，而 L2 缓存是片外的，在所有 SM 之间共享。它是指令、数据和页表访问的统一缓存。此外，GPU 使用页表将虚拟地址映射到物理地址，页表通常存储在全局内存中。TLB 是页表的缓存。一旦线程在 TLB 中找不到页表项，它将访问全局内存来搜索页表，这会导致显著的访问延迟。虽然全局内存和纹理内存具有相似的数据流，但前者是可读写的（R/W），而后者是只读的。两者都对内核函数中的所有线程公开。GPU 特有的 R/W 共享内存也位于 SM 内部。在 Fermi 和 Kepler 设备上，它与 L1 数据缓存共享内存空间，而在 Maxwell 设备上，它具有独立的空间。在 CUDA 中，共享内存是在协作线程数组（CTA，又称线程块）内部声明和访问的，CTA 是由程序员分配的一组并发执行的线程。

图 1 展示了 Kepler 设备 GeForce GTX780 的内存层次结构框图。箭头表示数据流。Maxwell 设备中 L1 缓存的架构与图 1 略有不同，因为它具有独立的共享内存空间。

在表 3 中，我们比较了 [18], [19] 中讨论的旧 Tesla GPU 和我们三个目标 GPU 平台的内存特性。计算能力被 NVIDIA 用于区分代际。表 3 显示最显著的区别在于全局内存。在 Tesla 设备上，全局内存访问没有缓存，而在 Fermi 设备上，全局内存访问在 L1 和 L2 数据缓存中都被缓存。Kepler 设备有 L1 数据缓存，但它设计用于本地内存访问而非全局内存访问。除了 L2 数据缓存外，对于内核整个生命周期内只读的全局内存数据，可以在计算能力 3.5 或以上的设备的只读数据缓存中被缓存。在 Maxwell 设备上，L1 数据缓存、纹理片上缓存和只读数据缓存被合并到一个物理空间中。请注意，Fermi 的 L1 数据缓存和 Maxwell 的只读数据缓存可以被打开或关闭。还值得注意的是，现代 GPU 具有更大的共享内存空间和更多的共享内存 bank。在 Tesla 设备上，每个 SM 的共享内存大小固定为 16 KB。在 Fermi 和 Kepler 设备上，共享内存和 L1 数据缓存共享 64 KB 的内存空间。在 Maxwell 设备上，共享内存是独立的，拥有 96 KB。可分配给每个 CTA 的最大共享内存容量已从 Tesla 设备的 16 KB 增加到后续设备的 48 KB。纹理内存在每一代 GPU 上都带有缓存。Tesla 的纹理单元由三个 SM 共享（即线程处理簇）。然而，后续设备上的纹理单元是每个 SM 独立的。纹理 L2 缓存与 L2 数据缓存共享空间。纹理 L1 缓存的大小取决于 GPU 硬件的代际。

> **表 2**: 常见 GPU 内存特性
> | 内存类型 | 类型 | 是否缓存 | 作用域 |
> |---------|------|---------|-------|
> | 全局内存 | R/W | 是（CA 2.0+） | 所有线程 |
> | 共享内存 | R/W | 不适用 | 线程块 |
> | 纹理内存 | R | 是 | 所有线程 |

> **表 3**: Tesla、Fermi、Kepler 和 Maxwell 设备内存特性比较
>
> ![表 3](figures/mei_chu2017/page-04.png)

> **图 1**: GeForce GTX780（Kepler）的内存层次结构
>
> ![图 1](figures/mei_chu2017/page-02.png)

---

## 4. 缓存结构

近期 GPU 与旧 Tesla GPU 之间最大的区别在于其缓存系统。在本节中，我们首先提出一种新颖的细粒度 P-chase 方法，然后探索两种缓存：数据缓存和 TLB。我们重点关注 Fermi/Maxwell L1 数据缓存、Fermi/Kepler/Maxwell 纹理内存 L1 缓存、只读数据缓存、L2 缓存和 TLB 的架构。

### 4.1 为什么典型的 P-chase 不够用？

通过利用局部性原理，缓存内存用于备份主存的一部分以实现更快的数据访问，并在现代计算机架构中扮演着重要角色。大多数现有的关于缓存架构的 GPU 微基准测试研究假设一个经典的组相联缓存模型，采用最近最少使用（LRU）替换策略，与传统 CPU 缓存相同 [23], [24]。缓存大小（C）远小于主存大小。数据以缓存行（cache line）为基本单位从主存加载到缓存。缓存行中的字数称为行大小（b）。对于经典的 LRU 组相联缓存，缓存内存被划分为 T 个缓存集合（cache set），每个集合由 a 个缓存行组成。

图 2 展示了一个 12 字的组相联缓存及其内存映射的示例。这种缓存模型有三个基本假设：

**假设 1**：所有缓存集合具有相同的大小，缓存参数满足 T * a * b = C。如果四个参数中的任意三个已知，则可求得剩余一个。

**假设 2**：在内存地址中，标识缓存集合的位域紧跟在标识偏移量（数据在缓存行内位置）的位域之后。

**假设 3**：缓存替换策略为 LRU。

假设 1 意味着所有缓存集合具有相同数量的缓存行。假设 2 表明从主存到缓存的数据映射遵循可预测的规则模式。例如，在图 2 中，每六个连续字中有两个字映射到一个缓存集合，它们可能出现在该集合的两个缓存行中的任意一个中。假设 3 意味着如果我们执行一段数据的顺序加载，内存访问是周期性的。

以图 2 中的缓存模型为例，我们初始化一个包含 13 个字的数组，并逐字读取。图 3 展示了完整的内存访问过程及其访问模式（访问一个数组元素产生的缓存缺失或缓存命中）。由于数组大小比缓存大小大一个字，缓存缺失就会发生。除了前 12 次数据访问（冷缓存缺失）外，对第 1、7、13 个数组元素的数据访问是缓存缺失，其余为缓存命中。第 13-25 次内存访问形成了一个模式 P0，该模式重复直到数据加载过程结束。这种内存访问模式的周期为 13，等于数组长度。

P-chase 微基准测试是获取缓存参数的一种成功方法 [17], [18], [19], [21], [22], [23], [24], [33]。P-chase 的核心思想是遍历一个数组，其元素被初始化为下一次内存访问的索引。两次连续访问的数组元素之间的距离称为步长（stride），在实验中通常固定。由于缓存效应，内存访问延迟高度依赖于步长。通过测量大量内存访问的平均内存访问延迟，可以从数组大小和步长大小推导出缓存参数。代码清单 1 和代码清单 2 给出了 P-chase 的数组初始化和内核函数。在代码清单 2 中，`j = A[j]` 被重复执行 iterations 次，使得数组 A 以固定步长被顺序遍历。在计时之前，我们先对数组元素进行若干次加载以消除冷指令缓存缺失。平均内存访问延迟 t_value 由总时钟周期数除以 iterations 计算得出。我们用 N、s 和 k 分别表示数组大小、步长大小和迭代次数。表 4 总结了相关符号。

> **代码清单 1**: P-chase：数组初始化
> ```c
> for (i = 0; i < arraysize; i++) {
>     A[i] = (i + stride) % arraysize;
> }
> ```

> **代码清单 2**: P-chase：内核函数
> ```c
> start_time = clock();
> for (it = 0; it < iterations; it++) {
>     j = A[j];
> }
> end_time = clock();
> // 计算平均内存延迟
> tvalue = (end_time - start_time) / iterations;
> ```

> **表 4**: 缓存和 P-chase 参数符号表
> | 符号 | 描述 |
> |------|------|
> | C | 缓存大小 |
> | b | 缓存行大小 |
> | a | 缓存相联度 |
> | T | 缓存集合数 |
> | N | 数组大小 |
> | s | 步长大小 |
> | k | 迭代次数 |
> | r | 缓存缺失率 |

基于假设 1-3，P-chase 的输出——即平均内存访问延迟 t_avg——满足：

```
t_avg = t0 * (1 - r) + (t0 + tm) * r = t0 + tm * r    (1)
```

其中 r 表示缓存缺失率，t0 表示缓存访问延迟，tm 表示缓存缺失代价。由于 t0 和 tm 是硬件相关的常数，典型的 P-chase 方法实际上依赖于缓存缺失率 r。

一直以来的观点是，缓存参数可以从 t_value-s 图（Saavedra1992）或 t_value-N 图（Wong2010）中推导出来。如前所述，在假设 1-3 下，内存访问或缓存缺失模式是周期性的。此外，Saavedra1992 和 Wong2010 都认为不仅缓存缺失模式是可预测的，而且 r 的可能值也是可预测的。

具体而言，Saavedra1992 建议以不同的步长多次运行实验。数组大小 N 和步长大小 s 通常设置为 2 的幂。如果 N 远大于缓存大小 C，且 s 小于缓存行大小 b，则在加载映射到缓存行起始地址的数据时发生缓存缺失，即缓存缺失率为 s/b。如果 s >= b 但不超过 N/a，则每次数据加载都是缓存缺失。当 s 继续增大时，加载的数据可以放入缓存，因此没有缓存缺失。总结来说，对于所有 (N, s) 对，缓存缺失率满足公式 (1)：

```
r ∈ {0, s/b, 1},  N >> C    (1)
```

Wong2010 建议使用固定步长（经过仔细选择，应约等于缓存行大小）访问不同大小的数组。如果我们选择 s = b，那么每次将数组大小增加 b 时，会有更多的缓存缺失。缓存缺失率对于所有 (N, s) 对满足公式 (2)：

```
r ∈ {0, 1/T, ..., k/T, ..., 1}, N ∈ [C, C + T * b], s = b    (2)
```

图 4 和图 5 展示了我们将 Saavedra1992 和 Wong2010 应用于 GTX780 上纹理 L1 缓存的实验结果。令人惊讶的是，我们从两种方法中得到了不同的结果。在图 4 中，N=12KB 线表明 C = 12 KB。N=48KB 线在 log2(s) = 5 处表明 b = 32 字节，在 log2(s) = 11 处表明 a = N/s = 24，因此 T = C/(ab) = 16。在图 5 中，在最小和最大内存延迟之间有 4 个平台（plateau），表明一个缓存集合中有 4 个缓存路（cache way）。缓存行大小等于每个平台的宽度。总体来说，它表明 C = 12 KB, b = 128 字节, T = 4, a = C/(bT) = 24。

这里我们面临一个矛盾：图 4 和图 5 基于相同的硬件，却推导出不同的缓存参数。这促使我们去寻找根本原因。

Saavedra1992 和 Wong2010 方法都基于假设 1-3，因此缓存缺失率满足公式 (1) 和 (2)。然而，我们的实验结果表明，假设 1-3 对于不同类型的 GPU 缓存很少成立，因此公式 (1) 和 (2) 失效。这样一来，典型的 P-chase 结果就不适用于揭示 GPU 缓存结构。例如，如果假设 1 和 2 成立但假设 3 不成立，并且缓存替换策略是随机的，那么即使对于给定的 (N, s) 对，测得的 t_avg 也会变化。r 的值也会变化，可能不属于公式 (1) 或 (2) 中列出的值。因此，仅凭 t_avg 无法作为 GPU 缓存架构的指示器。

基于以上观察，我们设计了一种利用 GPU 共享内存来显示每一次内存访问延迟的微基准测试。我们称其为细粒度 P-chase 微基准测试，因为它提供了数据访问过程中最详细的信息。

### 4.2 我们的方法：细粒度 P-Chase

> **代码清单 3**: 细粒度 P-chase 内核（单线程，单 CTA）
> ```c
> __global__ void KernelFunction(...) {
>     // 声明共享内存空间
>     __shared__ unsigned int stvalue[];
>     __shared__ unsigned int sindex[];
>     preheat_the_data;
>     for (it = 0; it < iterations; it++) {
>         start_time = clock();
>         j = my_array[j];
>         // 存储数组索引
>         sindex[it] = j;
>         end_time = clock();
>         // 存储访问延迟
>         stvalue[it] = end_time - start_time;
>     }
> }
> ```

我们的细粒度 P-chase 的核心思想是记录并分析单线程、单 CTA 内核中每一次数据访问的延迟。这种方法很难用于 CPU 缓存，因为在记录每次数据访问延迟的同时不干扰正常数据访问是一个挑战。然而，我们可以利用 GPU 共享内存来存储数据访问延迟的序列，基于此我们可以推导出缓存结构和参数。共享内存访问是即时的，不会影响数据缓存。代码清单 3 给出了我们单线程细粒度 P-chase 的内核代码。注意，在测量之前，我们需要在初始迭代中访问数据，目的是将数据加载到 L2 缓存。这样做可以避免冷指令缓存缺失以及可能的硬件预取的干扰。第 8 行中的核心语句 `j = my_array[j]` 与传统 P-chase 相同。区别在于计时函数的位置。我们将计时语句放在一个长循环内部，如第 7 行和第 11 行所示。CUDA 提供的 `clock()` 函数通过读取一个特殊寄存器来实现，该寄存器的值每个时钟周期递增。我们将 `clock()` 的开销测量为单个内核线程中两个连续 `clock()` 调用之间的差值。基于我们的实验结果，`clock()` 的开销在 Fermi、Kepler 和 Maxwell 平台上分别为 14、16 和 6 个周期。

虽然细粒度 P-chase 的思想很简单，但我们需要解决以下主要挑战：由于指令级并行（ILP），函数 `clock()` 可能与其前面的指令重叠，甚至在前面指令完成之前返回。例如，如果我们在语句 `j = my_array[j]`（第 8 行）之后立即放置第二个 `clock()`（第 11 行），可能会导致错误的内存延迟测量，因为第二个 `clock()` 可能在第 8 行完成之前就返回了。我们通过引入一个新语句 `sindex[it] = j`（第 10 行）来克服这个问题，该语句与第 8 行有数据依赖关系，以确保在第 11 行发出时内存访问已完成。我们使用一个单独的程序来测量第 10-11 行代码段的开销，在 Fermi、Kepler 和 Maxwell 上分别为 20、32 和 16 个周期。然后我们可以单独推导出第 8 行的延迟。

我们的细粒度 P-chase 微基准测试输出两个数组 `stvalue[]` 和 `sindex[]`，其长度等于 iterations 的值。前者包含数据访问延迟，后者包含被访问的数据索引。有了这两个数组，我们可以重现整个内存加载过程，并获得所有数据访问延迟而非仅仅平均值。

我们制定了一个流程，使用不同 (N, s) 配置的细粒度 P-chase 微基准测试来找到缓存参数。图 6 展示了我们两阶段流程的流程图。我们可以使用暴力 N 测试来获得缓存大小。然后在第一阶段，我们用增加一个元素来溢出缓存，获得缓存行大小。在此阶段中我们也可以发现缓存替换策略是否为 LRU。在第二阶段，我们以缓存行的粒度逐步溢出缓存，直到所有数据访问都变成缓存缺失。我们可以从第二阶段推导出缓存相联度和内存寻址方式。我们进一步阐述如下（注意 (N, s) 的基本单位是数组元素的长度）：

1. **确定缓存大小 C**：设 s = 1。从一个小 N 值开始，逐步增加，直到出现第一个缓存缺失。C 等于所有内存访问都是缓存命中的最大 N 值。
2. **确定缓存行大小 b**：设 s = 1。从 N = C + 1 开始，再次逐步增加 N。当 N < C + b + 1 时，缓存缺失的次数较为接近。当 N 增加到 C + b + 1 时，尽管我们只将 N 增加了 1，缓存缺失的次数会突然增加。据此我们可以找到 b。基于内存访问模式，我们还可以对缓存替换策略有一个大致的了解。
3. **确定缓存集合数 T**：设 s = b。然后从 N = C 开始，以 b 的粒度增加 N。每次增量都会导致一个新的缓存集合发生缓存缺失。当 N > C + (T - 1) * b 时，所有缓存集合都发生缺失。我们可以相应地根据缓存缺失模式推导出 T。
4. **确定缓存替换策略**：如前所述，如果缓存替换策略是 LRU，那么内存访问过程应该是周期性的，并且缓存集合中的所有缓存路都会发生缺失。如果内存访问过程是非周期性的，那么替换策略不能是 LRU。在这种情况下，我们设 N = C + b，s = b，并使用相当大的 k（k >> N/s），以便我们可以多次遍历数组。所有缓存缺失都来自一个缓存集合。每次缓存缺失都是由其前一次缓存替换引起的，因为我们仅以一个缓存行来溢出缓存。我们拥有被访问的数据索引，因此我们可以重现完整的内存访问过程，并找出缓存行是如何更新的。

应用上述方法，我们在以下各节中描述了纹理 L1 缓存、只读数据缓存、L1/L2 TLB 以及片上 L1 数据缓存的结构。我们还展示了片外 L2 数据缓存的一些初步结果。

> **图 2**: 12-字 2-路组相联缓存示例
>
> ![图 2](figures/mei_chu2017/page-04.png)
> **图 3**: 经典 LRU 组相联缓存的周期性内存访问模式
>
> ![图 3](figures/mei_chu2017/page-04.png)
> **图 4**: Kepler 纹理 L1 数据缓存的 t_value-s 图（8 字节步长）
>
> ![图 4](figures/mei_chu2017/page-05.png)
> **图 5**: Kepler 纹理 L1 数据缓存的 t_value-N 图
>
> ![图 5](figures/mei_chu2017/page-05.png)
> **图 6**: 应用细粒度 P-chase 的流程图
>
> ![图 6](figures/mei_chu2017/page-06.png)

### 4.3 纹理 L1 缓存与只读数据缓存

我们使用两阶段方法将 P-chase 微基准测试应用于纹理 L1 缓存。我们将一个无符号整数数组绑定到线性纹理，并使用 `tex1Dfetch()` 获取。在第一阶段，我们找出缓存大小 C，为 12 KB；然后设 s 为 1 个元素（即 4 字节），逐步溢出缓存以获得缓存行大小，为 32 字节。在第二阶段，我们将 N 从 12 KB 增加到 12.5 KB，s = 32 字节。我们的结果表明，在 Fermi 和 Kepler 设备上，这是一个 12 KB 的组相联缓存，具有如图 7 所示的特殊内存地址格式；在 Maxwell 设备上，是一个具有类似组织的 24 KB 缓存。

在 Fermi 和 Kepler GPU 上，12 KB 的纹理 L1 缓存被划分为 4 个缓存集合，可以存储最多 384 个缓存行。每个缓存集合包含 96 个缓存行，每个缓存行包含 8 个字（即 32 字节）。每连续的 32 个字（即 128 字节）被映射到 4 个连续的缓存集合上。特别地，内存地址的第 7-8 位决定对应的缓存集合，而在传统的组相联缓存设计中，由第 5-6 位决定。这种映射针对图形处理中的二维空间局部性进行了优化 [16], [35]。为了利用这种映射，在通用应用中，warp 内的线程需要访问相邻的内存地址，否则会有更多的缓存缺失。Maxwell 纹理 L1 缓存具有类似的结构，只是它包含 768 个缓存行。

计算能力 3.5 或以上的设备具有片上 per-SM 只读数据缓存，这是对纹理内存缓存的改进 [12]。只读数据缓存通过调用 `ldg(const __restrict__ * address)` 来加载。在我们的 GTX780 上，我们发现了一个 12 KB 的只读数据缓存，与纹理 L1 缓存相同。我们用一个单独的 4 字节元素溢出只读数据缓存，发现缓存行大小为 32 字节，替换策略为 LRU。然后我们以 s = 32 字节、N 从 12 KB 到 60 KB 进行测试。当数组大于 12.5 KB 时，每次数据访问都是缓存缺失。我们推断只读缓存结构与纹理 L1 缓存相同：4 个缓存集合，32 字节的缓存行，每个集合 96 行。同样地，128 个连续字节被映射到同一个集合，但数据映射不是由位域定义的。在 GTX980 上，只读数据缓存的结构也与纹理 L1 缓存相同，只是数据映射较为随机。

> **图 7**: Fermi 和 Kepler 设备的纹理 L1 缓存结构与内存地址映射
>
> ![图 7](figures/mei_chu2017/page-07.png)

### 4.4 旁路转换缓冲（TLB）

先前的研究表明，GTX280 具有两级 TLB 来支持 GPU 的虚拟内存寻址 [18], [19]，其中 L1 TLB 为 16 路全相联，L2 TLB 为 8 路组相联。我们应用细粒度 P-chase 方法研究了三代近期 GPU 架构的 TLB，发现它们具有相同的 16 路全相联 L1 TLB，且页面大小为 2 MB。

基于我们的微基准测试结果，我们在图 8 中绘制了 L2 TLB 的缓存缺失率。传统的具有相等集合的 LRU 缓存每次触发相同数量的缓存缺失，因此预期的缓存缺失率会线性增加。然而，我们实测的缺失率是分段线性增加的。当 N 等于 132 MB 时，我们观察到 17 个缺失项；将 N 从 134 MB 变化到 144 MB（s = 2 MB）每次都造成 8 个更多的缺失项。考虑到缓存缺失是按集合触发的，分段线性增加的唯一解释是第一个缓存集合比其他集合有更多的缓存路。此外，我们推断替换策略是 LRU，因为缓存路的数量等于缺失缓存项的数量。这给出了我们推测的 L2 TLB 结构，如图 9 所示：1 个包含 17 个项的大集合和 6 个各包含 8 个项的小集合。

> **图 8**: L2 TLB 缺失率（2 MB 步长）
>
> ![图 8](figures/mei_chu2017/page-07.png)
> **图 9**: L2 TLB 结构（1 个大集合 + 6 个小集合）
>
> ![图 9](figures/mei_chu2017/page-07.png)

### 4.5 L1 数据缓存

在 Fermi 和 Kepler 设备上，L1 数据缓存和共享内存在物理上是一起实现的。在 Maxwell 设备上，L1 数据缓存与纹理缓存统一在一起。

Fermi 的 L1 数据缓存可以是 16 KB 或 48 KB。为简洁起见，我们仅报告 16 KB 的情况。我们将数组大小从 15 KB 变化到 24 KB，s = 4 字节或 s = 128 字节，并观察内存访问模式。图 10 给出了基于我们实验结果的 Fermi 16 KB L1 缓存结构。16 KB 的 L1 缓存有 128 个缓存行，映射到四个缓存路上。对于每个缓存路，32 个缓存集合被划分为 8 个主要集合（major set）。每个主要集合包含 16 个缓存行。数据映射同样是非传统的。内存地址的第 12-13 位定义缓存路，第 9-11 位定义主要集合，第 0-6 位定义缓存行内的内存偏移量。

Fermi L1 缓存的一个显著特点是其替换策略不是 LRU，正如 Meltzer 等人在 [22] 中指出的。在我们的实验结果中，内存访问过程没有呈现周期性。我们在图 11 中展示了 N = 16.125 KB（即 129 个数据行）、s = 128 字节时部分内存访问过程。因为我们仅以一行溢出缓存，所有缓存缺失都来自一个单一的缓存集合。在我们的实验中，缓存缺失发生在访问数据行 3、35、68、100 和 129 时，因此它们属于第一个缓存集合。当我们读取第 129 个数据行时，有时导致缓存缺失，有时导致缓存命中。这在传统的 LRU 缓存模型中是不可能发生的。我们发现，在四个缓存路中，缓存路 2 被替换的概率是其他三个缓存路的三倍。它每两次缓存缺失就被更新一次。四个缓存路的替换概率分别为 1/6、1/2、1/6 和 1/6。

对于我们实验中的顺序数据加载，这种非 LRU 缓存相比传统缓存减少了缓存缺失的数量；例如，在图 11 中，如果使用 LRU 替换策略，列出的所有内存访问都应该是缓存缺失。

> **图 10**: L1 数据缓存结构（16 KB）
>
> ![图 10](figures/mei_chu2017/page-08.png)
> **图 11**: Fermi L1 数据缓存的非周期性内存访问
>
> ![图 11](figures/mei_chu2017/page-08.png)

### 4.6 L2 数据缓存

GTX560Ti、GTX780 和 GTX980 报告的最大 L2 缓存大小分别为 512 KB、1536 KB 和 2048 KB。我们的细粒度 P-chase 微基准测试方法受到共享内存大小的限制。对于最小的 Fermi L2 缓存，单个 CTA 至少需要 64 KB 的共享内存来存储一轮访问的数据，这超出了我们硬件设备的能力。不过，我们的细粒度 P-chase 仍然能够发现以下有趣的结果：

1. L2 缓存的替换策略也不是 LRU，因为我们的实验结果显示内存访问过程再次是非周期性的。
2. 通过观察溢出缓存并逐个访问数组元素的内存访问模式，发现 L2 缓存行大小为 32 字节。数据映射是复杂的，也不是传统的由位域定义的，因为缓存缺失模式非常不规则。
3. 我们在所有三个平台上检测到从 DRAM 到 L2 数据缓存的硬件级预取机制。例如，当我们以统一步长 P-chase 访问数组时，我们只观察到第一个数据项有长延迟；后续数据项的延迟都与 L2 缓存延迟匹配。预取大小约为 L2 缓存大小的 2/3，且预取是顺序的。这是从以下事实推导出来的：如果我们加载小于 L2 数据缓存大小 2/3 的数组，则不会出现冷缓存缺失模式。

总结起来，在本节中我们研究了三代 GPU 的各种 GPU 缓存。我们提出了一种新颖的细粒度 P-chase 微基准测试，提供最详细的测量结果。我们将各种 GPU 缓存的推导参数列在表 5 中。根据我们的实验结果，GPU 缓存与 CPU 缓存大不相同：它们具有不相等的缓存集合和特殊的替换策略或数据映射。没有一种 GPU 缓存使用假设 2 所述的传统位域定义的内存寻址方式。据我们所知，这些特性大部分在以往的 GPU 微基准测试研究中都被忽略了。

> **表 5**: 常见 GPU 缓存参数
> | 参数 | Fermi L1 数据缓存 | Fermi/Kepler/Maxwell L1 TLB | Fermi/Kepler/Maxwell L2 TLB | Fermi/Kepler 纹理 L1 缓存 / Kepler 只读数据缓存 | Maxwell L1 数据/纹理 L1 缓存/只读数据缓存 |
> |------|-------------------|---------------------------|---------------------------|---------------------------------------------|------------------------------------------|
> | C | 16 KB | 32 MB | 130 MB | 12 KB | 24 KB |
> | b | 128 byte | 2 MB | 2 MB | 32 byte | 32 byte |
> | T | 32 | 1 | 7 | 4 | 4 |
> | LRU | 否 | 否 | 是 | 是 | 是 |

---

## 5. 全局内存

在 CUDA 术语中，全局内存访问涉及访问 DRAM、L1 和 L2 数据缓存、TLB 和页表。它是 GPU 编程中最常访问的内存空间。在本节中，我们使用一系列微基准测试来定量研究近期 GPU 平台上的全局内存吞吐量和数据访问延迟。

### 5.1 全局内存吞吐量

虽然 GPU 被设计了高内存带宽，但在实际中其峰值性能很少能达到。理论带宽的计算公式为 `f_mem * 总线宽度 * DDR 因子`，其中 f_mem 是内存频率，在所有三个目标平台上 DDR 因子为 4。表 6 列出了三个设备的理论峰值带宽和实测最大吞吐量。

> **表 6**: 全局内存的理论与实测带宽
> | 设备 | f_mem (MHz) | 总线宽度 (bits) | 理论带宽 (GB/s) | 最大吞吐量 (GB/s) | 效率 (%) |
> |------|-------------|-----------------|-----------------|-------------------|----------|
> | GTX560Ti | 1050 | 256 | 134.40 | 109.38 | 81.38 |
> | GTX780 | 1502 | 384 | 288.38 | 215.92 | 74.87 |
> | GTX980 | 1753 | 256 | 224.38 | 156.25 | 69.64 |

全局内存吞吐量受许多因素影响。根据 Little 定律，需要尽可能多的在途内存请求以充分利用带宽。我们在三个设备上对大量固定数据执行了简单的内存拷贝。

我们测量 CPU 上总经过的时间。吞吐量计算公式为 `2 * data_size / time`。对于每组实验，我们改变 CTA 数量、CTA 大小（每个 CTA 中的线程数）和 ILP [36]。ILP 定义为每个线程一次拷贝的 4 字节字数。注意我们为一个 SM 分配了多个 CTA，但这些 CTA 并不总是并行执行，因为每个 SM 中活跃线程的数量是有限的。每个线程执行数据拷贝数百次以确保有足够的内存请求。我们在图 12 中绘制了实际达到的吞吐量，其中 T 表示每个 CTA 的线程数。总的来说，当 ILP/CTA 大小和 CTA 数量较大时，吞吐量收敛到其最大值。我们发现吞吐量受活跃 warp 数量的限制：当 CTA 的大小和数量都较小时，吞吐量几乎线性增长。ILP 也影响吞吐量。图 12 显示，对于所有三个设备，较大 ILP 的吞吐量饱和速度更快。

GTX560Ti 对 ILP 的依赖最大，因为其 SM 可以启动最少的 warp/CTA，而较大的 ILP 有助于处理更多的内存请求。GTX780 具有最高的吞吐量，因为它受益于最高的总线宽度，但其收敛速度最慢，即它需要最多的内存请求来隐藏流水线延迟。考虑到如此大量的并行内存在实际应用中很少能达到，更高的总线宽度有些浪费。这可能是 NVIDIA 在 Maxwell 设备上将总线宽度降回 256 位的部分原因。

> **图 12**: 全局内存拷贝实际吞吐量与 CTA 数、CTA 大小和 ILP 的关系（a-l，共 12 个子图）
>
> ![图 12](figures/mei_chu2017/page-09.png)

### 5.2 全局内存延迟

在本节中，我们报告各种数据访问模式下的全局内存延迟。全局内存访问延迟是访问位于 DRAM/L2 或 L1 缓存中的数据的完整时间，包括页表查找的延迟。我们应用细粒度 P-chase 并采用一种新颖的自定义数据初始化方式，以便在一次实验中收集尽可能多的内存延迟数据。我们手动设置数组元素的值来创建非统一步长的访问，而不是执行代码清单 1。我们的动机来自 Saavedra1992 方法的便利性——单张 t_value-s 图可以展示不同内存访问模式的内存延迟。图 13 展示了传统 P-chase 与我们的非统一步长细粒度 P-chase 在数据访问过程中的区别。

我们测量了 GTX980 和 GTX560Ti 在 L1 数据缓存打开和关闭（通过命令行选项控制）情况下的全局内存延迟。默认情况下，Maxwell L1 缓存关闭，Fermi L1 缓存开启。

图 14 展示了六种访问模式（记为 P1-P6）的全局内存延迟周期数。在我们的细粒度 P-chase 初始化中，我们首先设置一个非常大的 s1 = 32 MB 来构造 TLB/页表缺失和缓存缺失（P5 & P6）。然后设置 s2 = 1 MB 来构造 L1 TLB 命中但缓存缺失（P4）。在总共 65 次数据访问之后，65 个数据行被加载到缓存中。然后我们再次以 s1 多次访问已缓存的数据行，以构造缓存命中但 TLB 缺失（P2 & P3）。最后，设置 s3 = 1 个元素，反复加载缓存行中的数据，使得每次内存访问都是缓存命中（P1）。图 14 中的延迟值基于十次实验的平均值。数据缓存在 GTX980 和 GTX560Ti L1 数据缓存打开时代表 L1 缓存，否则代表 L2 缓存。我们列出一些发现如下：

1. Maxwell 和 Kepler 设备具有独特的页表上下文切换内存访问模式（P6）。当内核启动时，只有 512 MB 的内存页表项被激活。如果线程访问一个未激活的页表项，硬件需要相当长的时间来进行页表之间的切换。这种现象在 [22] 中也被报告为页表"缺失"。

2. Maxwell L1 数据缓存寻址不经过 TLB 或页表。在 GTX980 上，当 L1 数据缓存命中时，没有 TLB 缺失模式（即 P2 和 P3）。一旦 L1 缓存缺失，访问延迟从几十个周期增加到几百甚至几千个周期。

3. TLB 是片外的。图 14 显示，在 GTX560Ti 上，如果数据被缓存在 L1 中，L1 TLB 缺失代价为 288 个周期。如果数据被缓存在 L2 中，L1 TLB 缺失代价为 27 个周期。由于后者的代价要小得多，我们推断 L1 TLB 和 L2 数据缓存的物理内存位置相近。L1 TLB 和 L2 TLB 的物理内存位置也相近，这意味着 L1/L2 TLB 和 L2 数据缓存是所有 SM 共享的片外结构。

4. GTX780 通常具有最短的全局内存延迟，在 P2-P5 访问模式下几乎是 Fermi 的一半。默认情况下，GTX980 在 P1-P4 中具有与 GTX780 相似的延迟。然而，对于 P5（由冷缓存缺失引起），访问延迟约比 Kepler 长 3.5 倍，比 Fermi 长 2 倍。GTX980 的页表上下文切换也比 GTX780 昂贵得多。

总结来说，Maxwell 设备在冷缓存缺失和页表上下文切换时具有较长的全局内存访问延迟。除了这些罕见的访问模式外，其访问延迟周期数与 Kepler 设备接近。在我们的实验中，因为 GTX980 比 GTX780 具有更高的 f_mem，它实际上在 P2-P4 模式下提供了最短的全局内存访问时间。

> **图 13**: 传统 P-chase 数组访问与非统一步长数组访问的对比（(a) 统一步长，(b) 非统一步长）
>
> ![图 13](figures/mei_chu2017/page-10.png)
> **图 14**: 全局内存访问延迟谱（P1-P6 六种模式，含延迟值表格）
>
> ![图 14](figures/mei_chu2017/page-10.png)

---

## 6. 共享内存

共享内存被设计为具有高带宽和非常短的内存延迟，每个 SM 拥有独立的共享内存空间。在 CUDA 编程中，分配给同一 SM 的不同 CTA 必须共享相同的物理内存空间。在 Fermi 和 Kepler 平台上，共享内存在物理上与 L1 缓存集成在一起。在 Maxwell 平台上，它占据独立的内存空间。将数据存储在共享内存中是一种公认的 GPU 加速应用优化策略 [4], [5], [9]。程序员在算术执行前后将数据移入和移出共享内存（从全局内存），以避免频繁发生长时间的全局内存访问延迟。

在本节中，我们对共享内存的吞吐量和延迟进行微基准测试。特别地，我们讨论了 bank 冲突对共享内存访问延迟的影响。我们报告了 Maxwell 设备在此方面性能的显著改进。

### 6.1 共享内存吞吐量

在所有三个 GPU 平台上，共享内存被组织为 32 个内存 bank [15]。Fermi 和 Maxwell 设备的 bank 宽度为 4 字节，而 Kepler 设备的 bank 宽度为 8 字节。每个 bank 的带宽为 W_bank，如表 7 所示。每个 SM 的理论峰值吞吐量（W_SM）计算公式为 `f_core * W_bank * 32`。我们的微基准测试结果表明，虽然共享内存的带宽相当可观，但实际达到的吞吐量可能低得多。这在我们的 Fermi 和 Kepler 设备上最为明显。

微基准测试设计如下。我们将多个整数从一块共享内存区域复制到另一块，使用不同的网格配置和 ILP 级别。每个线程复制 ILP 个 4 字节数据，消耗 8 * ILP 字节的共享内存。对于每个 SM，我们使用 `__syncthreads()` 和 `clock()` 测量其所有活跃 warp 的总经过时钟周期。一对 `__syncthreads()` 和 `clock()` 的开销分别在 Fermi、Kepler 和 Maxwell 平台上测得为 78、37 和 36 个周期。每个 SM 的实际吞吐量计算为 `2 * f_core * sizeof(int) * (每个 SM 的活跃线程数) * ILP / (每个 SM 的总延迟)`。我们以 CTA 大小 = {32, 64, 128, 256, 512, 1024}、每 SM CTA 数 = {1, 2, 3, 4, 5, 6}、ILP = {1, 2, 4, 6, 8} 运行微基准测试，并受每 SM 共享内存大小约束。通常较大的 ILP 值会导致每 SM 的活跃 warp 数较少。峰值吞吐量 W_SM^0 表示上述组合中的最大吞吐量。影响吞吐量的两个关键因素是每 SM 的活跃 warp 数和 ILP 级别。

我们在图 15 中绘制了每 SM 的共享内存峰值吞吐量与活跃 warp 数的关系。总的来说，共享内存峰值吞吐量随活跃 warp 数的增加而增长，直到达到某个阈值。GTX560Ti 的共享内存峰值吞吐量出现在 CTA 大小 = 512、每 SM CTA 数 = 1 和 ILP = 4 时，即每 SM 16 个活跃 warp。峰值吞吐量为 34.90 GB/s，约为理论带宽的 58.7%。GTX780 在其 CTA 大小 = 1024、每 SM CTA 数 = 1 和 ILP = 6 时达到峰值吞吐量，即每 SM 32 个活跃 warp。峰值吞吐量为 83.81 GB/s，仅为理论带宽的 32.5%。GTX980 在其 CTA 大小 = 256、每 SM CTA 数 = 2 和 ILP = 8 时达到峰值吞吐量，即每 SM 16 个活跃 warp。峰值吞吐量为 137.41 GB/s，约为理论带宽的 83.9%。Maxwell 设备对其共享内存带宽的利用最好，而 Kepler 设备最差。

图 16 展示了 ILP 和每 SM 活跃 warp 数的不同组合下实际达到的共享内存吞吐量。注意在 GTX560Ti 和 GTX780 上，当存在 32 个活跃 warp 时，由于有限的共享内存大小，最大 ILP 为 6。在 GTX560Ti 上，实际吞吐量随 ILP 增加而增长，直到达到 4。在 GTX780 上，对于低 SM 占用率（即 1 到 4 个活跃 warp），ILP = 4 提供最高的吞吐量；而对于较高的 SM 占用率（即 8 到 32 个活跃 warp），ILP = 6 或 8 提供最高的吞吐量。GTX980 展现出与 GTX780 类似的行为：对于高 SM 占用率，需要高 ILP 来达到高吞吐量。

根据 Little 定律，我们大致有：活跃 warp 数 * ILP = 延迟周期 * 吞吐量。应用第 6.2 节中的延迟值，GTX780 在 ILP = 1 时大约需要 94 个活跃 warp，但 Kepler 设备最多允许 64 个 warp 并发执行 [15]。所需活跃 warp 数与允许的并发 warp 数之间的差距在 GTX780 上尤为明显。我们认为这是 GTX780 实际吞吐量与其设计值相比较差的主要原因。对于 Maxwell 设备，由于显著降低的访问延迟，我们观察到更高的共享内存吞吐量。

> **表 7**: 共享内存理论与实测吞吐量
> | 设备 | W_bank (byte/cycle) | f_core (GHz) | W_SM (GB/s) | W_SM^0 (GB/s) | 效率 (%) |
> |------|--------------------|---------------|-------------|---------------|----------|
> | GTX560Ti | 2 | 0.950 | 60.80 | 34.90 | 57.4 |
> | GTX780 | 8 | 1.006 | 257.54 | 83.81 | 32.5 |
> | GTX980 | 4 | 1.279 | 163.84 | 137.41 | 83.9 |

> **图 15**: 每 SM 共享内存峰值吞吐量与活跃 warp 数的关系
>
> ![图 15](figures/mei_chu2017/page-11.png)
> **图 16**: 每 SM 共享内存吞吐量与 ILP 的关系（三个设备对比）

### 6.2 共享内存延迟

> **代码清单 4**: 共享内存步长访问内核函数
> ```c
> for (i = 0; i <= iterations; i++) {
>     data = threadIdx.x * stride;
>     if (i == 1) sum = 0; // 忽略冷缺失
>     start_time = clock();
>     repeat 64 (data = sdata[data];); // 64 次步长访问
>     end_time = clock();
>     sum += (end_time - start_time);
> }
> ```

我们首先使用代码清单 4 中的 P-chase 内核，以单线程和单 CTA 测量没有 bank 冲突时的共享内存延迟。Fermi、Kepler 和 Maxwell 设备上的共享内存延迟分别为 50、47 和 28 个周期。然而，当 bank 冲突发生时，共享内存访问延迟会增加。在本节中，我们重点关注 bank 冲突对共享内存访问延迟的影响。

共享内存空间被划分为 32 个 bank。连续的字被分配到连续的 bank。如果同一 warp 中的两个线程访问同一 bank 中的内存空间，就会发生 2 路 bank 冲突。代码清单 4 也用于测量存在 bank 冲突时的共享内存访问延迟。与前一种情况不同，我们启动一个 warp 的线程，使用单个 CTA 来访问步长内存。我们将线程 ID 乘以一个整数 stride 来获得共享内存地址。我们执行 64 次内存访问并记录总时间消耗。然后计算每次内存访问的平均内存延迟。

图 17 说明了 Fermi 架构上由步长内存访问引起的 2 路 bank 冲突。例如，字 0 和字 32 被映射到同一个 bank。如果步长为 2，线程 0 和线程 16 将分别访问字 0 和字 32，这导致了 2 路 bank 冲突。潜在 bank 冲突的数量等于步长数字与 32 的最大公约数。奇数步长没有 bank 冲突。Fermi 和 Maxwell 设备具有相同数量的潜在 bank 冲突，因为它们具有相同的架构。

Kepler 通过将 bank 宽度加倍来在避免共享内存 bank 冲突方面优于 Fermi [37]。Kepler 设备的 bank 宽度为 8 字节，但它为程序员提供了两种可配置模式：4 字节模式和 8 字节模式。在 8 字节模式下，64 个连续整数被映射到 32 个连续 bank 上，而在 4 字节模式下，32 个连续整数被映射到 32 个连续 bank 上。图 18 说明了两种模式的数据映射。bank 冲突仅当两个或更多线程访问不同的 bank 行时才发生。图 19 展示了在 4 字节和 8 字节模式下 Kepler 共享内存在偶数步长下的延迟。当步长为 2 时，两种模式都没有 bank 冲突，而在 Fermi 上则是 2 路 bank 冲突。当步长为 4 时，两种模式都显示 2 路 bank 冲突。当步长为 6（图 18）时，4 字节模式有 2 路 bank 冲突，但 8 字节模式没有 bank 冲突。对于 4 字节模式，一半的共享内存 bank 被访问。线程 i 和线程 i + 16 访问同一个 bank 中的不同行（i = 0, ..., 15）。对于 8 字节模式，32 个线程访问 32 个不同的 bank，没有冲突。类似地，对于其他非 2 的幂的偶数步长，8 字节模式优于 4 字节模式。

我们在表 8 中列出了根据不同 bank 冲突路数测得的共享内存访问延迟。内存访问延迟几乎随潜在 bank 冲突路数线性增加。这证实了在发生 bank 冲突时，数据访问指令是按顺序执行的。对于 Fermi 和 Kepler 设备，当存在 32 路 bank 冲突时，访问共享内存所需的时间比常规全局内存（TLB 命中，缓存缺失）还要长。令人惊讶的是，Maxwell 设备上 bank 冲突对共享内存访问延迟的影响较为温和。即使最长的共享内存访问延迟仍然与 L1 数据缓存延迟处于同一水平。

总结来说，虽然共享内存具有非常短的访问延迟，但如果存在多路 bank 冲突，它可能变得相当长。这在 Fermi 硬件上最为明显。Kepler 设备试图通过将共享内存的 bank 宽度加倍来解决这个问题。与 Fermi 相比，Kepler 的 4 字节模式将 bank 冲突的概率减半，而 8 字节模式进一步降低了这一概率。然而，我们也发现 Kepler 的共享内存在吞吐量方面效率低下。Maxwell 设备具有最佳的共享内存性能。在具有与 Fermi 设备相同的架构下，Maxwell 硬件展示了 2 倍的容量、2 倍的内存访问速度，并达到了最高的吞吐量。最重要的是，Maxwell 设备的共享内存已被优化以避免由 bank 冲突引起的长延迟。由于许多 GPU 加速应用依赖共享内存性能，这一改进无疑会带来更快、更高效的 GPU 计算。

> **图 17**: 2 路共享内存 bank 冲突（步长 = 2）
> **表 8**: 共享内存在不同 bank 冲突下的访问延迟
> | Bank 冲突 | GTX980 | GTX780 | GTX560Ti |
> |-----------|--------|--------|----------|
> | 2 路 | 30 | 82 | 87 |
> | 4 路 | 34 | 96 | 162 |
> | 8 路 | 42 | 158 | 311 |
> | 16 路 | 58 | 257 | 611 |
> | 32 路 | 90 | 484 | 1209 |

> **图 18**: Kepler 共享内存 bank 冲突（步长 = 6）：(a) 4 字节模式，2 路 bank 冲突；(b) 8 字节模式，无 bank 冲突
> **图 19**: Kepler 共享内存在 bank 冲突下的延迟：4 字节模式对比 8 字节模式

---

## 7. 结论

在本研究中，我们对三代近期 NVIDIA GPU——Fermi、Kepler 和 Maxwell——的缓存特性、内存吞吐量和内存延迟进行了微基准测试。我们洞察到 NVIDIA GPU 内存层次结构的演进。与 Fermi 相比，Kepler 和 Maxwell 的内存容量显著增强。Kepler 设备面向性能，在其设计中融入了若干激进元素，如增加 DRAM 的总线宽度和将共享内存的 bank 宽度加倍。这些设计有一些副作用。全局内存和共享内存的理论带宽都难以饱和，硬件资源不平衡，利用率低。Maxwell 设备具有更高效和保守的设计。它减少了总线宽度和 bank 宽度，并调整了片上缓存架构，包括将共享内存大小和只读数据缓存大小加倍。此外，它大幅降低了共享内存在 bank 冲突下的延迟。凭借其优化的内存层次结构，Maxwell 设备不仅保持了良好的性能，而且更加经济。

---

## 致谢

我们感谢匿名审稿人提出的宝贵意见。本工作部分由香港研究资助局 GRF 项目 HKBU 210412、HKBU FRG2/14-15/059 以及深圳市基础研究项目 SCI-2015-SZTIC-002 资助。

---

## 参考文献

[1] J. Nickolls and W. J. Dally, "The GPU computing era," IEEE Micro, vol. 30, no. 2, pp. 56-69, 2010.

[2] W. mei Hwu, "What is ahead for parallel computing," Journal of Parallel and Distributed Computing, vol. 74, no. 7, pp. 2574-2581, 2014.

[3] S. W. Keckler, W. J. Dally, B. Khailany, M. Garland, and D. Glasco, "GPUs and the future of parallel computing," IEEE Micro, vol. 31, no. 5, pp. 0007-17, 2011.

[4] K. Zhao and X. Chu, "G-BLASTN: accelerating nucleotide alignment by graphics processors," Bioinformatics, vol. 30, no. 10, pp. 1384-91, 2014.

[5] Y. Li, H. Chi, L. Xia, and X. Chu, "Accelerating the scoring module of mass spectrometry-based peptide identification using GPUs," BMC bioinformatics, vol. 15, no. 1, pp. 1-11, 2014.

[6] S. Ryoo, C. I. Rodrigues, S. S. Baghsorkhi, S. S. Stone, D. B. Kirk, and W.-m. W. Hwu, "Optimization principles and application performance evaluation of a multithreaded GPU using CUDA," in Proc. of the 13th ACM SIGPLAN Symposium on Principles and Practice of Parallel Programming. ACM, 2008, pp. 73-82.

[7] NVIDIA GeForce GTX 980 Whitepaper, NVIDIA Corporation, 2014.

[8] P. Micikevicius, "3D finite difference computation on GPUs using CUDA," in Proc. of 2nd Workshop on General Purpose Processing on Graphics Processing Units. ACM, 2009, pp. 79-84.

[9] NVIDIA, "matrixMul," CUDA SDK 6.5, 2014.

[10] NVIDIA, "matrixMulCUBLAS," CUDA SDK 6.5, 2014.

[11] Fermi Whitepaper, NVIDIA Corporation, 2009.

[12] Kepler GK110 Whitepaper, NVIDIA Corporation, 2012.

[13] Tuning CUDA Applications for Kepler, NVIDIA Corporation, 2013.

[14] Tuning CUDA Applications for Maxwell, NVIDIA Corporation, 2014.

[15] CUDA C Programming Guide - v7.5, NVIDIA Corporation, 2015.

[16] CUDA C Best Practices Guide - v7.5, NVIDIA Corporation, 2015.

[17] V. Volkov and J. W. Demmel, "Benchmarking GPUs to tune dense linear algebra," in Proc. of the 2008 ACM/IEEE Conference on Supercomputing, no. 31. IEEE Press, 2008.

[18] M. Papadopoulou, M. Sadooghi-Alvandi, and H. Wong, "Microbenchmarking the GT200 GPU," Computer Group, ECE, University of Toronto, Tech. Rep, 2009.

[19] H. Wong, M.-M. Papadopoulou, M. Sadooghi-Alvandi, and A. Moshovos, "Demystifying GPU microarchitecture through microbenchmarking," in Proc. of Performance Analysis of Systems and Software (ISPASS), 2010 IEEE International Symposium on. IEEE, 2010, pp. 235-246.

[20] Y. Zhang and J. D. Owens, "A quantitative performance analysis model for GPU architectures," in Proc. of High Performance Computer Architecture (HPCA), 2011 IEEE 17th International Symposium on. IEEE, 2011, pp. 382-393.

[21] S. S. Baghsorkhi, I. Gelado, M. Delahaye, and W.-m. W. Hwu, "Efficient performance evaluation of memory hierarchy for highly multithreaded graphics processors," in ACM SIGPLAN Notices, vol. 47, no. 8. ACM, 2012, pp. 23-34.

[22] R. Meltzer, C. Zeng, and C. Cecka, "Micro-benchmarking the C2070," 2013, poster presented at GPU Technology Conference, March 18-21, San Jose, California.

[23] R. H. Saavedra, "CPU performance evaluation and execution time prediction using Narrow spectrum benchmarking," Ph.D. dissertation, EECS Department, University of California, Berkeley, Feb 1992.

[24] R. H. Saavedra and A. J. Smith, "Measuring cache and TLB performance and their effect on benchmark runtimes," Computers, IEEE Transactions on, vol. 44, no. 10, pp. 1223-1235, 1995.

[25] X. Mei, K. Zhao, C. Liu, and X. Chu, "Benchmarking the memory hierarchy of modern GPUs," in Proc. of Network and Parallel Computing, 2014 IFIP 11th International Conference on, 2014, pp. 144-156.

[26] S. Lal, J. Lucas, M. Andersch, M. Alvarez-Mesa, A. Elhossini, and B. Juurlink, "GPGPU workload characteristics and performance analysis," in Proc. of Embedded Computer Systems: Architectures, Modeling, and Simulation (SAMOS XIV), 2014 International Conference on. IEEE, 2014, pp. 115-124.

[27] W. Jia, K. A. Shaw, and M. Martonosi, "Characterizing and improving the use of demand-fetched caches in GPUs," in Proc. of the 26th ACM International Conference on Supercomputing. ACM, 2012, pp. 15-24.

[28] X. Xie, Y. Liang, G. Sun, and D. Chen, "An efficient compiler framework for cache bypassing on GPUs," in Proc. of Computer-Aided Design (ICCAD), 2013 IEEE/ACM International Conference on. IEEE, 2013, pp. 516-523.

[29] B. Jang, D. Schaa, P. Mistry, and D. Kaeli, "Exploiting memory access patterns to improve memory performance in data-parallel architectures," Parallel and Distributed Systems, IEEE Transactions on, vol. 22, no. 1, pp. 105-118, 2011.

[30] S. Che, J. W. Sheaffer, and K. Skadron, "Dymaxion: Optimizing memory access patterns for heterogeneous systems," in Proc. of 2011 International Conference for High Performance Computing, Networking, Storage and Analysis, 2011, pp. 13:1-13:11.

[31] I.-J. Sung, J. A. Stratton, and W.-M. W. Hwu, "Data layout transformation exploiting memory-level parallelism in structured grid many-core applications," in Proc. of the 19th International Conference on Parallel Architectures and Compilation Techniques. ACM, 2010, pp. 513-522.

[32] C. Li, S. L. Song, H. Dai, A. Sidelnik, S. K. S. Hari, and H. Zhou, "Locality-driven dynamic GPU cache bypassing," in Proceedings of the 29th ACM on International Conference on Supercomputing. ACM, 2015, pp. 67-77.

[33] L. W. McVoy, C. Staelin et al., "lmbench: Portable tools for performance analysis." in Proc. of USENIX Annual Technical Conference. San Diego, CA, USA, 1996, pp. 279-294.

[34] A. X. Duchateau, A. Sidelnik, M. J. Garzaran, and D. Padua, "P-ray: A software suite for multi-core architecture characterization," in Proc. of Languages and Compilers for Parallel Computing, 21th International Workshop on. Springer, 2008, pp. 187-201.

[35] Z. S. Hakura and A. Gupta, "The design and analysis of a cache architecture for texture mapping," ACM SIGARCH Computer Architecture News, vol. 25, no. 2, pp. 108-120, 1997.

[36] V. Volkov, "Better performance at lower occupancy," in the 1st GPU Technology Conference. San Jose, CA, USA, 2010.

[37] P. Micikevicius, "GPU performance analysis and optimization," in the 3rd GPU Technology Conference. San Jose, CA, USA, 2012.

---

## 作者简介

**Xinxin Mei** 于 2010 年在中国科学技术大学获得电子信息工程学士学位。她目前是香港浸会大学计算机科学系的博士研究生。她的研究兴趣包括分布式与并行计算以及 GPU 加速的并行偏微分方程求解器。

**Xiaowen Chu**（IEEE 高级会员）于 1999 年在清华大学获得计算机科学学士学位，2003 年在香港科技大学获得计算机科学博士学位。目前，他是香港浸会大学计算机科学系的副教授。他的研究兴趣包括分布式与并行计算以及无线网络。他担任 IEEE Access 和 IEEE Internet of Things Journal 的副编辑。他是 IEEE 高级会员。
