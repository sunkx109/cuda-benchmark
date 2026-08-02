# 通过微基准测试与指令级分析揭秘 Nvidia Ampere 架构

> **原文标题**: Demystifying the Nvidia Ampere Architecture through Microbenchmarking and Instruction-level Analysis
> **作者**: Hamdy Abdelkhalik, Yehia Arafa, Nandakishore Santhi, Abdel-Hameed Badawy
> **发表**: IEEE HPEC 2022, arXiv:2208.11174
> **翻译日期**: 2026-08-01

## 摘要

图形处理单元（GPU）如今被认为是加速通用工作负载（如人工智能、数据分析和高性能计算）的领先硬件。在过去十年中，研究人员一直致力于揭秘和评估各种 GPU 架构中超越厂商公开信息的微架构特性。这类工作是理解硬件并构建更高效工作负载和应用程序所必需的。已有许多研究探讨了最近的 Nvidia 架构（如 Volta 和 Turing），并将其与它们的后继者 Ampere 进行了比较。然而，某些微架构特性（例如不同指令的时钟周期数）在 Ampere 架构上尚未得到广泛研究。在本文中，我们研究了 Nvidia GPU 指令集架构（ISA）中各种数据类型的每指令时钟周期。通过微基准测试，我们测量了 PTX ISA 指令及其对应的 SASS ISA 指令的时钟周期。我们还进一步计算了访问每种内存单元所需的时钟周期。此外，我们通过使用 WMMA API 并测量其不同数据类型和输入形状下的每指令时钟周期与吞吐量，揭秘了 Ampere 架构中新版 Tensor Core 单元。本文的研究结果应当能为软件开发者和硬件架构师提供指导。此外，每条指令的时钟周期数被性能建模模拟器和工具广泛用于建模和预测硬件性能。

**关键词** — 指令延迟, Tensor Core 吞吐量, PTX, SASS, Ampere

## I. 引言

图形处理单元（GPU）在加速从神经网络到科学计算的通用应用中已取得显著增长。如今，GPU 被认为是任何高性能超级计算机中的主要硬件组件。例如，Meta 构建了基于 Nvidia Ampere 架构 GPU（A100）的最快超级计算机之一[1]，并计划在 2022 年年中将其扩展为全球最强大的超级计算机。此外，top500 超级计算机排行榜[2]中有数十台采用了 GPU 加速。

Nvidia 每两年推出新一代架构及其更新特性，但对于这些特性的微架构信息披露甚少，使得量化评估变得困难。这引发了对新特性在应用性能方面影响进行研究的需要。Nvidia 在 Volta 架构中引入了 Tensor Core（TC）单元以加速深度神经网络。该版本的 TC 支持 FP16 和 FP32 精度运算。Ampere 架构新增了稀疏特性，并为 TC 添加了新的数据精度，如 Int8、Int4、FP64、bf16 和 TF32。通常，除了厂商选择在其白皮书中披露的内容之外，信息非常有限，这引发了对这些特性进行量化的需求。因此，研究人员致力于解释和揭秘每一代 GPU 的新特性[3]–[8]。然而，文献中仍有一些领域尚未被充分覆盖。在本文中，我们聚焦于以指令集架构（ISA）中指令为粒度的时钟周期延迟揭秘。此前已有类似的工作被提出。例如，[9] 的作者改造了一些微基准测试来揭秘某些硬件单元（如内存、Tensor Core 和算术单元）。然而，他们仅以 warp 和 block 为粒度计算了内存延迟，而非以指令为粒度。在另一项工作[10]中，作者仅计算了老一代架构的内存层次延迟。

本文提出了微基准测试分析，以剖析 Nvidia Ampere GPU 架构[11]的每条指令的指令时钟周期。本文所提出的微基准测试基于并行线程执行（Parallel Thread Execution, PTX）[12]。PTX 是高级语言（CUDA）与汇编语言（SASS）之间的中间表示，因此它在不同架构之间是可移植的。PTX 是开源且文档齐全的。然而，它的指令并不直接运行在硬件上，必须转换为另一种架构相关的 ISA。在这种情况下，SASS 是闭源的且仅在同一架构族内兼容。本文展示了每条 PTX 指令如何映射到 SASS 指令，同时测量两种 ISA 的时钟周期。此外，我们给出了访问每种内存单元所需的时钟周期数。这些微基准测试基于 Arafa 等人[13]的先前工作，该工作计算了不同 Nvidia 架构上各种指令的时钟周期延迟。然而，在 Ampere 架构上尚未有此类研究。我们还展示了不同数据类型下 Tensor Core 指令的时钟周期和吞吐量。

测量指令时钟周期有助于 GPU 建模工具进行性能预测。例如，Arafa 等人[18]表明，通过为 GPU 指令采用正确的延迟值，其性能模型可以提升与实际硬件相比的预测精度。此外，Andersch 等人[10]也证明了延迟与性能之间的关键关系。本文是精确建模 Ampere GPU 架构的第一步。

本文的主要贡献如下：
- 我们通过微基准测试，测量不同数据类型下每条指令的时钟周期延迟，揭秘了 Nvidia Ampere[11] GPU 架构。
- 我们展示了 PTX 指令到 SASS 指令的映射关系，并同时测量两者的时钟周期。
- 我们计算了 Ampere 架构 Tensor Core 指令（WMMA）的时钟周期延迟和吞吐量，同时阐明了其 PTX 和 SASS 指令。
- 我们测量了 Ampere 架构内部不同内存单元的访问延迟。

## II. 背景

与拥有多个强大处理器的多核 CPU 不同，GPU 拥有数十个简单的处理器，这些处理器可以同时工作以高效地执行特定任务。这对于许多需要大量并行计算的应用（如人工智能和科学计算）来说是可行的。

Nvidia GPU 由多个流式多处理器（Streaming Multiprocessors, SM）组成。SM 的数量因 GPU 代际而异。老一代架构（如 Kepler）的 SM 数量较少（15 或 24 个），而当代架构（如 Ampere）的 SM 数量则显著增多（124 个）。SM 内部的计算资源也因架构代际而异。每个 SM 被划分为数百个执行不同操作的小核心。GPU 拥有不同类型的内存单元。全局内存和 L2 缓存由所有 SM 共享。此外，GPU 还有每个 SM 私有的 L1 缓存。并且，block 内的线程可以通过共享内存进行通信。

如今，GPU 在许多关键领域中的需求迫使厂商不断改进其 GPU 架构以提供更好的性能。NVIDIA 每两年推出一款新架构。新架构不仅包含新的硬件单元，还可能包含能提升性能的新 ISA。例如，在 Ampere 架构中，Nvidia 对 Tensor Core 单元做了大量增强，使其更快并能处理更大的矩阵。此外，它还引入了新的 L2 缓存驻留控制特性，可以自动管理缓存中数据的保留或驱逐。

尽管这些特性在白皮书和在线评测网站中都有详细记录，但关于 Ampere 架构的微架构和指令级增强的信息却非常有限。本文通过提供对 Ampere GPU 指令集架构（ISA）的详细指令级特性刻画，填补了这一空白。

## III. 相关工作

已有多种工作使用微基准测试来剖析 GPU 中每一个未公开的微架构特性[7], [8], [13], [19]–[21]。与 Nvidia Ampere 架构不同，老一代架构（如 Kepler、Fermi、Volta 和 Turing）在文献中已被大量研究。一些研究聚焦于指令级[6], [13]，而另一些则聚焦于硬件单元本身[20], [22], [23]。在本节中，我们将更详细地介绍其中一些工作。

Wong 等人[6]率先引入微基准测试来测量不同类型内存和指令的延迟与吞吐量。在[9]中，作者修改了一些微基准测试以隔离 GPU 特性并分别研究它们。他们研究了 warp 数量和 block 数量对内存、算术和 Tensor Core 操作吞吐量的影响。他们以 block 为粒度计算延迟，而非以指令为粒度。其他工作[7], [8], [24]计算了 Kepler、Volta 和 Turing 架构的指令与内存吞吐量和延迟。不过，[24] 额外增加了关于能耗的细节。本着同样的精神，Mei 等人[20]提出了一种微基准测试，用于计算老架构（如 Fermi、Kepler 和 Maxwell）上不同类型内存单元的吞吐量和延迟。

其他研究者则专注于对 Volta 和 Turing 架构中的 Tensor Core 进行性能画像[22], [25], [26]。最近，Sun 等人[21]尝试剖析 Ampere 架构中的 Tensor Core。作者重点研究了使用 MMA API 的矩阵乘累加操作（该操作在 Tensor Core 上执行），但他们没有提供 WMMA API 的结果。在[27]中，作者展示了 Tensor Core 操作中 PTX 到 SASS 指令的映射关系。Fasi 等人[23]开发了一种微基准测试来研究 Tensor Core 的数值行为，并证明了 Tensor Core 支持次正规数。

尽管所有先前工作都取得了良好进展，但没有一个工作聚焦于每条指令在所有数据类型下的时钟周期延迟，同时展示每条指令的 PTX 与 SASS 映射关系。此外，据我们所知，我们是首次全面研究 Nvidia Ampere 架构下每种 WMMA Tensor Core 指令在不同数据类型下的时钟周期和吞吐量的工作。最后，我们的工作可以轻松扩展到未来架构。

## IV. 方法

在本节中，我们介绍微基准测试的设计细节。我们的工作基于对[13]中提出的微基准测试进行扩展，以计算 Nvidia Ampere（A100）GPU 的每指令时钟周期。我们修改了微基准测试以计算相关指令和独立指令的延迟。此外，我们扩展了代码以计算不同类型内存单元和 Tensor Core 指令的时钟周期延迟。

微基准测试直接使用 PTX 编写，PTX 是一种伪汇编中间表示，在所有 Nvidia 架构之间是架构无关的 ISA。然而，直接以 PTX ISA 编写代码可能会比较棘手，因为编译器会将 PTX 代码转换为另一种架构相关的 ISA，即 SASS。关于编译器如何进行从 PTX 到 SASS 的映射，目前可用的信息并不多。例如，编译器可能将多条 PTX 指令优化为一条 SASS 指令。为了克服这些限制并确保实际执行的指令正是我们所需的指令，我们在运行时动态读取每个 PTX 微基准测试的 SASS 指令追踪。我们使用 PPT-GPU[17] 中的 Tracing Tool 来完成这一工作。然后我们通过反复试验调整 PTX 微基准测试，以得到正确的 SASS 结果。

### A. 指令时钟周期延迟

我们每个 block 仅使用一个线程来测量指令延迟。这里有两个步骤。第一步，我们运行一段代码，用于计算指定数据类型下目标指令的时钟周期。例如，图 1 所示的代码计算了操作数为 32 位寄存器时 add 指令的延迟。一般来说，测量延迟可以通过在指令前后读取时钟来完成，如图 1 第 13 行和第 17 行所示。然后，我们将两个时钟读数相减（第 18 行）以计算差值或所需的延迟。我们执行三条独立的 add 指令（第 14-16 行）。我们还使用了相关指令，发现相关指令的延迟比独立指令有所增加。最后，我们将延迟值返回给主 CUDA 函数，并将其除以 3 以计算每条指令的时钟周期数。我们使用 3 条指令来克服首次启动开销。我们发现，仅执行一条指令会导致意外的高周期数。表 I 以 `add.u32` 指令为例展示了这一现象。第一条指令大约花费 5 个周期。然而，当我们使用多于 3 条指令时，每指令平均周期数（CPI）为 2。

![图 1](figures/sun2022_ampere/page-03.png)


第二步，我们使用 PPT-GPU[18] 的 Dynamic Tracing Tool 检查 SASS 指令，以确保从 PTX 到 SASS 的映射是正确的，并且编译器在运行时没有添加额外的开销或指令。图 4(a) 所示的 PTX 代码在使用 32 位寄存器存储时钟时，给出了不准确的 add 指令延迟。动态 SASS 指令追踪在 SASS 部分的第二条指令（两个时钟读数之间）显示了一个屏障（barrier）。该屏障导致结果发生显著变化（在此情况下约增加 33 个周期）。克服这一屏障的一种方法是使用 64 位寄存器来存储时钟，这样可以消除屏障并提供准确的测量结果，如图 4(b) 所示。第一种和第二种情况的 CPI 分别为 13 和 2 个周期。最后，我们使用两条连续的时钟读取指令计算时钟开销，发现它等于 2 个周期。

![图 4](figures/sun2022_ampere/page-04.png)


**表 I：指令数量与 `add.u32` 指令平均周期数的关系**

| 指令数量 | CPI |
|---------|-----|
| 1       | 5   |
| 2       | 3   |
| 3       | 2   |
| 4       | 2   |

### B. 内存单元访问延迟

为了计算全局内存、L2 和 L1 缓存的延迟，我们使用了指针追踪技术，其中每个数组元素依赖于前一个元素。这种技术强制读取操作串行化，以正确计算延迟。否则，多个读取操作可能被同时发射，导致延迟测量不准确。图 2 显示了用于内存延迟计算的 PTX 微基准测试。第 1 行将数组地址移动到 `%r19` 寄存器。然后，我们在 `%r40` 寄存器中启动一个零值计数器。该计数器用于迭代数组元素。第 3 行和第 9-11 行表示循环指令。第 4 至 7 行用于存储数组元素，其中每个元素依赖于前一个元素。存储结果后，我们使用第 14 至 24 行的指令在读取数组中每个元素时读取时钟。从第 16 行到第 19 行，我们有 4 条加载指令来加载 4 个值，这些指令会被重复执行以读取所有数组元素。

![图 2](figures/sun2022_ampere/page-04.png)


`ld` 指令可以与多种操作符一起使用，如 `cv`、`ca` 和 `cg`。每个操作符有其用途。`ca` 用于在所有可用缓存层级（全局-L1-L2）上缓存，而 `cg` 仅在 L2 中缓存。相反，我们使用 `cv`，因为它绕过缓存，这在我们计算全局内存延迟时是必需的。我们使用 4 条指令，是因为我们在检查某些使用循环的 CUDA 应用程序的动态追踪时发现，编译器在很多情况下的循环展开因子为 4。

全局内存代码和 L2 缓存代码的区别在于 `ld` 指令所使用的操作符以及数组元素的数量。对于 L2 缓存，我们使用 `cg` 操作符，且数组元素的总大小必须小于 L2 的大小；而对于全局内存代码，则需要大于 L2 缓存的大小以避免 L2 缓存驻留。同样，我们使用 `ca` 操作符重复相同的方法来计算 L1 缓存延迟。

对于共享内存，我们在读取时钟之间使用加载和存储指令，如图 3 的第 3-12 行所示。不过，我们需要添加另一条依赖于 `ld` 或 `st` 指令的指令，以防止编译器在完成之前执行时钟读取指令，如第 4-13 行所示。

![图 3](figures/sun2022_ampere/page-04.png)


### C. Tensor Core 指令延迟与吞吐量

Tensor Core（TC）单元是加速机器学习应用的非常重要的单元。Ampere 架构中每个 SM 包含 4 个 Tensor Core，可以在 3 个矩阵上运行乘加操作，形式为 `D = A*B + C`，其中 A、B 是输入，C、D 是累加器。与仅支持 FP16 输入精度的 Volta 不同，Ampere 架构支持多种类型，如 FP16、bf16、TF32、FP64、U8、U4 和单比特类型。通用算术指令使用一个线程来执行，并且只能通过全局或共享内存进行通信。另一方面，TC 指令使用专用 warp 中的所有 32 个线程。为揭秘 Ampere 架构 TC 指令在新数据类型下的行为，我们设计了一种特殊的微基准测试，使用 CUDA 编程语言编写。该微基准测试受到 Jia 等人[7]工作的启发，该工作聚焦于 Volta 架构。

Ampere 架构中引入的某些新数据类型仍处于实验阶段，如 PTX 和 CUDA 文档[28]所述。此外，由于每种数据类型都有其自身的形状（shape）、步长（stride）和布局（layout），我们使用不同的函数来计算每种类型的延迟。图 5 展示了用于计算 U8 数据类型 TC 指令延迟的代码。第 5 至 7 行创建一个片段（fragment），在其中准备好寄存器以获取待存储的矩阵元素。我们创建了 4 个片段；然而，为了使代码更简洁，我们并未全部写出。然后，我们从内存中加载数据（第 10-12 行），其他片段同理。如前所述，我们在 TC WMMA 执行前后读取时钟（第 15 至 22 行），并在打印前相减，如第 28-29 行所示。从第 16 行到第 21 行，我们多次运行 4 条 TC 指令（每个 TC 一条）。我们使用 4 条指令是因为我们发现仅用一个 TC 的一条指令来计算延迟会提供不准确的测量结果。例如，图 6 显示了在一个 TC 上运行一条指令时的动态 SASS 指令。NOP 指令对应 PTX 中的 warp 同步，我们发现此处的延迟与白皮书中提到的并不相同。当我们多次运行一条指令时也会出现这种情况。最后，我们计算每条指令的延迟并通过第 28-29 行将其打印出来。使用类似的方法计算 TC 的 WMMA 吞吐量。

![图 5](figures/sun2022_ampere/page-05.png)


## V. 结果

在本节中，我们给出详细的实验设置和结果。我们首先展示指令的时钟周期延迟。接着，我们解释内存访问延迟。最后，我们给出 Tensor Core 的延迟和吞吐量。所有微基准测试均在 Nvidia Tesla A100 GPU 上运行。

### A. 指令延迟

我们发现数据依赖会直接影响指令的时钟周期延迟。因此，我们使用一组相关指令序列（如图 1 所示）重新运行微基准测试，并将相关序列替换为另一组独立指令序列。表 II 显示了部分指令在相关和独立序列下的 CPI。例如，单精度 add 指令分别显示 4 和 2 个周期。我们还发现，在没有依赖关系的情况下，图 1 中提到的 3 条 `add.u32` 指令被映射到同一条 SASS 指令（`IADD`），如图 4(a) 所示。然而，当我们使用三条相关指令时，PTX 指令可能被转换为不同的指令。例如，`add.u32` PTX 指令在依赖情况下可能被映射到 `IADD3` 或 `IMAD.IADD`。

表 V 描述了各种 PTX-SASS 指令及其测量得到的时钟周期延迟。表中每个字段均有独立的 PTX kernel（微基准测试）。

**表 II：相关指令与独立指令的 CPI**

| 指令        | 相关 CPI | 独立 CPI |
|------------|---------|---------|
| add.f16    | 3       | 2       |
| add.u32    | 4       | 2       |
| add.f64    | 5       | 4       |
| mul.lo.u32 | 3       | 2       |
| mad.rn.f32 | 4       | 2       |

接下来，我们讨论在生成结果过程中发现的一些额外见解：

1. **`mad` 指令运行在浮点流水线上，而非整数流水线**，即使我们将其与整数值一起使用也是如此。这可由以下事实证明：
   - 表 V 中的 PTX 指令 `mad.lo.u32` 被映射到 SASS 指令 `FFMA`（浮点乘加）。
   - 我们创建了一段特殊代码，使用一个线程运行两条 add 指令和两条 mad 指令，发现总周期数约为 4 个周期。这意味着四条指令中的每条指令占用 1 个周期。这证明了两种类型指令在不同流水线上同时执行。
   - 说明 mad 指令使用另一条流水线解释了为什么在某些情况下，相关的 PTX `add.u32` 指令被映射到 SASS 指令 `IMAD.IADD`。编译器试图在等待整数流水线提交的同时利用浮点流水线。

2. **除 `bfind`、`min` 和 `max` 指令外**，使用有符号或无符号指令时，PTX 到 SASS 的时钟周期和映射关系没有差别。例如，`add.u64` 和 `add.s64` 提供相同的映射和相同的延迟。

3. **通常**，使用 `mov` 或 `add` 指令将一个寄存器初始化为某个值，然后将该寄存器作为输入操作数提供给需要计算延迟的指令。然而，在某些情况下，我们发现时钟周期和 PTX-SASS 映射会根据输入初始化方式的不同而变化。例如，当使用 `add` 指令初始化输入时，PTX `neg.f32` 被映射到 SASS `FADD`。另一方面，当使用 `mov` 初始化时，它将 `mov` 和 `neg` 指令合并为一条 SASS 指令（`IMAD.MOV.u32`）。`abs.f32` 指令也存在同样的情况。

4. **虽然许多 PTX 指令与 SASS 具有一对一的映射关系**，但其他指令（如 `div`、`rem`、`sinf` 和 `cosf`）则被翻译为多条不同的 SASS 指令。

5. **并非所有具有相同数据类型的指令都具有相同的延迟**。更具体地说，`mad.lo.u64` 被映射到仅需 2 个周期的 `IMAD` SASS 指令。然而，双精度 add、sub 和 fma 指令各需 4 个周期。

6. **对于 `testp` 指令**，延迟取决于状态。

### B. 内存访问延迟

不同类型内存的观察延迟如表 IV 所示。全局内存延迟约为 290 个周期。该值不包括缓存缺失延迟，因为我们阻止了所有级别的缓存。与 Turing 架构的 434 个周期[13]相比，这一数值有所改善。L2 访问延迟为 200 个周期，相比之下 Turing 架构为 188 个周期。此外，Ampere 和 Turing 架构的 L1 缓存命中延迟分别为 33 和 32 个周期。对于共享内存，我们发现存储访问延迟小于加载指令，加载和存储分别为 23 和 19 个周期。

**表 IV：内存访问延迟**

| 内存类型              | CPI（周期） |
|----------------------|------------|
| 全局内存              | 290        |
| L2 缓存              | 200        |
| L1 缓存              | 33         |
| 共享内存（加载/存储）  | 23 / 19    |

### C. Tensor Core 延迟与吞吐量

Ampere 架构 ISA 提供了多种在 Tensor Core 上运行的 SASS 指令，支持新增的数据类型。Volta 架构的 ISA 仅有一条 `HMMA.884` SASS 指令处理所有 Tensor Core 操作（单精度和混合精度操作）。对于 Turing 架构，有两种类型的 `HMMA` SASS 指令，它们在不同输入形状上运行，即 `HMMA.1688` 和 `HMMA.884`[26]。

表 III 描述了 Ampere 架构的 TC 指令。具体来说，新增了 `DMMA.884`、`IMMA.16816` 和 `IMMA.8832`，分别用于处理 FP64、U8 和 U4 数据类型。每种数据类型的每条 PTX 指令被翻译为不同数量的 SASS 指令。对于 FP16、BF16 和 U8 输入，PTX 被翻译为 2 条指令。TensorFloat-32（TF32）精度被映射为 4 条 SASS 指令，而 FP64 和 U4 则仅被映射为 1 条指令。这些差异与支持的 PTX 形状和 SASS 可处理的形状之间的差异有关。例如，在表 III 的第一行中，PTX 指令可以使用多种形状（如 16x16x16），但 SASS 只能在 16x8x16 上工作。因此，需要 2 条 SASS 指令来遍历 PTX 形状。然而，物理 TC 实现可以执行 8x4x8[21]。虽然之前[25]中提到 Turing 架构的 TC 延迟与形状相关，但我们发现对于 Ampere 架构，相同数据类型的不同形状并不影响计算得到的延迟。延迟可能因数据类型的不同而不同。我们的 TC 吞吐量和延迟观测结果与白皮书[11]中描述的行为一致。

最后，我们注意到，对于所有半浮点精度（FP16 和 BF16）输入，SASS 指令 `MOVM.16.MT88` 被用于将矩阵加载到 TC 中。一般来说，`MOVM` SASS 指令用于对矩阵进行转置移动。发射的 `MOVM` 指令数量取决于矩阵形状和布局（行优先或列优先）。例如，如果在 PTX 代码中使用 A 和 B 矩阵作为行优先，那么 `MOVM` 指令被用于对 B 矩阵进行转置，以便将 A 的每一行与 B 的每一列相乘。然而，当两者都用作列优先时，`MOVM` 指令被用于 A 和 C 矩阵。它在执行前转置 A 和 C，并在执行后转置 C。最后，如果 A 是行优先、B 是列优先，则追踪中不存在 `MOVM` 指令。

我们使用与延迟计算相同的方法来计算内存吞吐量。观测结果与白皮书中提到的吞吐量数值非常相似。

**表 III：Tensor Core 延迟与吞吐量**

| 支持的形状                              | 输入    | 累加器  | 周期 | 测量-理论吞吐量    | 指令                                                                          |
|----------------------------------------|---------|---------|------|-------------------|-------------------------------------------------------------------------------|
| m16n16k16 - m8n32k16 - m32n8k16        | .f16    | .f16    | 16   | 311-312 GB/s      | PTX: wmma.mma.sync.aligned.row.row.m16n16k16.f16.f16<br>SASS: 2\*HMMA.16816.F16 – 每条 8 周期 |
| m16n16k16 - m8n32k16 - m32n8k16        | .f16    | .f32    | 16   | 310-312 GB/s      | PTX: wmma.mma.sync.aligned.row.row.m16n16k16.f16.f32<br>SASS: 2\*HMMA.16816.F32 – 每条 8 周期 |
| m16n16k16 - m8n32k16 - m32n8k16        | .bf16   | .f32    | 16   | 310-312 GB/s      | PTX: wmma.mma.sync.aligned.row.row.m16n16k16.f32.bf16.bf16.f32<br>SASS: 2\*HMMA.16816.F32.BF16 – 每条 8 周期 |
| m16n16k8                               | .tf32   | .f32    | 16   | 132-156 GB/s      | PTX: wmma.mma.sync.aligned.row.row.m16n16k8.f32.tf32.tf32.f32<br>SASS: 4\*HMMA.1684.F32.TF32 – 每条 4 周期 |
| m8n8k4                                 | .f64    | .f64    | 16   | 19-19.5 GB/s      | PTX: wmma.mma.sync.aligned.row.row.m8n8k4.f64.f64.f64.f64.rn<br>SASS: 1\*DMMA.884 – 每条 16 周期 |
| m16n16k16 - m32n8k16 - m8n32k16        | .u8     | .u32    | 8    | 594-624 GB/s      | PTX: wmma.mma.sync.aligned.row.row.m16n16k16.s32.u8.u8.s32<br>SASS: 2\*IMMA.16816.U8.U8 – 每条 4 周期 |
| m8n8k32                                | .u4     | .u32    | 4    | 1229-1248 GB/s    | PTX: wmma.mma.sync.aligned.row.col.m8n8k32.s32.u4.u4.s32<br>SASS: 1\*IMMA.8832.U4.U4 – 每条 4 周期 |

## VI. 结论

本文揭秘了 Nvidia Ampere 架构的指令、内存和 Tensor Core。我们对 PTX 指令延迟进行了详细分析，同时展示了其 SASS 翻译。所提出的微基准测试具有可移植性，并可扩展到未来的架构中。此外，我们指出了 Tensor Core 的微架构指令及其在 Ampere 架构支持的所有数据类型下的延迟。最后，我们使用指针追踪方法计算了全局内存和 L2 缓存的内存延迟。本工作有助于从微架构角度理解硬件，从而编写出更优化的应用程序和工作负载。

## 参考文献

[1] Meta AI Supercomputer, 2022. [Online]. Available: https://ai.facebook.com/blog/ai-rsc/

[2] Top500 List. [Online]. Available: https://www.top500.org/lists/top500/2022/06/

[3] X. Zhang, G. Tan, S. Xue, J. Li, K. Zhou, and M. Chen, "Understanding the gpu microarchitecture to achieve bare-metal performance tuning," in *Proceedings of the 22nd ACM SIGPLAN Symposium on Principles and Practice of Parallel Programming*, 2017, pp. 31–43.

[4] N.-M. Ho and W.-F. Wong, "Exploiting half precision arithmetic in nvidia gpus," in *2017 IEEE High Performance Extreme Computing Conference (HPEC)*, IEEE, 2017, pp. 1–7.

[5] D. Lustig, S. Sahasrabuddhe, and O. Giroux, "A formal analysis of the nvidia ptx memory consistency model," in *Proceedings of the Twenty-Fourth International Conference on Architectural Support for Programming Languages and Operating Systems*, 2019, pp. 257–270.

[6] H. Wong, M.-M. Papadopoulou, M. Sadooghi-Alvandi, and A. Moshovos, "Demystifying gpu microarchitecture through microbenchmarking," in *2010 IEEE International Symposium on Performance Analysis of Systems and Software (ISPASS)*, IEEE, 2010, pp. 235–246.

[7] Z. Jia, M. Maggioni, B. Staiger, and D. P. Scarpazza, "Dissecting the nvidia volta gpu architecture via microbenchmarking," arXiv preprint, arXiv:1804.06826, 2018.

[8] Z. Jia, M. Maggioni, J. Smith, and D. P. Scarpazza, "Dissecting the nvidia turing t4 gpu via microbenchmarking," arXiv preprint, arXiv:1804.06826, 2019.

[9] R. van Stigt, S. N. Swatman, and A.-L. Varbanescu, "Isolating gpu architectural features using parallelism-aware microbenchmarks," in *Proceedings of the 2022 ACM/SPEC on International Conference on Performance Engineering*, 2022, pp. 77–88.

[10] M. Andersch, J. Lucas, M. A. Alvarez-Mesa, and B. Juurlink, "On latency in gpu throughput microarchitectures," in *2015 IEEE International Symposium on Performance Analysis of Systems and Software (ISPASS)*, IEEE, 2015, pp. 169–170.

[11] NVIDIA A100 Tensor Core GPU Architecture, 2022. [Online]. Available: https://images.nvidia.com/aem-dam/en-zz/Solutions/datacenter/nvidia-ampere-architecture-whitepaper.pdf

[12] Parallel Thread Execution ISA Version 7.7, 2022. [Online]. Available: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#instruction-set

[13] Y. Arafa, A.-H. A. Badawy, G. Chennupati, N. Santhi, and S. Eidenbenz, "Low overhead instruction latency characterization for nvidia gpgpus," in *2019 IEEE High Performance Extreme Computing Conference (HPEC)*, IEEE, 2019, pp. 1–8.

[14] V. Volkov, "A microbenchmark to study gpu performance models," in *ACM SIGPLAN Notices*, vol. 53, no. 1, pp. 421–422, 2018.

[15] A. Bakhoda, G. L. Yuan, W. W. Fung, H. Wong, and T. M. Aamodt, "Analyzing cuda workloads using a detailed gpu simulator," in *2009 IEEE international symposium on performance analysis of systems and software*, IEEE, 2009, pp. 163–174.

[16] M. Samadi, D. A. Jamshidi, J. Lee, and S. Mahlke, "Paraprox: Pattern-based approximation for data parallel applications," in *Proceedings of the 19th international conference on Architectural support for programming languages and operating systems*, 2014, pp. 35–50.

[17] Y. Arafa, A.-H. Badawy, A. ElWazir, A. Barai, A. Eker, G. Chennupati, N. Santhi, and S. Eidenbenz, "Hybrid, scalable, trace-driven performance modeling of gpgpus," in *Proceedings of the International Conference for High Performance Computing, Networking, Storage and Analysis*, 2021, pp. 1–15.

[18] Y. Arafa, A.-H. A. Badawy, G. Chennupati, N. Santhi, and S. Eidenbenz, "Ppt-gpu: Scalable gpu performance modeling," *IEEE Computer Architecture Letters*, vol. 18, no. 1, pp. 55–58, 2019.

[19] Y. Arafa, A. ElWazir, A. ElKanishy, Y. Aly, A. Elsayed, A.-H. Badawy, G. Chennupati, S. Eidenbenz, and N. Santhi, "Verified instruction-level energy consumption measurement for nvidia gpus," in *Proceedings of the 17th ACM International Conference on Computing Frontiers*, 2020, pp. 60–70.

[20] X. Mei and X. Chu, "Dissecting gpu memory hierarchy through microbenchmarking," *IEEE Transactions on Parallel and Distributed Systems*, vol. 28, no. 1, pp. 72–86, 2016.

[21] W. Sun, A. Li, T. Geng, S. Stuijk, and H. Corporaal, "Dissecting tensor cores via microbenchmarks: Latency, throughput and numerical behaviors," arXiv preprint arXiv:2206.02874, 2022.

[22] S. Markidis, S. W. Der Chien, E. Laure, I. B. Peng, and J. S. Vetter, "Nvidia tensor core programmability, performance & precision," in *2018 IEEE international parallel and distributed processing symposium workshops (IPDPSW)*, IEEE, 2018, pp. 522–531.

[23] M. Fasi, N. J. Higham, M. Mikaitis, and S. Pranesh, "Numerical behavior of nvidia tensor cores," *PeerJ Computer Science*, vol. 7, p. e330, 2021.

[24] N. Bombieri, F. Busato, F. Fummi, and M. Scala, "Mipp: A microbenchmark suite for performance, power, and energy consumption characterization of gpu architectures," in *2016 11th IEEE Symposium on Industrial Embedded Systems (SIES)*, IEEE, 2016, pp. 1–6.

[25] M. A. Raihan, N. Goli, and T. M. Aamodt, "Modeling deep learning accelerator enabled gpus," in *2019 IEEE International Symposium on Performance Analysis of Systems and Software (ISPASS)*, IEEE, 2019, pp. 79–92.

[26] D. Yan, W. Wang, and X. Chu, "Demystifying tensor cores to optimize half-precision matrix multiply," in *2020 IEEE International Parallel and Distributed Processing Symposium (IPDPS)*, IEEE, 2020, pp. 634–643.

[27] M. V. Kothiya et al, "Understanding the isa impact on gpu architecture," 2014.

[28] NVIDIA CUDA programming. User's guide, 2022. [Online]. Available: https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html

---

## 附录：表 V — Ampere A100 GPU 指令时钟周期

| PTX 指令 | SASS 指令 | 周期 |
|---------|----------|------|
| **Add / Sub 指令** | | |
| add.u16 | UIADD3 | 2 |
| addc.u32 | IADD3.X | 2 |
| add.u32 | IADD | 2 |
| add.u64 | UIADD3.x + UIADD3 | 4 |
| add.s64 | UIADD3.x + UIADD3 | 4 |
| add.f16 | HADD | 2 |
| add.f32 | FADD | 2 |
| add.f64 | DADD | 4 |
| **Mul 指令** | | |
| mul.wide.u16 | LOP3.LUT + IMAD | 4 |
| mul.wide.u32 | IMAD | 4 |
| mul.lo.u16 | LOP3.LUT + IMAD | 4 |
| mul.lo.u32 | IMAD | 2 |
| mul.lo.u64 | IMAD | 2 |
| mul24.lo.u32 | PRMT + IMAD | 3 |
| mul24.hi.u32 | UPRMT + USHF.R.U32.HI + IMAD.U32 + PRMT | 9 |
| mul.rn.f16 | HMUL2 | 2 |
| mul.rn.f32 | FMUL | 2 |
| mul.rn.f64 | DMUL | 4 |
| **MAD 指令** | | |
| mad.lo.u16 | LOP3.LUT + IMAD | 4 |
| mad.lo.u32 | FFMA | 2 |
| mad.lo.u64 | IMAD | 2 |
| mad24.lo.u32 | SGXT.U32 + IMAD | 4 |
| mad24.hi.u32 | USHF.R.U32.HI + UIMAD.WIDE.U32 + 2\*UPRMT + IADD3 | 11 |
| mad.rn.f32 | FFMA | 2 |
| mad.rn.f64 | DFMA | 4 |
| **Sad 指令** | | |
| sad.u16/s16 | (2\*LOP3) + ULOP3 + VABSDIFF | 6 |
| sad.u32/s32 | VABSDIFF + IMAD（3 条指令时为 1 IMAD + 1 Umov）| 3 |
| sad.u64/s64 | UISETP.GE.U32.AND + UIADD + IADD | 10 |
| **Div / Rem 指令** | | |
| rem/div.u16/s16 | 多条指令 | 290 |
| rem/div.s32/u32 | 多条指令 | 66 |
| rem/div.u64/s64 | 多条指令 | 420 |
| div.rn.f32 | 多条指令 | 525 |
| div.rn.f64 | 多条指令 | 426 |
| **Abs 指令** | | |
| abs.s16 | PRMT + IABS + PRMT | 4 |
| abs.s32 | IABS | 2 |
| abs.s64 | UISETP.LT.AND + UIADD3.X + UIADD3 + 2\*USEL | 11 |
| abs.f16 | PRMT | 1 |
| abs.ftz.f32 | FADD.FTZ | 2 |
| abs.f64 | DADD 或 (DADD + UMOV) | 4 |
| **Brev 指令** | | |
| brev.b32 | BREV + SGXT.U32 | 11 |
| brev.b64 | 2\*UBREV + MOV | 5 |
| **copysign 指令** | | |
| copysign.f32 | 2\*LOP3.LUT 或 1.5\*LOP3.LUT | 14 |
| copysign.f64 | 2\*ULOP3.LUT + IMAD.U32 + MOV | 6 |
| **and/or/xor 指令** | | |
| and.b16 | LOP3.LUT 或 1.5\*LOP3.LUT | 7 |
| and.b32 | LOP3.LUT | 7 |
| and.b64 | ULOP3.LUT | 13 |
| **Not 指令** | | |
| not.b16 | LOP3.LUT | 6 |
| not.b32 | LOP3.LUT | 6 |
| not.b64 | 2\*ULOP3.LUT | 164 |
| **lop3 指令** | | |
| lop3.b32 | IMAD.MOV.U32 + LOP3.LUT | 6 |
| **cnot 指令** | | |
| cnot.b16 | ULOP3.LUT + ISETP.EQ.U32.AND + SEL | 195 |
| cnot.b32 | UISETP.EQ.U32.AND + USEL | 0 或 6 |
| cnot.b64 | 多条指令 | 0 或 6 |
| **bfe 指令** | | |
| bfe.s32/.u32 | 3\*PRMT + 2\*IMAD.MOV + SHF.R.U32.HI + SGXT/.U32 | 13 |
| bfe.u64 | UMOV + USHF.L.U32 + (UIADD3 + ULOP3.LUT)\* | 8 |
| bfe.s64 | 多条指令 | 8 |
| **Min/Max 指令** | | |
| min.u16 | ULOP3.LUT + UISETP.LT.U32.AND + USEL | 8 |
| min.u32 | IMNMX.U32 | 2 |
| min.u64 | UISETP.LT.U32.AND + 2\*USEL | 8 |
| min.s16 | PRMT + IMNMX | 4 |
| min.s32 | IMNMX | 2 |
| min.s64 | UISETP.LT.U32.AND + UISETP.LT.AND.EX + 2\*USEL | 8 |
| min.f16 | HMNMX2 + PRMT | 4 |
| min.f32 | FMNMX | 2 |
| min.f64 | DSETP.MIN.AND + IMAD.MOV.U32 + UMOV + FSEL | 10 |
| **Neg 指令** | | |
| neg.s16 | UIADD3 + UPRMT | 5 |
| neg.s32 | IADD3 | 2 |
| neg.s64 | IMAD.MOV.U32 + HFMA2.MMA + MOV + UIADD3 | 10 |
| neg.f32 | FADD 或 IMAD.MOV.U32\* | 2 |
| neg.f64 | DADD + (UMOV) | 4 |
| **FMA 指令** | | |
| fma.rn.f16 | HFMA2 | 2 |
| fma.rn.f32 | FFMA | 2 |
| fma.rn.f64 | DFMA | 4 |
| **Sqrt 指令** | | |
| sqrt.rn.f32 | [多条指令，包括 MUFU.RSQ] | 190-235 |
| sqrt.approx.f32 | [多条指令，包括 MUFU.SQRT] | 2-18 |
| sqrt.rn.f64 | [多条指令，包括 MUFU.RSQ64] | 260-340 |
| **Rsqrt 指令** | | |
| rsqrt.approx.f32 | [多条指令，包括 MUFU.RSQ] | 2-18 |
| rsqrt.approx.f64 | MUFU.RSQ64H | 8-11 |
| **Rcp 指令** | | |
| rcp.rn.f32 | [多条指令，包括 MUFU.RCP] | 198 |
| rcp.approx.f32 | [多条指令，包括 MUFU.RCP] | 23 |
| rcp.rn.f64 | [多条指令，包括 MUFU.RCP64H] | 244 |
| **其他数学指令** | | |
| ex2.approx.f32 | FSTEP + FMUL + MUFU.EX2 + FMUL | 14 |
| **Pop 指令** | | |
| popc.b32 | POPC | 6 |
| popc.b64 | 2\*UPOPC + UIADD3 | 7 |
| **Clz 指令** | | |
| clz.b32 | FLO.U32 + IADD | 7 |
| clz.b64 | UISETP.NE.U32.AND + USEL + UFLO.U32 + 2\*UIADD3 | 13 |
| **Bfind 指令** | | |
| bfind.u32 | FLO.U32 | 6 |
| bfind.u64 | FLO.U32 + ISETP.NE.U32.AND + IADD3 + BRA | 164 |
| bfind.s32 | FLO | 6 |
| bfind.s64 | 多条指令 | 195 |
| **testp 指令** | | |
| testp.normal.f32 | IMAD.MOV.U32 + 2\*ISETP.GE.U32.AND | 6 |
| testp.subnor.f32 | ISETP.LT.U32.AND | 6 |
| testp.normal.f64 | 2\*UISETP.LE.U32.AND + 2\*UISETP.GE.U32.AND | 6 |
| testp.subnor.f64 | UISETP.LT.U32.AND + 2\*UISETP.GE.U32.AND.EX | 18 |
| **其他指令** | | |
| sin.approx.f32 | FMUL + MUFU.SIN | 1256 |
| cos.approx.f32 | FMUL.RZ + MUFU.COS | 79 |
| lg2.approx.f32 | FSETP.GEU.AND + FMUL + MUFU.LG2 + FADD | 6 |
| tanh.approx.f32 | MUFU.TANH | 10 |
| tanh.approx.f16 | MUFU.TANH.F16 | 2 |
| bar.warp.sync | NOP | 11 |
| fns.b32 | 多条指令 | 5 |
| cvt.rzi.s32.f32 | F2I.TRUNC.NTZ | 135-170 |
| setp.ne.s32 | ISETP.NE.AND | 135-170 |
| mov.u32 clock | CS2R.32 | 18 |
| **Bfi 指令** | | |
| bfi.b32 | 3\*PRMT + 2\*IMAD.MOV + SHF.L.U32 + BMSK + LOP3.LUT | 18 |
| bfi.b64 | UMOV + USHF.L.U32 + (UIADD3 + ULOP3.LUT)\* | 变化 |
| **dp4a / dp2a 指令** | | |
| dp4a.u32.u32 | IMAD.MOV.U32 + IDP.4A.U8.U8 | 6 |
| dp2a.lo.u32.u32 | IMAD.MOV.U32 + IDP.2A.LO.U16.U8 | 6 |
