// memory/latency_pointer_chase.cu
//
// Pointer-chase 延迟实验
// ======================
// 单线程沿"下一个索引存在当前位置"的依赖链做 load：
//
//     j = next[j];  j = next[j];  ...
//
// 每次 load 的地址依赖上一次 load 的结果，硬件无法并行/投机，因此
// (总周期数 / 步数) 就是该工作集所在缓存层级的单次 load 命中延迟。
// 扫描 buffer 大小得到 延迟-容量 曲线：**平台 = 延迟，拐点 = 容量**。
//
// 两种 cache-op（用 inline PTX 固定指令，防编译器改动）：
//   ld.global.ca —— 经 L1 缓存（默认路径）
//   ld.global.cg —— 绕过 L1，只经 L2
//
// 曲线读法（详见 NOTES.md）：
//   - 小 buffer 的 CA 平台 ≈ L1 命中延迟，CA 第一个拐点 ≈ L1 可用容量
//   - CG 的小 buffer 平台 ≈ L2 命中延迟
//   - 大 buffer 的平台 ≈ DRAM 延迟；其前的拐点 ≈ L2 容量（注意分区台阶）
//   - 继续加大 buffer 还能看到 TLB 拐点
//
// 方法学纪律：
//   1. 跑之前 scripts/lock_clocks.sh 锁频（boost 波动会污染数据）
//   2. 跑之后 scripts/dump_sass.sh，确认 SASS 里是 LDG.E.CA / LDG.E.CG
//   3. 单 block 单线程，排除排队与调度效应

#include <cuda_runtime.h>

#include "harness.cuh"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace
{

constexpr int kUnroll = 8;  // 展开仅为摊薄循环分支开销（<1 cy/load），不改变依赖链

enum class CacheOp
{
    kCA,
    kCG
};

__device__ __forceinline__ uint32_t ld_ca(const uint32_t* p)
{
    uint32_t v;
    asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ uint32_t ld_cg(const uint32_t* p)
{
    uint32_t v;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

template <CacheOp kOp>
__global__ void __launch_bounds__(1)
    chase_kernel(const uint32_t* __restrict__ next, uint32_t* __restrict__ sink,
                 unsigned long long* __restrict__ cycles, uint32_t start, int iters)
{
    uint32_t j = start;
    const unsigned long long t0 = clock64();
#pragma unroll 8
    for (int i = 0; i < iters; ++i)
    {
        j = (kOp == CacheOp::kCA) ? ld_ca(next + j) : ld_cg(next + j);
    }
    const unsigned long long t1 = clock64();
    cycles[0] = t1 - t0;
    sink[0] = j;  // 消费依赖链的结果，防止整条链被死代码消除
}

struct Config
{
    size_t min_bytes = size_t{1} << 10;  // 1 KiB
    size_t max_bytes = size_t{1} << 30;  // 1 GiB
    double growth = 1.41421356237;       // sqrt(2)，对数等比扫尺寸
    int stride_bytes = 128;              // = 一个 128B line
    int iters = 1000000;                 // 每个尺寸追的步数
    bool run_ca = true;
    bool run_cg = true;
    std::string out_csv = "results/latency_pointer_chase.csv";
};

// 支持 K/M/G 后缀，如 "512M"
size_t parse_size(const char* s)
{
    char* end = nullptr;
    unsigned long long v = std::strtoull(s, &end, 10);
    if (end == s)
    {
        std::fprintf(stderr, "bad size: %s\n", s);
        std::exit(1);
    }
    switch (*end)
    {
        case 'K':
        case 'k':
            v <<= 10;
            break;
        case 'M':
        case 'm':
            v <<= 20;
            break;
        case 'G':
        case 'g':
            v <<= 30;
            break;
        case '\0':
            break;
        default:
            std::fprintf(stderr, "bad size suffix: %s\n", s);
            std::exit(1);
    }
    return static_cast<size_t>(v);
}

Config parse_args(int argc, char** argv)
{
    Config c;
    for (int i = 1; i < argc; ++i)
    {
        const std::string a = argv[i];
        auto need = [&](const char* name) -> const char*
        {
            if (i + 1 >= argc)
            {
                std::fprintf(stderr, "%s needs a value\n", name);
                std::exit(1);
            }
            return argv[++i];
        };
        if (a == "--min-bytes")
            c.min_bytes = parse_size(need("--min-bytes"));
        else if (a == "--max-bytes")
            c.max_bytes = parse_size(need("--max-bytes"));
        else if (a == "--stride-bytes")
            c.stride_bytes = std::atoi(need("--stride-bytes"));
        else if (a == "--iters")
            c.iters = std::atoi(need("--iters"));
        else if (a == "--op")
        {
            const std::string v = need("--op");
            c.run_ca = (v == "ca" || v == "both");
            c.run_cg = (v == "cg" || v == "both");
            if (!c.run_ca && !c.run_cg)
            {
                std::fprintf(stderr, "bad --op %s\n", v.c_str());
                std::exit(1);
            }
        }
        else if (a == "--out")
            c.out_csv = need("--out");
        else if (a == "--quick")
        {  // 冒烟测试：少步数、小上限
            c.iters = 100000;
            c.max_bytes = size_t{64} << 20;
        }
        else if (a == "--help" || a == "-h")
        {
            std::printf(
                "usage: %s [--min-bytes N] [--max-bytes N] [--stride-bytes N]\n"
                "          [--iters N] [--op ca|cg|both] [--out csv] [--quick]\n"
                "size 参数支持 K/M/G 后缀，如 --max-bytes 512M\n",
                argv[0]);
            std::exit(0);
        }
        else
        {
            std::fprintf(stderr, "unknown arg: %s\n", a.c_str());
            std::exit(1);
        }
    }
    if (c.stride_bytes <= 0 || c.stride_bytes % 4 != 0)
    {
        std::fprintf(stderr, "stride must be a positive multiple of 4\n");
        std::exit(1);
    }
    return c;
}

// 在 n 个 uint32 上构造步长 stride_elems 的循环链：0, s, 2s, ..., 回绕。
// n 是 32 的倍数且 s=32 时链长恰为 n/32，每步落在不同的 128B line 上，
// 即整个 buffer 的 footprint 都被链覆盖（stride 建议保持 2 的幂）。
std::vector<uint32_t> build_chain(size_t n, uint32_t stride_elems)
{
    std::vector<uint32_t> next(n);
    for (size_t i = 0; i < n; ++i)
        next[i] = static_cast<uint32_t>((i + stride_elems) % n);
    return next;
}

struct OneResult
{
    double cycles_per_load;
    double ns_per_load;
    double clock_mhz;
};

template <CacheOp kOp>
OneResult run_one(const bench::DeviceBuffer<uint32_t>& next, bench::DeviceBuffer<uint32_t>& sink,
                  bench::DeviceBuffer<unsigned long long>& cycles, int chain_len, int iters)
{
    bench::EventTimer timer;
    // 预热：至少跑满一整圈，把 TLB / icache / 目标缓存层热起来
    int warm = std::min(chain_len, iters);
    warm = (warm + kUnroll - 1) / kUnroll * kUnroll;
    chase_kernel<kOp><<<1, 1>>>(next.get(), sink.get(), cycles.get(), 0, warm);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    timer.start();
    chase_kernel<kOp><<<1, 1>>>(next.get(), sink.get(), cycles.get(), 0, iters);
    CUDA_CHECK(cudaGetLastError());
    const float ms = timer.stop_ms();

    unsigned long long cy = 0;
    cycles.copy_to(&cy, 1);

    OneResult r;
    r.cycles_per_load = static_cast<double>(cy) / iters;
    r.ns_per_load = static_cast<double>(ms) * 1e6 / iters;
    // clock64 的 cycles 对 event 的 ns 反推有效频率 —— 用来交叉验证锁频是否生效
    r.clock_mhz = r.cycles_per_load / r.ns_per_load * 1e3;
    return r;
}

}  // namespace

int main(int argc, char** argv)
{
    const Config cfg = parse_args(argc, argv);
    const bench::DeviceInfo dev = bench::query_device();
    bench::print_banner(dev);

    const int stride_elems = cfg.stride_bytes / 4;
    bench::DeviceBuffer<uint32_t> next(cfg.max_bytes / 4);
    bench::DeviceBuffer<uint32_t> sink(1);
    bench::DeviceBuffer<unsigned long long> cycles(1);

    bench::CsvWriter csv(cfg.out_csv,
                         "op,size_bytes,size_kib,stride_bytes,chain_len,iters,"
                         "cycles_per_load,ns_per_load,effective_clock_mhz");
    std::printf("[csv] %s\n", cfg.out_csv.c_str());
    std::printf("%-4s %12s %10s %10s %10s %8s\n", "op", "size", "chain_len", "cy/load", "ns/load",
                "MHz");

    for (size_t bytes = cfg.min_bytes; bytes <= cfg.max_bytes;)
    {
        const size_t n = bytes / 4;
        std::vector<uint32_t> chain = build_chain(n, stride_elems);
        next.copy_from(chain.data(), n);
        const int chain_len = static_cast<int>(n / stride_elems);

        for (int which = 0; which < 2; ++which)
        {
            const bool is_ca = (which == 0);
            if (is_ca && !cfg.run_ca)
                continue;
            if (!is_ca && !cfg.run_cg)
                continue;
            const OneResult r =
                is_ca ? run_one<CacheOp::kCA>(next, sink, cycles, chain_len, cfg.iters)
                      : run_one<CacheOp::kCG>(next, sink, cycles, chain_len, cfg.iters);
            const char* op = is_ca ? "ca" : "cg";
            std::printf("%-4s %10.0fK %10d %10.1f %10.2f %8.0f\n", op, bytes / 1024.0, chain_len,
                        r.cycles_per_load, r.ns_per_load, r.clock_mhz);
            csv.row(op, bytes, bytes / 1024.0, cfg.stride_bytes, chain_len, cfg.iters,
                    r.cycles_per_load, r.ns_per_load, r.clock_mhz);
        }

        size_t next_bytes = static_cast<size_t>(bytes * cfg.growth) & ~size_t{127};
        if (next_bytes <= bytes)
            next_bytes = bytes + 128;
        bytes = next_bytes;
    }
    return 0;
}
