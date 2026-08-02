// common/harness.cuh
//
// 公共 harness：所有 microbenchmark 实验复用的基础设施。
// 使用约定：
//   - 跑实验前：scripts/check_env.sh + scripts/lock_clocks.sh
//   - 跑实验后：scripts/dump_sass.sh 归档并检查 SASS
//   - 结果写 CSV 到 results/，并在对应主题目录的 NOTES.md 记录"预测 vs 实测"

#pragma once

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>

#define CUDA_CHECK(call)                                                                           \
    do                                                                                             \
    {                                                                                              \
        cudaError_t err_ = (call);                                                                 \
        if (err_ != cudaSuccess)                                                                   \
        {                                                                                          \
            std::fprintf(stderr, "[CUDA_CHECK] %s:%d: `%s` failed: %s (%d)\n", __FILE__, __LINE__, \
                         #call, cudaGetErrorString(err_), static_cast<int>(err_));                 \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

namespace bench
{

// ---------- 设备信息 ----------

struct DeviceInfo
{
    std::string name;
    int cc_major = 0, cc_minor = 0;
    int sm_count = 0;
    size_t global_mem = 0;
    int clock_rate_khz = 0;  // 驱动报告的时钟（通常为 boost 上限）
    int l2_bytes = 0;
    size_t smem_per_sm = 0;
    int smem_per_block_optin = 0;
    int persisting_l2_max = 0;
};

inline DeviceInfo query_device(int dev = 0)
{
    DeviceInfo info;
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    info.name = prop.name;
    info.cc_major = prop.major;
    info.cc_minor = prop.minor;
    info.sm_count = prop.multiProcessorCount;
    info.global_mem = prop.totalGlobalMem;
    info.l2_bytes = prop.l2CacheSize;
    info.smem_per_sm = prop.sharedMemPerMultiprocessor;
    // CUDA 13 起 clockRate 等字段从 cudaDeviceProp 移除，改用属性查询；
    // 这些属性在老架构上可能不存在，尽力而为，失败不致命
    cudaDeviceGetAttribute(&info.clock_rate_khz, cudaDevAttrClockRate, dev);
    cudaDeviceGetAttribute(&info.smem_per_block_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin,
                           dev);
    cudaDeviceGetAttribute(&info.persisting_l2_max, cudaDevAttrMaxPersistingL2CacheSize, dev);
    (void) cudaGetLastError();  // 清掉上面可能的"属性不存在"错误，避免污染后续检查
    return info;
}

inline void print_banner(const DeviceInfo& d)
{
    std::fprintf(stdout,
                 "=== device ===\n"
                 "  name            : %s\n"
                 "  compute cap     : sm_%d%d\n"
                 "  SM count        : %d\n"
                 "  global mem      : %.1f GiB\n"
                 "  L2 cache        : %.1f MiB\n"
                 "  smem / SM       : %zu KiB\n"
                 "  smem / block max: %d KiB\n"
                 "  persisting L2   : %.1f MiB\n"
                 "  clock (driver)  : %.0f MHz\n"
                 "==============\n",
                 d.name.c_str(), d.cc_major, d.cc_minor, d.sm_count, d.global_mem / 1073741824.0,
                 d.l2_bytes / 1048576.0, d.smem_per_sm / 1024, d.smem_per_block_optin / 1024,
                 d.persisting_l2_max / 1048576.0, d.clock_rate_khz / 1.0e3);
}

// ---------- RAII device buffer ----------

template <typename T>
class DeviceBuffer
{
   public:
    DeviceBuffer() = default;
    explicit DeviceBuffer(size_t n) { alloc(n); }
    ~DeviceBuffer() { reset(); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    void alloc(size_t n)
    {
        reset();
        n_ = n;
        CUDA_CHECK(cudaMalloc(&p_, n * sizeof(T)));
    }
    void reset()
    {
        if (p_)
            cudaFree(p_);
        p_ = nullptr;
        n_ = 0;
    }
    void copy_from(const T* host, size_t n)
    {
        CUDA_CHECK(cudaMemcpy(p_, host, n * sizeof(T), cudaMemcpyHostToDevice));
    }
    void copy_to(T* host, size_t n) const
    {
        CUDA_CHECK(cudaMemcpy(host, p_, n * sizeof(T), cudaMemcpyDeviceToHost));
    }
    T* get() { return p_; }
    const T* get() const { return p_; }
    size_t size() const { return n_; }

   private:
    T* p_ = nullptr;
    size_t n_ = 0;
};

// ---------- CUDA event 计时 ----------

class EventTimer
{
   public:
    EventTimer()
    {
        CUDA_CHECK(cudaEventCreate(&a_));
        CUDA_CHECK(cudaEventCreate(&b_));
    }
    ~EventTimer()
    {
        cudaEventDestroy(a_);
        cudaEventDestroy(b_);
    }
    EventTimer(const EventTimer&) = delete;
    EventTimer& operator=(const EventTimer&) = delete;

    void start(cudaStream_t s = 0) { CUDA_CHECK(cudaEventRecord(a_, s)); }
    // 返回自 start 以来的毫秒数（含 launch 开销，约几 us，
    // 只有 kernel 时长 >> launch 开销时才可忽略，见各实验 NOTES）
    float stop_ms(cudaStream_t s = 0)
    {
        CUDA_CHECK(cudaEventRecord(b_, s));
        CUDA_CHECK(cudaEventSynchronize(b_));
        float ms = 0.f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, a_, b_));
        return ms;
    }

   private:
    cudaEvent_t a_{}, b_{};
};

// ---------- CSV 输出 ----------

class CsvWriter
{
   public:
    CsvWriter(const std::string& path, const std::string& header)
    {
        const std::filesystem::path p(path);
        if (p.has_parent_path())
            std::filesystem::create_directories(p.parent_path());
        f_.open(path, std::ios::out | std::ios::trunc);
        if (!f_)
        {
            std::fprintf(stderr, "[csv] cannot open %s\n", path.c_str());
            std::exit(1);
        }
        f_ << header << '\n';
    }
    template <typename... Args>
    void row(Args&&... args)
    {
        std::ostringstream oss;
        ((oss << std::forward<Args>(args) << ','), ...);
        std::string s = oss.str();
        s.pop_back();  // 去掉末尾逗号
        f_ << s << '\n';
    }

   private:
    std::ofstream f_;
};

}  // namespace bench
