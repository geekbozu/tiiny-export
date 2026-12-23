#pragma once

#include "error.hpp"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <map>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace tiiny::xh2 {

inline constexpr uint64_t RV_DDR_BASE               = 0x10'0000'0000ULL;
inline constexpr uint32_t MAX_CORES                 = 2;
inline constexpr uint32_t TILES_PER_CORE            = 4;
inline constexpr uint32_t PARAM_TYPE_DDR            = 0x1U;
inline constexpr uint32_t PARAM_TYPE_SPM            = 0x2U;
inline constexpr size_t MAX_GROUP_PARAM_BYTES       = 1024U * 1024U;
inline constexpr size_t MAX_KERNELS_PER_GROUP       = 255U;
inline constexpr uint32_t DEFAULT_LAUNCH_TIMEOUT_US = 60'000'000U;
// XH2A 1.5 sums kernel timeouts before usecs_to_jiffies(unsigned int).
// Leave room for rounding up to the next tick.
inline constexpr uint32_t MAX_GROUP_TIMEOUT_US = 4'294'000'000U;

uint32_t parse_kernel_timeout_us(const char *value);

inline uint32_t kernel_timeout_share(uint32_t total_us, size_t count, size_t index) noexcept {
    return static_cast<uint32_t>(total_us / count + (index < total_us % count));
}

enum class MemoryPool {
    Ddr,
    Spm0,
    Spm1,
};

struct GlobalAddr {
    uint64_t value = 0;

    bool valid() const noexcept {
        return value != 0;
    }

    GlobalAddr offset(size_t bytes) const noexcept {
        return GlobalAddr{.value = value + bytes};
    }

    bool operator==(const GlobalAddr &other) const noexcept = default;
};

struct CorePhyAddr {
    uint64_t value = 0;

    bool valid() const noexcept {
        return value != 0;
    }

    CorePhyAddr offset(size_t bytes) const noexcept {
        return CorePhyAddr{.value = value + bytes};
    }

    bool operator==(const CorePhyAddr &other) const noexcept = default;
};

struct KernelLaunchSpec {
    CorePhyAddr kernel_addr{};
    uint32_t kernel_size = 0;
    uint64_t param_addr  = 0;
    uint32_t param_size  = 0;
    uint32_t param_type  = PARAM_TYPE_SPM;
    uint32_t core_num    = 1;
    uint32_t tile_num    = TILES_PER_CORE;
    uint32_t ilm_mode    = 1;
    uint32_t timeout_us  = DEFAULT_LAUNCH_TIMEOUT_US;

    bool compatible_with(const KernelLaunchSpec &other) const noexcept {
        return core_num == other.core_num && tile_num == other.tile_num && param_type == other.param_type;
    }
};

struct GroupDiagnostics {
    int32_t group_id    = -1;
    uint64_t state      = 0;
    uint64_t flags      = 0;
    uint32_t kernel_num = 0;
    uint32_t core_num   = 0;
    uint32_t core_mask  = 0;
    bool valid          = false;
    uint64_t wait_ns    = 0;
    uint32_t timeout_us = 0;
};

struct DeviceStats {
    uint64_t alloc_count          = 0;
    uint64_t free_count           = 0;
    uint64_t alloc_bytes          = 0;
    uint64_t h2d_count            = 0;
    uint64_t h2d_bytes            = 0;
    uint64_t d2h_count            = 0;
    uint64_t d2h_bytes            = 0;
    uint64_t d2d_count            = 0;
    uint64_t d2d_bytes            = 0;
    uint64_t group_execute_count  = 0;
    uint64_t group_wait_ns        = 0;
    uint32_t last_group_timeout_us = 0;
    uint64_t kernel_launch_count  = 0;
    uint64_t param_upload_count   = 0;
    uint64_t param_upload_skipped = 0;
};

class Xh2aDevice;

// Once allocated, a buffer has a fixed address until its last owner releases it.
// Graph instances rely on this to validate pinned resources once per device epoch.
class DeviceBuffer {
private:
    friend class Xh2aDevice;
    std::shared_ptr<Xh2aDevice> device_;
    MemoryPool pool_ = MemoryPool::Ddr;
    GlobalAddr global_addr_{};
    CorePhyAddr core_phy_addr_{};
    size_t size_bytes_     = 0;
    uint64_t health_epoch_ = 0;

public:
    DeviceBuffer() = default;
    ~DeviceBuffer() noexcept;

    DeviceBuffer(const DeviceBuffer &)            = delete;
    DeviceBuffer &operator=(const DeviceBuffer &) = delete;

    bool valid() const noexcept;

    const std::shared_ptr<Xh2aDevice> &device() const noexcept {
        return device_;
    }

    MemoryPool pool() const noexcept {
        return pool_;
    }

    GlobalAddr global_addr() const noexcept {
        return global_addr_;
    }

    CorePhyAddr core_phy_addr() const noexcept {
        return core_phy_addr_;
    }

    size_t size_bytes() const noexcept {
        return size_bytes_;
    }

    uint64_t health_epoch() const noexcept {
        return health_epoch_;
    }
};

struct DeviceSlice {
    std::shared_ptr<DeviceBuffer> owner;
    size_t offset_bytes = 0;
    size_t size_bytes   = 0;

    bool valid() const noexcept {
        return owner != nullptr && owner->valid() && offset_bytes <= owner->size_bytes() && size_bytes <= owner->size_bytes() - offset_bytes;
    }

    GlobalAddr global_addr() const noexcept {
        return owner ? owner->global_addr().offset(offset_bytes) : GlobalAddr{};
    }

    CorePhyAddr core_phy_addr() const noexcept {
        return owner ? owner->core_phy_addr().offset(offset_bytes) : CorePhyAddr{};
    }

    bool overlaps(const DeviceSlice &other) const noexcept {
        if (!valid() || !other.valid() || owner->device().get() != other.owner->device().get() || owner->pool() != other.owner->pool()) {
            return false;
        }
        if (size_bytes == 0 || other.size_bytes == 0) {
            return false;
        }
        const uint64_t start       = global_addr().value;
        const uint64_t other_start = other.global_addr().value;
        return start < other_start + other.size_bytes && other_start < start + size_bytes;
    }

    DeviceSlice subslice(size_t rel_offset, size_t rel_size) const;
};

class DeviceArena {
private:
    std::shared_ptr<DeviceBuffer> buffer_;
    size_t cursor_bytes_ = 0;

public:
    DeviceArena() = default;

    explicit DeviceArena(std::shared_ptr<DeviceBuffer> buffer) : buffer_(std::move(buffer)) {}

    static DeviceArena create(const std::shared_ptr<Xh2aDevice> &device, size_t total_bytes, MemoryPool pool = MemoryPool::Ddr);

    bool valid() const noexcept {
        return buffer_ != nullptr && buffer_->valid();
    }

    size_t capacity_bytes() const noexcept {
        return buffer_ ? buffer_->size_bytes() : 0;
    }

    size_t used_bytes() const noexcept {
        return cursor_bytes_;
    }

    size_t remaining_bytes() const noexcept {
        return capacity_bytes() - cursor_bytes_;
    }

    const std::shared_ptr<DeviceBuffer> &buffer() const noexcept {
        return buffer_;
    }

    DeviceSlice allocate_slice(size_t size_bytes, size_t alignment = 64);

    DeviceSlice slice_at(size_t offset_bytes, size_t size_bytes) const;

    void reset() noexcept {
        cursor_bytes_ = 0;
    }
};

class Xh2aDevice final : public std::enable_shared_from_this<Xh2aDevice> {
private:
    int32_t device_id_ = 0;
    const uint32_t kernel_timeout_us_;
    // Match TCIM's default with APB register access disabled.
    int chip_version_  = 2;
    int ddr_fd_        = -1;
    int spm0_fd_       = -1;
    int spm1_fd_       = -1;
    int transfer_fd_   = -1;
    int ipu_fd_        = -1;
    std::atomic<uint64_t> health_epoch_{1};
    std::atomic<DeviceHealth> health_{DeviceHealth::Healthy};
    mutable std::mutex stats_mutex_;
    DeviceStats stats_{};

    // Lightweight persistent DMA pool used only for large transfers (>= 1 MiB)
    // to saturate PCIe bandwidth without adding thread overhead to small transfers.
    size_t dma_threads_            = 4;
    size_t dma_parallel_min_bytes_ = 1024U * 1024U;
    bool dma_pool_stop_            = false;
    std::mutex dma_pool_mutex_;
    std::condition_variable dma_pool_cv_;
    struct DmaBatch;
    std::deque<DmaBatch *> dma_batches_;
    std::vector<std::thread> dma_pool_workers_;

public:
    explicit Xh2aDevice(int32_t device_id);
    ~Xh2aDevice() noexcept;

    Xh2aDevice(const Xh2aDevice &)            = delete;
    Xh2aDevice &operator=(const Xh2aDevice &) = delete;

    static std::shared_ptr<Xh2aDevice> open(int32_t device_id = 0);
    static bool is_device_present(int32_t device_id = 0) noexcept;

    uint32_t kernel_timeout_us() const noexcept {
        return kernel_timeout_us_;
    }

    int32_t device_id() const noexcept {
        return device_id_;
    }

    int chip_version() const noexcept {
        return chip_version_;
    }

    uint64_t health_epoch() const noexcept {
        return health_epoch_.load(std::memory_order_acquire);
    }

    DeviceHealth health() const noexcept {
        return health_.load(std::memory_order_acquire);
    }

    void mark_health(DeviceHealth new_health, bool advance_epoch = false) noexcept {
        health_.store(new_health, std::memory_order_release);
        if (advance_epoch) {
            health_epoch_.fetch_add(1, std::memory_order_acq_rel);
        }
    }

    DeviceStats stats() const noexcept;
    void record_param_upload(bool uploaded) noexcept;

    Xh2aError query_mem_info(MemoryPool pool, MemoryPoolSnapshot &snapshot) const noexcept;

    Xh2aError allocate(MemoryPool pool, size_t size_bytes, DeviceBuffer &out_buffer);

    Xh2aError transfer_h2d(const void *host_src, GlobalAddr device_dst, size_t size_bytes);
    Xh2aError transfer_d2h(GlobalAddr device_src, void *host_dst, size_t size_bytes);
    Xh2aError transfer_d2d(GlobalAddr device_src, GlobalAddr device_dst, size_t size_bytes);
    Xh2aError memset_device(GlobalAddr device_dst, int32_t value, size_t size_bytes);

    Xh2aError transfer_h2d(const void *host_src, const DeviceSlice &destination, size_t size_bytes);
    Xh2aError transfer_d2h(const DeviceSlice &source, void *host_dst, size_t size_bytes);
    Xh2aError transfer_d2d(const DeviceSlice &source, const DeviceSlice &destination, size_t size_bytes);
    Xh2aError memset_device(const DeviceSlice &destination, int32_t value, size_t size_bytes);

    Xh2aError execute_group(std::span<const KernelLaunchSpec> kernels, uint32_t timeout_us = 0,
                            uint32_t core_mask = 0, GroupDiagnostics *out_diagnostics = nullptr);

private:
    friend class DeviceBuffer;

    struct SuballocState {
        bool active           = false;
        bool failed           = false;
        GlobalAddr raw_base{};
        size_t raw_size       = 0;
        uint64_t base_addr    = 0;
        size_t capacity       = 0;
        std::map<uint64_t, size_t> free_blocks;
    };
    mutable std::mutex suballoc_mutex_;
    SuballocState ddr_suballoc_;

    Xh2aError allocate_direct(MemoryPool pool, size_t size_bytes, DeviceBuffer &out_buffer);
    Xh2aError allocate_driver_raw(MemoryPool pool, size_t size_bytes, GlobalAddr &out_addr, size_t &out_size);
    void free_driver_raw(MemoryPool pool, GlobalAddr global_addr, size_t size_bytes) noexcept;
    void free_raw(MemoryPool pool, GlobalAddr global_addr, size_t size_bytes) noexcept;
    int pool_fd(MemoryPool pool) const noexcept;
    void close_descriptors() noexcept;
    void start_dma_pool();
    void stop_dma_pool() noexcept;
    Xh2aError validate_device_healthy(std::string_view operation) const noexcept;
    Xh2aError validate_slice_access(const DeviceSlice &slice, size_t size_bytes, std::string_view operation) const noexcept;
    Xh2aError transfer_single_ioctl(uint64_t src_addr, uint64_t dst_addr, size_t size_bytes, int32_t transfer_type,
                                    std::string_view operation);
    Xh2aError transfer_parallel(uint64_t src_addr, uint64_t dst_addr, size_t size_bytes, int32_t transfer_type, std::string_view operation);
    Xh2aError transfer_impl(uint64_t src_addr, uint64_t dst_addr, size_t size_bytes, int32_t transfer_type, std::string_view operation);
};

} // namespace tiiny::xh2

namespace fmt {

template<>
struct formatter<tiiny::xh2::MemoryPool> {
    constexpr auto parse(format_parse_context &ctx) -> decltype(ctx.begin()) {
        return ctx.begin();
    }

    template<typename FormatContext>
    auto format(const tiiny::xh2::MemoryPool &value, FormatContext &ctx) const -> decltype(ctx.out()) {
        using tiiny::xh2::MemoryPool;
        std::string_view name = "Unknown";
        switch (value) {
        case MemoryPool::Ddr:
            name = "DDR";
            break;
        case MemoryPool::Spm0:
            name = "SPM0";
            break;
        case MemoryPool::Spm1:
            name = "SPM1";
            break;
        }
        return format_to(ctx.out(), "{}", name);
    }
};

} // namespace fmt
