#include "device.hpp"

#include "logging.hpp"

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <limits>
#include <sys/ioctl.h>
#include <unistd.h>

namespace tiiny::xh2 {

namespace {

// Kernel-user ioctl ABI from xh2a driver (verified against v1.4.1 and v1.5.0 public UAPI headers).
struct Xh2aAllocRequestArg {
    uint64_t start = 0;
    uint64_t size  = 0;
};

static_assert(sizeof(Xh2aAllocRequestArg) == 16);
static_assert(offsetof(Xh2aAllocRequestArg, size) == 8);

struct Xh2aAllocMemInfoArg {
    uint64_t start                = 0;
    uint64_t total_size           = 0;
    uint64_t free_size            = 0;
    uint64_t max_free_buffer_size = 0;
};

static_assert(sizeof(Xh2aAllocMemInfoArg) == 32);

struct Xh2aTransferRequestArg {
    uint64_t src_addr = 0;
    uint64_t dst_addr = 0;
    uint64_t size     = 0;
    int32_t type      = 0;
};

static_assert(offsetof(Xh2aTransferRequestArg, type) == 24);

struct Xh2aTransferMemsetArg {
    uint64_t paddr = 0;
    uint64_t size  = 0;
    int32_t value  = 0;
};

static_assert(offsetof(Xh2aTransferMemsetArg, value) == 16);

struct Xh2aIpuKernelLaunchData {
    uint64_t kernel_addr    = 0;
    uint32_t kernel_size    = 0;
    uint64_t param_phy_addr = 0;
    uint32_t param_size     = 0;
    uint32_t param_type     = 0;
    uint32_t core_num       = 0;
    uint32_t tile_num       = 0;
    uint32_t ilm_mode       = 0;
    uint32_t timeout_us     = 0;
};

static_assert(sizeof(Xh2aIpuKernelLaunchData) == 48);
static_assert(offsetof(Xh2aIpuKernelLaunchData, param_phy_addr) == 16);
static_assert(offsetof(Xh2aIpuKernelLaunchData, timeout_us) == 44);

struct Xh2aGroupIoctlCmd {
    int32_t group_id    = -1;
    uint32_t timeout_us = 0;

    struct {
        Xh2aIpuKernelLaunchData kld{};
        uint32_t result[1]{0};
    } cmd{};
};

static_assert(offsetof(Xh2aGroupIoctlCmd, cmd) == 8);

struct Xh2aGroupInfoArg {
    int32_t group_id        = -1;
    unsigned long state     = 0;
    unsigned long flags     = 0;
    unsigned int kernel_num = 0;
    unsigned int core_num   = 0;
    unsigned int core_mask  = 0;
};

struct Xh2aGroupAttributeArg {
    int32_t group_id       = -1;
    unsigned int core_mask = 0;
};

constexpr unsigned long IOCTL_ALLOC          = _IOWR('A', 0, Xh2aAllocRequestArg);
constexpr unsigned long IOCTL_FREE           = _IOW('A', 1, Xh2aAllocRequestArg);
constexpr unsigned long IOCTL_GET_MEM_INFO   = _IOR('A', 2, Xh2aAllocMemInfoArg);
constexpr unsigned long IOCTL_COPY_BUFFER    = _IOWR('B', 0, Xh2aTransferRequestArg);
constexpr unsigned long IOCTL_MEMSET         = _IOWR('B', 2, Xh2aTransferMemsetArg);
constexpr unsigned long IOCTL_CREATE_GROUP   = _IOR('C', 0, int32_t);
constexpr unsigned long IOCTL_DESTROY_GROUP  = _IOW('C', 1, int32_t);
constexpr unsigned long IOCTL_LAUNCH_KERNEL  = _IOW('C', 2, Xh2aGroupIoctlCmd);
constexpr unsigned long IOCTL_EXECUTE_GROUP  = _IOWR('C', 3, Xh2aGroupIoctlCmd);
constexpr unsigned long IOCTL_GET_GROUP_INFO = _IOWR('C', 6, Xh2aGroupInfoArg);
constexpr unsigned long IOCTL_SET_GROUP_ATTR = _IOW('C', 7, Xh2aGroupAttributeArg);

constexpr int32_t TRANSFER_TYPE_H2D = 0;
constexpr int32_t TRANSFER_TYPE_D2H = 1;
constexpr int32_t TRANSFER_TYPE_D2D = 2;

int ioctl_with_eagain_retry(int file_descriptor, unsigned long request, void *arg, int32_t &out_errno) noexcept {
    int result = ::ioctl(file_descriptor, request, arg);
    if (result < 0 && errno == EAGAIN) {
        result = ::ioctl(file_descriptor, request, arg);
    }
    out_errno = result < 0 ? errno : 0;
    return result;
}

size_t align_up(size_t value, size_t alignment) {
    if (alignment <= 1) {
        return value;
    }
    const size_t remainder = value % alignment;
    if (remainder == 0) {
        return value;
    }
    const size_t delta = alignment - remainder;
    if (value > std::numeric_limits<size_t>::max() - delta) {
        throw std::overflow_error("DeviceArena alignment overflow");
    }
    return value + delta;
}

CorePhyAddr to_core_phy_addr(MemoryPool pool, GlobalAddr global_addr) noexcept {
    if (pool == MemoryPool::Ddr && global_addr.value >= RV_DDR_BASE) {
        return CorePhyAddr{.value = global_addr.value - RV_DDR_BASE};
    }
    return CorePhyAddr{};
}

class ScopedGroup {
private:
    int ipu_fd_        = -1;
    int32_t device_id_ = 0;
    int32_t group_id_  = -1;

public:
    ScopedGroup(int ipu_fd, int32_t device_id, int32_t group_id) noexcept
        : ipu_fd_(ipu_fd), device_id_(device_id), group_id_(group_id) {}

    ~ScopedGroup() noexcept {
        destroy(nullptr);
    }

    ScopedGroup(const ScopedGroup &)            = delete;
    ScopedGroup &operator=(const ScopedGroup &) = delete;

    int32_t id() const noexcept {
        return group_id_;
    }

    void destroy(Xh2aError *parent_error) noexcept {
        if (group_id_ < 0 || ipu_fd_ < 0) {
            return;
        }
        int32_t destroy_errno = 0;
        if (ioctl_with_eagain_retry(ipu_fd_, IOCTL_DESTROY_GROUP, &group_id_, destroy_errno) < 0) {
            if (parent_error) {
                try {
                    parent_error->secondary_errors.push_back(fmt::format("destroy_group({}) failed errno={}", group_id_, destroy_errno));
                } catch (...) {
                }
            } else {
                XH2_LOG_WARN("xh2a.destroy_group_failed device={} group={} errno={}", device_id_, group_id_, destroy_errno);
            }
        }
        group_id_ = -1;
    }
};

} // namespace

std::string Xh2aError::format_message() const {
    fmt::memory_buffer buffer;
    fmt::format_to(std::back_inserter(buffer), "xh2a {} failed: category={} reason={} device={} health={} retry={}", operation, category,
                   reason, device_id, device_health, retry);
    if (ioctl_errno != 0) {
        fmt::format_to(std::back_inserter(buffer), " errno={}({})", ioctl_errno, std::strerror(ioctl_errno));
    }
    if (hal_rc != 0) {
        fmt::format_to(std::back_inserter(buffer), " hal_rc={}", hal_rc);
    }
    if (requested_bytes > 0) {
        fmt::format_to(std::back_inserter(buffer), " requested_bytes={}", requested_bytes);
    }
    if (pool_snapshot && pool_snapshot->valid) {
        fmt::format_to(std::back_inserter(buffer), " pool_total={} pool_free={} pool_max_contiguous={}", pool_snapshot->total_bytes,
                       pool_snapshot->free_bytes, pool_snapshot->max_contiguous_bytes);
    }
    if (partial_write_possible) {
        fmt::format_to(std::back_inserter(buffer), " partial_write_possible=true");
    }
    if (!detail.empty()) {
        fmt::format_to(std::back_inserter(buffer), " detail={}", detail);
    }
    for (const std::string &secondary : secondary_errors) {
        fmt::format_to(std::back_inserter(buffer), " [secondary: {}]", secondary);
    }
    return fmt::to_string(buffer);
}

DeviceBuffer::~DeviceBuffer() noexcept {
    if (device_ && size_bytes_ > 0 && global_addr_.valid()) {
        device_->free_raw(pool_, global_addr_, size_bytes_);
    }
}

bool DeviceBuffer::valid() const noexcept {
    return device_ != nullptr && size_bytes_ > 0 && global_addr_.valid() && health_epoch_ == device_->health_epoch() &&
           device_->health() != DeviceHealth::Lost;
}

DeviceSlice DeviceSlice::subslice(size_t rel_offset, size_t rel_size) const {
    if (!valid() || rel_offset > size_bytes || rel_size > size_bytes - rel_offset) {
        throw std::out_of_range(fmt::format("DeviceSlice::subslice({}, {}) out of bounds for size {}", rel_offset, rel_size, size_bytes));
    }
    return DeviceSlice{
        .owner        = owner,
        .offset_bytes = offset_bytes + rel_offset,
        .size_bytes   = rel_size,
    };
}

DeviceArena DeviceArena::create(const std::shared_ptr<Xh2aDevice> &device, size_t total_bytes, MemoryPool pool) {
    if (!device) {
        throw std::invalid_argument("DeviceArena::create requires a valid Xh2aDevice");
    }
    auto buffer           = std::make_shared<DeviceBuffer>();
    const Xh2aError error = device->allocate(pool, total_bytes, *buffer);
    if (!error.ok()) {
        throw Xh2aException(error);
    }
    return DeviceArena(std::move(buffer));
}

DeviceSlice DeviceArena::allocate_slice(size_t size_bytes, size_t alignment) {
    if (!valid()) {
        throw std::runtime_error("DeviceArena::allocate_slice called on invalid arena");
    }
    const size_t aligned_offset = align_up(cursor_bytes_, alignment);
    if (aligned_offset > buffer_->size_bytes() || size_bytes > buffer_->size_bytes() - aligned_offset) {
        throw Xh2aException(Xh2aError{
            .category        = ErrorCategory::Allocation,
            .reason          = ErrorReason::DeviceMemoryExhausted,
            .retry           = RetryDisposition::AfterEviction,
            .device_health   = buffer_->device()->health(),
            .device_id       = buffer_->device()->device_id(),
            .requested_bytes = size_bytes,
            .operation       = "arena.allocate_slice",
            .detail          = fmt::format("arena capacity={} used={} aligned_offset={}", buffer_->size_bytes(), cursor_bytes_, aligned_offset),
        });
    }
    cursor_bytes_ = aligned_offset + size_bytes;
    return DeviceSlice{
        .owner        = buffer_,
        .offset_bytes = aligned_offset,
        .size_bytes   = size_bytes,
    };
}

DeviceSlice DeviceArena::slice_at(size_t offset_bytes, size_t size_bytes) const {
    if (!valid() || offset_bytes > buffer_->size_bytes() || size_bytes > buffer_->size_bytes() - offset_bytes) {
        throw std::out_of_range(
            fmt::format("DeviceArena::slice_at({}, {}) out of bounds for capacity {}", offset_bytes, size_bytes, capacity_bytes()));
    }
    return DeviceSlice{
        .owner        = buffer_,
        .offset_bytes = offset_bytes,
        .size_bytes   = size_bytes,
    };
}

bool Xh2aDevice::is_device_present(int32_t device_id) noexcept {
    const std::string ipu_path  = fmt::format("/dev/xh2a_ipu{}", device_id);
    const std::string ddr_path  = fmt::format("/dev/xh2a_memory_allocator_device{}_ddr", device_id);
    const std::string xfer_path = fmt::format("/dev/xh2a_memory_transfer_device{}", device_id);
    return ::access(ipu_path.c_str(), R_OK | W_OK) == 0 && ::access(ddr_path.c_str(), R_OK | W_OK) == 0 &&
           ::access(xfer_path.c_str(), R_OK | W_OK) == 0;
}

std::shared_ptr<Xh2aDevice> Xh2aDevice::open(int32_t device_id) {
    return std::make_shared<Xh2aDevice>(device_id);
}

uint32_t parse_kernel_timeout_us(const char *value) {
    if (!value) {
        return DEFAULT_LAUNCH_TIMEOUT_US;
    }
    uint32_t result      = 0;
    const char *end      = value + std::strlen(value);
    const auto [ptr, ec] = std::from_chars(value, end, result);
    if (ec != std::errc{} || ptr != end || result == 0 || result > MAX_GROUP_TIMEOUT_US) {
        throw std::invalid_argument(fmt::format("HDPL_API_TIMEOUT must be in [1, {}] microseconds", MAX_GROUP_TIMEOUT_US));
    }
    return result;
}

Xh2aDevice::Xh2aDevice(int32_t device_id)
    : device_id_(device_id), kernel_timeout_us_(parse_kernel_timeout_us(std::getenv("HDPL_API_TIMEOUT"))) {
    if (const char *version = std::getenv("TIINY_XH2A_CHIP_VERSION"); version && *version) {
        if (std::string_view(version) != "1" && std::string_view(version) != "2") {
            throw std::invalid_argument("TIINY_XH2A_CHIP_VERSION must be 1 or 2");
        }
        chip_version_ = *version - '0';
    }
    const auto open_node = [&](const std::string &path, bool required) -> int {
        const int descriptor = ::open(path.c_str(), O_RDWR | O_CLOEXEC);
        if (descriptor < 0 && required) {
            const int open_errno = errno;
            close_descriptors();
            throw Xh2aException(Xh2aError{
                .category      = ErrorCategory::Load,
                .reason        = ErrorReason::DeviceLost,
                .device_health = DeviceHealth::Lost,
                .device_id     = device_id_,
                .ioctl_errno   = open_errno,
                .operation     = "device.open",
                .detail        = fmt::format("failed to open {}", path),
            });
        }
        return descriptor;
    };

    try {
        ddr_fd_      = open_node(fmt::format("/dev/xh2a_memory_allocator_device{}_ddr", device_id_), true);
        spm0_fd_     = open_node(fmt::format("/dev/xh2a_memory_allocator_device{}_spm0", device_id_), false);
        spm1_fd_     = open_node(fmt::format("/dev/xh2a_memory_allocator_device{}_spm1", device_id_), false);
        transfer_fd_ = open_node(fmt::format("/dev/xh2a_memory_transfer_device{}", device_id_), true);
        ipu_fd_      = open_node(fmt::format("/dev/xh2a_ipu{}", device_id_), true);

        if (const char *dma_env = std::getenv("TIINY_XH2A_DMA_THREADS"); dma_env && dma_env[0] != '\0') {
            const long parsed = std::strtol(dma_env, nullptr, 10);
            if (parsed >= 1 && parsed <= 16) {
                dma_threads_ = static_cast<size_t>(parsed);
            }
        }
        if (dma_threads_ > 1) {
            start_dma_pool();
        }
    } catch (...) {
        stop_dma_pool();
        close_descriptors();
        throw;
    }

    MemoryPoolSnapshot ddr_snapshot{};
    if (query_mem_info(MemoryPool::Ddr, ddr_snapshot).ok() && ddr_snapshot.valid) {
        XH2_LOG_DETAIL("xh2a.device_open device={} configured_chip_version={} ddr_total_mib={} ddr_free_mib={} ddr_max_contig_mib={} dma_threads={}", device_id_, chip_version_,
                          ddr_snapshot.total_bytes / (1024 * 1024), ddr_snapshot.free_bytes / (1024 * 1024),
                          ddr_snapshot.max_contiguous_bytes / (1024 * 1024), dma_threads_);
    }
}

Xh2aDevice::~Xh2aDevice() noexcept {
    stop_dma_pool();
    {
        const std::lock_guard<std::mutex> lock(suballoc_mutex_);
        if (ddr_suballoc_.active && ddr_suballoc_.raw_base.valid() && ddr_suballoc_.raw_size > 0) {
            free_driver_raw(MemoryPool::Ddr, ddr_suballoc_.raw_base, ddr_suballoc_.raw_size);
        }
        ddr_suballoc_ = SuballocState{};
    }
    close_descriptors();
}

void Xh2aDevice::close_descriptors() noexcept {
    const auto close_node = [](int &descriptor) {
        if (descriptor >= 0) {
            ::close(descriptor);
            descriptor = -1;
        }
    };
    close_node(ipu_fd_);
    close_node(transfer_fd_);
    close_node(spm1_fd_);
    close_node(spm0_fd_);
    close_node(ddr_fd_);
}

// A synchronous transfer owns its batch until all workers have completed, including on failure.
struct Xh2aDevice::DmaBatch {
    uint64_t src_addr;
    uint64_t dst_addr;
    size_t size_bytes;
    size_t chunk_size;
    int32_t transfer_type;
    std::string_view operation;
    std::vector<Xh2aError> results;
    size_t next      = 0;
    size_t completed = 0;
    std::exception_ptr exception;
    std::condition_variable done;
};

void Xh2aDevice::start_dma_pool() {
    dma_pool_workers_.reserve(dma_threads_);
    for (size_t index = 0; index < dma_threads_; ++index) {
        dma_pool_workers_.emplace_back([this]() {
            std::unique_lock<std::mutex> lock(dma_pool_mutex_);
            while (true) {
                dma_pool_cv_.wait(lock, [this]() { return dma_pool_stop_ || !dma_batches_.empty(); });
                if (dma_batches_.empty()) {
                    return;
                }
                DmaBatch &batch    = *dma_batches_.front();
                const size_t chunk = batch.next++;
                if (batch.next == batch.results.size()) {
                    dma_batches_.pop_front();
                }
                lock.unlock();

                std::exception_ptr exception;
                try {
                    const size_t offset  = chunk * batch.chunk_size;
                    const size_t bytes   = std::min(batch.chunk_size, batch.size_bytes - offset);
                    batch.results[chunk] = transfer_single_ioctl(batch.src_addr + offset, batch.dst_addr + offset,
                                                                 bytes, batch.transfer_type, batch.operation);
                } catch (...) {
                    exception = std::current_exception();
                }

                lock.lock();
                if (exception && !batch.exception) {
                    batch.exception = exception;
                }
                if (++batch.completed == batch.results.size()) {
                    batch.done.notify_one();
                }
            }
        });
    }
}

void Xh2aDevice::stop_dma_pool() noexcept {
    {
        const std::lock_guard<std::mutex> lock(dma_pool_mutex_);
        dma_pool_stop_ = true;
    }
    dma_pool_cv_.notify_all();
    for (std::thread &worker : dma_pool_workers_) {
        if (worker.joinable()) {
            worker.join();
        }
    }
    dma_pool_workers_.clear();
}

int Xh2aDevice::pool_fd(MemoryPool pool) const noexcept {
    switch (pool) {
    case MemoryPool::Ddr:
        return ddr_fd_;
    case MemoryPool::Spm0:
        return spm0_fd_;
    case MemoryPool::Spm1:
        return spm1_fd_;
    }
    return -1;
}

DeviceStats Xh2aDevice::stats() const noexcept {
    const std::lock_guard<std::mutex> lock(stats_mutex_);
    return stats_;
}

void Xh2aDevice::record_param_upload(bool uploaded) noexcept {
    const std::lock_guard<std::mutex> lock(stats_mutex_);
    if (uploaded) {
        stats_.param_upload_count += 1;
    } else {
        stats_.param_upload_skipped += 1;
    }
}

Xh2aError Xh2aDevice::validate_device_healthy(std::string_view operation) const noexcept {
    const DeviceHealth current = health();
    if (current == DeviceHealth::Healthy || current == DeviceHealth::Degraded) {
        return {};
    }
    ErrorReason reason = ErrorReason::ResetRequired;
    if (current == DeviceHealth::Lost) {
        reason = ErrorReason::DeviceLost;
    } else if (current == DeviceHealth::ResetInProgress) {
        reason = ErrorReason::ResetInProgress;
    }
    return Xh2aError{
        .category      = ErrorCategory::Execution,
        .reason        = reason,
        .device_health = current,
        .device_id     = device_id_,
        .operation     = std::string(operation),
        .detail        = "device is not healthy for new submissions",
    };
}

Xh2aError Xh2aDevice::validate_slice_access(const DeviceSlice &slice, size_t size_bytes, std::string_view operation) const noexcept {
    if (!slice.owner || slice.owner->device().get() != this) {
        return Xh2aError{
            .category      = ErrorCategory::Transfer,
            .reason        = ErrorReason::TransferInvalidArg,
            .device_health = health(),
            .device_id     = device_id_,
            .operation     = std::string(operation),
            .detail        = "device slice does not belong to this xh2a device",
        };
    }
    if (!slice.valid()) {
        return Xh2aError{
            .category      = ErrorCategory::Execution,
            .reason        = ErrorReason::ResetRequired,
            .device_health = health(),
            .device_id     = device_id_,
            .operation     = std::string(operation),
            .detail        = "device slice is stale or belongs to an expired health_epoch",
        };
    }
    if (size_bytes > slice.size_bytes) {
        return Xh2aError{
            .category        = ErrorCategory::Transfer,
            .reason          = ErrorReason::TransferInvalidArg,
            .device_health   = health(),
            .device_id       = device_id_,
            .requested_bytes = size_bytes,
            .operation       = std::string(operation),
            .detail          = fmt::format("transfer size {} exceeds slice capacity {}", size_bytes, slice.size_bytes),
        };
    }
    return {};
}

Xh2aError Xh2aDevice::query_mem_info(MemoryPool pool, MemoryPoolSnapshot &snapshot) const noexcept {
    snapshot             = {};
    const int descriptor = pool_fd(pool);
    if (descriptor < 0) {
        return Xh2aError{
            .category      = ErrorCategory::Allocation,
            .reason        = ErrorReason::InvalidAllocation,
            .device_health = health(),
            .device_id     = device_id_,
            .operation     = fmt::format("allocator.get_mem_info({})", pool),
            .detail        = "memory pool device descriptor is closed",
        };
    }

    Xh2aAllocMemInfoArg arg{};
    int32_t ioctl_err = 0;
    if (ioctl_with_eagain_retry(descriptor, IOCTL_GET_MEM_INFO, &arg, ioctl_err) < 0) {
        return Xh2aError{
            .category      = ErrorCategory::Allocation,
            .reason        = ioctl_err == ENODEV ? ErrorReason::DeviceLost : ErrorReason::AllocationUnknown,
            .device_health = ioctl_err == ENODEV ? DeviceHealth::Lost : health(),
            .device_id     = device_id_,
            .ioctl_errno   = ioctl_err,
            .operation     = fmt::format("allocator.get_mem_info({})", pool),
        };
    }

    snapshot = MemoryPoolSnapshot{
        .start_addr           = arg.start,
        .total_bytes          = arg.total_size,
        .free_bytes           = arg.free_size,
        .max_contiguous_bytes = arg.max_free_buffer_size,
        .valid                = true,
    };
    return {};
}

Xh2aError Xh2aDevice::allocate_driver_raw(MemoryPool pool, size_t size_bytes, GlobalAddr &out_addr, size_t &out_size) {
    out_addr = {};
    out_size = 0;
    const int descriptor = pool_fd(pool);
    if (descriptor < 0) {
        return Xh2aError{
            .category        = ErrorCategory::Allocation,
            .reason          = ErrorReason::InvalidAllocation,
            .device_health   = health(),
            .device_id       = device_id_,
            .requested_bytes = size_bytes,
            .operation       = fmt::format("allocator.alloc({})", pool),
            .detail          = "memory pool is unavailable",
        };
    }
    Xh2aAllocRequestArg arg{.start = 0, .size = size_bytes};
    int32_t ioctl_err = 0;
    if (ioctl_with_eagain_retry(descriptor, IOCTL_ALLOC, &arg, ioctl_err) < 0) {
        MemoryPoolSnapshot snapshot{};
        const Xh2aError info_err = query_mem_info(pool, snapshot);
        ErrorReason reason       = ErrorReason::AllocationUnknown;
        RetryDisposition retry   = RetryDisposition::None;
        DeviceHealth dev_health  = health();

        if (ioctl_err == ENODEV) {
            reason     = ErrorReason::DeviceLost;
            dev_health = DeviceHealth::Lost;
            mark_health(DeviceHealth::Lost, true);
        } else if (ioctl_err == EINVAL) {
            if (snapshot.valid && size_bytes > snapshot.total_bytes) {
                reason = ErrorReason::DeviceMemoryExhausted;
            } else {
                reason = ErrorReason::InvalidAllocation;
            }
        } else if (ioctl_err == ENOMEM && snapshot.valid) {
            // Only classify as confirmed device memory pressure when pool snapshot confirms it;
            // ENOMEM without snapshot evidence may stem from kernel BO metadata allocation.
            if (snapshot.free_bytes < size_bytes) {
                reason = ErrorReason::DeviceMemoryExhausted;
                retry  = RetryDisposition::AfterEviction;
            } else if (snapshot.max_contiguous_bytes < size_bytes) {
                reason = ErrorReason::MemoryFragmented;
                retry  = RetryDisposition::AfterEviction;
            }
        }

        Xh2aError error{
            .category        = ErrorCategory::Allocation,
            .reason          = reason,
            .retry           = retry,
            .device_health   = dev_health,
            .device_id       = device_id_,
            .ioctl_errno     = ioctl_err,
            .requested_bytes = size_bytes,
            .operation       = fmt::format("allocator.alloc({})", pool),
            .pool_snapshot   = snapshot.valid ? std::optional<MemoryPoolSnapshot>(snapshot) : std::nullopt,
        };
        if (!info_err.ok()) {
            error.secondary_errors.push_back(info_err.format_message());
        }
        return error;
    }

    out_addr = GlobalAddr{.value = arg.start};
    out_size = arg.size;
    return {};
}

Xh2aError Xh2aDevice::allocate_direct(MemoryPool pool, size_t size_bytes, DeviceBuffer &out_buffer) {
    if (out_buffer.device_) {
        return Xh2aError{
            .category  = ErrorCategory::Allocation,
            .reason    = ErrorReason::InvalidAllocation,
            .device_id = device_id_,
            .operation = "allocator.alloc",
            .detail    = "cannot replace a live allocation",
        };
    }
    const Xh2aError health_err = validate_device_healthy("allocator.alloc");
    if (!health_err.ok()) {
        return health_err;
    }
    if (size_bytes == 0) {
        return Xh2aError{
            .category        = ErrorCategory::Allocation,
            .reason          = ErrorReason::InvalidAllocation,
            .device_health   = health(),
            .device_id       = device_id_,
            .requested_bytes = 0,
            .operation       = fmt::format("allocator.alloc({})", pool),
            .detail          = "zero-byte allocation is not allowed",
        };
    }
    GlobalAddr global_addr{};
    size_t driver_size = 0;
    const Xh2aError raw_err = allocate_driver_raw(pool, size_bytes, global_addr, driver_size);
    if (!raw_err.ok()) {
        return raw_err;
    }
    out_buffer.device_        = shared_from_this();
    out_buffer.pool_          = pool;
    out_buffer.global_addr_   = global_addr;
    out_buffer.core_phy_addr_ = to_core_phy_addr(pool, global_addr);
    out_buffer.size_bytes_    = size_bytes;
    out_buffer.health_epoch_  = health_epoch();
    {
        const std::lock_guard<std::mutex> lock(stats_mutex_);
        stats_.alloc_count += 1;
        stats_.alloc_bytes += size_bytes;
    }
    return {};
}

Xh2aError Xh2aDevice::allocate(MemoryPool pool, size_t size_bytes, DeviceBuffer &out_buffer) {
    if (pool != MemoryPool::Ddr) {
        return allocate_direct(pool, size_bytes, out_buffer);
    }
    if (out_buffer.device_) {
        return Xh2aError{
            .category  = ErrorCategory::Allocation,
            .reason    = ErrorReason::InvalidAllocation,
            .device_id = device_id_,
            .operation = "allocator.alloc",
            .detail    = "cannot replace a live allocation",
        };
    }
    const Xh2aError health_err = validate_device_healthy("allocator.alloc");
    if (!health_err.ok()) {
        return health_err;
    }
    if (size_bytes == 0) {
        return Xh2aError{
            .category        = ErrorCategory::Allocation,
            .reason          = ErrorReason::InvalidAllocation,
            .device_health   = health(),
            .device_id       = device_id_,
            .requested_bytes = 0,
            .operation       = fmt::format("allocator.alloc({})", pool),
            .detail          = "zero-byte allocation is not allowed",
        };
    }

    constexpr size_t kAlign = 4096;
    const size_t need = align_up(size_bytes, kAlign);
    std::unique_lock<std::mutex> lock(suballoc_mutex_);
    if (!ddr_suballoc_.active && !ddr_suballoc_.failed) {
        MemoryPoolSnapshot snapshot{};
        const Xh2aError info_err = query_mem_info(MemoryPool::Ddr, snapshot);
        if (info_err.ok() && snapshot.valid && snapshot.free_bytes > 0) {
            const size_t reserve = 4096;
            const size_t request = snapshot.free_bytes > reserve ? snapshot.free_bytes - reserve : snapshot.free_bytes;
            GlobalAddr raw_base{};
            size_t raw_size = 0;
            const Xh2aError raw_err = allocate_driver_raw(MemoryPool::Ddr, request, raw_base, raw_size);
            if (raw_err.ok() && raw_base.valid() && raw_size > 0) {
                const uint64_t raw_end = raw_base.value + raw_size;
                const uint64_t base    = align_up(raw_base.value, kAlign);
                if (base < raw_end) {
                    ddr_suballoc_.active      = true;
                    ddr_suballoc_.raw_base    = raw_base;
                    ddr_suballoc_.raw_size    = raw_size;
                    ddr_suballoc_.base_addr   = base;
                    ddr_suballoc_.capacity    = static_cast<size_t>(raw_end - base);
                    ddr_suballoc_.free_blocks.clear();
                    ddr_suballoc_.free_blocks.emplace(base, ddr_suballoc_.capacity);
                } else {
                    free_driver_raw(MemoryPool::Ddr, raw_base, raw_size);
                    ddr_suballoc_.failed = true;
                }
            } else {
                ddr_suballoc_.failed = true;
                XH2_LOG_WARN("xh2a.allocator.suballoc_init_failed device={} request={} reason={}", device_id_, request,
                             raw_err.format_message());
            }
        } else {
            ddr_suballoc_.failed = true;
        }
    }
    if (!ddr_suballoc_.active) {
        lock.unlock();
        return allocate_direct(pool, size_bytes, out_buffer);
    }

    uint64_t best_start = 0;
    size_t best_size    = 0;
    for (const auto &[start, block_size] : ddr_suballoc_.free_blocks) {
        if (block_size >= need && (best_size == 0 || block_size < best_size)) {
            best_start = start;
            best_size  = block_size;
            if (best_size == need) {
                break;
            }
        }
    }
    if (best_size == 0) {
        size_t free_total = 0;
        size_t max_contig = 0;
        for (const auto &[start, block_size] : ddr_suballoc_.free_blocks) {
            (void)start;
            free_total += block_size;
            max_contig = std::max(max_contig, block_size);
        }
        MemoryPoolSnapshot snapshot{
            .start_addr           = ddr_suballoc_.base_addr,
            .total_bytes          = ddr_suballoc_.capacity,
            .free_bytes           = free_total,
            .max_contiguous_bytes = max_contig,
            .valid                = true,
        };
        return Xh2aError{
            .category        = ErrorCategory::Allocation,
            .reason          = free_total >= size_bytes ? ErrorReason::MemoryFragmented : ErrorReason::DeviceMemoryExhausted,
            .retry           = RetryDisposition::AfterEviction,
            .device_health   = health(),
            .device_id       = device_id_,
            .requested_bytes = size_bytes,
            .operation       = fmt::format("allocator.alloc({})", pool),
            .pool_snapshot   = snapshot,
        };
    }
    auto it = ddr_suballoc_.free_blocks.find(best_start);
    ddr_suballoc_.free_blocks.erase(it);
    if (best_size > need) {
        ddr_suballoc_.free_blocks.emplace(best_start + need, best_size - need);
    }
    const GlobalAddr global_addr{.value = best_start};
    out_buffer.device_        = shared_from_this();
    out_buffer.pool_          = pool;
    out_buffer.global_addr_   = global_addr;
    out_buffer.core_phy_addr_ = to_core_phy_addr(pool, global_addr);
    out_buffer.size_bytes_    = size_bytes;
    out_buffer.health_epoch_  = health_epoch();
    {
        const std::lock_guard<std::mutex> stats_lock(stats_mutex_);
        stats_.alloc_count += 1;
        stats_.alloc_bytes += size_bytes;
    }
    return {};
}

void Xh2aDevice::free_driver_raw(MemoryPool pool, GlobalAddr global_addr, size_t size_bytes) noexcept {
    const int descriptor = pool_fd(pool);
    if (descriptor < 0 || !global_addr.valid() || size_bytes == 0) {
        return;
    }
    Xh2aAllocRequestArg arg{.start = global_addr.value, .size = size_bytes};
    int32_t ioctl_err = 0;
    if (ioctl_with_eagain_retry(descriptor, IOCTL_FREE, &arg, ioctl_err) < 0) {
        XH2_LOG_WARN("xh2a.free_failed device={} pool={} addr=0x{:x} size={} errno={}", device_id_, pool, global_addr.value, size_bytes,
                        ioctl_err);
        return;
    }
    const std::lock_guard<std::mutex> lock(stats_mutex_);
    stats_.free_count += 1;
}

void Xh2aDevice::free_raw(MemoryPool pool, GlobalAddr global_addr, size_t size_bytes) noexcept {
    if (pool == MemoryPool::Ddr) {
        std::lock_guard<std::mutex> lock(suballoc_mutex_);
        if (ddr_suballoc_.active && global_addr.value >= ddr_suballoc_.base_addr &&
            global_addr.value < ddr_suballoc_.base_addr + ddr_suballoc_.capacity) {
            const size_t block = align_up(size_bytes, 4096);
            uint64_t start = global_addr.value;
            size_t merged = block;
            auto next = ddr_suballoc_.free_blocks.lower_bound(start);
            if (next != ddr_suballoc_.free_blocks.end() && start + merged == next->first) {
                merged += next->second;
                ddr_suballoc_.free_blocks.erase(next);
            }
            auto prev = ddr_suballoc_.free_blocks.lower_bound(start);
            if (prev != ddr_suballoc_.free_blocks.begin()) {
                --prev;
                if (prev->first + prev->second == start) {
                    start = prev->first;
                    merged += prev->second;
                    ddr_suballoc_.free_blocks.erase(prev);
                }
            }
            // Coalesce the next block after a previous merge as well.
            auto after = ddr_suballoc_.free_blocks.lower_bound(start);
            if (after != ddr_suballoc_.free_blocks.end() && start + merged == after->first) {
                merged += after->second;
                ddr_suballoc_.free_blocks.erase(after);
            }
            ddr_suballoc_.free_blocks.emplace(start, merged);
            const std::lock_guard<std::mutex> stats_lock(stats_mutex_);
            stats_.free_count += 1;
            return;
        }
    }
    free_driver_raw(pool, global_addr, size_bytes);
}

Xh2aError Xh2aDevice::transfer_single_ioctl(uint64_t src_addr, uint64_t dst_addr, size_t size_bytes, int32_t transfer_type,
                                            std::string_view operation) {
    Xh2aTransferRequestArg arg{
        .src_addr = src_addr,
        .dst_addr = dst_addr,
        .size     = size_bytes,
        .type     = transfer_type,
    };
    int32_t ioctl_err = 0;
    if (ioctl_with_eagain_retry(transfer_fd_, IOCTL_COPY_BUFFER, &arg, ioctl_err) < 0) {
        ErrorReason reason      = ErrorReason::TransferFailed;
        DeviceHealth dev_health = health();
        RetryDisposition retry  = RetryDisposition::None;
        if (ioctl_err == EINVAL || ioctl_err == EFAULT) {
            reason = ErrorReason::TransferInvalidArg;
        } else if (ioctl_err == EINTR) {
            reason = ErrorReason::TransferInterrupted;
            retry  = RetryDisposition::ImmediateBounded;
        } else if (ioctl_err == ECANCELED) {
            reason = ErrorReason::TransferCanceled;
        } else if (ioctl_err == ENODEV) {
            reason     = ErrorReason::DeviceLost;
            dev_health = DeviceHealth::Lost;
            mark_health(DeviceHealth::Lost, true);
        }
        return Xh2aError{
            .category               = ErrorCategory::Transfer,
            .reason                 = reason,
            .retry                  = retry,
            .device_health          = dev_health,
            .device_id              = device_id_,
            .ioctl_errno            = ioctl_err,
            .requested_bytes        = size_bytes,
            .partial_write_possible = (reason != ErrorReason::TransferInvalidArg),
            .operation              = std::string(operation),
            .detail                 = fmt::format("src=0x{:x} dst=0x{:x}", src_addr, dst_addr),
        };
    }
    return {};
}

Xh2aError Xh2aDevice::transfer_parallel(uint64_t src_addr, uint64_t dst_addr, size_t size_bytes, int32_t transfer_type,
                                        std::string_view operation) {
    const size_t chunk_size = align_up(1 + (size_bytes - 1) / dma_threads_, 64);
    const size_t chunks     = 1 + (size_bytes - 1) / chunk_size;
    DmaBatch batch{
        .src_addr      = src_addr,
        .dst_addr      = dst_addr,
        .size_bytes    = size_bytes,
        .chunk_size    = chunk_size,
        .transfer_type = transfer_type,
        .operation     = operation,
        .results       = std::vector<Xh2aError>(chunks),
    };
    {
        std::unique_lock<std::mutex> lock(dma_pool_mutex_);
        dma_batches_.push_back(&batch);
        dma_pool_cv_.notify_all();
        batch.done.wait(lock, [&batch]() { return batch.completed == batch.results.size(); });
    }
    if (batch.exception) {
        std::rethrow_exception(batch.exception);
    }

    Xh2aError first_error;
    bool any_chunk_succeeded = false;
    for (Xh2aError &result : batch.results) {
        if (result.ok()) {
            any_chunk_succeeded = true;
        } else if (first_error.ok()) {
            first_error = std::move(result);
        } else {
            first_error.secondary_errors.push_back(result.format_message());
        }
    }
    if (!first_error.ok() && any_chunk_succeeded) {
        first_error.partial_write_possible = true;
    }
    return first_error;
}

Xh2aError Xh2aDevice::transfer_impl(uint64_t src_addr, uint64_t dst_addr, size_t size_bytes, int32_t transfer_type,
                                    std::string_view operation) {
    const Xh2aError health_err = validate_device_healthy(operation);
    if (!health_err.ok()) {
        return health_err;
    }
    if (size_bytes == 0) {
        return {};
    }
    if (src_addr == 0 || dst_addr == 0) {
        return Xh2aError{
            .category        = ErrorCategory::Transfer,
            .reason          = ErrorReason::TransferInvalidArg,
            .device_health   = health(),
            .device_id       = device_id_,
            .requested_bytes = size_bytes,
            .operation       = std::string(operation),
            .detail          = "null source or destination address",
        };
    }

    const bool parallel = size_bytes >= dma_parallel_min_bytes_ && !dma_pool_workers_.empty();
    Xh2aError result    = parallel ? transfer_parallel(src_addr, dst_addr, size_bytes, transfer_type, operation)
                                   : transfer_single_ioctl(src_addr, dst_addr, size_bytes, transfer_type, operation);
    if (!result.ok()) {
        return result;
    }

    {
        const std::lock_guard<std::mutex> lock(stats_mutex_);
        if (transfer_type == TRANSFER_TYPE_H2D) {
            stats_.h2d_count += 1;
            stats_.h2d_bytes += size_bytes;
        } else if (transfer_type == TRANSFER_TYPE_D2H) {
            stats_.d2h_count += 1;
            stats_.d2h_bytes += size_bytes;
        } else if (transfer_type == TRANSFER_TYPE_D2D) {
            stats_.d2d_count += 1;
            stats_.d2d_bytes += size_bytes;
        }
    }
    return result;
}

Xh2aError Xh2aDevice::transfer_h2d(const void *host_src, GlobalAddr device_dst, size_t size_bytes) {
    return transfer_impl(reinterpret_cast<uint64_t>(host_src), device_dst.value, size_bytes, TRANSFER_TYPE_H2D, "transfer.h2d");
}

Xh2aError Xh2aDevice::transfer_d2h(GlobalAddr device_src, void *host_dst, size_t size_bytes) {
    return transfer_impl(device_src.value, reinterpret_cast<uint64_t>(host_dst), size_bytes, TRANSFER_TYPE_D2H, "transfer.d2h");
}

Xh2aError Xh2aDevice::transfer_d2d(GlobalAddr device_src, GlobalAddr device_dst, size_t size_bytes) {
    return transfer_impl(device_src.value, device_dst.value, size_bytes, TRANSFER_TYPE_D2D, "transfer.d2d");
}

Xh2aError Xh2aDevice::memset_device(GlobalAddr device_dst, int32_t value, size_t size_bytes) {
    const Xh2aError health_err = validate_device_healthy("transfer.memset");
    if (!health_err.ok()) {
        return health_err;
    }
    if (size_bytes == 0) {
        return {};
    }
    if (!device_dst.valid()) {
        return Xh2aError{
            .category        = ErrorCategory::Transfer,
            .reason          = ErrorReason::TransferInvalidArg,
            .device_health   = health(),
            .device_id       = device_id_,
            .requested_bytes = size_bytes,
            .operation       = "transfer.memset",
            .detail          = "invalid device destination address",
        };
    }
    Xh2aTransferMemsetArg arg{
        .paddr = device_dst.value,
        .size  = size_bytes,
        .value = value,
    };
    int32_t ioctl_err = 0;
    if (ioctl_with_eagain_retry(transfer_fd_, IOCTL_MEMSET, &arg, ioctl_err) < 0) {
        if (ioctl_err == ENODEV) {
            mark_health(DeviceHealth::Lost, true);
        }
        return Xh2aError{
            .category               = ErrorCategory::Transfer,
            .reason                 = ioctl_err == EINVAL   ? ErrorReason::TransferInvalidArg
                                      : ioctl_err == ENODEV ? ErrorReason::DeviceLost
                                                            : ErrorReason::TransferFailed,
            .device_health          = health(),
            .device_id              = device_id_,
            .ioctl_errno            = ioctl_err,
            .requested_bytes        = size_bytes,
            .partial_write_possible = (ioctl_err != EINVAL),
            .operation              = "transfer.memset",
            .detail                 = fmt::format("dst=0x{:x} value={}", device_dst.value, value),
        };
    }
    return {};
}

Xh2aError Xh2aDevice::transfer_h2d(const void *host_src, const DeviceSlice &destination, size_t size_bytes) {
    const Xh2aError check = validate_slice_access(destination, size_bytes, "transfer.h2d");
    if (!check.ok()) {
        return check;
    }
    return transfer_h2d(host_src, destination.global_addr(), size_bytes);
}

Xh2aError Xh2aDevice::transfer_d2h(const DeviceSlice &source, void *host_dst, size_t size_bytes) {
    const Xh2aError check = validate_slice_access(source, size_bytes, "transfer.d2h");
    if (!check.ok()) {
        return check;
    }
    return transfer_d2h(source.global_addr(), host_dst, size_bytes);
}

Xh2aError Xh2aDevice::transfer_d2d(const DeviceSlice &source, const DeviceSlice &destination, size_t size_bytes) {
    const Xh2aError src_check = validate_slice_access(source, size_bytes, "transfer.d2d");
    if (!src_check.ok()) {
        return src_check;
    }
    const Xh2aError dst_check = validate_slice_access(destination, size_bytes, "transfer.d2d");
    if (!dst_check.ok()) {
        return dst_check;
    }
    return transfer_d2d(source.global_addr(), destination.global_addr(), size_bytes);
}

Xh2aError Xh2aDevice::memset_device(const DeviceSlice &destination, int32_t value, size_t size_bytes) {
    const Xh2aError check = validate_slice_access(destination, size_bytes, "transfer.memset");
    if (!check.ok()) {
        return check;
    }
    return memset_device(destination.global_addr(), value, size_bytes);
}

Xh2aError Xh2aDevice::execute_group(std::span<const KernelLaunchSpec> kernels, uint32_t timeout_us, uint32_t core_mask,
                                    GroupDiagnostics *out_diagnostics) {
    if (out_diagnostics) {
        *out_diagnostics = {};
    }
    const Xh2aError health_err = validate_device_healthy("ipu.execute_group");
    if (!health_err.ok()) {
        return health_err;
    }
    if (kernels.empty() || kernels.size() > MAX_KERNELS_PER_GROUP) {
        return Xh2aError{
            .category      = ErrorCategory::Execution,
            .reason        = ErrorReason::ParamLimitExceeded,
            .device_health = health(),
            .device_id     = device_id_,
            .operation     = "ipu.execute_group",
            .detail        = fmt::format("invalid kernel count {} (allowed 1..{})", kernels.size(), MAX_KERNELS_PER_GROUP),
        };
    }

    uint64_t total_timeout_us     = 0;
    size_t total_param_bytes      = 0;
    const KernelLaunchSpec &first = kernels[0];
    for (size_t index = 0; index < kernels.size(); ++index) {
        const KernelLaunchSpec &spec = kernels[index];
        if (spec.core_num == 0 || spec.core_num > MAX_CORES || spec.tile_num != TILES_PER_CORE ||
            (spec.param_type != PARAM_TYPE_DDR && spec.param_type != PARAM_TYPE_SPM) || !spec.kernel_addr.valid() || spec.kernel_size == 0 || spec.param_addr == 0 || spec.param_size == 0) {
            return Xh2aError{
                .category      = ErrorCategory::Execution,
                .reason        = ErrorReason::FormatInvalid,
                .device_health = health(),
                .device_id     = device_id_,
                .operation     = "ipu.execute_group.validate",
                .detail        = fmt::format("kernel[{}] has invalid kernel/param descriptor", index),
            };
        }
        if (!spec.compatible_with(first)) {
            return Xh2aError{
                .category      = ErrorCategory::Execution,
                .reason        = ErrorReason::ParamLimitExceeded,
                .device_health = health(),
                .device_id     = device_id_,
                .operation     = "ipu.execute_group.validate",
                .detail        = fmt::format("kernel[{}] topology mismatch with group leader", index),
            };
        }
        total_timeout_us += timeout_us != 0 ? timeout_us : spec.timeout_us;
        total_param_bytes += spec.param_size;
        if (total_param_bytes > MAX_GROUP_PARAM_BYTES) {
            return Xh2aError{
                .category        = ErrorCategory::Execution,
                .reason          = ErrorReason::ParamLimitExceeded,
                .device_health   = health(),
                .device_id       = device_id_,
                .requested_bytes = total_param_bytes,
                .operation       = "ipu.execute_group.validate",
                .detail          = fmt::format("group param bytes {} exceeds 1 MiB limit", total_param_bytes),
            };
        }
    }

    // The driver arms one watchdog for the sum, not one timer per kernel.
    const bool cap_timeout      = total_timeout_us > MAX_GROUP_TIMEOUT_US;
    const auto group_timeout_us = static_cast<uint32_t>(std::min<uint64_t>(total_timeout_us, MAX_GROUP_TIMEOUT_US));
    ExecutionScope::check();
    int32_t raw_group_id = -1;
    int32_t ioctl_err    = 0;
    if (ioctl_with_eagain_retry(ipu_fd_, IOCTL_CREATE_GROUP, &raw_group_id, ioctl_err) < 0) {
        if (ioctl_err == ENODEV) {
            mark_health(DeviceHealth::Lost, true);
        }
        return Xh2aError{
            .category      = ErrorCategory::Execution,
            .reason        = ioctl_err == ENODEV ? ErrorReason::DeviceLost : ErrorReason::Unknown,
            .device_health = health(),
            .device_id     = device_id_,
            .ioctl_errno   = ioctl_err,
            .operation     = "ipu.create_group",
        };
    }

    ScopedGroup group(ipu_fd_, device_id_, raw_group_id);

    if (core_mask != 0) {
        Xh2aGroupAttributeArg attr{.group_id = group.id(), .core_mask = core_mask};
        if (ioctl_with_eagain_retry(ipu_fd_, IOCTL_SET_GROUP_ATTR, &attr, ioctl_err) < 0) {
            Xh2aError error{
                .category      = ErrorCategory::Execution,
                .reason        = ErrorReason::ParamLimitExceeded,
                .device_health = health(),
                .device_id     = device_id_,
                .ioctl_errno   = ioctl_err,
                .operation     = "ipu.set_group_attribute",
                .detail        = fmt::format("group_id={} core_mask=0x{:x}", group.id(), core_mask),
            };
            group.destroy(&error);
            return error;
        }
    }

    for (size_t index = 0; index < kernels.size(); ++index) {
        const KernelLaunchSpec &spec = kernels[index];
        Xh2aGroupIoctlCmd cmd{};
        const uint32_t requested_us = timeout_us != 0 ? timeout_us : spec.timeout_us;
        cmd.group_id                = group.id();
        cmd.timeout_us              = cap_timeout ? kernel_timeout_share(group_timeout_us, kernels.size(), index) : requested_us;
        cmd.cmd.kld.kernel_addr     = spec.kernel_addr.value;
        cmd.cmd.kld.kernel_size     = spec.kernel_size;
        cmd.cmd.kld.param_phy_addr  = spec.param_addr;
        cmd.cmd.kld.param_size      = spec.param_size;
        cmd.cmd.kld.param_type      = spec.param_type;
        cmd.cmd.kld.core_num        = spec.core_num;
        cmd.cmd.kld.tile_num        = spec.tile_num;
        cmd.cmd.kld.ilm_mode        = spec.ilm_mode;
        cmd.cmd.kld.timeout_us      = cmd.timeout_us;

        if (ioctl_with_eagain_retry(ipu_fd_, IOCTL_LAUNCH_KERNEL, &cmd, ioctl_err) < 0) {
            // LAUNCH_KERNEL only packs KLD into the group; map non-ENODEV errors to ParamLimitExceeded/Unknown
            // so caller validation bugs do not trip InferenceGate as fatal device errors.
            ErrorReason reason = ErrorReason::Unknown;
            if (ioctl_err == EINVAL || ioctl_err == ENOMEM || ioctl_err == EFAULT) {
                reason = ErrorReason::ParamLimitExceeded;
            } else if (ioctl_err == ENODEV) {
                reason = ErrorReason::DeviceLost;
                mark_health(DeviceHealth::Lost, true);
            }
            Xh2aError error{
                .category      = ErrorCategory::Execution,
                .reason        = reason,
                .device_health = health(),
                .device_id     = device_id_,
                .ioctl_errno   = ioctl_err,
                .operation     = "ipu.launch_kernel",
                .detail        = fmt::format("group_id={} kernel_index={}", group.id(), index),
            };
            group.destroy(&error);
            return error;
        }
    }

    Xh2aGroupIoctlCmd exec_cmd{};
    exec_cmd.group_id   = group.id();
    exec_cmd.timeout_us = group_timeout_us;
    ExecutionScope::check();
    const auto wait_start = std::chrono::steady_clock::now();
    if (ioctl_with_eagain_retry(ipu_fd_, IOCTL_EXECUTE_GROUP, &exec_cmd, ioctl_err) < 0) {
        Xh2aGroupInfoArg info_arg{};
        info_arg.group_id = group.id();
        int32_t info_err  = 0;
        std::string info_str;
        if (ioctl_with_eagain_retry(ipu_fd_, IOCTL_GET_GROUP_INFO, &info_arg, info_err) == 0) {
            info_str = fmt::format("group_id={} state={} kernels={} cores={} mask=0x{:x}", group.id(), info_arg.state, info_arg.kernel_num,
                                   info_arg.core_num, info_arg.core_mask);
            if (out_diagnostics) {
                *out_diagnostics = GroupDiagnostics{
                    .group_id   = group.id(),
                    .state      = info_arg.state,
                    .flags      = info_arg.flags,
                    .kernel_num = info_arg.kernel_num,
                    .core_num   = info_arg.core_num,
                    .core_mask  = info_arg.core_mask,
                    .valid      = true,
                };
            }
        }

        ErrorReason reason = ErrorReason::KernelFailure;
        if (ioctl_err == ETIMEDOUT) {
            reason = ErrorReason::Timeout;
            mark_health(DeviceHealth::ResetRequired, true);
        } else if (ioctl_err == ECANCELED) {
            reason = ErrorReason::ResetInProgress;
            mark_health(DeviceHealth::ResetInProgress, true);
        } else if (ioctl_err == EBUSY) {
            // The driver can reject a group before enqueue while quiescing. Never replay it.
            reason = ErrorReason::DeviceBusy;
        } else if (ioctl_err == ENODEV) {
            reason = ErrorReason::DeviceLost;
            mark_health(DeviceHealth::Lost, true);
        } else if (ioctl_err == EINTR) {
            reason = ErrorReason::TransferInterrupted;
        } else if (ioctl_err == ENOMEM && first.param_type == PARAM_TYPE_SPM) {
            reason = ErrorReason::SpmAllocationFailed;
        }

        Xh2aError error{
            .category      = ErrorCategory::Execution,
            .reason        = reason,
            .device_health = health(),
            .device_id     = device_id_,
            .ioctl_errno   = ioctl_err,
            .group_result  = exec_cmd.cmd.result[0],
            .operation     = "ipu.execute_group",
            .detail        = fmt::format("{} timeout_us={}", info_str.empty() ? fmt::format("group_id={}", group.id()) : info_str, group_timeout_us),
        };
        group.destroy(&error);
        return error;
    }

    const auto wait_duration = std::chrono::steady_clock::now() - wait_start;
    group.destroy(nullptr);
    const auto wait_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(wait_duration).count();
    if (out_diagnostics) {
        out_diagnostics->wait_ns    = wait_ns;
        out_diagnostics->timeout_us = group_timeout_us;
    }
    {
        const std::lock_guard<std::mutex> lock(stats_mutex_);
        stats_.group_execute_count += 1;
        stats_.last_group_timeout_us = group_timeout_us;
        stats_.group_wait_ns += wait_ns;
        stats_.kernel_launch_count += kernels.size();
    }
    return {};
}

} // namespace tiiny::xh2
