// Copyright 2026 Tiiny Inc.
// Licensed under the Apache License, Version 2.0.
//
// pybind11 bindings for the direct XH2A NPU runtime (zero tcim_runtime_lite dependency).

#include "direct/artifact.hpp"
#include "direct/device.hpp"
#include "direct/dtype.hpp"
#include "direct/fast_mem.hpp"
#include "direct/graph_instance.hpp"
#include "direct/input_slice_copy.hpp"
#include "direct/layout.hpp"
#include "direct/logging.hpp"
#include "direct/mapped_file.hpp"
#include "direct/weight_package.hpp"
#include "direct/weight_store.hpp"

#include <fmt/format.h>
#include <nlohmann/json.hpp>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace py = pybind11;
namespace direct = tiiny::xh2;

namespace {

class StatusError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

class FileNotFoundErr : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

class KeyNotFoundErr : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

PyObject *g_status_error        = nullptr;
PyObject *g_device_memory_error = nullptr;
PyObject *g_device_timeout_error = nullptr;
PyObject *g_device_lost_error   = nullptr;

PyObject *select_py_exception(const direct::Xh2aError &err) noexcept {
    switch (err.reason) {
    case direct::ErrorReason::DeviceMemoryExhausted:
    case direct::ErrorReason::MemoryFragmented:
    case direct::ErrorReason::SpmAllocationFailed:
        return g_device_memory_error ? g_device_memory_error : PyExc_MemoryError;
    case direct::ErrorReason::Timeout:
    case direct::ErrorReason::DeadlineExceeded:
        return g_device_timeout_error ? g_device_timeout_error : PyExc_TimeoutError;
    case direct::ErrorReason::DeviceLost:
    case direct::ErrorReason::ResetRequired:
    case direct::ErrorReason::ResetInProgress:
        return g_device_lost_error ? g_device_lost_error : PyExc_RuntimeError;
    default:
        return g_status_error ? g_status_error : PyExc_RuntimeError;
    }
}

struct SliceSpan {
    size_t device_offset;
    size_t host_offset;
    size_t bytes;
};

std::vector<SliceSpan> compute_slice_spans(const direct::LayoutDesc &layout, size_t axis, size_t offset, size_t length,
                                           size_t buffer_bytes) {
    const auto &shape = layout.shape;
    const auto &strides = layout.byte_strides;
    if (axis >= shape.size() || shape.size() != strides.size() || layout.elem_bytes == 0) {
        throw std::invalid_argument("invalid slice layout");
    }
    for (size_t d = 0; d < shape.size(); ++d) {
        if (shape[d] <= 0 || strides[d] < 0 || (shape[d] > 1 && strides[d] == 0)) {
            throw std::invalid_argument("slice transfer requires positive dimensions and strides");
        }
    }
    const size_t axis_len = static_cast<size_t>(shape[axis]);
    if (offset > axis_len || length > axis_len - offset) {
        throw std::out_of_range(
            fmt::format("slice range [{}, {}) exceeds axis length {}", offset, offset + length, axis_len));
    }
    size_t row_bytes = layout.elem_bytes;
    for (size_t d = shape.size(); d-- > axis;) {
        if (shape[d] > 1 && static_cast<size_t>(strides[d]) != row_bytes) {
            throw std::invalid_argument("slice transfer requires contiguous axis and suffix");
        }
        if (d != axis) {
            row_bytes *= static_cast<size_t>(shape[d]);
        }
    }
    if (length == 0) {
        return {};
    }
    const size_t span_bytes = length * row_bytes;
    size_t outer_count = 1;
    for (size_t d = 0; d < axis; ++d) {
        outer_count *= static_cast<size_t>(shape[d]);
    }
    std::vector<SliceSpan> spans;
    spans.reserve(outer_count);
    for (size_t outer = 0; outer < outer_count; ++outer) {
        size_t idx = outer;
        size_t base = 0;
        for (size_t d = axis; d-- > 0;) {
            const size_t coord = idx % static_cast<size_t>(shape[d]);
            base += coord * static_cast<size_t>(strides[d]);
            idx /= static_cast<size_t>(shape[d]);
        }
        const size_t dev_off = base + offset * row_bytes;
        if (dev_off > buffer_bytes || span_bytes > buffer_bytes - dev_off) {
            throw std::out_of_range("slice transfer exceeds device buffer size");
        }
        spans.push_back(SliceSpan{
            .device_offset = dev_off,
            .host_offset   = outer * span_bytes,
            .bytes         = span_bytes,
        });
    }
    return spans;
}

void check_ok(const direct::Xh2aError &err) {
    if (!err.ok()) {
        throw direct::Xh2aException(err);
    }
}

void require_file_exists(const std::filesystem::path &path) {
    if (!std::filesystem::exists(path)) {
        throw FileNotFoundErr(fmt::format("file not found: {}", path.string()));
    }
}

std::string require_numpy_dtype(int32_t native_dtype) {
    const auto dt = static_cast<direct::NativeDataType>(native_dtype);
    if (direct::native_dtype_info(dt) == nullptr) {
        throw StatusError(fmt::format("unsupported native tensor dtype: {}", native_dtype));
    }
    return fmt::format("{}", dt);
}

size_t align_up(size_t value, size_t alignment) noexcept {
    if (alignment <= 1) {
        return value;
    }
    const size_t rem = value % alignment;
    return rem == 0 ? value : value + (alignment - rem);
}

uint64_t parse_hash_obj(const py::handle &obj) {
    if (py::isinstance<py::int_>(obj)) {
        return obj.cast<uint64_t>();
    }
    const std::string text = obj.cast<std::string>();
    const char *begin = text.data();
    const char *end = text.data() + text.size();
    int base = 10;
    if (text.size() > 2 && text[0] == '0' && (text[1] == 'x' || text[1] == 'X')) {
        begin += 2;
        base = 16;
    }
    uint64_t val = 0;
    const auto res = std::from_chars(begin, end, val, base);
    if (res.ec != std::errc{} || res.ptr != end) {
        throw std::invalid_argument(fmt::format("invalid weight hash: {}", text));
    }
    return val;
}

// Keep one shared Xh2aDevice + KernelCache per device_id so multiple WeightManagers
// in the same process reuse device file descriptors cleanly.
std::shared_ptr<direct::Xh2aDevice> get_or_open_device(int32_t device_id) {
    static std::mutex mu;
    static std::unordered_map<int32_t, std::weak_ptr<direct::Xh2aDevice>> devices;
    const std::lock_guard<std::mutex> lock(mu);
    if (auto it = devices.find(device_id); it != devices.end()) {
        if (auto sp = it->second.lock()) {
            return sp;
        }
    }
    auto dev = direct::Xh2aDevice::open(device_id);
    devices[device_id] = dev;
    return dev;
}

struct PyTensorInfo {
    direct::LayoutDesc layout;

    std::string name() const {
        return layout.name;
    }
    py::tuple shape() const {
        py::tuple out(layout.shape.size());
        for (size_t i = 0; i < layout.shape.size(); ++i) {
            out[i] = py::int_(layout.shape[i]);
        }
        return out;
    }
    std::string dtype() const {
        return require_numpy_dtype(layout.native_dtype);
    }
    size_t mem_size() const {
        return layout.mem_size;
    }
    int32_t format() const {
        return layout.format;
    }
    bool contiguous() const {
        return layout.contiguous;
    }
};

struct PyDeviceBufferHandle {
    direct::DeviceSlice slice;
};

struct PyDeviceTensor {
    std::shared_ptr<direct::Xh2aDevice> device;
    direct::LayoutDesc layout;
    direct::DeviceSlice slice;

    PyTensorInfo info() const {
        return PyTensorInfo{layout};
    }

    PyDeviceBufferHandle buffer() const {
        return PyDeviceBufferHandle{slice};
    }

    py::array numpy() const {
        if (!device || !slice.valid()) {
            throw StatusError("device tensor is unbound or invalid");
        }
        const std::string dt_str = require_numpy_dtype(layout.native_dtype);
        py::dtype dt(dt_str);
        std::vector<py::ssize_t> dims(layout.shape.begin(), layout.shape.end());
        py::array arr(dt, dims);
        const size_t host_bytes = static_cast<size_t>(arr.nbytes());
        void *host_ptr = arr.mutable_data();

        direct::Xh2aError err;
        {
            py::gil_scoped_release release;
            direct::HostStagingBuffer staging;
            err = direct::LayoutCodec::unpack_device_to_contiguous(
                slice, layout, host_ptr, host_bytes, staging, *device);
        }
        check_ok(err);
        return arr;
    }

    py::array slice_numpy(size_t axis, size_t offset, size_t length) const {
        if (!device || !slice.valid()) {
            throw StatusError("device tensor is unbound or invalid");
        }
        const auto spans = compute_slice_spans(layout, axis, offset, length, slice.size_bytes);
        const std::string dt_str = require_numpy_dtype(layout.native_dtype);
        py::dtype dt(dt_str);
        std::vector<py::ssize_t> dims(layout.shape.begin(), layout.shape.end());
        dims[axis] = static_cast<py::ssize_t>(length);
        py::array arr(dt, dims);
        if (spans.empty()) {
            return arr;
        }
        auto *base_ptr = static_cast<uint8_t *>(arr.mutable_data());
        direct::Xh2aError err;
        {
            py::gil_scoped_release release;
            for (const auto &span : spans) {
                err = device->transfer_d2h(slice.subslice(span.device_offset, span.bytes),
                                           base_ptr + span.host_offset, span.bytes);
                if (!err.ok()) {
                    break;
                }
            }
        }
        check_ok(err);
        return arr;
    }
};

class PyWeightManager {
public:
    explicit PyWeightManager(int32_t device_id = 0)
        : device_(get_or_open_device(device_id)),
          kernel_cache_(std::make_shared<direct::KernelCache>()),
          store_(std::make_shared<direct::WeightStore>(device_, direct::WeightRetentionMode::Strong)),
          fast_mem_(std::make_shared<direct::DirectFastMemOps>(device_, kernel_cache_)) {}

    std::shared_ptr<direct::Xh2aDevice> device() const {
        return device_;
    }
    std::shared_ptr<direct::KernelCache> kernel_cache() const {
        return kernel_cache_;
    }
    std::shared_ptr<direct::WeightStore> store() const {
        return store_;
    }
    std::shared_ptr<direct::DirectFastMemOps> fast_mem() const {
        return fast_mem_;
    }

    size_t installed_count() const {
        return store_ ? store_->installed_count() : 0;
    }
    size_t total_device_bytes() const {
        return store_ ? store_->total_device_bytes() : 0;
    }

    void close() noexcept {
        if (fast_mem_) {
            fast_mem_->release();
        }
        if (store_) {
            store_->clear();
        }
        if (kernel_cache_) {
            kernel_cache_->clear();
        }
    }

    py::dict stats() const {
        py::dict out;
        if (!device_) {
            return out;
        }
        const direct::DeviceStats s = device_->stats();
        out["alloc_count"] = s.alloc_count;
        out["free_count"] = s.free_count;
        out["alloc_bytes"] = s.alloc_bytes;
        out["h2d_count"] = s.h2d_count;
        out["h2d_bytes"] = s.h2d_bytes;
        out["d2h_count"] = s.d2h_count;
        out["d2h_bytes"] = s.d2h_bytes;
        out["group_execute_count"] = s.group_execute_count;
        out["kernel_launch_count"] = s.kernel_launch_count;
        out["group_wait_ns"] = s.group_wait_ns;
        return out;
    }

private:
    std::shared_ptr<direct::Xh2aDevice> device_;
    std::shared_ptr<direct::KernelCache> kernel_cache_;
    std::shared_ptr<direct::WeightStore> store_;
    std::shared_ptr<direct::DirectFastMemOps> fast_mem_;
};

class PyWeightPackage {
public:
    explicit PyWeightPackage(const std::string &manifest_path) {
        const std::filesystem::path p(manifest_path);
        require_file_exists(p);
        package_ = std::make_unique<direct::WeightPackage>(p);
    }

    std::vector<uint64_t> hashes() const {
        if (!package_) {
            return {};
        }
        const auto &all = package_->all_weights();
        std::vector<uint64_t> result;
        result.reserve(all.size());
        for (const auto &[h, entry] : all) {
            (void)entry;
            result.push_back(h);
        }
        return result;
    }

    void install(const std::shared_ptr<PyWeightManager> &manager, const py::object &hashes_obj = py::none()) {
        if (!package_) {
            throw StatusError("WeightPackage is closed");
        }
        if (!manager || !manager->store()) {
            throw std::invalid_argument("invalid WeightManager");
        }
        const auto &all = package_->all_weights();
        std::vector<direct::WeightEntry> entries;
        if (hashes_obj.is_none()) {
            entries.reserve(all.size());
            for (const auto &[h, entry] : all) {
                (void)h;
                if (!manager->store()->contains(entry.hash)) {
                    entries.push_back(entry);
                }
            }
        } else {
            for (py::handle item : hashes_obj) {
                const uint64_t h = parse_hash_obj(item);
                const auto it = all.find(h);
                if (it == all.end()) {
                    throw KeyNotFoundErr("weight hash not found in package");
                }
                if (!manager->store()->contains(h)) {
                    entries.push_back(it->second);
                }
            }
        }
        if (entries.empty()) {
            return;
        }
        std::ranges::sort(entries, {}, &direct::WeightEntry::file_offset);

        const std::filesystem::path bin_path = package_->binary_path();
        require_file_exists(bin_path);
        const size_t file_size = static_cast<size_t>(std::filesystem::file_size(bin_path));
        direct::ReadOnlyFile file(bin_path);
        if (file.get() < 0) {
            throw StatusError(fmt::format("failed to open weight binary: {}", bin_path.string()));
        }
        direct::ReadOnlyMapping mapping(file.get(), file_size);
        if (!mapping.valid()) {
            throw StatusError(fmt::format("failed to mmap weight binary: {}", bin_path.string()));
        }

        const auto bytes = mapping.bytes();
        auto store = manager->store();
        direct::Xh2aError err;
        {
            py::gil_scoped_release release;
            constexpr size_t MAX_SLAB_BYTES = 256ULL * 1024ULL * 1024ULL;
            std::vector<direct::HostWeight> batch;
            size_t batch_bytes = 0;

            auto flush = [&]() -> direct::Xh2aError {
                if (batch.empty()) {
                    return {};
                }
                auto e = store->install_group(batch, 64);
                batch.clear();
                batch_bytes = 0;
                return e;
            };

            for (const auto &entry : entries) {
                const size_t aligned = align_up(entry.size, 64);
                if (!batch.empty() && batch_bytes + aligned > MAX_SLAB_BYTES) {
                    err = flush();
                    if (!err.ok()) {
                        break;
                    }
                }
                batch.push_back(direct::HostWeight{
                    .hash       = entry.hash,
                    .data       = bytes.data() + entry.file_offset,
                    .size_bytes = entry.size,
                });
                batch_bytes += aligned;
            }
            if (err.ok()) {
                err = flush();
            }
        }
        check_ok(err);
    }

    void uninstall(const std::shared_ptr<PyWeightManager> &manager, const py::object &hashes_obj = py::none()) {
        if (!manager || !manager->store()) {
            return;
        }
        std::vector<uint64_t> target;
        if (hashes_obj.is_none()) {
            target = hashes();
        } else {
            for (py::handle item : hashes_obj) {
                target.push_back(parse_hash_obj(item));
            }
        }
        if (!target.empty()) {
            manager->store()->erase_hashes(target);
        }
    }

    void close() noexcept {
        package_.reset();
    }

private:
    std::unique_ptr<direct::WeightPackage> package_;
};

struct PyOption {
    std::shared_ptr<PyWeightManager> weight_manager;
    std::unordered_set<std::string> dummy_tensors;

    explicit PyOption(std::shared_ptr<PyWeightManager> wm = nullptr)
        : weight_manager(wm ? std::move(wm) : std::make_shared<PyWeightManager>(0)) {}

    void set_dummy_tensors(const std::vector<std::string> &names) {
        dummy_tensors.clear();
        for (const auto &n : names) {
            dummy_tensors.insert(n);
        }
    }
};

class PyModel {
public:
    PyModel(const std::string &hmm_path, const PyOption &option)
        : manager_(option.weight_manager ? option.weight_manager : std::make_shared<PyWeightManager>(0)),
          device_(manager_->device()),
          weight_store_(manager_->store()),
          fast_mem_(manager_->fast_mem()) {
        const std::filesystem::path path(hmm_path);
        require_file_exists(path);
        direct::HmmArtifact artifact;
        check_ok(direct::HmmArtifact::parse_file(path, artifact));

        // Upload embedded (non-stripped) weights from the HMM file if any are missing in WeightStore.
        upload_embedded_weights(hmm_path, artifact);

        check_ok(direct::LaunchPlan::prepare(device_, *manager_->kernel_cache(), std::move(artifact), plan_));

        // Allocate workspace arena.
        size_t total_ws_bytes = 0;
        for (size_t ws : plan_->artifact.workspace_sizes) {
            if (ws > 0) {
                total_ws_bytes += align_up(ws, 64);
            }
        }
        if (total_ws_bytes > 0) {
            ws_arena_ = direct::DeviceArena::create(device_, total_ws_bytes, direct::MemoryPool::Ddr);
        }
        workspace_slices_.reserve(plan_->artifact.workspace_sizes.size());
        for (size_t ws : plan_->artifact.workspace_sizes) {
            if (ws > 0) {
                workspace_slices_.push_back(ws_arena_.allocate_slice(ws, 64));
            } else {
                workspace_slices_.emplace_back();
            }
        }

        // Try SPM params first; fall back to DDR params automatically if SPM limit is exceeded.
        direct::Xh2aError inst_err = direct::GraphInstance::instantiate(
            device_, plan_, weight_store_, workspace_slices_, /*use_ddr_params=*/false, instance_);
        if (!inst_err.ok() && (inst_err.reason == direct::ErrorReason::ParamLimitExceeded ||
                               inst_err.reason == direct::ErrorReason::SpmAllocationFailed)) {
            inst_err = direct::GraphInstance::instantiate(
                device_, plan_, weight_store_, workspace_slices_, /*use_ddr_params=*/true, instance_);
        }
        check_ok(inst_err);

        // Allocate input buffers (skip dummy tensors which will be bound via set_dev_input).
        const size_t num_in = plan_->artifact.inputs.size();
        input_slices_.resize(num_in);
        for (size_t i = 0; i < num_in; ++i) {
            const auto &layout = plan_->artifact.inputs[i];
            if (option.dummy_tensors.contains(layout.name)) {
                continue;
            }
            input_slices_[i] = alloc_port_slice(layout);
            check_ok(instance_->bind_input(i, input_slices_[i]));
        }

        // Allocate output buffers.
        const size_t num_out = plan_->artifact.outputs.size();
        output_slices_.resize(num_out);
        for (size_t i = 0; i < num_out; ++i) {
            output_slices_[i] = alloc_port_slice(plan_->artifact.outputs[i]);
            check_ok(instance_->bind_output(i, output_slices_[i]));
        }
    }

    ~PyModel() noexcept {
        close();
    }

    size_t get_num_inputs() const {
        ensure_open();
        return plan_->artifact.inputs.size();
    }
    size_t get_num_outputs() const {
        ensure_open();
        return plan_->artifact.outputs.size();
    }
    std::string get_input_name(size_t idx) const {
        ensure_open();
        return plan_->artifact.inputs.at(idx).name;
    }
    std::string get_output_name(size_t idx) const {
        ensure_open();
        return plan_->artifact.outputs.at(idx).name;
    }

    PyTensorInfo get_input_info_idx(size_t idx) const {
        ensure_open();
        return PyTensorInfo{plan_->artifact.inputs.at(idx)};
    }
    PyTensorInfo get_input_info_name(const std::string &name) const {
        ensure_open();
        return PyTensorInfo{plan_->artifact.inputs.at(resolve_input_index(name))};
    }
    PyTensorInfo get_output_info_idx(size_t idx) const {
        ensure_open();
        return PyTensorInfo{plan_->artifact.outputs.at(idx)};
    }
    PyTensorInfo get_output_info_name(const std::string &name) const {
        ensure_open();
        return PyTensorInfo{plan_->artifact.outputs.at(resolve_output_index(name))};
    }

    void set_input(const std::string &name, py::array arr) {
        ensure_open();
        const size_t idx = resolve_input_index(name);
        const auto &layout = plan_->artifact.inputs[idx];
        if (!input_slices_[idx].valid()) {
            input_slices_[idx] = alloc_port_slice(layout);
            check_ok(instance_->bind_input(idx, input_slices_[idx]));
        }
        // Ensure C-contiguous host buffer.
        py::array contig = py::array::ensure(arr, py::array::c_style);
        if (!contig) {
            throw std::invalid_argument("set_input requires a C-contiguous numpy array");
        }
        const void *src_ptr = contig.data();
        const size_t src_bytes = static_cast<size_t>(contig.nbytes());
        const size_t expected_logical = layout.logical_bytes();
        if (src_bytes != expected_logical && src_bytes != layout.mem_size) {
            throw std::invalid_argument(
                fmt::format("set_input('{}'): byte size mismatch: got {}, expected logical={} or physical={}", name,
                            src_bytes, expected_logical, layout.mem_size));
        }

        direct::Xh2aError err;
        {
            py::gil_scoped_release release;
            if (src_bytes == layout.mem_size && layout.contiguous) {
                err = device_->transfer_h2d(src_ptr, input_slices_[idx], src_bytes);
            } else {
                err = direct::LayoutCodec::pack_contiguous_to_device(
                    src_ptr, src_bytes, layout, input_slices_[idx], staging_, *device_);
            }
        }
        check_ok(err);
    }

    void zero_input(const std::string &name) {
        ensure_open();
        const size_t idx = resolve_input_index(name);
        const auto &layout = plan_->artifact.inputs[idx];
        if (!input_slices_[idx].valid()) {
            input_slices_[idx] = alloc_port_slice(layout);
            check_ok(instance_->bind_input(idx, input_slices_[idx]));
        }
        direct::Xh2aError err;
        {
            py::gil_scoped_release release;
            err = fast_mem_->zero(input_slices_[idx], layout.mem_size);
        }
        check_ok(err);
    }

    void copy_input_slice(const std::string &name, size_t axis, size_t src_offset, size_t dst_offset, size_t length) {
        ensure_open();
        const size_t idx = resolve_input_index(name);
        const auto &layout = plan_->artifact.inputs[idx];
        if (!input_slices_[idx].valid()) {
            throw StatusError(fmt::format("copy_input_slice('{}'): input buffer is unbound", name));
        }
        const auto spans = direct::input_slice_copy_spans(
            layout.shape, layout.byte_strides, layout.elem_bytes, axis, src_offset, dst_offset, length,
            input_slices_[idx].size_bytes);
        if (spans.empty()) {
            return;
        }
        direct::Xh2aError err;
        {
            py::gil_scoped_release release;
            for (const auto &span : spans) {
                err = fast_mem_->copy(input_slices_[idx].subslice(span.source_offset, span.bytes),
                                      input_slices_[idx].subslice(span.destination_offset, span.bytes), span.bytes);
                if (!err.ok()) {
                    break;
                }
            }
        }
        check_ok(err);
    }

    void set_input_slice(const std::string &name, size_t axis, size_t offset, py::array arr) {
        ensure_open();
        const size_t idx = resolve_input_index(name);
        const auto &layout = plan_->artifact.inputs[idx];
        if (!input_slices_[idx].valid()) {
            input_slices_[idx] = alloc_port_slice(layout);
            check_ok(instance_->bind_input(idx, input_slices_[idx]));
        }
        py::array contig = py::array::ensure(arr, py::array::c_style);
        if (!contig) {
            throw std::invalid_argument("set_input_slice requires a C-contiguous numpy array");
        }
        if (static_cast<size_t>(contig.ndim()) != layout.shape.size()) {
            throw std::invalid_argument(fmt::format("set_input_slice('{}'): ndim mismatch", name));
        }
        for (size_t d = 0; d < layout.shape.size(); ++d) {
            if (d != axis && static_cast<int64_t>(contig.shape(static_cast<py::ssize_t>(d))) != layout.shape[d]) {
                throw std::invalid_argument(
                    fmt::format("set_input_slice('{}'): shape mismatch at axis {}", name, d));
            }
        }
        const size_t length = static_cast<size_t>(contig.shape(static_cast<py::ssize_t>(axis)));
        if (static_cast<size_t>(contig.itemsize()) != layout.elem_bytes) {
            throw std::invalid_argument(fmt::format("set_input_slice('{}'): element byte size mismatch", name));
        }
        const auto spans = compute_slice_spans(layout, axis, offset, length, input_slices_[idx].size_bytes);
        if (spans.empty()) {
            return;
        }
        const auto *base_ptr = static_cast<const uint8_t *>(contig.data());
        direct::Xh2aError err;
        {
            py::gil_scoped_release release;
            for (const auto &span : spans) {
                err = device_->transfer_h2d(base_ptr + span.host_offset,
                                            input_slices_[idx].subslice(span.device_offset, span.bytes), span.bytes);
                if (!err.ok()) {
                    break;
                }
            }
        }
        check_ok(err);
    }

    py::array get_output_slice(const std::string &name, size_t axis, size_t offset, size_t length) const {
        ensure_open();
        const size_t idx = resolve_output_index(name);
        const auto &layout = plan_->artifact.outputs[idx];
        if (!output_slices_[idx].valid()) {
            throw StatusError(fmt::format("get_output_slice('{}'): output buffer is unbound", name));
        }
        const auto spans = compute_slice_spans(layout, axis, offset, length, output_slices_[idx].size_bytes);
        const std::string dt_str = require_numpy_dtype(layout.native_dtype);
        py::dtype dt(dt_str);
        std::vector<py::ssize_t> dims(layout.shape.begin(), layout.shape.end());
        dims[axis] = static_cast<py::ssize_t>(length);
        py::array arr(dt, dims);
        if (spans.empty()) {
            return arr;
        }
        auto *base_ptr = static_cast<uint8_t *>(arr.mutable_data());
        direct::Xh2aError err;
        {
            py::gil_scoped_release release;
            for (const auto &span : spans) {
                err = device_->transfer_d2h(output_slices_[idx].subslice(span.device_offset, span.bytes),
                                            base_ptr + span.host_offset, span.bytes);
                if (!err.ok()) {
                    break;
                }
            }
        }
        check_ok(err);
        return arr;
    }

    PyDeviceTensor get_output(const std::string &name) const {
        ensure_open();
        const size_t idx = resolve_output_index(name);
        return PyDeviceTensor{device_, plan_->artifact.outputs[idx], output_slices_[idx]};
    }

    PyDeviceTensor get_dev_input(const std::string &name) {
        ensure_open();
        const size_t idx = resolve_input_index(name);
        if (!input_slices_[idx].valid()) {
            input_slices_[idx] = alloc_port_slice(plan_->artifact.inputs[idx]);
            check_ok(instance_->bind_input(idx, input_slices_[idx]));
        }
        return PyDeviceTensor{device_, plan_->artifact.inputs[idx], input_slices_[idx]};
    }

    PyDeviceTensor get_dev_output(const std::string &name) const {
        return get_output(name);
    }

    void set_dev_input(const std::string &name, const PyDeviceTensor &tensor) {
        ensure_open();
        const size_t idx = resolve_input_index(name);
        const auto &expected = plan_->artifact.inputs[idx];
        if (!tensor.slice.valid()) {
            throw std::invalid_argument(fmt::format("set_dev_input('{}'): source device tensor is invalid", name));
        }
        if (tensor.slice.size_bytes < expected.mem_size) {
            throw std::invalid_argument(fmt::format("set_dev_input('{}'): source buffer too small ({} < {})", name,
                                                    tensor.slice.size_bytes, expected.mem_size));
        }
        input_slices_[idx] = tensor.slice.size_bytes == expected.mem_size
                                 ? tensor.slice
                                 : tensor.slice.subslice(0, expected.mem_size);
        check_ok(instance_->bind_input(idx, input_slices_[idx]));
    }

    void set_dev_output(const std::string &name, const PyDeviceTensor &tensor) {
        ensure_open();
        const size_t idx = resolve_output_index(name);
        const auto &expected = plan_->artifact.outputs[idx];
        if (!tensor.slice.valid()) {
            throw std::invalid_argument(fmt::format("set_dev_output('{}'): target device tensor is invalid", name));
        }
        if (tensor.slice.size_bytes < expected.mem_size) {
            throw std::invalid_argument(fmt::format("set_dev_output('{}'): target buffer too small ({} < {})", name,
                                                    tensor.slice.size_bytes, expected.mem_size));
        }
        output_slices_[idx] = tensor.slice.size_bytes == expected.mem_size
                                  ? tensor.slice
                                  : tensor.slice.subslice(0, expected.mem_size);
        check_ok(instance_->bind_output(idx, output_slices_[idx]));
    }

    void run() {
        ensure_open();
        direct::Xh2aError err;
        {
            py::gil_scoped_release release;
            err = instance_->execute(/*run_round=*/1);
        }
        check_ok(err);
    }

    void sync() {
        ensure_open();
        // GraphInstance::execute() is synchronous on XH2A; nothing pending.
    }

    void close() noexcept {
        instance_.reset();
        input_slices_.clear();
        output_slices_.clear();
        workspace_slices_.clear();
        ws_arena_ = direct::DeviceArena{};
        plan_.reset();
        staging_.release();
    }

private:
    void ensure_open() const {
        if (!instance_ || !plan_) {
            throw StatusError("Model has been closed");
        }
    }

    size_t resolve_input_index(const std::string &name) const {
        const auto it = plan_->input_index.find(name);
        if (it == plan_->input_index.end()) {
            throw KeyNotFoundErr(fmt::format("unknown input tensor: {}", name));
        }
        return it->second;
    }

    size_t resolve_output_index(const std::string &name) const {
        const auto it = plan_->output_index.find(name);
        if (it == plan_->output_index.end()) {
            throw KeyNotFoundErr(fmt::format("unknown output tensor: {}", name));
        }
        return it->second;
    }

    direct::DeviceSlice alloc_port_slice(const direct::LayoutDesc &layout) {
        auto buf = std::make_shared<direct::DeviceBuffer>();
        check_ok(device_->allocate(direct::MemoryPool::Ddr, align_up(layout.mem_size, 64), *buf));
        return direct::DeviceSlice{.owner = std::move(buf), .offset_bytes = 0, .size_bytes = layout.mem_size};
    }

    void upload_embedded_weights(const std::string &hmm_path, const direct::HmmArtifact &artifact) {
        std::vector<direct::WeightRef> missing;
        for (const auto &w : artifact.weights) {
            if (!w.is_stripped && !weight_store_->contains(w.hash)) {
                missing.push_back(w);
            }
        }
        if (missing.empty()) {
            return;
        }
        const std::filesystem::path path(hmm_path);
        const size_t fsize = static_cast<size_t>(std::filesystem::file_size(path));
        direct::ReadOnlyFile file(path);
        if (file.get() < 0) {
            throw StatusError(fmt::format("failed to open HMM for embedded weights: {}", hmm_path));
        }
        direct::ReadOnlyMapping mapping(file.get(), fsize);
        if (!mapping.valid()) {
            throw StatusError(fmt::format("failed to mmap HMM for embedded weights: {}", hmm_path));
        }
        const auto bytes = mapping.bytes();
        std::vector<direct::HostWeight> batch;
        batch.reserve(missing.size());
        for (const auto &w : missing) {
            if (w.file_offset > fsize || w.size_bytes > fsize - w.file_offset) {
                throw StatusError("embedded weight offset out of range in HMM");
            }
            batch.push_back(direct::HostWeight{
                .hash       = w.hash,
                .data       = bytes.data() + w.file_offset,
                .size_bytes = w.size_bytes,
            });
        }
        direct::Xh2aError err;
        {
            py::gil_scoped_release release;
            err = weight_store_->install_group(batch, 64);
        }
        check_ok(err);
    }

    std::shared_ptr<PyWeightManager> manager_;
    std::shared_ptr<direct::Xh2aDevice> device_;
    std::shared_ptr<direct::WeightStore> weight_store_;
    std::shared_ptr<direct::DirectFastMemOps> fast_mem_;
    std::shared_ptr<direct::LaunchPlan> plan_;
    direct::DeviceArena ws_arena_;
    std::vector<direct::DeviceSlice> workspace_slices_;
    std::unique_ptr<direct::GraphInstance> instance_;
    std::vector<direct::DeviceSlice> input_slices_;
    std::vector<direct::DeviceSlice> output_slices_;
    direct::HostStagingBuffer staging_;
};

std::string load_model_info_json(const std::string &hmm_path) {
    const std::filesystem::path path(hmm_path);
    require_file_exists(path);
    direct::HmmArtifact artifact;
    check_ok(direct::HmmArtifact::parse_file(path, artifact));

    nlohmann::json j;
    j["model_name"] = artifact.model_name;
    j["backend"] = artifact.backend_name;
    j["core_num"] = artifact.core_num;
    j["input"] = nlohmann::json::array();
    for (const auto &in : artifact.inputs) {
        j["input"].push_back({
            {"name", in.name},
            {"shape", in.shape},
            {"dtype", fmt::format("{:U}", static_cast<direct::NativeDataType>(in.native_dtype))},
            {"mem_size", in.mem_size},
            {"format", in.format},
        });
    }
    j["output"] = nlohmann::json::array();
    for (const auto &out : artifact.outputs) {
        j["output"].push_back({
            {"name", out.name},
            {"shape", out.shape},
            {"dtype", fmt::format("{:U}", static_cast<direct::NativeDataType>(out.native_dtype))},
            {"mem_size", out.mem_size},
            {"format", out.format},
        });
    }
    return j.dump();
}

} // namespace

PYBIND11_MODULE(_xh2_direct, m) {
    m.doc() = "Direct XH2A NPU runtime (ioctl-based, zero tcim_runtime_lite dependency)";

    g_status_error = PyErr_NewException("_xh2_direct.StatusError", PyExc_RuntimeError, nullptr);
    if (!g_status_error) {
        throw py::error_already_set();
    }
    m.add_object("StatusError", py::reinterpret_steal<py::object>(g_status_error));

    {
        py::tuple mem_bases = py::make_tuple(py::reinterpret_borrow<py::object>(g_status_error),
                                             py::reinterpret_borrow<py::object>(PyExc_MemoryError));
        g_device_memory_error = PyErr_NewException("_xh2_direct.DeviceMemoryError", mem_bases.ptr(), nullptr);
        if (!g_device_memory_error) {
            throw py::error_already_set();
        }
        m.add_object("DeviceMemoryError", py::reinterpret_steal<py::object>(g_device_memory_error));
    }

    {
        py::tuple timeout_bases = py::make_tuple(py::reinterpret_borrow<py::object>(g_status_error),
                                                 py::reinterpret_borrow<py::object>(PyExc_TimeoutError));
        g_device_timeout_error = PyErr_NewException("_xh2_direct.DeviceTimeoutError", timeout_bases.ptr(), nullptr);
        if (!g_device_timeout_error) {
            throw py::error_already_set();
        }
        m.add_object("DeviceTimeoutError", py::reinterpret_steal<py::object>(g_device_timeout_error));
    }

    g_device_lost_error = PyErr_NewException("_xh2_direct.DeviceLostError", g_status_error, nullptr);
    if (!g_device_lost_error) {
        throw py::error_already_set();
    }
    m.add_object("DeviceLostError", py::reinterpret_steal<py::object>(g_device_lost_error));

    py::register_exception_translator([](std::exception_ptr p) {
        try {
            if (p) {
                std::rethrow_exception(p);
            }
        } catch (const direct::Xh2aException &e) {
            PyErr_SetString(select_py_exception(e.error()), e.what());
        } catch (const direct::DeadlineExceeded &e) {
            PyErr_SetString(g_device_timeout_error, e.what());
        } catch (const StatusError &e) {
            PyErr_SetString(g_status_error, e.what());
        } catch (const FileNotFoundErr &e) {
            PyErr_SetString(PyExc_FileNotFoundError, e.what());
        } catch (const KeyNotFoundErr &e) {
            PyErr_SetString(PyExc_KeyError, e.what());
        }
    });

    py::class_<PyTensorInfo>(m, "TensorInfo")
        .def_property_readonly("name", &PyTensorInfo::name)
        .def_property_readonly("shape", &PyTensorInfo::shape)
        .def_property_readonly("dtype", &PyTensorInfo::dtype)
        .def_property_readonly("mem_size", &PyTensorInfo::mem_size)
        .def_property_readonly("format", &PyTensorInfo::format)
        .def_property_readonly("contiguous", &PyTensorInfo::contiguous);

    py::class_<PyDeviceBufferHandle>(m, "DeviceBuffer")
        .def_property_readonly("size_bytes", [](const PyDeviceBufferHandle &b) { return b.slice.size_bytes; });

    py::class_<PyDeviceTensor>(m, "DeviceTensor")
        .def(py::init([](const PyTensorInfo &info, const PyDeviceBufferHandle &buf) {
            if (!buf.slice.valid() || !buf.slice.owner) {
                throw StatusError("cannot alias invalid device buffer");
            }
            return PyDeviceTensor{buf.slice.owner->device(), info.layout, buf.slice};
        }))
        .def_property_readonly("info", &PyDeviceTensor::info)
        .def("buffer", &PyDeviceTensor::buffer)
        .def("numpy", &PyDeviceTensor::numpy)
        .def("slice_numpy", &PyDeviceTensor::slice_numpy, py::arg("axis"), py::arg("offset"), py::arg("length"));

    py::class_<PyWeightManager, std::shared_ptr<PyWeightManager>>(m, "WeightManager")
        .def(py::init<int32_t>(), py::arg("device_id") = 0)
        .def_property_readonly("installed_count", &PyWeightManager::installed_count)
        .def_property_readonly("total_device_bytes", &PyWeightManager::total_device_bytes)
        .def("stats", &PyWeightManager::stats)
        .def("close", &PyWeightManager::close)
        .def("uninstall", &PyWeightManager::close);

    py::class_<PyWeightPackage>(m, "WeightPackage")
        .def(py::init<const std::string &>(), py::arg("manifest_path"))
        .def_property_readonly("hashes", &PyWeightPackage::hashes)
        .def("install", &PyWeightPackage::install, py::arg("weight_manager"), py::arg("hashes") = py::none())
        .def("uninstall", &PyWeightPackage::uninstall, py::arg("weight_manager"), py::arg("hashes") = py::none())
        .def("close", &PyWeightPackage::close)
        .def("__enter__", [](PyWeightPackage &self) -> PyWeightPackage & { return self; })
        .def("__exit__", [](PyWeightPackage &self, py::object, py::object, py::object) { self.close(); });

    py::class_<PyOption>(m, "Option")
        .def(py::init<std::shared_ptr<PyWeightManager>>(), py::arg("weight_manager") = nullptr)
        .def("set_dummy_tensors", &PyOption::set_dummy_tensors, py::arg("names"));

    py::class_<PyModel>(m, "Model")
        .def("get_num_inputs", &PyModel::get_num_inputs)
        .def("get_num_outputs", &PyModel::get_num_outputs)
        .def("get_input_name", &PyModel::get_input_name)
        .def("get_output_name", &PyModel::get_output_name)
        .def("get_input_info", &PyModel::get_input_info_idx)
        .def("get_input_info", &PyModel::get_input_info_name)
        .def("get_output_info", &PyModel::get_output_info_idx)
        .def("get_output_info", &PyModel::get_output_info_name)
        .def("set_input", &PyModel::set_input)
        .def("zero_input", &PyModel::zero_input, py::arg("name"))
        .def("copy_input_slice", &PyModel::copy_input_slice, py::arg("name"), py::arg("axis"), py::arg("src_offset"),
             py::arg("dst_offset"), py::arg("length"))
        .def("set_input_slice", &PyModel::set_input_slice, py::arg("name"), py::arg("axis"), py::arg("offset"),
             py::arg("array"))
        .def("get_output_slice", &PyModel::get_output_slice, py::arg("name"), py::arg("axis"), py::arg("offset"),
             py::arg("length"))
        .def("get_output", &PyModel::get_output)
        .def("get_dev_input", &PyModel::get_dev_input)
        .def("get_dev_output", &PyModel::get_dev_output)
        .def("set_dev_input", &PyModel::set_dev_input)
        .def("set_dev_output", &PyModel::set_dev_output)
        .def("run", &PyModel::run)
        .def("sync", &PyModel::sync)
        .def("close", &PyModel::close)
        .def("uninstall", &PyModel::close);

    m.def(
        "load",
        [](const std::string &path, const std::optional<PyOption> &option) {
            return std::make_unique<PyModel>(path, option.value_or(PyOption{}));
        },
        py::arg("path"),
        py::arg("option") = std::nullopt);

    m.def("load_model_info", &load_model_info_json, py::arg("path"));
    m.def("is_device_present", &direct::Xh2aDevice::is_device_present, py::arg("device_id") = 0);
}
