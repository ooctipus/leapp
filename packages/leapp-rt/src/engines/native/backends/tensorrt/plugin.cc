// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Native TensorRT engine backend for bundle nodes with backend `trt`.
//
// Each node deserializes its engine once; peers share it and own an execution
// context, a stream (unless the session supplies one) and their buffers. The
// engine's I/O tensors must match the declared ports by name, direction, dtype
// and rank, which is checked when the session opens.
//
// - Shape inputs (TensorRT's isShapeInferenceIO) are read on the host, so
//   integer shape inputs of any rank work.
// - Each call selects the first optimization profile that accepts its input
//   shapes and shape values, keeping the current profile when it still fits.
// - Outputs whose shape TensorRT only knows after execution use an
//   IOutputAllocator. Results not written to a supplied destination are lent
//   through forwarded_output() until release_outputs(), without copies.
// - Fixed bindings use the prepared path and bind the engine's buffers
//   directly; misaligned or host inputs are staged on the device.

#include <NvInferRuntime.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "leapp/native/export.h"

namespace leapp_tensorrt {

namespace {

namespace native = lrt::native;
using lrt::DataType;
using lrt::ErrorCode;
using lrt::Status;
using nvinfer1::Dims;
using nvinfer1::OptProfileSelector;
using nvinfer1::TensorIOMode;

// setTensorAddress requires 256-byte aligned I/O addresses.
constexpr size_t kAlignment = 256;

[[noreturn]] void fail(ErrorCode code, const char* phase, std::string message) {
  throw native::BackendError({code, phase, std::move(message)});
}

void cuda(cudaError_t result, const char* what) {
  if (result != cudaSuccess) {
    fail(ErrorCode::kInternal, "cuda",
         std::string(what) + ": " + cudaGetErrorString(result));
  }
}

// TensorRT reports API failures through the logger on the calling thread. It
// keeps the first logger registered in the process, so one is never destroyed.
class Logger final : public nvinfer1::ILogger {
 public:
  void log(Severity severity,
           nvinfer1::AsciiChar const* message) noexcept override {
    if (severity <= Severity::kERROR) {
      try {
        last() = message;
      } catch (...) {
      }
    } else if (severity == Severity::kWARNING) {
      std::fprintf(stderr, "[leapp-rt TensorRT] %s\n", message);
    }
  }

  static std::string take() { return std::exchange(last(), {}); }

  static Logger& instance() {
    static auto* logger = new Logger;
    return *logger;
  }

 private:
  static std::string& last() {
    thread_local std::string value;
    return value;
  }
};

[[noreturn]] void trt_fail(const char* phase, std::string what,
                           ErrorCode code = ErrorCode::kInternal) {
  auto detail = Logger::take();
  if (!detail.empty()) {
    what += ": " + detail;
  }
  fail(code, phase, std::move(what));
}

std::string format(std::span<const int64_t> dims) {
  std::string text = "[";
  for (size_t i = 0; i < dims.size(); ++i) {
    text += (i ? ", " : "") + std::to_string(dims[i]);
  }
  return text + "]";
}

std::span<const int64_t> span(const Dims& dims) {
  return {dims.d, static_cast<size_t>(std::max<int32_t>(dims.nbDims, 0))};
}

Dims dims(std::span<const int64_t> shape) {
  Dims result{};
  if (shape.size() > static_cast<size_t>(Dims::MAX_DIMS)) {
    fail(ErrorCode::kUnsupported, "execute",
         "TensorRT supports at most 8 dimensions");
  }
  result.nbDims = static_cast<int32_t>(shape.size());
  std::copy(shape.begin(), shape.end(), result.d);
  return result;
}

std::optional<DataType> data_type(nvinfer1::DataType type) {
  using T = nvinfer1::DataType;
  switch (type) {
    case T::kFLOAT:
      return DataType::kFloat32;
    case T::kHALF:
      return DataType::kFloat16;
    case T::kBF16:
      return DataType::kBfloat16;
    case T::kINT8:
      return DataType::kInt8;
    case T::kINT32:
      return DataType::kInt32;
    case T::kINT64:
      return DataType::kInt64;
    case T::kBOOL:
      return DataType::kBool;
    case T::kUINT8:
      return DataType::kUint8;
    default:
      return std::nullopt;
  }
}

class DeviceGuard {
 public:
  explicit DeviceGuard(int device) {
    cuda(cudaGetDevice(&previous_), "query CUDA device");
    if (previous_ != device) {
      cuda(cudaSetDevice(device), "select CUDA device");
    }
  }

  ~DeviceGuard() { cudaSetDevice(previous_); }

  DeviceGuard(const DeviceGuard&) = delete;
  DeviceGuard& operator=(const DeviceGuard&) = delete;

 private:
  int previous_ = 0;
};

// Growable allocation reused across calls; cudaMalloc and cudaMallocHost
// return addresses aligned beyond kAlignment.
template <bool Host>
class Buffer {
 public:
  Buffer() = default;
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;

  ~Buffer() { release(); }

  void* reserve(size_t bytes) {
    bytes = std::max<size_t>(bytes, 1);
    if (bytes > capacity_) {
      release();
      if constexpr (Host) {
        cuda(cudaMallocHost(&data_, bytes), "allocate pinned host buffer");
      } else {
        cuda(cudaMalloc(&data_, bytes), "allocate TensorRT buffer");
      }
      capacity_ = bytes;
    }
    return data_;
  }

  void* data() const noexcept { return data_; }

 private:
  void release() noexcept {
    if (data_) {
      if constexpr (Host) {
        cudaFreeHost(data_);
      } else {
        cudaFree(data_);
      }
    }
    data_ = nullptr;
    capacity_ = 0;
  }

  void* data_ = nullptr;
  size_t capacity_ = 0;
};

using DeviceBuffer = Buffer<false>;
using HostBuffer = Buffer<true>;

struct Port {
  std::string name;
  DataType dtype;
  std::vector<int64_t> declared;
  bool shape_input = false;
};

// Immutable after loading and shared by peers.
struct Engine {
  std::unique_ptr<nvinfer1::IRuntime> runtime;
  std::unique_ptr<nvinfer1::ICudaEngine> engine;
  int device = 0;
  cudaStream_t stream = nullptr;
  std::vector<Port> inputs, outputs;
  int profiles = 1;

  ~Engine() {
    cudaSetDevice(device);
    engine.reset();
    runtime.reset();
  }
};

std::vector<Port> describe(const nvinfer1::ICudaEngine& engine,
                           std::span<const native::PortSpec> specs,
                           TensorIOMode mode) {
  const char* direction = mode == TensorIOMode::kINPUT ? "input" : "output";
  std::vector<Port> ports;
  for (const auto& spec : specs) {
    const char* name = spec.name.c_str();
    const auto fault = [&](ErrorCode code, const std::string& message) {
      fail(code, "load",
           std::string(direction) + " " + spec.name + ": " + message);
    };
    if (engine.getTensorIOMode(name) != mode) {
      fault(ErrorCode::kInvalidArgument,
            std::string("the TensorRT engine has no ") + direction +
                " with this name");
    }
    const auto type = data_type(engine.getTensorDataType(name));
    if (!type) {
      fault(ErrorCode::kUnsupported, "unsupported TensorRT dtype");
    }
    if (*type != spec.dtype) {
      fault(ErrorCode::kInvalidArgument,
            "the engine dtype differs from the declared dtype");
    }
    for (int profile = 0; profile < engine.getNbOptimizationProfiles();
         ++profile) {
      if (engine.getTensorFormat(name, profile) !=
          nvinfer1::TensorFormat::kLINEAR) {
        fault(ErrorCode::kUnsupported,
              "vectorized TensorRT I/O formats are unsupported; build the "
              "engine with linear I/O formats");
      }
    }
    const auto shape = engine.getTensorShape(name);
    const auto actual = span(shape);
    bool compatible = actual.size() == spec.shape.size();
    for (size_t i = 0; compatible && i < actual.size(); ++i) {
      compatible =
          actual[i] < 0 || spec.shape[i] < 0 || actual[i] == spec.shape[i];
    }
    if (!compatible) {
      fault(ErrorCode::kInvalidArgument,
            "engine shape " + format(actual) +
                " does not match the declared shape " + format(spec.shape));
    }
    const bool shape_input =
        mode == TensorIOMode::kINPUT && engine.isShapeInferenceIO(name);
    if (!shape_input &&
        engine.getTensorLocation(name) == nvinfer1::TensorLocation::kHOST) {
      fault(ErrorCode::kUnsupported,
            "host-resident engine tensors are "
            "supported only for shape inputs");
    }
    ports.push_back({spec.name, spec.dtype, spec.shape, shape_input});
  }
  return ports;
}

std::shared_ptr<const Engine> load_engine(const native::LoadContext& context) {
  if (context.device < 0) {
    fail(ErrorCode::kUnsupported, "load",
         "TensorRT engines require CUDA execution");
  }
  auto engine = std::make_shared<Engine>();
  engine->device = context.device;
  engine->stream = static_cast<cudaStream_t>(context.cuda_stream);
  DeviceGuard guard(context.device);
  const std::string path(context.model_path);
  std::ifstream file(path, std::ios::binary);
  if (!file) {
    fail(ErrorCode::kNotFound, "load", "open TensorRT engine " + path);
  }
  const std::vector<char> blob((std::istreambuf_iterator<char>(file)), {});
  engine->runtime.reset(nvinfer1::createInferRuntime(Logger::instance()));
  if (!engine->runtime) {
    trt_fail("load", "create the TensorRT runtime");
  }
  engine->engine.reset(
      engine->runtime->deserializeCudaEngine(blob.data(), blob.size()));
  if (!engine->engine) {
    trt_fail("load",
             "deserialize TensorRT engine " + path +
                 "; build it with the loaded TensorRT version on this GPU",
             ErrorCode::kInvalidArgument);
  }
  const auto& trt = *engine->engine;
  const auto declared = context.inputs.size() + context.outputs.size();
  if (static_cast<size_t>(trt.getNbIOTensors()) != declared) {
    std::string names;
    for (int i = 0; i < trt.getNbIOTensors(); ++i) {
      names += std::string(i ? ", " : "") + trt.getIOTensorName(i);
    }
    fail(ErrorCode::kInvalidArgument, "load",
         "TensorRT engine I/O tensors (" + names +
             ") do not match the node's " + std::to_string(declared) +
             " declared ports");
  }
  engine->inputs = describe(trt, context.inputs, TensorIOMode::kINPUT);
  engine->outputs = describe(trt, context.outputs, TensorIOMode::kOUTPUT);
  engine->profiles = trt.getNbOptimizationProfiles();
  return engine;
}

// Collects a data-dependent output, preferring a supplied destination.
class OutputAllocator final : public nvinfer1::IOutputAllocator {
 public:
  void reset(void* fixed, size_t bytes) {
    fixed_ = fixed;
    fixed_bytes_ = bytes;
    address_ = nullptr;
    shape_.clear();
  }

  void* reallocateOutputAsync(char const*, void*, uint64_t size, uint64_t,
                              cudaStream_t) noexcept override {
    if (fixed_) {
      address_ = size <= fixed_bytes_ ? fixed_ : nullptr;
    } else {
      try {
        address_ = owned_.reserve(size);
      } catch (...) {
        address_ = nullptr;
      }
    }
    return address_;
  }

  void notifyShape(char const*, Dims const& dims) noexcept override {
    try {
      const auto values = span(dims);
      shape_.assign(values.begin(), values.end());
    } catch (...) {
      shape_.clear();
    }
  }

  void* address() const noexcept { return address_; }

  const std::vector<int64_t>& shape() const noexcept { return shape_; }

 private:
  void* fixed_ = nullptr;
  size_t fixed_bytes_ = 0;
  void* address_ = nullptr;
  DeviceBuffer owned_;
  std::vector<int64_t> shape_;
};

// A result lent until release_outputs(); `descriptor.shape` points at `shape`.
struct Lent {
  std::vector<int64_t> shape;
  DLTensor descriptor{};
};

// A descriptor with owned shape metadata, kept for prepared bindings.
struct Fixed {
  std::vector<int64_t> shape;
  DLTensor descriptor{};
};

size_t volume(std::span<const int64_t> shape) {
  size_t result = 1;
  for (auto dim : shape) {
    result *= static_cast<size_t>(dim);
  }
  return result;
}

size_t element_size(DataType dtype) { return native::dl_type(dtype).bits / 8; }

bool on_host(const DLTensor& tensor) {
  return tensor.device.device_type == kDLCPU ||
         tensor.device.device_type == kDLCUDAHost;
}

class Plugin final : public native::BackendPlugin {
 public:
  explicit Plugin(std::shared_ptr<const Engine> engine)
      : engine_(std::move(engine)),
        host_(engine_->inputs.size()),
        staged_(engine_->inputs.size()),
        owned_(engine_->outputs.size()),
        allocators_(engine_->outputs.size()),
        lent_(engine_->outputs.size()),
        output_shapes_(engine_->outputs.size()),
        output_addresses_(engine_->outputs.size()),
        data_dependent_(engine_->outputs.size()) {
    DeviceGuard guard(engine_->device);
    context_.reset(engine_->engine->createExecutionContext());
    if (!context_) {
      trt_fail("load", "create a TensorRT execution context");
    }
    stream_ = engine_->stream;
    if (!stream_) {
      cuda(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking),
           "create TensorRT stream");
      owned_stream_ = true;
    }
  }

  ~Plugin() override {
    cudaSetDevice(engine_->device);
    // The context references the allocators and must go first.
    context_.reset();
    if (owned_stream_) {
      cudaStreamDestroy(stream_);
    }
  }

  Status new_session(std::unique_ptr<BackendPlugin>* peer) const override {
    *peer = std::make_unique<Plugin>(engine_);
    return {};
  }

  // The engine is immutable; each peer owns its execution context.
  bool needs_guard() const noexcept override { return false; }

  bool can_prepare() const noexcept override { return true; }

  bool is_prepared() const noexcept override { return prepared_; }

  size_t input_alignment() const noexcept override { return kAlignment; }

  size_t output_alignment() const noexcept override { return kAlignment; }

  Status prepare(std::span<const native::BorrowedTensor> inputs,
                 std::span<const native::WritableTensor> outputs) override {
    fixed_inputs_ = keep(inputs);
    fixed_outputs_ = keep(outputs);
    prepared_ = true;
    return {};
  }

  Status run(std::span<const native::NamedTensor> inputs,
             std::span<const native::InputRoute> routes,
             std::span<const native::OutputBinding> outputs) override {
    std::vector<const DLTensor*> in;
    for (const auto& fixed : fixed_inputs_) {
      in.push_back(&fixed.descriptor);
    }
    for (const auto& route : routes) {
      in.at(route.position) = &inputs[route.boundary].tensor.descriptor();
    }
    std::vector<const DLTensor*> targets;
    for (const auto& fixed : fixed_outputs_) {
      targets.push_back(&fixed.descriptor);
    }
    for (const auto& binding : outputs) {
      targets.at(binding.position) = &binding.tensor.descriptor();
    }
    DeviceGuard guard(engine_->device);
    execute(in, targets);
    return {};
  }

  std::optional<native::BorrowedTensor> forwarded_output(
      size_t position) const noexcept override {
    if (position >= lent_.size() || !lent_[position]) {
      return std::nullopt;
    }
    return native::BorrowedTensor(lent_[position]->descriptor);
  }

  void release_outputs() noexcept override {
    for (auto& value : lent_) {
      value.reset();
    }
  }

  Status run_dynamic(std::span<const native::BorrowedTensor> inputs,
                     std::span<const native::OutputBinding> outputs,
                     native::Transfers&,
                     native::DynamicOutputs* result) override {
    std::vector<const DLTensor*> in;
    for (const auto& input : inputs) {
      in.push_back(&input.descriptor());
    }
    std::vector<const DLTensor*> targets(engine_->outputs.size());
    for (const auto& binding : outputs) {
      targets.at(binding.position) = &binding.tensor.descriptor();
    }
    DeviceGuard guard(engine_->device);
    execute(in, targets);
    // Supplied outputs were written; the others are lent.
    *result = native::DynamicOutputs(engine_->outputs.size());
    return {};
  }

 private:
  template <typename Tensor>
  static std::vector<Fixed> keep(std::span<const Tensor> tensors) {
    std::vector<Fixed> result(tensors.size());
    for (size_t i = 0; i < tensors.size(); ++i) {
      const auto shape = tensors[i].shape();
      result[i].shape.assign(shape.begin(), shape.end());
      result[i].descriptor = tensors[i].descriptor();
      result[i].descriptor.shape = result[i].shape.data();
    }
    return result;
  }

  void execute(std::span<const DLTensor* const> inputs,
               std::span<const DLTensor* const> targets) {
    release_outputs();
    bind_inputs(inputs);
    bind_outputs(targets);
    if (!context_->enqueueV3(stream_)) {
      trt_fail("execute", "enqueue the TensorRT engine");
    }
    cuda(cudaStreamSynchronize(stream_), "synchronize TensorRT execution");
    collect(targets);
  }

  void bind_inputs(std::span<const DLTensor* const> inputs) {
    const auto& ports = engine_->inputs;
    if (inputs.size() != ports.size()) {
      fail(ErrorCode::kInternal, "execute", "input count mismatch");
    }
    // Shape inputs are read on the host, including for profile selection.
    bool copied = false;
    for (size_t i = 0; i < ports.size(); ++i) {
      if (!ports[i].shape_input) {
        continue;
      }
      const native::BorrowedTensor tensor(*inputs[i]);
      const auto bytes = tensor.bytes();
      auto* host = host_[i].reserve(bytes);
      if (on_host(*inputs[i])) {
        std::memcpy(host, tensor.data(), bytes);
      } else {
        cuda(cudaMemcpyAsync(host, tensor.data(), bytes, cudaMemcpyDeviceToHost,
                             stream_),
             "copy shape input to the host");
        copied = true;
      }
    }
    if (copied) {
      cuda(cudaStreamSynchronize(stream_), "read shape inputs");
    }
    select_profile(inputs);
    for (size_t i = 0; i < ports.size(); ++i) {
      const char* name = ports[i].name.c_str();
      const native::BorrowedTensor tensor(*inputs[i]);
      if (!context_->setInputShape(name, dims(tensor.shape()))) {
        trt_fail("execute",
                 "set input " + ports[i].name + " to shape " +
                     format(tensor.shape()),
                 ErrorCode::kInvalidArgument);
      }
      const void* address = tensor.data();
      if (ports[i].shape_input) {
        address = host_[i].data();
      } else if (on_host(*inputs[i]) ||
                 reinterpret_cast<uintptr_t>(address) % kAlignment ||
                 !address) {
        const auto bytes = tensor.bytes();
        auto* staged = staged_[i].reserve(bytes);
        if (bytes) {
          cuda(cudaMemcpyAsync(staged, address, bytes, cudaMemcpyDefault,
                               stream_),
               "stage TensorRT input");
        }
        address = staged;
      }
      if (!context_->setInputTensorAddress(name, address)) {
        trt_fail("execute", "bind input " + ports[i].name);
      }
    }
  }

  // Keep the current profile while it fits; otherwise take the first that does.
  void select_profile(std::span<const DLTensor* const> inputs) {
    if (fits(profile_, inputs)) {
      return;
    }
    for (int profile = 0; profile < engine_->profiles; ++profile) {
      if (profile != profile_ && fits(profile, inputs)) {
        if (!context_->setOptimizationProfileAsync(profile, stream_)) {
          trt_fail("execute", "select TensorRT optimization profile " +
                                  std::to_string(profile));
        }
        profile_ = profile;
        return;
      }
    }
    std::string shapes;
    for (size_t i = 0; i < inputs.size(); ++i) {
      shapes += (i ? ", " : "") + engine_->inputs[i].name + " " +
                format(native::BorrowedTensor(*inputs[i]).shape());
      if (engine_->inputs[i].shape_input) {
        shapes += " = " + format(values(i, *inputs[i]));
      }
    }
    fail(ErrorCode::kInvalidArgument, "execute",
         "inputs fit no TensorRT optimization profile: " + shapes);
  }

  std::vector<int64_t> values(size_t input, const DLTensor& tensor) const {
    const auto count = volume(native::BorrowedTensor(tensor).shape());
    std::vector<int64_t> result(count);
    const auto* host = host_[input].data();
    for (size_t k = 0; k < count; ++k) {
      result[k] = engine_->inputs[input].dtype == DataType::kInt64
                      ? static_cast<const int64_t*>(host)[k]
                      : static_cast<const int32_t*>(host)[k];
    }
    return result;
  }

  bool fits(int profile, std::span<const DLTensor* const> inputs) const {
    const auto& trt = *engine_->engine;
    for (size_t i = 0; i < inputs.size(); ++i) {
      const char* name = engine_->inputs[i].name.c_str();
      if (engine_->inputs[i].shape_input) {
        const auto actual = values(i, *inputs[i]);
        const auto* min = trt.getProfileTensorValuesV2(
            name, profile, OptProfileSelector::kMIN);
        const auto* max = trt.getProfileTensorValuesV2(
            name, profile, OptProfileSelector::kMAX);
        if (min && max) {
          for (size_t k = 0; k < actual.size(); ++k) {
            if (actual[k] < min[k] || actual[k] > max[k]) {
              return false;
            }
          }
          continue;
        }
#if NV_TENSORRT_MAJOR < 11
        // TensorRT 10 profiles built with int32 shape values report them here
        // instead; TensorRT 11 removed this query.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
        const auto* min32 =
            trt.getProfileTensorValues(name, profile, OptProfileSelector::kMIN);
        const auto* max32 =
            trt.getProfileTensorValues(name, profile, OptProfileSelector::kMAX);
#pragma GCC diagnostic pop
        if (min32 && max32) {
          for (size_t k = 0; k < actual.size(); ++k) {
            if (actual[k] < min32[k] || actual[k] > max32[k]) {
              return false;
            }
          }
        }
#endif
        continue;
      }
      const auto shape = native::BorrowedTensor(*inputs[i]).shape();
      const auto min =
          trt.getProfileShape(name, profile, OptProfileSelector::kMIN);
      const auto max =
          trt.getProfileShape(name, profile, OptProfileSelector::kMAX);
      if (min.nbDims != static_cast<int32_t>(shape.size()) ||
          max.nbDims != min.nbDims) {
        continue;
      }
      for (size_t d = 0; d < shape.size(); ++d) {
        if (shape[d] < min.d[d] || shape[d] > max.d[d]) {
          return false;
        }
      }
    }
    return true;
  }

  void bind_outputs(std::span<const DLTensor* const> targets) {
    for (size_t i = 0; i < engine_->outputs.size(); ++i) {
      const auto& port = engine_->outputs[i];
      const char* name = port.name.c_str();
      const auto shape = context_->getTensorShape(name);
      if (shape.nbDims < 0) {
        trt_fail("execute", "infer the shape of output " + port.name,
                 ErrorCode::kInvalidArgument);
      }
      const auto inferred = span(shape);
      data_dependent_[i] = std::any_of(inferred.begin(), inferred.end(),
                                       [](int64_t dim) { return dim < 0; });
      void* address = nullptr;
      size_t capacity = 0;
      if (targets[i]) {
        const native::WritableTensor target(*targets[i]);
        address = target.data();
        capacity = target.bytes();
        if (!data_dependent_[i]) {
          const auto expected = target.shape();
          if (!std::equal(inferred.begin(), inferred.end(), expected.begin(),
                          expected.end())) {
            fail(ErrorCode::kInvalidArgument, "execute",
                 "output " + port.name + " has shape " + format(inferred) +
                     ", but its destination has shape " + format(expected));
          }
        }
      }
      if (data_dependent_[i]) {
        allocators_[i].reset(address, capacity);
        if (!context_->setOutputAllocator(name, &allocators_[i]) ||
            !context_->setTensorAddress(name, address)) {
          trt_fail("execute", "bind output " + port.name);
        }
        continue;
      }
      check_declared(i, inferred);
      if (!targets[i]) {
        address =
            owned_[i].reserve(volume(inferred) * element_size(port.dtype));
      }
      output_shapes_[i].assign(inferred.begin(), inferred.end());
      output_addresses_[i] = address;
      if (!context_->setOutputAllocator(name, nullptr) ||
          !context_->setTensorAddress(name, address)) {
        trt_fail("execute", "bind output " + port.name);
      }
    }
  }

  void check_declared(size_t output, std::span<const int64_t> shape) const {
    const auto& declared = engine_->outputs[output].declared;
    bool matches = declared.size() == shape.size();
    for (size_t d = 0; matches && d < shape.size(); ++d) {
      matches = declared[d] < 0 || declared[d] == shape[d];
    }
    if (!matches) {
      fail(ErrorCode::kInvalidArgument, "execute",
           "output " + engine_->outputs[output].name + " has shape " +
               format(shape) + ", but the node declares " + format(declared));
    }
  }

  void collect(std::span<const DLTensor* const> targets) {
    for (size_t i = 0; i < engine_->outputs.size(); ++i) {
      const auto& port = engine_->outputs[i];
      if (data_dependent_[i]) {
        const auto& shape = allocators_[i].shape();
        if (!allocators_[i].address()) {
          fail(ErrorCode::kInternal, "execute",
               "TensorRT did not produce output " + port.name);
        }
        check_declared(i, shape);
        if (targets[i]) {
          const auto expected = native::WritableTensor(*targets[i]).shape();
          if (!std::equal(shape.begin(), shape.end(), expected.begin(),
                          expected.end())) {
            fail(ErrorCode::kInvalidArgument, "execute",
                 "output " + port.name + " has shape " + format(shape) +
                     ", but its destination has shape " + format(expected));
          }
        }
        output_shapes_[i] = shape;
        output_addresses_[i] = allocators_[i].address();
      }
      if (targets[i]) {
        continue;
      }
      auto& lent = lent_[i].emplace();
      lent.shape = output_shapes_[i];
      lent.descriptor.data = output_addresses_[i];
      lent.descriptor.device = {kDLCUDA, engine_->device};
      lent.descriptor.ndim = static_cast<int32_t>(lent.shape.size());
      lent.descriptor.dtype = native::dl_type(port.dtype);
      lent.descriptor.shape = lent.shape.data();
    }
  }

  std::shared_ptr<const Engine> engine_;
  std::unique_ptr<nvinfer1::IExecutionContext> context_;
  cudaStream_t stream_ = nullptr;
  bool owned_stream_ = false;
  int profile_ = 0;
  std::vector<HostBuffer> host_;
  std::vector<DeviceBuffer> staged_;
  std::vector<DeviceBuffer> owned_;
  std::vector<OutputAllocator> allocators_;
  std::vector<std::optional<Lent>> lent_;
  std::vector<std::vector<int64_t>> output_shapes_;
  std::vector<void*> output_addresses_;
  std::vector<bool> data_dependent_;
  std::vector<Fixed> fixed_inputs_, fixed_outputs_;
  bool prepared_ = false;
};

Status load(const native::LoadContext& context,
            std::unique_ptr<native::BackendPlugin>* output) {
  *output = std::make_unique<Plugin>(load_engine(context));
  return {};
}

}  // namespace

}  // namespace leapp_tensorrt

LEAPP_NATIVE_BACKEND(tensorrt, leapp_tensorrt::load)
