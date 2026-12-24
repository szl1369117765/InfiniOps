#pragma once
#include <cstdlib>
#include <cstring>
#include "base/per_channel_quant_i8.h"
#include "base/fm9g_panel_config.h"
#include "native/cuda/hygon/dynamic_int8_quant.cuh"
#include "quantize_fixed.cuh"
#include "quant_scale.cuh"
#include "quant_half_inverse.cuh"

namespace infini::ops {

template <>
class Operator<PerChannelQuantI8, Device::Type::kHygon>
    : public PerChannelQuantI8 {
 public:
  using PerChannelQuantI8::PerChannelQuantI8;
  Operator(const Config& config, Tensor x, Tensor packed, Tensor scale)
      : PerChannelQuantI8(x, packed, scale),
        interleaved_(dynamic_cast<const FM9GInterleavedConfig*>(&config) != nullptr) {}
  bool capture_safe() const override { return true; }
  static bool supports(Tensor x, Tensor packed, Tensor scale) {
    return x.device().type() == Device::Type::kHygon &&
           packed.device() == x.device() && scale.device() == x.device() &&
           x.ndim() == 2 && x.size(1) > 0 &&
           (x.dtype() == DataType::kBFloat16 ||
            x.dtype() == DataType::kFloat32 ||
            x.dtype() == DataType::kFloat16) &&
           packed.dtype() == DataType::kInt8 &&
           scale.dtype() == DataType::kFloat32 && packed.shape() == x.shape() &&
           scale.shape() == Tensor::Shape{x.size(0), 1} && x.IsContiguous() &&
           packed.IsContiguous() && scale.IsContiguous();
  }
  void operator()(Tensor x, Tensor packed, Tensor scale) const override {
    if (!supports(x, packed, scale))
      throw std::invalid_argument("Unsupported Hygon INT8 quantization");
    if (!x.size(0)) return;
    using namespace hygon_dynamic_int8;
    if (interleaved_) {
      if (x.size(0) != 16 || x.dtype() != DataType::kBFloat16 ||
          (x.size(1) != 8192 && x.size(1) != 3696) ||
          (reinterpret_cast<uintptr_t>(x.data()) & 7u) ||
          (reinterpret_cast<uintptr_t>(packed.data()) & 15u))
        throw std::invalid_argument("Unexpected FM9G tiled activation");
      auto stream = static_cast<cudaStream_t>(stream_);
      auto in = static_cast<const __nv_bfloat16*>(x.data());
      auto out = static_cast<int8_t*>(packed.data());
      auto factors = static_cast<float*>(scale.data());
      if (x.size(1) == 8192)
        QuantizePackedReplay<__nv_bfloat16,8192,512,true,true,true>
            <<<16,512,0,stream>>>(in,out,factors,16);
      else
        QuantizePackedReplay<__nv_bfloat16,3696,256,true,true,true>
            <<<16,256,0,stream>>>(in,out,factors,16);
      if (cudaGetLastError() != cudaSuccess)
        throw std::runtime_error("FM9G activation quantization failed");
      return;
    }
    auto launch = [&](auto tag) {
      using T = decltype(tag);
      // Four Qwen3 TP8 rows, reshaped as 16 QKV or 8 output groups per row.
      // One wave handles an entire contiguous group without a cross-wave reduction.
      if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        if (((x.size(0) == 64 && x.size(1) == 256) ||
             (x.size(0) == 32 && x.size(1) == 128)) &&
            !(reinterpret_cast<uintptr_t>(x.data()) & 7u) &&
            !(reinterpret_cast<uintptr_t>(packed.data()) & 3u)) {
          const char* blocks = std::getenv("INFINIOPS_QWEN3_W8A8_BLOCKS");
          if (blocks && std::strcmp(blocks, "1") == 0) {
            auto run = [&](auto width) {
              constexpr int W = decltype(width)::value;
              const unsigned rows = unsigned(x.size(0));
              QuantizePackedReplay<T, W, 64><<<rows, 64, 0, static_cast<cudaStream_t>(stream_)>>>(
                  static_cast<const T*>(x.data()), static_cast<int8_t*>(packed.data()),
                  static_cast<float*>(scale.data()), rows);
            };
            if (x.size(1) == 256) run(std::integral_constant<int, 256>{});
            else run(std::integral_constant<int, 128>{});
            if (cudaGetLastError() != cudaSuccess)
              throw std::runtime_error("Qwen short batch quant failed");
            return;
          }
        }
      }
      if constexpr (std::is_same_v<T, __half>) {
        if (x.size(0) <= 128 && (x.size(1) == 2048 || x.size(1) == 4096) &&
            (reinterpret_cast<uintptr_t>(x.data()) % 8) == 0 &&
            (reinterpret_cast<uintptr_t>(packed.data()) % 4) == 0) {
          const unsigned rows = static_cast<unsigned>(x.size(0));
          if (x.size(1) == 2048)
            QuantizeHalfRefine<T,2048,256><<<rows,256,0,static_cast<cudaStream_t>(stream_)>>>(
                static_cast<const T*>(x.data()),static_cast<int8_t*>(packed.data()),static_cast<float*>(scale.data()),rows);
          else
            QuantizeHalfRefine<T,4096,256><<<rows,256,0,static_cast<cudaStream_t>(stream_)>>>(
                static_cast<const T*>(x.data()),static_cast<int8_t*>(packed.data()),static_cast<float*>(scale.data()),rows);
          return;
        }
      }

      // A single wave owns an aligned small K512 row, avoiding inter-wave
      // shared-memory synchronization. Preserve generic alignment fallbacks.
      if constexpr (sizeof(T) == 2) {
        if (x.size(1) == 512 && x.size(0) <= 32 &&
            reinterpret_cast<uintptr_t>(x.data()) % (4 * sizeof(T)) == 0 &&
            reinterpret_cast<uintptr_t>(packed.data()) % 4 == 0) {
          QuantizePackedReplay<T,512,64><<<static_cast<unsigned>(x.size(0)),64,0,static_cast<cudaStream_t>(stream_)>>>(
              static_cast<const T*>(x.data()),static_cast<int8_t*>(packed.data()),
              static_cast<float*>(scale.data()),x.size(0));
          return;
        }
      }
      // K512 single-token quantization retains four values per thread.
      // Two wave64 reductions replace the generic shared-memory tree.
      if ((x.size(0) == 1 ||
           (x.dtype() == DataType::kFloat16 && x.size(0) <= 32)) &&
          x.size(1) == 512) {
        QuantizeFixed<T,512,128><<<static_cast<unsigned>(x.size(0)),128,0,static_cast<cudaStream_t>(stream_)>>>(
            static_cast<const T*>(x.data()), static_cast<int8_t*>(packed.data()),
            static_cast<float*>(scale.data()), x.size(0));
        return;
      }
      if (x.size(1) == 3696 && x.size(0) <= 65535 && x.dtype() == DataType::kBFloat16 &&
          !(reinterpret_cast<uintptr_t>(x.data()) % (4*sizeof(T))) &&
          !(reinterpret_cast<uintptr_t>(packed.data()) % 4)) {
        const auto* flag = std::getenv("INFINIOPS_FM9G_W8A8_TP8");
        if (flag && std::strcmp(flag, "1") == 0) {
          QuantizePackedReplay<T,3696,256><<<unsigned(x.size(0)),256,0,static_cast<cudaStream_t>(stream_)>>>(
              static_cast<const T*>(x.data()),static_cast<int8_t*>(packed.data()),
              static_cast<float*>(scale.data()),x.size(0));
          return;
        }
      }
      if (x.size(0)<=65535 && x.size(1)==8192 &&
          (reinterpret_cast<uintptr_t>(x.data())%(4*sizeof(T)))==0 &&
          (reinterpret_cast<uintptr_t>(packed.data())%4)==0 &&
          x.dtype()==DataType::kBFloat16) {
        QuantizePackedReplay<T,8192,512><<<unsigned(x.size(0)),512,0,static_cast<cudaStream_t>(stream_)>>>(
          static_cast<const T*>(x.data()),static_cast<int8_t*>(packed.data()),
          static_cast<float*>(scale.data()),x.size(0));
        return;
      }
      // Single-row blocks retain values and use packed output. Oversized grids
      // and unaligned views keep the generic/fixed-width contract below.
      if (x.size(0) <= 65535 &&
          (reinterpret_cast<uintptr_t>(x.data()) % (4 * sizeof(T))) == 0 &&
          (reinterpret_cast<uintptr_t>(packed.data()) % 4) == 0 &&
          (x.size(1) == 2048 || x.size(1) == 4096)) {
        const unsigned rows = static_cast<unsigned>(x.size(0));
        if (x.size(1) == 2048)
          QuantizePackedReplay<T,2048,256><<<rows,256,0,static_cast<cudaStream_t>(stream_)>>>(
              static_cast<const T*>(x.data()),static_cast<int8_t*>(packed.data()),
              static_cast<float*>(scale.data()),x.size(0));
        else
          QuantizePackedReplay<T,4096,256><<<rows,256,0,static_cast<cudaStream_t>(stream_)>>>(
              static_cast<const T*>(x.data()),static_cast<int8_t*>(packed.data()),
              static_cast<float*>(scale.data()),x.size(0));
        return;
      }
      // Retain the entire model-width row instead of reading it twice in the
      // generic runtime-width reduction. Reuse the existing rounding contract.
      if (x.size(1) == 2048) {
        QuantizeFixed<T, 2048>
            <<<static_cast<unsigned>(std::min<size_t>(x.size(0), 65535)),
               256, 0, static_cast<cudaStream_t>(stream_)>>>(
                static_cast<const T*>(x.data()),
                static_cast<int8_t*>(packed.data()),
                static_cast<float*>(scale.data()), x.size(0));
        return;
      }
      if (x.dtype() == DataType::kFloat32 && x.size(1) == 4096) {
        QuantizeFixed<T, 4096>
            <<<static_cast<unsigned>(std::min<size_t>(x.size(0), 65535)),
               256, 0, static_cast<cudaStream_t>(stream_)>>>(
                static_cast<const T*>(x.data()),
                static_cast<int8_t*>(packed.data()),
                static_cast<float*>(scale.data()), x.size(0));
        return;
      }
      if constexpr (sizeof(T) == 2) {
        const unsigned blocks =
            static_cast<unsigned>(std::min<size_t>(x.size(0), 65535));
        if (x.size(1) == 1024) {
          QuantizeFixed<T, 1024>
              <<<blocks, 256, 0, static_cast<cudaStream_t>(stream_)>>>(
                  static_cast<const T*>(x.data()),
                  static_cast<int8_t*>(packed.data()),
                  static_cast<float*>(scale.data()), x.size(0));
          return;
        }
        if (x.size(1) == 4096) {
          QuantizeFixed<T, 4096>
              <<<blocks, 256, 0, static_cast<cudaStream_t>(stream_)>>>(
                  static_cast<const T*>(x.data()),
                  static_cast<int8_t*>(packed.data()),
                  static_cast<float*>(scale.data()), x.size(0));
          return;
        }
      }
      Quantize<T, true>
          <<<static_cast<unsigned>(std::min<size_t>(x.size(0), 65535)),
             kThreads, 0, static_cast<cudaStream_t>(stream_)>>>(
              static_cast<const T*>(x.data()),
              static_cast<int8_t*>(packed.data()),
              static_cast<float*>(scale.data()), x.size(0), x.size(1));
    };
    if (x.dtype() == DataType::kFloat32)
      launch(float{});
    else if (x.dtype() == DataType::kFloat16)
      launch(__half{});
    else
      launch(__nv_bfloat16{});
    if (cudaGetLastError() != cudaSuccess)
      throw std::runtime_error("Hygon INT8 quantization launch failed");
  }
 private:
  bool interleaved_{};
};

}  // namespace infini::ops
