#pragma once
#include "base/dynamic_quant_linear_i8.h"
#include "fused_single_row.cuh"
#include "fused_multirow.cuh"
#include "base/qwen3_panel_config.h"
#include "qwen3_fused.cuh"
#include <cstring>

namespace infini::ops {
template <>
class Operator<DynamicQuantLinearI8, Device::Type::kHygon>
    : public DynamicQuantLinearI8 {
 public:
  using DynamicQuantLinearI8::DynamicQuantLinearI8;

  Operator(const Config& config, const Tensor x, const Tensor w, const Tensor ws, Tensor y)
      : DynamicQuantLinearI8(x,w,ws,y),
        panel_(dynamic_cast<const Qwen3PanelConfig*>(&config) != nullptr) {
    if (panel_) {
      cudaDeviceProp prop{};
      if (!panel_valid(x,w,ws,y) ||
          cudaGetDeviceProperties(&prop,x.device().index()) != cudaSuccess ||
          prop.warpSize != 64 || !std::strstr(prop.name, "gfx936"))
        throw std::invalid_argument("Unsupported Qwen3 W8A8 fused panel");
    }
  }
  static bool panel_valid(Tensor x, Tensor w, Tensor ws, Tensor y) {
    if (x.device().type()!=Device::Type::kHygon ||
        w.device()!=x.device() || ws.device()!=x.device() || y.device()!=x.device() ||
        x.ndim()!=2 || w.ndim()!=2 || x.size(0)!=4 || w.size(1)!=x.size(1) ||
        !((w.size(0)==1280 && x.size(1)==4096) || (w.size(0)==4096 && x.size(1)==1024)) ||
        y.shape()!=Tensor::Shape{4,w.size(0)} || ws.shape()!=Tensor::Shape{w.size(0),1} ||
        w.dtype()!=DataType::kInt8 || ws.dtype()!=DataType::kFloat32 ||
        x.dtype()!=DataType::kBFloat16 || y.dtype()!=x.dtype() ||
        !x.IsContiguous() || !w.IsContiguous() || !ws.IsContiguous() || !y.IsContiguous() ||
        ((reinterpret_cast<uintptr_t>(x.data()) | reinterpret_cast<uintptr_t>(w.data())) & 15u) ||
        (reinterpret_cast<uintptr_t>(ws.data()) & 3u) || (reinterpret_cast<uintptr_t>(y.data()) & 1u))
      return false;
    const auto dst = reinterpret_cast<uintptr_t>(y.data());
    const auto safe = [&](Tensor t, size_t bytes) {
      const auto src = reinterpret_cast<uintptr_t>(t.data());
      return src <= dst ? dst-src >= bytes : src-dst >= y.numel()*sizeof(uint16_t);
    };
    return safe(x,x.numel()*2) && safe(w,w.numel()) && safe(ws,ws.numel()*4);
  }
  bool capture_safe() const override { return true; }
  static bool supports(const Config& config, Tensor x, Tensor w, Tensor ws, Tensor y) {
    if (dynamic_cast<const Qwen3PanelConfig*>(&config)) return panel_valid(x,w,ws,y);
    return typeid(config)==typeid(Config) && supports(x,w,ws,y);
  }
  static bool supports(Tensor x, Tensor w, Tensor ws, Tensor y) {
    if (x.device().type() != Device::Type::kHygon ||
        w.device() != x.device() || ws.device() != x.device() ||
        y.device() != x.device() || x.ndim() != 2 || w.ndim() != 2 ||
        !(x.size(0) == 1 || x.size(0) == 16) || x.size(1) != 512 || w.size(1) != 512 ||
        w.size(0) == 0 || w.size(0) > 512 ||
        y.shape() != Tensor::Shape{x.size(0),w.size(0)} ||
        ws.shape() != Tensor::Shape{w.size(0),1} ||
        w.dtype() != DataType::kInt8 || ws.dtype() != DataType::kFloat32 ||
        y.dtype() != x.dtype() ||
        !(x.dtype() == DataType::kFloat16 || x.dtype() == DataType::kBFloat16) ||
        !x.IsContiguous() || !w.IsContiguous() ||
        !ws.IsContiguous() || !y.IsContiguous()) return false;
    if (reinterpret_cast<uintptr_t>(x.data()) % 8 ||
        reinterpret_cast<uintptr_t>(w.data()) % (x.size(0)==16 ? 8 : 4) ||
        reinterpret_cast<uintptr_t>(ws.data()) % 4 ||
        reinterpret_cast<uintptr_t>(y.data()) % 2) return false;
    const auto dst = reinterpret_cast<uintptr_t>(y.data());
    const size_t bytes = x.size(0)*w.size(0)*2;
    auto overlaps = [dst,bytes](Tensor t, size_t count) {
      const auto p = reinterpret_cast<uintptr_t>(t.data());
      return p <= dst ? dst-p < count : p-dst < bytes;
    };
    return !overlaps(x,x.size(0)*1024) && !overlaps(w,w.size(0)*512) &&
           !overlaps(ws,w.size(0)*4);
  }
  void operator()(const Tensor x,const Tensor w,const Tensor ws,Tensor y) const override {
    if (panel_) {
      if (!panel_valid(x,w,ws,y))
        throw std::invalid_argument("Qwen3 fused projection layout changed");
      auto stream = static_cast<cudaStream_t>(stream_);
      auto* out = static_cast<__nv_bfloat16*>(y.data());
      const auto* input = static_cast<const __nv_bfloat16*>(x.data());
      const auto* matrix = static_cast<const int8_t*>(w.data());
      const auto* scales = static_cast<const float*>(ws.data());
      if (x.size(1)==4096)
        hygon_i8_gemm::Qwen3FourRowProjection<4096,1280,8,1><<<80,512,0,stream>>>(
            out,input,matrix,scales);
      else
        hygon_i8_gemm::Qwen3FourRowProjection<1024,4096,4,2><<<128,256,0,stream>>>(
            out,input,matrix,scales);
      if (cudaGetLastError()!=cudaSuccess)
        throw std::runtime_error("Qwen3 fused W8A8 projection launch failed");
      return;
    }
    if (!supports(x,w,ws,y))
      throw std::invalid_argument("Unsupported Hygon dynamic INT8 linear geometry or storage");
    const int n = static_cast<int>(w.size(0));
    auto launch = [&](auto tag) {
      using T = decltype(tag);
      if (x.size(0) == 16) {
        hygon_dynamic_multirow::CooperativeLinear<T><<<(n+15)/16,256,0,static_cast<cudaStream_t>(stream_)>>>(
          static_cast<const T*>(x.data()),static_cast<const int8_t*>(w.data()),
          static_cast<const float*>(ws.data()),static_cast<T*>(y.data()),n);
        return;
      }
      hygon_dynamic_linear::FusedSingleRow<T><<<(n+3)/4,256,0,static_cast<cudaStream_t>(stream_)>>>(
        static_cast<const T*>(x.data()),static_cast<const int8_t*>(w.data()),
        static_cast<const float*>(ws.data()),static_cast<T*>(y.data()),n);
    };
    if (x.dtype() == DataType::kFloat16) launch(__half{});
    else launch(__nv_bfloat16{});
    if (cudaGetLastError() != cudaSuccess)
      throw std::runtime_error("Hygon dynamic INT8 linear launch failed");
  }
 private:
  bool panel_{};
};
}  // namespace infini::ops
