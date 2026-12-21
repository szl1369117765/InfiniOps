#pragma once
#include <climits>
#include <cmath>
#include <type_traits>

#include "base/flash_attn_with_kvcache.h"
#include "decode.cuh"
#include "streaming_decode.cuh"
#include "fm9g_decode.cuh"
#include "gqa_plan.h"
#if __has_include("q9_images.h")
#include "q9_plan.h"
#define INFINIOPS_Q9_KV_AOT
#endif
// These macros only spell the existing public overloads, not a second API.
#define INFINI_HYGON_KVCACHE_PARAMS(Lengths)                               \
  const Tensor q, Tensor k_cache, Tensor v_cache,                          \
      const std::optional<Tensor> k, const std::optional<Tensor> v,        \
      const std::optional<Tensor> rotary_cos,                              \
      const std::optional<Tensor> rotary_sin, const Lengths cache_seqlens, \
      const std::optional<Tensor> cache_batch_idx,                         \
      const std::optional<Tensor> cache_leftpad,                           \
      const std::optional<Tensor> block_table,                             \
      const std::optional<Tensor> alibi_slopes,                            \
      const std::optional<double> softmax_scale, const bool causal,        \
      const std::vector<int64_t> window_size, const double softcap,        \
      const bool rotary_interleaved, const int64_t num_splits,             \
      const bool return_softmax_lse, Tensor out,                           \
      std::optional<Tensor> softmax_lse
#define INFINI_HYGON_KVCACHE_VALUES                                    \
  q, k_cache, v_cache, k, v, rotary_cos, rotary_sin, cache_seqlens,    \
      cache_batch_idx, cache_leftpad, block_table, alibi_slopes,       \
      softmax_scale, causal, window_size, softcap, rotary_interleaved, \
      num_splits, return_softmax_lse, out, softmax_lse

namespace infini::ops {
// Read-only global decode. The device length and page map are read on every
// replay; unsupported capacities and features retain the existing provider.
template <>
class Operator<FlashAttnWithKvcache, Device::Type::kHygon, 0>
    : public FlashAttnWithKvcache {
 public:
  template <class Lengths>
  static bool supports(INFINI_HYGON_KVCACHE_PARAMS(Lengths)) {
    if constexpr (!std::is_same_v<Lengths, std::optional<Tensor>>)
      return false;
    else {
      if (!FlashAttnWithKvcache::supports(INFINI_HYGON_KVCACHE_VALUES))
        return false;
      if (k || v || rotary_cos || rotary_sin || cache_batch_idx ||
          cache_leftpad || alibi_slopes || !cache_seqlens || !block_table ||
          return_softmax_lse || softcap != 0 || num_splits != 0 ||
          window_size != std::vector<int64_t>{-1, -1})
        return false;
      if (q.device().type() != Device::Type::kHygon || q.size(1) != 1 ||
          (q.size(3) != 64 && q.size(3) != 128 && q.size(3) != 256) ||
          q.size(3) != v_cache.size(3) || q.size(0) > 65535 ||
          q.size(2) > INT_MAX || k_cache.size(0) > INT_MAX ||
          k_cache.size(1) > 1024 || block_table->size(1) == 0 ||
          block_table->size(1) > INT_MAX / k_cache.size(1))
        return false;
      if (softmax_scale && !std::isfinite(*softmax_scale)) return false;
      for (const auto& t : {q, k_cache, v_cache, out})
        for (auto stride : t.strides())
          if (stride < 0) return false;
      return out.stride(2) >= static_cast<ptrdiff_t>(out.size(3)) &&
             out.stride(0) >=
                 static_cast<ptrdiff_t>(out.size(2)) * out.stride(2);
    }
  }
  static bool supports(const Tensor, Tensor, Tensor, Tensor) { return false; }
  template <class Lengths>
  static bool supports(const Config& config,
                       INFINI_HYGON_KVCACHE_PARAMS(Lengths)) {
    // Finite logical bounds require a separate window-aware implementation.
    return FlashAttnWithKvcacheConfig::BoundFrom(config) == 0 &&
           supports(INFINI_HYGON_KVCACHE_VALUES);
  }
  static bool supports(const Config&, const Tensor, Tensor, Tensor, Tensor) {
    return false;
  }
  template <class Lengths>
  Operator(INFINI_HYGON_KVCACHE_PARAMS(Lengths))
      : FlashAttnWithKvcache(checked_q(INFINI_HYGON_KVCACHE_VALUES), k_cache,
                             v_cache, k, v, rotary_cos, rotary_sin,
                             cache_seqlens, cache_batch_idx, cache_leftpad,
                             block_table, alibi_slopes, softmax_scale, causal,
                             window_size, softcap, rotary_interleaved,
                             num_splits, return_softmax_lse, out, softmax_lse) {
    if constexpr (std::is_same_v<Lengths, std::optional<Tensor>>)
      {
#ifdef INFINIOPS_Q9_KV_AOT
        q9_=hygon_cache_decode::Q9Plan::Create(q,k_cache,v_cache,*cache_seqlens,*block_table,out);
        if (!q9_)
#endif
          gqa_=hygon_cache_decode::GqaPlan::Create(q,k_cache,v_cache,*cache_seqlens,*block_table,out);
        mha_bytes_ = MhaWorkspace(q, k_cache, v_cache, *cache_seqlens, *block_table, out);
      }
  }
  template <class Lengths>
  Operator(const Config& config, INFINI_HYGON_KVCACHE_PARAMS(Lengths))
      : Operator(INFINI_HYGON_KVCACHE_VALUES) {
    if (!supports(config, INFINI_HYGON_KVCACHE_VALUES))
      throw std::invalid_argument("Unsupported Hygon native KV bound");
  }
  Operator(const Tensor q, Tensor k, Tensor v, Tensor out)
      : FlashAttnWithKvcache(q, k, v, out) {
    throw std::invalid_argument(
        "Hygon native KV decode requires device metadata");
  }
  Operator(const Config&, const Tensor q, Tensor k, Tensor v, Tensor out)
      : Operator(q, k, v, out) {}
  using FlashAttnWithKvcache::operator();
  bool capture_safe() const override { return true; }
  size_t workspace_size_in_bytes() const override {
#ifdef INFINIOPS_Q9_KV_AOT
    if (q9_) return q9_->Bytes();
#endif
    return gqa_ ? gqa_->Bytes() : mha_bytes_; }
  void operator()(INFINI_HYGON_KVCACHE_PARAMS(int64_t)) const override {
    throw std::invalid_argument(
        "Hygon native KV decode requires device metadata");
  }
  void operator()(
      INFINI_HYGON_KVCACHE_PARAMS(std::optional<Tensor>)) const override {
    checked_q(INFINI_HYGON_KVCACHE_VALUES);
    for (const auto& t :
         {q, k_cache, v_cache, out, *cache_seqlens, *block_table})
      if (!t.data())
        throw std::invalid_argument("Null Hygon native KV storage");
#ifdef INFINIOPS_Q9_KV_AOT
    if (q9_ && workspace_ && workspace_size_in_bytes_>=q9_->Bytes() &&
        !(reinterpret_cast<uintptr_t>(workspace_)&15u) &&
        q9_->Matches(q,k_cache,v_cache,*cache_seqlens,*block_table,out)) {
      q9_->Run(q,k_cache,v_cache,*cache_seqlens,*block_table,out,
                float(softmax_scale.value_or(1.0/std::sqrt(double(q.size(3))))),workspace_,stream_);
      return;
    }
#endif
    if (gqa_ && workspace_ && workspace_size_in_bytes_>=gqa_->Bytes() &&
        !(reinterpret_cast<uintptr_t>(workspace_)&15u) &&
        gqa_->Matches(q,k_cache,v_cache,*cache_seqlens,*block_table,out)) {
      gqa_->Run(q,k_cache,v_cache,*cache_seqlens,*block_table,out,
                float(softmax_scale.value_or(1.0/std::sqrt(double(q.size(3))))),workspace_,stream_);
      return;
    }
    using namespace hygon_cache_decode;
    Layout s{int(q.size(0)),
             int(q.size(2)),
             int(k_cache.size(2)),
             int(q.size(3)),
             int(k_cache.size(1)),
             int(k_cache.size(0)),
             int(block_table->size(1)),
             q.stride(0),
             q.stride(2),
             k_cache.stride(0),
             k_cache.stride(1),
             k_cache.stride(2),
             v_cache.stride(0),
             v_cache.stride(1),
             v_cache.stride(2),
             out.stride(0),
             out.stride(2),
             block_table->stride(0)};
    const float scale =
        float(softmax_scale.value_or(1.0 / std::sqrt(double(q.size(3)))));
    auto run = [&](auto tag) {
      using T = decltype(tag);
      if (mha_bytes_ && workspace_ && workspace_size_in_bytes_ >= mha_bytes_ &&
          !(reinterpret_cast<uintptr_t>(workspace_) & 15u) &&
          MhaWorkspace(q, k_cache, v_cache, *cache_seqlens, *block_table, out) == mha_bytes_) {
        const int parts = s.blocks * 4;
        auto stream = static_cast<cudaStream_t>(stream_);
        auto* tmp = static_cast<float*>(workspace_);
        auto* lengths = static_cast<const int32_t*>(cache_seqlens->data());
        if (s.batch == 4 && parts == 32 && q.dtype() == DataType::kBFloat16) {
          MhaPageSplit<T,128><<<dim3(8, 16, s.batch), 512, 0, stream>>>(
              static_cast<const T*>(q.data()), static_cast<const T*>(k_cache.data()),
              static_cast<const T*>(v_cache.data()), lengths,
              static_cast<const int32_t*>(block_table->data()), s, scale, tmp);
          if (cudaGetLastError() != cudaSuccess) throw std::runtime_error("FM9G MHA split failed");
          MhaMergeFour<T,16,128><<<32,512,0,stream>>>(static_cast<T*>(out.data()),tmp,lengths);
          return;
        }
        MhaPageSplit<T><<<dim3(8, parts, s.batch), 512, 0, stream>>>(
            static_cast<const T*>(q.data()), static_cast<const T*>(k_cache.data()),
            static_cast<const T*>(v_cache.data()), lengths,
            static_cast<const int32_t*>(block_table->data()), s, scale, tmp);
        if (cudaGetLastError() != cudaSuccess)
          throw std::runtime_error("Hygon MHA split launch failed");
        if (s.batch == 4 && parts == 32) {
          MhaMergeFour<T,32><<<32,512,0,stream>>>(static_cast<T*>(out.data()),tmp,lengths);
          return;
        }
        if (s.batch == 4 && parts == 128) {
          MhaMergeFour<T,128><<<32,512,0,stream>>>(static_cast<T*>(out.data()),tmp,lengths);
          return;
        }
        MhaPageMerge<T><<<s.batch * 8, 512, 0, stream>>>(
            static_cast<T*>(out.data()), tmp, lengths, parts);
        return;
      }
      if (s.blocks * s.page_size > 1024) {
#define INFINI_HYGON_STREAM(D) \
  DecodeStreaming<T,D><<<dim3(s.heads,s.batch),1024,0,static_cast<cudaStream_t>(stream_)>>>( \
    static_cast<T*>(out.data()),static_cast<const T*>(q.data()), \
    static_cast<const T*>(k_cache.data()),static_cast<const T*>(v_cache.data()), \
    static_cast<const int32_t*>(cache_seqlens->data()),static_cast<const int32_t*>(block_table->data()),s,scale)
        if(s.dim==64) { INFINI_HYGON_STREAM(64); }
        else if(s.dim==128) { INFINI_HYGON_STREAM(128); }
        else { INFINI_HYGON_STREAM(256); }
#undef INFINI_HYGON_STREAM
        return;
      }
      constexpr int Group = 8;
#define INFINI_HYGON_DECODE(D, P)                                       \
  DecodeLocalSoftmax<T, D, 16, 1024, Group, P>                          \
      <<<dim3(s.heads, s.batch), 1024, 0,                               \
         static_cast<cudaStream_t>(stream_)>>>(                         \
          static_cast<T*>(out.data()), static_cast<const T*>(q.data()), \
          static_cast<const T*>(k_cache.data()),                        \
          static_cast<const T*>(v_cache.data()),                        \
          static_cast<const int32_t*>(cache_seqlens->data()),           \
          static_cast<const int32_t*>(block_table->data()), s, scale)
      if (s.blocks == 1) {
        if (s.dim == 64) {
          INFINI_HYGON_DECODE(64, true);
        } else if (s.dim == 128) {
          INFINI_HYGON_DECODE(128, true);
        } else {
          INFINI_HYGON_DECODE(256, true);
        }
      } else {
        if (s.dim == 64) {
          INFINI_HYGON_DECODE(64, false);
        } else if (s.dim == 128) {
          INFINI_HYGON_DECODE(128, false);
        } else {
          INFINI_HYGON_DECODE(256, false);
        }
      }
#undef INFINI_HYGON_DECODE
    };
    if (q.dtype() == DataType::kFloat16)
      run(__half{});
    else
      run(__nv_bfloat16{});
    if (cudaGetLastError() != cudaSuccess)
      throw std::runtime_error("Hygon native KV decode launch failed");
  }

 private:
#ifdef INFINIOPS_Q9_KV_AOT
  std::shared_ptr<hygon_cache_decode::Q9Plan> q9_;
#endif
  std::shared_ptr<hygon_cache_decode::GqaPlan> gqa_;
  size_t mha_bytes_ = 0;
  // Dense TP8 MHA only. Qwen GQA, MLA, larger caches and other layouts
  // retain their original plans. Graph replays reuse caller-owned scratch.
  static size_t MhaWorkspace(Tensor q, Tensor k, Tensor v, Tensor lengths,
                             Tensor table, Tensor y) {
    if (q.size(1) != 1 || q.size(2) != 8 || q.size(3) != 128 ||
        (q.size(0) != 4 && q.size(0) != 16) || k.size(1) != 256 ||
        k.size(2) != 8 || k.size(3) != 128 || k.size(0) > 8191 ||
        table.size(1) < 1 || table.size(1) > 32 ||
        (q.dtype() != DataType::kBFloat16 && q.dtype() != DataType::kFloat16) ||
        q.stride(3) != 1 || q.stride(2) != 128 ||
        (q.stride(0) != 1024 && q.stride(0) != 3072) ||
        // InfiniLM inserts the length-one query axis with stride zero.
        // This axis is never indexed. Validate the three strides we do use.
        y.stride(0) != 1024 || y.stride(2) != 128 || y.stride(3) != 1 ||
        !k.IsContiguous() || !v.IsContiguous() ||
        !lengths.IsContiguous() || !table.IsContiguous()) return 0;
    for (const auto& z : {q, k, v})
      if (reinterpret_cast<uintptr_t>(z.data()) & 15u) return 0;
    return size_t(q.size(0)) * 8 * table.size(1) * 4 * 130 * sizeof(float);
  }
  template <class Lengths>
  static Tensor checked_q(INFINI_HYGON_KVCACHE_PARAMS(Lengths)) {
    if (!supports(INFINI_HYGON_KVCACHE_VALUES))
      throw std::invalid_argument(
          "Unsupported Hygon native KV decode configuration");
    return q;
  }
};
}  // namespace infini::ops
#undef INFINI_HYGON_KVCACHE_PARAMS
#undef INFINI_HYGON_KVCACHE_VALUES

#ifdef INFINIOPS_Q9_KV_AOT
#undef INFINIOPS_Q9_KV_AOT
#endif
