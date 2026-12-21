#pragma once
#include "grouped.cuh"
#include <mutex>
#include <unordered_map>

// Qwen3-235B TP8 uses 192 local channels, 128 experts and eight routes.
// The DeepSeek-wide kernels assume 256 channels and cannot index these weights.
// Group only the rows sharing an expert. Keep both quantization boundaries,
// INT32 reductions and the eight per-route BF16 rounding operations intact.
namespace infini::ops::qwen3_w8a8 {
namespace eg = expert_grouped;
constexpr unsigned kHidden = 4096, kInner = 192, kExperts = 128, kTopK = 8;
constexpr unsigned kDecode = 64;
constexpr unsigned kActivationGroups = 32;
static_assert(kHidden % (kActivationGroups * 64) == 0 && kActivationGroups % 4 == 0);

inline bool enabled(size_t tokens, size_t hidden, size_t inner,
                    size_t experts, size_t top_k, int device) {
  if (tokens == 0 || tokens > 4096 || hidden != kHidden || inner != kInner ||
      experts != kExperts || top_k != kTopK) return false;
  const auto* option = std::getenv("INFINIOPS_QWEN3_W8A8_GROUPED");
  return (!option || std::strcmp(option, "0") != 0) && eg::available(device);
}

// The owning Qwen3 module registers the two model buffers after loading
// and unregisters before either allocation can be reused. No extra copy of
// the checkpoint is kept. Each 16 x 16 panel groups the 16-byte MMAC reads.
static __global__ void PackPanel(const eg::Int4* src, eg::Int4* dst, unsigned width16) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned index = i / (width16 * 16) * (width16 * 16) +
                         (i % 16) * width16 + (i / 16) % width16;
  dst[i] = src[index];
}

extern "C" __attribute__((weak, noinline, visibility("default"))) int
infinilm_qwen3_w8a8_panel_v1(unsigned mode, const void* gate, const void* down,
                              void* scratch, void* stream_handle) {
  struct Registry {
    std::mutex mutex;
    std::unordered_map<const void*, const void*> pairs;
  };
  static auto* registry = new Registry;
  {
    std::lock_guard<std::mutex> guard(registry->mutex);
    if (const auto it = registry->pairs.find(gate); it != registry->pairs.end()) {
      if (it->second != down || mode == 1) return -1;
      if (mode == 2) registry->pairs.erase(it);
      return 1;
    }
    if (mode != 1) return 0;
  }
  int device = -1;
  if (!gate || !down || !scratch ||
      ((uintptr_t(gate) | uintptr_t(down) | uintptr_t(scratch)) & 15u) ||
      cudaGetDevice(&device) != cudaSuccess ||
      !enabled(16, kHidden, kInner, kExperts, kTopK, device)) return -2;
  constexpr unsigned bytes = kInner * kHidden * 8;  // 6 MiB
  const auto stream = static_cast<cudaStream_t>(stream_handle);
  for (unsigned matrix = 0; matrix < 2; ++matrix) {
    auto* w = static_cast<eg::Int4*>(const_cast<void*>(matrix ? down : gate));
    const unsigned width16 = (matrix ? kInner : kHidden) / 16;
    const unsigned chunks = kExperts / (matrix ? 8 : 4);
    for (unsigned b = 0; b < chunks; ++b) {
      auto* data = w + b * (bytes / 16);
      PackPanel<<<bytes / (16 * 256), 256, 0, stream>>>(
          data, static_cast<eg::Int4*>(scratch), width16);
      if (cudaGetLastError() != cudaSuccess ||
          cudaMemcpyAsync(data, scratch, bytes, cudaMemcpyDeviceToDevice, stream) != cudaSuccess)
        return -3;
    }
  }
  if (cudaStreamSynchronize(stream) != cudaSuccess) return -4;
  std::lock_guard<std::mutex> guard(registry->mutex);
  return registry->pairs.emplace(gate, down).second ? 0 : -5;
}

inline size_t scratch_bytes(size_t routes) {
  return 15 + (routes / kTopK) * kActivationGroups * sizeof(float) + eg::workspace_bytes(routes, kExperts) +
         routes * kHidden * sizeof(__nv_bfloat16);
}

// One block handles at most 512 routes in decode. Use 128 counters so an
// invalid ID in [128, 256) is ignored just as in the generic routed kernel.
static __device__ __forceinline__ void DecodePlan(
    const int64_t* ids, unsigned routes, eg::Plan plan) {
  __shared__ unsigned offsets[kExperts], rows, tiles;
  const unsigned i = threadIdx.x;
  if (i < kExperts) offsets[i] = 0;
  if (!i) rows = tiles = 0;
  __syncthreads();
  const auto id = i < routes ? ids[i] : int64_t(-1);
  const bool valid = uint64_t(id) < kExperts;
  const unsigned slot = valid ? atomicAdd(offsets + unsigned(id), 1u) : 0;
  __syncthreads();
  if (i < kExperts) {
    const unsigned count = offsets[i];
    if (count) {
      const unsigned first = atomicAdd(&rows, count);
      const unsigned n = (count + 15) / 16;
      const unsigned base = atomicAdd(&tiles, n);
      offsets[i] = first;
      for (unsigned t = 0; t < n; ++t)
        plan.tiles[base + t] = {i, first + 16 * t, min(16u, count - 16 * t)};
    }
  }
  __syncthreads();
  if (!i) *plan.tile_count = tiles;
  if (valid) plan.routes[offsets[unsigned(id)] + slot] = i;
}

template<unsigned Threads>
static __global__ __launch_bounds__(Threads) void DecodePrepare(
    const __nv_bfloat16* input, int8_t* q, float* sx, const int64_t* ids,
    unsigned routes, eg::Plan plan) {
  if (blockIdx.x == 0) {
    DecodePlan(ids, routes, plan);
    return;
  }
  constexpr unsigned n = kHidden / Threads;
  constexpr uint64_t mask = 0xffffffffffffffffull;
  const unsigned row = blockIdx.x - 1, lane = threadIdx.x % 64;
  const unsigned first = row * kHidden + threadIdx.x * 4;
  float v[n], maximum = 1.0e-10f;
#pragma unroll
  for (unsigned i = 0; i < n; i += 4) {
    __nv_bfloat16 pack[4];
    __builtin_memcpy(pack, input + first + i * Threads, sizeof(pack));
#pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
      v[i+j] = Caster<Device::Type::kHygon>::Cast<float>(pack[j]);
      maximum = fmaxf(maximum, fabsf(v[i+j]));
    }
  }
#pragma unroll
  for (unsigned d = 32; d; d /= 2)
    maximum = fmaxf(maximum, __shfl_xor_sync(mask, maximum, d, 64));
  __shared__ float maxima[Threads/64];
  if (!lane) maxima[threadIdx.x/64] = maximum;
  __syncthreads();
#pragma unroll
  for (unsigned i = 0; i < Threads/64; ++i) maximum = fmaxf(maximum, maxima[i]);
  if (!threadIdx.x) sx[row] = maximum / 127.0f;
  const float inv = 127.0f / maximum;
#pragma unroll
  for (unsigned i = 0; i < n; i += 4) {
    int8_t pack[4];
#pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
      const int z = __float2int_rn(v[i+j] * inv);
      pack[j] = static_cast<int8_t>(min(max(z, -127), 127));
    }
    __builtin_memcpy(q + first + i * Threads, pack, sizeof(pack));
  }
}

// The order of the eight additions is observable after BF16 rounding.
template<unsigned Width>
static __global__ void CombineRoutes(const __nv_bfloat16* partial,
    const int64_t* ids, __nv_bfloat16* output) {
  using Convert = Caster<Device::Type::kHygon>;
  const unsigned index = (blockIdx.x * blockDim.x + threadIdx.x) * Width;
  const unsigned token = index / kHidden;
  float sum[Width]{};
#pragma unroll
  for (unsigned k = 0; k < kTopK; ++k) {
    const unsigned route = token * kTopK + k;
    if (uint64_t(ids[route]) < kExperts) {
      __nv_bfloat16 values[Width];
      __builtin_memcpy(values, partial + route * kHidden + index % kHidden, sizeof(values));
#pragma unroll
      for (unsigned i = 0; i < Width; ++i)
        sum[i] += Convert::Cast<float>(values[i]);
    }
  }
  __nv_bfloat16 result[Width];
#pragma unroll
  for (unsigned i = 0; i < Width; ++i)
    result[i] = Convert::Cast<__nv_bfloat16>(sum[i]);
  __builtin_memcpy(output + index, result, sizeof(result));
}

// Match the Qwen floating-point path's rounding points when explicitly
// requested: round gate and up to BF16, keep SiLU in FP32 through the
// product, then round that product once before dynamic A8 quantization.
static __device__ __forceinline__ float ActivateQwen(
    int gate, int up, float sx, float sg, float su, float limit, bool fp32_silu) {
  if (!fp32_silu) return eg::Activate<true>(gate, up, sx, sg, su, limit);
  using Convert = Caster<Device::Type::kHygon>;
  using deepseek_v4_w8a8_detail::ScaledDot;
  const auto g = Convert::Cast<__nv_bfloat16>(ScaledDot(gate, sx, sg, true));
  const auto u = Convert::Cast<__nv_bfloat16>(ScaledDot(up, sx, su, true));
  const float a = fminf(fmaxf(Convert::Cast<float>(g), -limit), limit);
  const float b = fminf(fmaxf(Convert::Cast<float>(u), -limit), limit);
  const float sigmoid = 1.0f / (1.0f + expf(-a));
  return Convert::Cast<float>(Convert::Cast<__nv_bfloat16>((a * sigmoid) * b));
}

// Low row counts need more K parallelism. Four waves reduce exact integer
// accumulators, then run the original joint-scale SwiGLU epilogue once.
template<bool Packed>
static __global__ __launch_bounds__(256) void DecodeGate(
    const int8_t* __restrict__ x, const float* __restrict__ sx,
    const int8_t* __restrict__ w, const float* __restrict__ sw,
    float* __restrict__ activation, eg::Plan plan, float limit, bool fp32_silu) {
  if (blockIdx.y >= *plan.tile_count) return;
  const auto tile = plan.tiles[blockIdx.y];
  const unsigned lane = threadIdx.x % 64, wave = threadIdx.x / 64;
  const unsigned row = lane % 16, group = lane / 16, col = blockIdx.x * 16;
  const bool valid = row < tile.count;
  const unsigned route = valid ? plan.routes[tile.start + row] : 0;
  const unsigned start = group * 16 + wave * 64;
  const unsigned weight_row = tile.expert * (2 * kInner) + col;
  const int8_t* input = x + route / kTopK * kHidden + start;
  const int8_t* gate = w + weight_row * kHidden + (Packed ? 16 * (row + start) : row * kHidden + start);
  const int8_t* up = gate + kInner * kHidden;
  eg::Int4 g{}, u{};
#pragma unroll 4
  for (unsigned k = 0; k < kHidden; k += 256) {
    // Inactive rows may read token zero. They never store an activation.
    const auto a = eg::v16(input + k);
    g = eg::mac64(a, eg::v16(gate + k * (Packed ? 16 : 1)), g);
    u = eg::mac64(a, eg::v16(up + k * (Packed ? 16 : 1)), u);
  }
  __shared__ eg::Int4 parts[2][4][64];
  if (wave) {
    parts[0][wave][lane] = g;
    parts[1][wave][lane] = u;
  }
  __syncthreads();
  if (wave || !valid) return;
#pragma unroll
  for (unsigned i = 1; i < 4; ++i) {
    g += parts[0][i][lane];
    u += parts[1][i][lane];
  }
#pragma unroll
  for (unsigned o = 0; o < 4; ++o) {
    const unsigned c = group + 4 * o;
    activation[route * kInner + col + c] = ActivateQwen(
        g[o], u[o], sx[route / kTopK], sw[weight_row + c],
        sw[weight_row + c + kInner], limit, fp32_silu);
  }
}

// Prefill has enough rows for one block to quantize 16 x 192 values in
// registers. Three groups of 64 columns span the entire local projection.
template<bool Packed>
static __global__ __launch_bounds__(256) void PrefillGateQuant(
    const int8_t* __restrict__ x, const float* __restrict__ sx,
    const int8_t* __restrict__ w, const float* __restrict__ sw,
    int8_t* __restrict__ q, float* __restrict__ sq, eg::Plan plan, float limit, bool fp32_silu) {
  if (blockIdx.x >= *plan.tile_count) return;
  constexpr unsigned slices = kInner / 64;
  const auto tile = plan.tiles[blockIdx.x];
  const unsigned row = threadIdx.x % 16, group = threadIdx.x / 16 % 4;
  const unsigned wave = threadIdx.x / 64, col = wave * 16;
  const bool valid = row < tile.count;
  const unsigned route = valid ? plan.routes[tile.start + row] : 0;
  const unsigned weight_row = tile.expert * (2 * kInner) + col;
  const int8_t* input = x + route / kTopK * kHidden + group * 16;
  const int8_t* gate = w + weight_row * kHidden + (Packed ? 16 * (row + group * 16) : row * kHidden + group * 16);
  const int8_t* up = gate + kInner * kHidden;
  eg::Int4 g[slices]{}, u[slices]{};
#pragma unroll 2
  for (unsigned k = 0; k < kHidden; k += 64) {
    const auto a = valid ? eg::v16(input + k) : eg::Two8{};
#pragma unroll
    for (unsigned s = 0; s < slices; ++s) {
      const unsigned off = k * (Packed ? 16 : 1) + s * 64 * kHidden;
      g[s] = eg::mac64(a, eg::v16(gate + off), g[s]);
      u[s] = eg::mac64(a, eg::v16(up + off), u[s]);
    }
  }
  float v[slices][4], maximum = 1.0e-10f;
#pragma unroll
  for (unsigned s = 0; s < slices; ++s) {
#pragma unroll
    for (unsigned o = 0; o < 4; ++o) {
      const unsigned c = weight_row + s * 64 + group + o * 4;
      v[s][o] = ActivateQwen(g[s][o], u[s][o], sx[route / kTopK],
                                   sw[c], sw[c + kInner], limit, fp32_silu);
      maximum = fmaxf(maximum, fabsf(v[s][o]));
    }
  }
  constexpr uint64_t mask = 0xffffffffffffffffull;
  maximum = fmaxf(maximum, __shfl_xor_sync(mask, maximum, 32, 64));
  maximum = fmaxf(maximum, __shfl_xor_sync(mask, maximum, 16, 64));
  __shared__ float maxima[4][16];
  if (!group) maxima[wave][row] = maximum;
  __syncthreads();
  if (!valid) return;
#pragma unroll
  for (unsigned i = 0; i < 4; ++i) maximum = fmaxf(maximum, maxima[i][row]);
  if (threadIdx.x < 16) sq[route] = maximum / 127.0f;
  const float inverse = 127.0f / maximum;
#pragma unroll
  for (unsigned s = 0; s < slices; ++s) {
#pragma unroll
    for (unsigned o = 0; o < 4; ++o) {
      const int z = __float2int_rn(v[s][o] * inverse);
      q[route * kInner + col + s * 64 + group + o * 4] =
          static_cast<int8_t>(min(max(z, -127), 127));
    }
  }
}

#include "qwen3_router.cuh"
#include "qwen3_block.cuh"
#include "qwen3_short_down.cuh"

// Invalid expert IDs are ignored by Combine. Avoid reading their unwritten
// activations while keeping the same max/127 and 127/max operation order.
static __global__ void DecodeQuant(const float* a, int8_t* q, float* sq,
                                   const int64_t* ids) {
  const unsigned route = blockIdx.x, lane = threadIdx.x;
  if (uint64_t(ids[route]) >= kExperts) {
    if (!lane) sq[route] = 0.0f;
    return;
  }
  constexpr uint64_t mask = 0xffffffffffffffffull;
  float values[3], maximum = 1.0e-10f;
#pragma unroll
  for (unsigned i = 0; i < 3; ++i) {
    values[i] = a[route * kInner + i * 64 + lane];
    maximum = fmaxf(maximum, fabsf(values[i]));
  }
#pragma unroll
  for (unsigned d = 32; d; d /= 2)
    maximum = fmaxf(maximum, __shfl_xor_sync(mask, maximum, d, 64));
  if (!lane) sq[route] = maximum / 127.0f;
  const float inverse = 127.0f / maximum;
#pragma unroll
  for (unsigned i = 0; i < 3; ++i) {
    const int z = __float2int_rn(values[i] * inverse);
    q[route * kInner + i * 64 + lane] = static_cast<int8_t>(min(max(z, -127), 127));
  }
}

// Keep neighboring blocks on a single expert. Vector loads consume the
// 192-channel dot product in three steps and preserve the joint-scale order.
template<unsigned Slices, bool Packed, bool Coalesced = false>
static __global__ void DecodeDown(
    const int8_t* __restrict__ q, const float* __restrict__ sq,
    const float* __restrict__ weights, const int8_t* __restrict__ down,
    const float* __restrict__ scales, __nv_bfloat16* __restrict__ output, eg::Plan plan) {
  const unsigned tile_id = blockIdx.y;
  const unsigned col = blockIdx.x * (Slices * 64) + threadIdx.x / 64 * 16;
  if (tile_id >= *plan.tile_count) return;
  const auto tile = plan.tiles[tile_id];
  const unsigned row = threadIdx.x % 16, group = threadIdx.x / 16 % 4;
  const bool valid = row < tile.count;
  const unsigned route = valid ? plan.routes[tile.start + row] : 0;
  const unsigned weight_row = tile.expert * kHidden + col;
  const int8_t* input = q + route * kInner + group * 16;
  const int8_t* weight = down + weight_row * kInner + (Packed ? 16 * (row + group * 16) : row * kInner + group * 16);
  eg::Int4 sums[Slices]{};
#pragma unroll
  for (unsigned k = 0; k < kInner; k += 64) {
    const auto a = valid ? eg::v16(input + k) : eg::Two8{};
#pragma unroll
    for (unsigned s = 0; s < Slices; ++s)
      sums[s] = eg::mac64(a, eg::v16(weight + k * (Packed ? 16 : 1) + s * 64 * kInner), sums[s]);
  }
  // In prefill all 16 rows are typically active. Stage their interleaved
  // MMAC fragments in LDS so each wave writes adjacent output channels.
  using deepseek_v4_w8a8_detail::ScaledDot;
  using Convert = Caster<Device::Type::kHygon>;
  constexpr unsigned width = Slices * 64;
  __shared__ __nv_bfloat16 tmp[Coalesced ? 16 : 1][width + 2];
  if (valid) {
#pragma unroll
    for (unsigned s = 0; s < Slices; ++s) {
#pragma unroll
      for (unsigned o = 0; o < 4; ++o) {
        const unsigned c = s * 64 + group + 4 * o;
        const float y = ScaledDot(sums[s][o], sq[route], scales[weight_row + c], true) * weights[route];
        const auto value = Convert::template Cast<__nv_bfloat16>(y);
        if constexpr (Coalesced) tmp[row][threadIdx.x / 64 * 16 + c] = value;
        else output[route * kHidden + col + c] = value;
      }
    }
  }
  if constexpr (Coalesced) {
    __syncthreads();
    for (unsigned i = threadIdx.x; i < tile.count * width; i += blockDim.x) {
      const unsigned r = plan.routes[tile.start + i / width];
      output[r * kHidden + blockIdx.x * width + i % width] = tmp[i / width][i % width];
    }
  }
}

// Preserve the expert-major tile order of Build. Instead of a single
// thread emitting thousands of tiles, give each expert a separate lane.
static __global__ void PrefillPlan(eg::Plan plan) {
  __shared__ unsigned counts[kExperts];
  const unsigned e = threadIdx.x;
  const unsigned count = plan.counts[e];
  counts[e] = count;
  __syncthreads();
  unsigned first = 0, tile = 0;
  for (unsigned i = 0; i < e; ++i) {
    first += counts[i];
    tile += (counts[i] + 15) / 16;
  }
  plan.cursors[e] = first;
  for (unsigned i = 0; i < count; i += 16)
    plan.tiles[tile++] = {e, first + i, min(16u, count - i)};
  if (e + 1 == kExperts) *plan.tile_count = tile;
}

template<bool Packed>
inline void run(cudaStream_t stream, const __nv_bfloat16* x, const int64_t* ids,
                const float* weights, const int8_t* gate, const float* gate_scale,
                const int8_t* down, const float* down_scale, __nv_bfloat16* output,
                float* activation, float* sx, float* sq, int8_t* qx,
                unsigned tokens, float limit, const __nv_bfloat16* logits, int64_t* routed_ids) {
  const auto* silu = std::getenv("INFINIOPS_QWEN3_W8A8_SILU_FP32");
  const bool fp32_silu = silu && std::strcmp(silu, "1") == 0;
  const auto* prefill = std::getenv("INFINIOPS_QWEN3_W8A8_PREFILL_V2");
  const bool wide = Packed && tokens >= 512 && (!prefill || std::strcmp(prefill, "0") != 0);
  const unsigned routes = tokens * kTopK;
  qx = reinterpret_cast<int8_t*>((reinterpret_cast<uintptr_t>(qx) + 15) & ~uintptr_t{15});
  const auto* opt = std::getenv("INFINIOPS_QWEN3_W8A8_BLOCKS");
  const bool blocked = opt && std::strcmp(opt, "1") == 0;
  auto* group_scales = reinterpret_cast<float*>(qx);
  if (blocked) qx += tokens * kActivationGroups * sizeof(float);
  auto* q = qx + tokens * kHidden;
  const auto plan = eg::workspace(q + routes * kInner, routes, kExperts);
  const auto capacity = eg::max_tiles(routes, kExperts);
  const unsigned tiles = routes < capacity ? routes : unsigned(capacity);
  auto* partial = reinterpret_cast<__nv_bfloat16*>(plan.tiles + capacity);
  if (logits) {
    if (!Packed || !blocked || tokens!=4 || !routed_ids)
      throw std::invalid_argument("Invalid Qwen3 fused routing geometry");
    // The fused down projection never uses the partial-output buffer.
    auto* probabilities = reinterpret_cast<float*>(partial);
    BlockInput<true><<<1 + tokens * kActivationGroups / 4,256,0,stream>>>(
        x,qx,group_scales,nullptr,routes,plan,true,logits,probabilities,routed_ids);
    BlockDecode<true,true><<<dim3(kInner / 16,tiles),256,0,stream>>>(
        qx,group_scales,gate,gate_scale,activation,plan);
    DecodeQuant<<<routes,64,0,stream>>>(activation,q,sq,routed_ids);
    ShortDown<4,1><<<dim3(kHidden/16,tokens),256,0,stream>>>(
        q,sq,probabilities,down,down_scale,routed_ids,output);
    if (cudaGetLastError()!=cudaSuccess)
      throw std::runtime_error("Qwen3 fused Top-8 experts failed");
    return;
  }
  if (tokens <= kDecode) {
    // The grouping block and per-token quantization blocks are independent.
    if (blocked) {
      BlockInput<false><<<1 + tokens * kActivationGroups / 4, 256, 0, stream>>>(
          x, qx, group_scales, ids, routes, plan, true);
      BlockDecode<Packed><<<dim3(kInner / 16, tiles), 256, 0, stream>>>(
          qx, group_scales, gate, gate_scale, activation, plan);
    } else {
      if (tokens <= 32)
        DecodePrepare<256><<<tokens + 1, 256, 0, stream>>>(x, qx, sx, ids, routes, plan);
      else
        DecodePrepare<512><<<tokens + 1, 512, 0, stream>>>(x, qx, sx, ids, routes, plan);
      DecodeGate<Packed><<<dim3(kInner / 16, tiles), 256, 0, stream>>>(
          qx, sx, gate, gate_scale, activation, plan, limit, fp32_silu);
    }
    DecodeQuant<<<routes, 64, 0, stream>>>(activation, q, sq, ids);
  } else {
    if (wide) {
      if (cudaMemsetAsync(plan.counts, 0, kExperts * sizeof(uint32_t), stream) != cudaSuccess)
        throw std::runtime_error("Qwen3 W8A8 route count reset failed");
      const auto blocks = (routes + 255) / 256;
      eg::Count<<<blocks, 256, 0, stream>>>(ids, routes, kExperts, plan.counts);
      PrefillPlan<<<1, kExperts, 0, stream>>>(plan);
      eg::Scatter<<<blocks, 256, 0, stream>>>(ids, routes, kExperts, plan);
    } else if (eg::make_plan(stream, ids, routes, kExperts, plan) != cudaSuccess)
      throw std::runtime_error("Qwen3 W8A8 expert grouping failed");
    if (blocked) {
      BlockInput<false><<<tokens * kActivationGroups / 4, 256, 0, stream>>>(
          x, qx, group_scales, ids, routes, plan, false);
      BlockPrefill<Packed><<<tiles, 256, 0, stream>>>(
          qx, group_scales, gate, gate_scale, q, sq, plan);
    } else {
      expert_wave::Quant<__nv_bfloat16><<<tokens, 256, 0, stream>>>(
          x, qx, sx, tokens, kHidden);
      PrefillGateQuant<Packed><<<tiles, 256, 0, stream>>>(
          qx, sx, gate, gate_scale, q, sq, plan, limit, fp32_silu);
    }
  }
  if constexpr (Packed) {
    if (blocked && tokens == 4) {
      ShortDown<4, 1><<<dim3(kHidden / 16, tokens), 256, 0, stream>>>(
          q, sq, weights, down, down_scale, ids, output);
      if (cudaGetLastError() != cudaSuccess)
        throw std::runtime_error("Qwen3 four-token expert launch failed");
      return;
    }
  }
  if (wide)
    DecodeDown<2, Packed, true><<<dim3(kHidden / 128, tiles), 256, 0, stream>>>(
        q, sq, weights, down, down_scale, partial, plan);
  else if (tokens <= 4)
    DecodeDown<1, Packed><<<dim3(kHidden / 64, tiles), 256, 0, stream>>>(
        q, sq, weights, down, down_scale, partial, plan);
  else if (tokens <= kDecode || Packed)
    DecodeDown<2, Packed><<<dim3(kHidden / 128, tiles), 256, 0, stream>>>(
        q, sq, weights, down, down_scale, partial, plan);
  else
    eg::Down<true, 4, true, kHidden><<<dim3(tiles, kHidden / 256), 256, 0, stream>>>(
        q, sq, weights, down, down_scale, partial, plan, kHidden, kInner, 0);
  if (wide)
    CombineRoutes<8><<<tokens * (kHidden / 1024), 128, 0, stream>>>(partial, ids, output);
  else if (tokens <= kDecode)
    CombineRoutes<2><<<tokens * (kHidden / 256), 128, 0, stream>>>(partial, ids, output);
  else
    eg::Combine<kHidden><<<tokens * (kHidden / 256), 256, 0, stream>>>(
        partial, ids, output, tokens, kTopK, kExperts, kHidden, 0, 1.0f);
  if (cudaGetLastError() != cudaSuccess)
    throw std::runtime_error("Qwen3 W8A8 expert launch failed");
}
}  // namespace infini::ops::qwen3_w8a8
