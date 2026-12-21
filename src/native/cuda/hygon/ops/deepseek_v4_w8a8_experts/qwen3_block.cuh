#pragma once
// Included in qwen3_w8a8 after the route planner. Gate and up reuse the
// same INT8 activation fragments. Dequantize each INT32 partial with its
// group scale before applying the output channel weight scale.
// Blockwise symmetric A8. One wave reduces one group of at most 1024 columns.
template<bool Fused = false>
static __global__ __launch_bounds__(256) void BlockInput(const __nv_bfloat16* x, int8_t* q,
                                                         float* sx, const int64_t* ids,
                                                         unsigned routes, eg::Plan plan,
                                                         bool decode, const __nv_bfloat16* logits = nullptr,
                                                         float* scores = nullptr, int64_t* routed_ids = nullptr) {
  if (decode && !blockIdx.x) {
    if constexpr (Fused) SoftmaxPlan4(logits,scores,routed_ids,plan);
    else DecodePlan(ids, routes, plan);
    return;
  }
  const unsigned wave = threadIdx.x / 64, lane = threadIdx.x % 64;
  const unsigned group = (blockIdx.x - unsigned(decode)) * 4 + wave;
  const unsigned width = kHidden / kActivationGroups;
  const unsigned base = group * width + lane;
  constexpr unsigned values = kHidden / kActivationGroups / 64;
  float vals[values], peak = 1.e-10f;
#pragma unroll
  for (unsigned i = 0; i < values; i++) {
    vals[i] = Caster<Device::Type::kHygon>::Cast<float>(x[base + i * 64]);
    peak = fmaxf(peak, fabsf(vals[i]));
  }
#pragma unroll
  for (unsigned d = 32; d; d /= 2)
    peak = fmaxf(peak, __shfl_xor_sync(0xffffffffffffffffull, peak, d, 64));

  if (!lane) sx[group] = peak / 127.0f;
  const float inv = 127.0f / peak;
#pragma unroll
  for (unsigned i = 0; i < values; i++) {
    q[base + i * 64] = static_cast<int8_t>(min(max(__float2int_rn(vals[i] * inv), -127), 127));
  }
}

// Keep both projections in FP32 through SwiGLU. Round only its result
// before the per-route INT8 quantizer for the down projection.
static __device__ __forceinline__ float BlockActivate(float gate, float up, float sg, float su) {
  using Convert = Caster<Device::Type::kHygon>;
  float a = gate * sg, b = up * su;
  float result = (a * (1.0f / (1.0f + expf(-a)))) * b;
  return Convert::Cast<float>(Convert::Cast<__nv_bfloat16>(result));
}

using BlockVec = float __attribute__((ext_vector_type(4)));
template <bool Packed, bool Fused = false>
static __global__ __launch_bounds__(256) void BlockDecode(const int8_t* __restrict__ x,
                                                          const float* __restrict__ sx,
                                                          const int8_t* __restrict__ w,
                                                          const float* __restrict__ sw,
                                                          float* __restrict__ act, eg::Plan plan) {
  if (blockIdx.y >= *plan.tile_count) return;
  const auto tile = plan.tiles[blockIdx.y];
  const unsigned lane = threadIdx.x % 64, wave = threadIdx.x / 64;
  const unsigned row = lane % 16, group = lane / 16, col = blockIdx.x * 16;
  const bool valid = row < tile.count;
  const unsigned route = valid ? (Fused ? ((tile.start >> (8 * (row % 4))) & 255u)
                                          : plan.routes[tile.start + row]) : 0;
  // Each wave owns one contiguous quarter of K. Reduce dequantized
  // partials, since adjacent activation groups can have different scales.
  const unsigned start = group * 16 + wave * (kHidden / 4);
  const unsigned weight_row = tile.expert * (2 * kInner) + col;
  const int8_t* input = x + route / kTopK * kHidden + start;
  const int8_t* gate =
      w + weight_row * kHidden + (Packed ? 16 * (row + start) : row * kHidden + start);
  const int8_t* up = gate + kInner * kHidden;
  const unsigned width = kHidden / kActivationGroups;
  BlockVec g{}, u{};
#pragma unroll
  for (unsigned first = 0; first < kHidden / 4; first += width) {
    eg::Int4 gg{}, uu{};
#pragma unroll 4
    for (unsigned k = first; k < first + width; k += 64) {
      const auto a = eg::v16(input + k);
      gg = eg::mac64(a, eg::v16(gate + k * (Packed ? 16 : 1)), gg);
      uu = eg::mac64(a, eg::v16(up + k * (Packed ? 16 : 1)), uu);
    }
    const float scale =
        sx[route / kTopK * kActivationGroups + (wave * (kHidden / 4) + first) / width];
    g += __builtin_convertvector(gg, BlockVec) * scale;
    u += __builtin_convertvector(uu, BlockVec) * scale;
  }
  __shared__ BlockVec parts[2][4][64];
  if (wave) {
    parts[0][wave][lane] = g;
    parts[1][wave][lane] = u;
  }
  __syncthreads();
  if (wave || !valid) return;
#pragma unroll
  for (unsigned i = 1; i < 4; i++) {
    g += parts[0][i][lane];
    u += parts[1][i][lane];
  }
#pragma unroll
  for (unsigned i = 0; i < 4; i++) {
    const unsigned c = group + 4 * i;
    act[route * kInner + col + c] =
        BlockActivate(g[i], u[i], sw[weight_row + c], sw[weight_row + c + kInner]);
  }
}

template <bool Packed>
static __global__ __launch_bounds__(256) void BlockPrefill(
    const int8_t* __restrict__ x, const float* __restrict__ sx, const int8_t* __restrict__ w,
    const float* __restrict__ sw, int8_t* __restrict__ q, float* __restrict__ sq, eg::Plan plan) {
  if (blockIdx.x >= *plan.tile_count) return;
  constexpr unsigned slices = kInner / 64;
  const auto tile = plan.tiles[blockIdx.x];
  const unsigned row = threadIdx.x % 16, group = threadIdx.x / 16 % 4;
  const unsigned wave = threadIdx.x / 64, col = wave * 16;
  const bool valid = row < tile.count;
  const unsigned route = valid ? plan.routes[tile.start + row] : 0;
  const unsigned weight_row = tile.expert * (2 * kInner) + col;
  const int8_t* input = x + route / kTopK * kHidden + group * 16;
  const int8_t* gate =
      w + weight_row * kHidden + (Packed ? 16 * (row + group * 16) : row * kHidden + group * 16);
  const int8_t* up = gate + kInner * kHidden;
  BlockVec g[slices]{}, u[slices]{};
  const unsigned width = kHidden / kActivationGroups;
#pragma unroll 2
  for (unsigned first = 0; first < kHidden; first += width) {
    eg::Int4 gg[slices]{}, uu[slices]{};
#pragma unroll 4
    for (unsigned k = first; k < first + width; k += 64) {
      const auto a = valid ? eg::v16(input + k) : eg::Two8{};
#pragma unroll
      for (unsigned s = 0; s < slices; s++) {
        const unsigned off = k * (Packed ? 16 : 1) + s * 64 * kHidden;
        gg[s] = eg::mac64(a, eg::v16(gate + off), gg[s]);
        uu[s] = eg::mac64(a, eg::v16(up + off), uu[s]);
      }
    }
    const float scale = sx[route / kTopK * kActivationGroups + first / width];
#pragma unroll
    for (unsigned s = 0; s < slices; s++) {
      g[s] += __builtin_convertvector(gg[s], BlockVec) * scale;
      u[s] += __builtin_convertvector(uu[s], BlockVec) * scale;
    }
  }
  float v[slices][4], maximum = 1.0e-10f;
#pragma unroll
  for (unsigned s = 0; s < slices; ++s) {
#pragma unroll
    for (unsigned o = 0; o < 4; ++o) {
      const unsigned c = weight_row + s * 64 + group + o * 4;
      v[s][o] = BlockActivate(g[s][o], u[s][o], sw[c], sw[c + kInner]);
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
