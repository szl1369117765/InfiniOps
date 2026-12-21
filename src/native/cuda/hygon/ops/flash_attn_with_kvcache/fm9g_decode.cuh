#pragma once
#include "decode.cuh"

namespace infini::ops::hygon_cache_decode {

// FM9G TP8 decode: a CTA owns one 64-token interval of one head. Intervals
// never straddle a 256-token KV page. Keep all softmax statistics in FP32.
template <class T>
struct alignas(16) MhaVector {
  T x[8];
};

template <class T, int Span = 64>
__global__ __launch_bounds__(512) void MhaPageSplit(
    const T* q, const T* k, const T* v, const int32_t* lengths,
    const int32_t* table, Layout s, float scale, float* work) {
  using Convert = Caster<Device::Type::kHygon>;
  using Vec = MhaVector<T>;
  const int h = blockIdx.x, part = blockIdx.y, b = blockIdx.z;
  const int t = threadIdx.x, col = t & 15, group = t >> 4;
  const int first = part * Span, remaining = max(lengths[b], 0) - first;
  if (remaining <= 0) return;
  const int page = table[b * s.tb + part / (256 / Span)];
  const int row = (b * 8 + h) * gridDim.y + part;
  float* stats = work + s.batch * 8 * gridDim.y * 128 + row * 2;
  if (page < 0 || page >= s.pages) {
    if (t < 128) work[row * 128 + t] = 0;
    if (!t) { stats[0] = -INFINITY; stats[1] = 0; }
    return;
  }

  const int offset = h * 128 + col * 8;
  const int base = (page * 256 + (first & 255)) * 1024 + offset;
  const Vec query = *reinterpret_cast<const Vec*>(q + b * s.qb + offset);
  Vec keys[Span/32], values[Span/32];
#pragma unroll
  for (int i = 0; i < Span/32; ++i) {
    const int addr = base + min(group + 32 * i, remaining - 1) * 1024;
    keys[i] = *reinterpret_cast<const Vec*>(k + addr);
    values[i] = *reinterpret_cast<const Vec*>(v + addr);
  }

  float score[Span/32];
#pragma unroll
  for (int i = 0; i < Span/32; ++i) {
    float dot = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j)
      dot = fmaf(Convert::template Cast<float>(query.x[j]),
                 Convert::template Cast<float>(keys[i].x[j]), dot);
#pragma unroll
    for (int d = 8; d; d >>= 1)
      dot += __shfl_xor_sync(0xffffffffffffffffull, dot, d, 16);
    score[i] = group + 32 * i < remaining ? dot * scale : -INFINITY;
  }
  __shared__ float maxima[32], sums[32], partial[32][128];
  float max_score = score[0];
#pragma unroll
  for(int i=1;i<Span/32;i++) max_score=fmaxf(max_score,score[i]);
  if (!col) maxima[group] = max_score;
  __syncthreads();
  float top = maxima[t & 31];
#pragma unroll
  for (int d = 16; d; d >>= 1)
    top = fmaxf(top, __shfl_xor_sync(0xffffffffffffffffull, top, d, 32));


  float factors[Span/32], z=0.f;
#pragma unroll
  for(int i=0;i<Span/32;++i) {
    factors[i]=expf(score[i]-top);
    z+=factors[i];
  }
  if (!col) sums[group]=z;
#pragma unroll
  for (int j=0;j<8;++j) {
    float acc=factors[0]*Convert::template Cast<float>(values[0].x[j]);
#pragma unroll
    for(int i=1;i<Span/32;++i)
      acc=fmaf(factors[i],Convert::template Cast<float>(values[i].x[j]),acc);
    partial[group][(j*16+col)^((group&1)*16)]=acc;
  }
  __syncthreads();
  if (t < 128) {
    float value = 0;
#pragma unroll
    for (int i = 0; i < 32; ++i)
      value += partial[i][t ^ ((i & 1) * 16)];
    work[row * 128 + t] = value;
    if (!t) {
      float sum = 0;
#pragma unroll
      for (int i = 0; i < 32; ++i) sum += sums[i];
      stats[0] = top;
      stats[1] = sum;
    }
  }
}

template <class T>
__global__ __launch_bounds__(512) void MhaPageMerge(
    T* out, const float* work, const int32_t* lengths, int parts) {
  using Convert = Caster<Device::Type::kHygon>;
  const int row = blockIdx.x, t = threadIdx.x, lane = t & 63;
  const int length = max(0, min(lengths[row / 8], parts * 64));
  const int used = (length + 63) / 64;
  const float* stats = work + gridDim.x * parts * 128 + row * parts * 2;
  __shared__ float weight[128], partial[4][128];
  float top = -INFINITY;
  for (int i = lane; i < used; i += 64) top = fmaxf(top, stats[2 * i]);
#pragma unroll
  for (int d = 32; d; d >>= 1)
    top = fmaxf(top, __shfl_xor_sync(0xffffffffffffffffull, top, d, 64));
  float sum = 0;
  for (int i = lane; i < used; i += 64) {
    float factor = top == -INFINITY ? 0 : expf(stats[2 * i] - top);
    if (t < 64) weight[i] = factor;
    sum += factor * stats[2 * i + 1];
  }
#pragma unroll
  for (int d = 32; d; d >>= 1)
    sum += __shfl_xor_sync(0xffffffffffffffffull, sum, d, 64);
  __syncthreads();
  const int c = t & 127, g = t >> 7;
  float acc = 0;
  for (int i = g; i < used; i += 4)
    acc = fmaf(weight[i], work[(row * parts + i) * 128 + c], acc);
  partial[g][c] = acc;
  __syncthreads();
  if (t < 128) {
    float result = (partial[0][t] + partial[1][t]) + (partial[2][t] + partial[3][t]);
    out[row * 128 + (t & 15) * 8 + (t >> 4)] =
        Convert::template Cast<T>(sum > 0 ? result / sum : 0.f);
  }
}

template <class T, int Parts, int Span = 64>
__global__ __launch_bounds__(512) void MhaMergeFour(
    T* out, const float* work, const int32_t* lengths) {
  constexpr int parts = Parts;
  using Convert = Caster<Device::Type::kHygon>;
  const int row = blockIdx.x, t = threadIdx.x, lane = t & 63;
  const int length = max(0, min(lengths[row / 8], parts * Span));
  const int used = (length + Span - 1) / Span;
  const float* stats = work + gridDim.x * parts * 128 + row * parts * 2;
  // Overlap the read of each split with the softmax reduction. Avoid
  // reading uninitialized slots on a short final page.
  const int c = t & 127, g = t >> 7;
  float values[Parts / 4];
#pragma unroll
  for(int j=0;j<Parts/4;++j) {
    int i = j*4 + g;
    values[j] = i < used ? work[(row*parts + i)*128 + c] : 0.f;
  }
  __shared__ float weight[Parts], partial[4][128];
  float top = -INFINITY;
  for (int i = lane; i < used; i += 64) top = fmaxf(top, stats[2 * i]);
#pragma unroll
  for (int d = 32; d; d >>= 1)
    top = fmaxf(top, __shfl_xor_sync(0xffffffffffffffffull, top, d, 64));
  float sum = 0;
  for (int i = lane; i < used; i += 64) {
    float factor = top == -INFINITY ? 0 : expf(stats[2 * i] - top);
    if (t < 64) weight[i] = factor;
    sum += factor * stats[2 * i + 1];
  }
#pragma unroll
  for (int d = 32; d; d >>= 1)
    sum += __shfl_xor_sync(0xffffffffffffffffull, sum, d, 64);
  __syncthreads();
  float acc = 0;
#pragma unroll
  for (int j=0; j<Parts/4; ++j) {
    const int i = j*4 + g;
    if(i < used) acc = fmaf(weight[i],values[j],acc);
  }
  partial[g][c] = acc;
  __syncthreads();
  if (t < 128) {
    float result = (partial[0][t] + partial[1][t]) + (partial[2][t] + partial[3][t]);
    out[row * 128 + (t & 15) * 8 + (t >> 4)] =
        Convert::template Cast<T>(sum > 0 ? result / sum : 0.f);
  }
}

}  // namespace infini::ops::hygon_cache_decode
