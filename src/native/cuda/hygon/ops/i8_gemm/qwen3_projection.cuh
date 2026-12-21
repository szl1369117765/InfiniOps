#pragma once

// Include after ScaleDot and RoundOutput in hygon_i8_gemm. Keep the joint
// FP32 scaling and BF16 conversion used by the default integer GEMM epilogue.

template<unsigned In, unsigned Out, unsigned Split>
static __global__ void QwenProjection(__nv_bfloat16* y,
    const int8_t* x, const float* sx, const int8_t* w, const float* sw, unsigned rows) {
#if defined(__gfx936__)
  static_assert(In % (64 * Split) == 0 && Out % 16 == 0);
  using V2 = int __attribute__((ext_vector_type(2)));
  using V4 = int __attribute__((ext_vector_type(4)));
  const unsigned row = threadIdx.x % 16, group = threadIdx.x / 16 % 4, wave = threadIdx.x / 64;
  const unsigned col = blockIdx.x * 16;
  const unsigned off = wave * 64 + group * 16;
  const auto* a = x + (row < rows ? row : 0) * In + off;
  const auto* b = w + (col + row) * In + off;
  V4 dots{};
#pragma unroll 4
  for (unsigned k = 0; k < In; k += Split * 64) {
    const auto* aa = reinterpret_cast<const V2*>(a + k);
    const auto* bb = reinterpret_cast<const V2*>(b + k);
    dots = __builtin_hcu_mmac_i32_16x16x32_i8(aa[0], bb[0], dots);
    dots = __builtin_hcu_mmac_i32_16x16x32_i8(aa[1], bb[1], dots);
  }
  if constexpr (Split > 1) {
    __shared__ V4 tmp[Split][64];
    const unsigned lane = threadIdx.x % 64;
    if (wave) tmp[wave][lane] = dots;
    __syncthreads();
    if (wave) return;
#pragma unroll
    for (unsigned i = 1; i < Split; ++i) dots += tmp[i][lane];
  }
  if (row >= rows) return;
#pragma unroll
  for (unsigned j = 0; j < 4; ++j) {
    const unsigned c = col + group + 4 * j;
    float v = ScaleDot(dots[j], sx[row], sw[c]);
    asm volatile("" : "+v"(v));
    y[row * Out + c] = RoundOutput<__nv_bfloat16>(v);
  }
#endif
}

// MMAC returns INT32 partials. Each input group has its own scale;
// a single scale after the complete dot product would be incorrect.
template <unsigned K, unsigned N, unsigned Split, bool Panel = false>
static __global__ void QwenBlockProjection(__nv_bfloat16* y, const int8_t* x, const float* sx,
                                           const int8_t* w, const float* sw, unsigned rows) {
#if defined(__gfx936__)
  using V2 = int __attribute__((ext_vector_type(2)));
  using V4 = int __attribute__((ext_vector_type(4)));
  using F4 = float __attribute__((ext_vector_type(4)));
  const unsigned lane = threadIdx.x % 64, wave = threadIdx.x / 64;
  const unsigned row = blockIdx.y * 16 + lane % 16, group = lane / 16;
  const unsigned col = blockIdx.x * 16;
  const unsigned r = row < rows ? row : 0;
  constexpr unsigned ng = K == 4096 ? 16 : 8;
  constexpr unsigned width = K / ng;
  const auto* a = x + r * K + group * 16;
  const auto* b = w + col * K + (Panel ? (lane % 16) * 16 + group * 256
                                         : (lane % 16) * K + group * 16);
  F4 sum{};
#pragma unroll 4
  for (unsigned j = wave; j < ng; j += Split) {
    V4 dots{};
    const float scale = sx[r * ng + j];
#pragma unroll 4
    for (unsigned k = 0; k < width; k += 64) {
      const auto* aa = reinterpret_cast<const V2*>(a + j * width + k);
      const auto* bb = reinterpret_cast<const V2*>(b + (j * width + k) * (Panel ? 16 : 1));
      dots = __builtin_hcu_mmac_i32_16x16x32_i8(aa[0], bb[0], dots);
      dots = __builtin_hcu_mmac_i32_16x16x32_i8(aa[1], bb[1], dots);
    }
    sum += __builtin_convertvector(dots, F4) * scale;
  }
  if constexpr (Split > 1) {
    __shared__ F4 tmp[Split][64];
    if (wave) tmp[wave][lane] = sum;
    __syncthreads();
    if (wave) return;
#pragma unroll
    for (unsigned i = 1; i < Split; i++) sum += tmp[i][lane];
  }
  if (row >= rows) return;
#pragma unroll
  for (unsigned j = 0; j < 4; j++) {
    const unsigned c = col + group + 4 * j;
    y[row * N + c] = RoundOutput<__nv_bfloat16>(sum[j] * sw[c]);
  }
#endif
}
