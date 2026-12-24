#pragma once

// Each wave computes 16 output channels for up to 16 requests.
// A lane reads 16 successive bytes, two MMAC operations per 64-channel tile.
// K=3696 ends with 48 bytes: no load into the next request or output row.
template<unsigned K, unsigned N, unsigned Split, bool Panel=false, int Unroll=4, bool Interleaved=false,
         bool StreamWeights=Interleaved>
static __global__ void __launch_bounds__(Split*64) FMDecode(__nv_bfloat16* y, const int8_t* x, const float* sx,
    const int8_t* w, const float* sw, const __nv_bfloat16* bias, unsigned rows) {
#if defined(__gfx936__)
  static_assert(K%16==0 && N%16==0);
  using V4=int __attribute__((ext_vector_type(4)));
  const unsigned lane=threadIdx.x%64, wave=threadIdx.x/64;
  const unsigned row=lane%16, group=lane/16;
  const unsigned col=blockIdx.x*16;
  const auto* a=x+(Interleaved ? row*16 : (row<rows?row:0)*K);
  const auto* b=Panel ? w+col*K+row*16 : w+(col+row)*K;
  V4 dots{};
  constexpr unsigned step=64*Split;
  constexpr unsigned bulk=K/step*step;
  const unsigned off=wave*64+group*16;
  #pragma unroll Unroll
  for(unsigned i=0;i<bulk;i+=step) {
    const unsigned k=i+off;
    V4 aa=*reinterpret_cast<const V4*>(a+(Interleaved ? k*16 : k));
    const auto* tile=reinterpret_cast<const V4*>(b+(Panel ? k*16 : k));
    // Weights are streamed once per step. Keep the hot activation tiles cached.
    V4 bb=StreamWeights ? __builtin_nontemporal_load(tile) : *tile;
    dots=__builtin_hcu_mmac_i32_16x16x32_i8(aa.xy,bb.xy,dots);
    dots=__builtin_hcu_mmac_i32_16x16x32_i8(aa.zw,bb.zw,dots);
  }
  if constexpr(bulk<K){
    const unsigned k=bulk+off;
    V4 aa=k<K?*reinterpret_cast<const V4*>(a+(Interleaved ? k*16 : k)):V4{};
    V4 bb=k<K?*reinterpret_cast<const V4*>(b+(Panel ? k*16 : k)):V4{};
    dots=__builtin_hcu_mmac_i32_16x16x32_i8(aa.xy,bb.xy,dots);
    dots=__builtin_hcu_mmac_i32_16x16x32_i8(aa.zw,bb.zw,dots);
  }
  // Only the W8A8 long graph uses the streaming paths. All 16 rows are valid.
  static_assert(!StreamWeights || (Panel && Split>=4));
  constexpr bool ParallelReduce=StreamWeights && K==3696;
  constexpr bool Prefetch=StreamWeights && !ParallelReduce;
  float scales[4], offsets[4];
  if constexpr(Prefetch) {
    // Fetch scales and optional bias before the barrier on the output wave.
    if(!wave) {
      #pragma unroll
      for(unsigned j=0;j<4;++j) {
        const unsigned c=col+group+j*4;
        scales[j]=__fmul_rn(sx[row],sw[c]);
        offsets[j]=bias ? Caster<Device::Type::kHygon>::Cast<float>(bias[c]) : 0.f;
        asm volatile("" : "+v"(scales[j]), "+v"(offsets[j]));
      }
    }
  }
  if constexpr(ParallelReduce) {
    // Shorter, non-power-of-two K: distribute the four output groups across
    // four waves. Sum the same int32 partials in the same order.
    __shared__ int partial[4][Split][64];
    #pragma unroll
    for(unsigned j=0;j<4;++j)partial[j][wave][lane]=dots[j];
    __syncthreads();
    if(wave>=4)return;
    const unsigned c=col+group+wave*4;
    int dot=0;
    #pragma unroll
    for(unsigned s=0;s<Split;++s)dot+=partial[wave][s][lane];
    float v=ScaleDot(dot,sx[row],sw[c]);
    asm volatile("" : "+v"(v));
    if(bias)v+=Caster<Device::Type::kHygon>::Cast<float>(bias[c]);
    y[row*N+c]=RoundOutput<__nv_bfloat16>(v);
    return;
  } else if constexpr(Split>1) {
    __shared__ V4 tmp[Split][64];
    if(wave)tmp[wave][lane]=dots;
    __syncthreads();
    if(wave)return;
    #pragma unroll
    for(unsigned s=1;s<Split;++s)dots+=tmp[s][lane];
  }
  if(row>=rows)return;
  #pragma unroll
  for(unsigned j=0;j<4;++j) {
    const unsigned c=col+group+j*4;
    float v=Prefetch ? __fmul_rn(float(dots[j]),scales[j]) : ScaleDot(dots[j],sx[row],sw[c]);
    asm volatile("" : "+v"(v));
    if(bias)v+=Prefetch ? offsets[j] : Caster<Device::Type::kHygon>::Cast<float>(bias[c]);
    y[row*N+c]=RoundOutput<__nv_bfloat16>(v);
  }
  return;
#endif
}
