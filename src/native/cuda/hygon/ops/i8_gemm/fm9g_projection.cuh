#pragma once

// Each wave computes 16 output channels for up to 16 requests.
// A lane reads 16 successive bytes, two MMAC operations per 64-channel tile.
// K=3696 ends with 48 bytes: no load into the next request or output row.
template<unsigned K, unsigned N, unsigned Split, bool Panel=false, int Unroll=4>
static __global__ void __launch_bounds__(Split*64) FMDecode(__nv_bfloat16* y, const int8_t* x, const float* sx,
    const int8_t* w, const float* sw, const __nv_bfloat16* bias, unsigned rows) {
#if defined(__gfx936__)
  static_assert(K%16==0 && N%16==0);
  using V4=int __attribute__((ext_vector_type(4)));
  const unsigned lane=threadIdx.x%64, wave=threadIdx.x/64;
  const unsigned row=lane%16, group=lane/16;
  const unsigned col=blockIdx.x*16;
  const auto* a=x+(row<rows?row:0)*K;
  const auto* b=Panel ? w+col*K+row*16 : w+(col+row)*K;
  V4 dots{};
  constexpr unsigned step=64*Split;
  constexpr unsigned bulk=K/step*step;
  const unsigned off=wave*64+group*16;
  #pragma unroll Unroll
  for(unsigned i=0;i<bulk;i+=step) {
    const unsigned k=i+off;
    V4 aa=*reinterpret_cast<const V4*>(a+k);
    V4 bb=*reinterpret_cast<const V4*>(b+(Panel ? k*16 : k));
    dots=__builtin_hcu_mmac_i32_16x16x32_i8(aa.xy,bb.xy,dots);
    dots=__builtin_hcu_mmac_i32_16x16x32_i8(aa.zw,bb.zw,dots);
  }
  if constexpr(bulk<K){
    const unsigned k=bulk+off;
    V4 aa=k<K?*reinterpret_cast<const V4*>(a+k):V4{};
    V4 bb=k<K?*reinterpret_cast<const V4*>(b+(Panel ? k*16 : k)):V4{};
    dots=__builtin_hcu_mmac_i32_16x16x32_i8(aa.xy,bb.xy,dots);
    dots=__builtin_hcu_mmac_i32_16x16x32_i8(aa.zw,bb.zw,dots);
  }
  if constexpr(Split>1) {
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
    float v=ScaleDot(dots[j],sx[row],sw[c]);
    asm volatile("" : "+v"(v));
    if(bias)v+=Caster<Device::Type::kHygon>::Cast<float>(bias[c]);
    y[row*N+c]=RoundOutput<__nv_bfloat16>(v);
  }
  return;
#endif
}
