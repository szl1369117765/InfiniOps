#pragma once
namespace infini::ops::hygon_i8_gemm {
// One wave per activation group, four rows, a tile of 16 output columns.
template<int K, int N, int Slice, int Tiles>
static __global__ __launch_bounds__(Slice*64) void Qwen3FourRowProjection(
    __nv_bfloat16* __restrict__ y, const __nv_bfloat16* __restrict__ x,
    const int8_t* __restrict__ w, const float* __restrict__ sw) {
#if defined(__gfx936__)
  using V2 = int __attribute__((ext_vector_type(2)));
  using V4 = int __attribute__((ext_vector_type(4)));
  using F4 = float __attribute__((ext_vector_type(4)));
  constexpr unsigned G=K==4096?16:8, W=K/G, V=W/16;
  constexpr unsigned Split=K==4096?4:1;
  constexpr auto Mask=0xffffffffffffffffull;
  const unsigned tid=threadIdx.x, wave=tid/64, lane=tid%64;
  const unsigned row=lane/16, part=lane%16, col=blockIdx.x*16*Tiles;
  __shared__ int dots[Tiles][G][4][16];
  __shared__ float scales[G][4];
#pragma unroll
  for(unsigned j=wave;j<G;j+=Slice){
    const auto* xp=x+row*K+j*W+part*V;
    __nv_bfloat16 values[V];
    __builtin_memcpy(values,__builtin_assume_aligned(xp,16),sizeof(values));
    V4 wt[Tiles][W/64];
#pragma unroll
    for(int s=0;s<Tiles;++s){
      const auto* wp=w+(col+s*16)*K+j*W*16+part*16+row*256;
#pragma unroll
      for(unsigned i=0;i<W/64;i++)
        wt[s][i]=*reinterpret_cast<const V4*>(wp+i*1024);
    }
    float peak=1.e-10f;
#pragma unroll
    for(unsigned i=0;i<V;i++)
      peak=fmaxf(peak,fabsf(__bfloat162float(values[i])));
#pragma unroll
    for(unsigned d=8;d;d/=2)peak=fmaxf(peak,__shfl_xor_sync(Mask,peak,d,64));
    if(!part)scales[j][row]=hygon_dynamic_int8::Divide127(peak);
    const float inv=127.f/peak;
    unsigned data[V/4]{};
#pragma unroll
    for(unsigned i=0;i<V;++i) {
      const int z=__float2int_rn(__bfloat162float(values[i])*inv);
      data[i/4]|=unsigned(uint8_t(min(max(z,-127),127)))<<(8*(i%4));
    }
    V4 sum[Tiles]{};
#pragma unroll
    for(unsigned i=0;i<W/64;i++) {
      const unsigned source=(part%4)*16+(i*64+row*16)/V;
      V2 a[2];
#pragma unroll
      for(unsigned u=0;u<4;u++)
        a[u/2][u%2]=__shfl_sync(Mask,data[u%(V/4)],source+u/(V/4),64);
#pragma unroll
      for(int s=0;s<Tiles;++s) {
        sum[s]=__builtin_hcu_mmac_i32_16x16x32_i8(a[0],wt[s][i].xy,sum[s]);
        sum[s]=__builtin_hcu_mmac_i32_16x16x32_i8(a[1],wt[s][i].zw,sum[s]);
      }
    }
    if(part<4) {
#pragma unroll
      for(int s=0;s<Tiles;++s)
#pragma unroll
        for(unsigned c=0;c<4;c++) dots[s][j][part][row+4*c]=sum[s][c];
    }
  }
  __syncthreads();
  if(tid < 64*Tiles){
    float acc[Split]{};
#pragma unroll
    for(unsigned i=0;i<G;++i)
      acc[i%Split]+=float(dots[wave][i][row][part])*scales[i][row];
#pragma unroll
    for(unsigned j=1;j<Split;++j)acc[0]+=acc[j];
    const unsigned dst=col+wave*16+part;
    y[row*N+dst]=RoundOutput<__nv_bfloat16>(acc[0]*sw[dst]);
  }
#endif
}

}  // namespace infini::ops::hygon_i8_gemm
