#pragma once

// Fused Qwen3 TP8 output for four concurrent requests. Each wave evaluates
// one or more of the eight routes. Preserve per-route rounding and top-k order.
template<unsigned Waves, unsigned Unroll>
static __global__ __launch_bounds__(64*Waves) void ShortDown(
    const int8_t* __restrict__ q, const float* __restrict__ sq,
    const float* __restrict__ weights, const int8_t* __restrict__ down,
    const float* __restrict__ scales, const int64_t* __restrict__ ids,
    __nv_bfloat16* __restrict__ output) {
  using Convert = Caster<Device::Type::kHygon>;
  using deepseek_v4_w8a8_detail::ScaledDot;
  constexpr unsigned Batch = kTopK / Waves;
  const unsigned token=blockIdx.y, column=blockIdx.x * 16;
  const unsigned wave=threadIdx.x/64, lane=threadIdx.x%64;
  const unsigned group=lane/16, row=lane%16;
  __shared__ float partial[kTopK][16];
  float total[4]{};
#pragma unroll Unroll
  for(unsigned i=0;i<Batch;++i) {
    const unsigned k=wave*Batch+i, route=token*kTopK+k;
    const uint64_t id=ids[route];
    const bool valid=id<kExperts;
    const unsigned offset=(valid?unsigned(id):0)*kHidden+column;
    eg::Int4 sum{};
    if(valid){
      const auto* w=down+offset*kInner+row*16+group*256;
      const auto* x=q+route*kInner+group*16;
#pragma unroll
      for(unsigned j=0;j<kInner;j+=64)
        sum=eg::mac64(eg::v16(x+j),eg::v16(w+16*j),sum);
    }
    if(!row) {
#pragma unroll
      for(unsigned z=0;z<4;++z) {
        const unsigned c=group+z*4;
        float v=valid?ScaledDot(sum[z],sq[route],scales[offset+c],true)*weights[route]:0.f;
        v=Convert::Cast<float>(Convert::Cast<__nv_bfloat16>(v));
        if constexpr(Waves==1) total[z]+=v;
        else partial[k][c]=v;
      }
    }
  }
  if constexpr(Waves==1) {
    if(!row){
#pragma unroll
      for(unsigned z=0;z<4;++z)
        output[token*kHidden+column+group+4*z]=Convert::Cast<__nv_bfloat16>(total[z]);
    }
  } else {
    __syncthreads();
    if(threadIdx.x<16) {
      float v=0;
#pragma unroll
      for(unsigned j=0;j<kTopK;++j) v+=partial[j][threadIdx.x];
      output[token*kHidden+column+threadIdx.x]=Convert::Cast<__nv_bfloat16>(v);
    }
  }
}
