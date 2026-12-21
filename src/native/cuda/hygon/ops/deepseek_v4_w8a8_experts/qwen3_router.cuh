#pragma once

// Four waves compute Top-8 once, alongside the independent quantization CTAs.
// The per-expert mask groups the 32 unique (token, expert) combinations.
static __device__ __forceinline__ void SoftmaxPlan4(
    const __nv_bfloat16* logits, float* weights, int64_t* ids, eg::Plan plan) {
  constexpr auto mask = 0xffffffffffffffffull;
  const unsigned t=threadIdx.x, token=t/64, lane=t%64;
  using Convert = Caster<Device::Type::kHygon>;
  __shared__ unsigned selected[kExperts], expert_id[32];
  if(t<kExperts) selected[t]=0;
  __syncthreads();
  float lo=Convert::Cast<float>(logits[token*kExperts+lane]);
  float hi=Convert::Cast<float>(logits[token*kExperts+lane+64]);
  float peak=fmaxf(-std::numeric_limits<float>::max(),fmaxf(lo,hi));
#pragma unroll
  for(int d=32;d;d>>=1)peak=fmaxf(peak,__shfl_xor_sync(mask,peak,d,64));
  lo=expf(lo-peak); hi=expf(hi-peak);
  float sum=lo+hi;
#pragma unroll
  for(int d=32;d;d>>=1)sum+=__shfl_xor_sync(mask,sum,d,64);
  lo/=sum; hi/=sum;
  if(!isfinite(lo))lo=0;
  if(!isfinite(hi))hi=0;
  float score=0, denom=0;
  unsigned id=0;
#pragma unroll
  for(unsigned j=0;j<kTopK;++j){
    float v=fmaxf(lo,hi);
#pragma unroll
    for(int d=32;d;d>>=1)v=fmaxf(v,__shfl_xor_sync(mask,v,d,64));
    const auto left=__ballot_sync(mask,lo==v), right=__ballot_sync(mask,hi==v);
    const unsigned best=left ? __ffsll(left)-1 : 63+__ffsll(right);
    if(lane==j){score=v;id=best;}
    denom+=v;
    if(lane==best)lo=-1.f;
    if(lane+64==best)hi=-1.f;
  }
  if(lane<kTopK){
    const unsigned route=token*kTopK+lane;
    if(denom>0)score*=1.f/denom;
    weights[route]=score;
    ids[route]=id;
    expert_id[route]=id;
    atomicOr(selected+id,1u<<route);
  }
  __syncthreads();
  if(token==0){
    const unsigned expert=expert_id[lane%32];
    unsigned bits=selected[expert];
    const bool first=lane<32 && !(bits & ((1u<<(lane%32))-1));
    const unsigned leaders=unsigned(__ballot_sync(mask,first));
    if(!lane)*plan.tile_count=__popc(leaders);
    if(first){
      const unsigned tile=__popc(leaders&((1u<<lane)-1));
      const unsigned count=__popc(bits);
      unsigned packed=0;
#pragma unroll
      for(unsigned i=0;i<4;i++){
        if(bits)packed|=unsigned(__ffs(bits)-1)<<(8*i);
        bits&=bits-1;
      }
      plan.tiles[tile]={expert,packed,count};
    }
  }
}
