#pragma once
// gfx936 TP-local DSV4 BF16 attention. A block owns one row, including both
// its sliding window and compressed history. No partial softmax crosses CTAs.
namespace compact {
using B4 = short __attribute__((ext_vector_type(4)));
using B8 = short __attribute__((ext_vector_type(8)));
using Acc = float __attribute__((ext_vector_type(4)));
__device__ __forceinline__ Acc dot(B4 a,B4 b,Acc c) {
#if defined(__gfx936__)
  using BF4 = B4;
  return __builtin_amdgcn_mmac_f32_16x16x16bf16(
      __builtin_bit_cast(BF4,a),__builtin_bit_cast(BF4,b),c);
#else
  return c;
#endif
}
__device__ __forceinline__ short bf(float x) {
  const uint32_t u=__float_as_uint(x);
  return static_cast<short>((u+0x7fffu+((u>>16)&1))>>16);
}
template<int Width>
__device__ __forceinline__ float reduce(float v,bool maximum) {
#pragma unroll
  for(int i=Width/2;i;i/=2) {
    float p=__shfl_xor(v,i,Width);
    v=maximum?fmaxf(v,p):v+p;
  }
  return v;
}
// C4 groups four adjacent queries per compressed token. Merge only when
// the live index lists really share the same K/V entries in this call.
constexpr int N=656;
struct alignas(16) Window {
  int ids[N];
  int mismatch;
};
struct alignas(16) Single {
  int loc[640];
  float score[8][640];
  short prob[8][640];
};
struct alignas(16) Tile {
  Window list;
  union {
    Single one;
    struct {
      short prob[32][N];
      float partial[4][32];
    } group;
  };
};

__device__ __forceinline__ void single(
    const short* __restrict__ q,const short* __restrict__ cache,
    const int* __restrict__ sw,const int* __restrict__ sl,
    const int* __restrict__ ex,const int* __restrict__ el,
    const float* __restrict__ sink,float scale,int nsw,int nex,
    short* __restrict__ out,int r,Single& temp) {
  constexpr int width=640;
  auto& loc=temp.loc; auto& score=temp.score; auto& prob=temp.prob;
  const int t=threadIdx.x,lane=t%64,w=t/64,i=lane%16,g=lane/16;
  const int a=min(max(sl[r],0),128),b=min(max(el[r],0),512);
  const int count=a+b, end=(count+15)&~15;
  for(int j=t;j<end;j+=256) {
    int id=-1;
    if(j<a) {
      int k=sw[r*128+j];
      if(unsigned(k)<unsigned(nsw))id=k;
    } else if(j<count) {
      int k=ex[r*512+j-a];
      if(unsigned(k)<unsigned(nex))id=k+nsw;
    }
    loc[j]=id;
  }
  __syncthreads();
  const short* qr=q+r*4096+(i%8)*512+g*4;
  B4 query[32];
#pragma unroll
  for(int d=0;d<32;d++)query[d]=*reinterpret_cast<const B4*>(qr+d*16);
  // Lane i owns one key. The two accumulator components cover heads g and g+4.
  for(int j=w*16+i;j<end;j+=64) {
    const int index=loc[j];
    const short* k=cache+max(index,0)*512+g*4;
    Acc acc{};
#pragma unroll
    for(int d=0;d<32;d++)
      acc=dot(*reinterpret_cast<const B4*>(k+d*16),query[d],acc);
    score[g][j]=index>=0?acc[0]*scale:-INFINITY;
    score[g+4][j]=index>=0?acc[1]*scale:-INFINITY;
  }
  __syncthreads();
  const int h=t/32;
  float peak=sink[h];
  for(int j=t%32;j<end;j+=32) peak=fmaxf(peak,score[h][j]);
  peak=reduce<32>(peak,true);
  const float log2e=1.4426950408889634f;
  if (peak==-INFINITY || peak==INFINITY) peak=0;
  float sum=0;
  for(int j=t%32;j<end;j+=32){
    const float u=exp2f((score[h][j]-peak)*log2e);
    score[h][j]=u;
    sum+=u;
  }
  sum=reduce<32>(sum,false)+exp2f((sink[h]-peak)*log2e);
  const float inv=sum>0?1.f/sum:0;
  for(int j=t%32;j<end;j+=32)prob[h][j]=bf(score[h][j]*inv);
  __syncthreads();
  // A wave writes 128 adjacent channels. Load four 128-bit vectors and
  // transpose their key dimension in registers for eight independent MMACs.
  const int col=w*128+i*8;
  Acc acc[8]{};
#pragma unroll 2
  for(int j=0;j<end;j+=16){
    const int s=j+g*4;
    B4 p=*reinterpret_cast<const B4*>(&prob[i%8][s]);
    B8 v[4];
#pragma unroll
    for(int z=0;z<4;++z) {
      const int k=loc[s+z];
      v[z]=k<0?B8{}:*reinterpret_cast<const B8*>(cache+k*512+col);
    }
#pragma unroll
    for(int d=0;d<8;d++)
      acc[d]=dot(B4{v[0][d],v[1][d],v[2][d],v[3][d]},p,acc[d]);
  }
#pragma unroll
  for(int j=0;j<2;++j) {
    B8 vec;
#pragma unroll
    for(int d=0;d<8;++d)vec[d]=bf(acc[d][j]);
    *reinterpret_cast<B8*>(out+r*4096+(g+4*j)*512+col)=vec;
  }
}
__global__ __launch_bounds__(256) void grouped(
    const short* __restrict__ q,const short* __restrict__ cache,
    const int* __restrict__ sw,const int* __restrict__ sl,
    const int* __restrict__ ex,const int* __restrict__ el,
    const float* __restrict__ sink,float scale,int nsw,int nex,
    short* __restrict__ out,int rows) {
  __shared__ Tile sm;
  // A complete compressed slot is visible on the last token of each quartet.
  const int r=4*int(blockIdx.x)-1,t=threadIdx.x,w=t/64,l=t%64,i=l%16,g=l/16;
  const int first=max(r,0),stop=min(rows,r+4);
  if(t==0)sm.list.mismatch=(stop-first!=4);
  __syncthreads();
  if(stop-first==4){
    const int extra=min(max(el[r],0),512);
    for(int j=t;j<N;j+=256) {
      int v=-1;
      if(j<3) v=sw[(r+3-j)*128];
      else if(j<131) v=sw[r*128+j-3];
      else if(j<131+extra) {
        int x=ex[r*512+j-131];
        if(unsigned(x)<unsigned(nex)) v=nsw+x;
      }
      sm.list.ids[j]=j<131 && unsigned(v)>=unsigned(nsw)?-1:v;
    }
    __syncthreads();
    bool bad=false;
#pragma unroll
    for(int b=1;b<4;b++){
      const int len=min(max(sl[r+b],0),128);
      if(t<len){
        const int k=sw[(r+b)*128+t];
        bad|=(unsigned(k)<unsigned(nsw)?k:-1)!=sm.list.ids[3-b+t];
      }
      bad|=min(max(el[r+b],0),512)!=extra;
      for(int j=t;j<extra;j+=256){
        int k=ex[(r+b)*512+j];
        bad|=(unsigned(k)<unsigned(nex)?k+nsw:-1)!=sm.list.ids[131+j];
      }
    }
    if(bad)atomicExch(&sm.list.mismatch,1);
    __syncthreads();
  }
  if(sm.list.mismatch){
    for(int row=first;row<stop;row++){
      single(q,cache,sw,sl,ex,el,sink,scale,nsw,nex,out,row,sm.one);
      __syncthreads();
    }
    return;
  }
  const int count=131+min(max(el[r],0),512);
  const int end=(count+15)&~15;
  auto& p=sm.group.prob;
  auto& red=sm.group.partial;
  const float l2=1.4426950408889634f;
  // Reuse K for two head tiles. Accumulator column g+4*m is one head.
  float logits[11][8];
  const int begin[4]={3,2,1,0};
  int limit[4];
#pragma unroll
  for(int b=0;b<4;b++)limit[b]=begin[b]+min(max(sl[r+b],0),128);
  float peak[8];
#pragma unroll
  for(int h=0;h<8;h++)peak[h]=sink[g+4*(h%2)];
#pragma unroll
  for(int u=0;u<11;u++){
    const int j=u*64+w*16+i;
    Acc a{},b{};
    int id=-1;
    if(u*64+w*16<end){
      id=sm.list.ids[j];
      const short* k=cache+max(id,0)*512+g*128;
      const short* x=q+r*4096+i*512+g*128;
#pragma unroll 8
      for(int d=0;d<32;d++) {
        B4 key=*reinterpret_cast<const B4*>(k+d*4);
        a=dot(key,*reinterpret_cast<const B4*>(x+d*4),a);
        b=dot(key,*reinterpret_cast<const B4*>(x+8192+d*4),b);
      }
    }
#pragma unroll
    for(int h=0;h<8;h++) {
      bool valid=id>=0 && (j>=131 || (j>=begin[h/2] && j<limit[h/2]));
      float v=valid?(h<4?a[h%4]:b[h%4])*scale:-INFINITY;
      logits[u][h]=v;
      peak[h]=fmaxf(peak[h],v);
    }
  }
#pragma unroll
  for(int h=0;h<8;h++){
    float v=reduce<16>(peak[h],true);
    if(i==0) red[w][g+4*h]=v;
  }
  __syncthreads();
  float sum[8]{};
#pragma unroll
  for(int h=0;h<8;h++) {
    int idx=g+4*h;
    peak[h]=fmaxf(fmaxf(red[0][idx],red[1][idx]),fmaxf(red[2][idx],red[3][idx]));
    if(!isfinite(peak[h]))peak[h]=0;
  }
  __syncthreads();
#pragma unroll
  for(int u=0;u<11;u++){
    if(u*64+w*16<end){
#pragma unroll
      for(int h=0;h<8;h++){
        float v=exp2f((logits[u][h]-peak[h])*l2);
        logits[u][h]=v;
        sum[h]+=v;
      }
    }
  }
#pragma unroll
  for(int h=0;h<8;h++){
    float v=reduce<16>(sum[h],false);
    if(i==0)red[w][g+4*h]=v;
  }
  __syncthreads();
#pragma unroll
  for(int h=0;h<8;h++){
    int idx=g+4*h;
    float v=red[0][idx]+red[1][idx]+red[2][idx]+red[3][idx]+exp2f((sink[idx%8]-peak[h])*l2);
    sum[h]=v>0?1.f/v:0;
  }
#pragma unroll
  for(int u=0;u<11;u++){
    int j=u*64+w*16+i;
    if(j<end){
#pragma unroll
      for(int h=0;h<8;h++)p[g+4*h][j]=bf(logits[u][h]*sum[h]);
    }
  }
  __syncthreads();
  const int col=w*128+i*8;
  Acc total[2][8]{};
#pragma unroll 2
  for(int j=0;j<end;j+=16){
    const int s=j+g*4;
    const B4 p0=*reinterpret_cast<const B4*>(&p[i][s]);
    const B4 p1=*reinterpret_cast<const B4*>(&p[i+16][s]);
    B8 v[4];
#pragma unroll
    for(int z=0;z<4;++z) {
      const int k=sm.list.ids[s+z];
      v[z]=k<0?B8{}:*reinterpret_cast<const B8*>(cache+k*512+col);
    }
#pragma unroll
    for(int d=0;d<8;d++){
      B4 a={v[0][d],v[1][d],v[2][d],v[3][d]};
      total[0][d]=dot(a,p0,total[0][d]);
      total[1][d]=dot(a,p1,total[1][d]);
    }
  }
#pragma unroll
  for(int j=0;j<8;++j){
    B8 vec;
#pragma unroll
    for(int d=0;d<8;++d)vec[d]=bf(total[j/4][d][j%4]);
    *reinterpret_cast<B8*>(out+r*4096+(g+4*j)*512+col)=vec;
  }
}

inline bool try_run(const Arguments& a) {
  if(a.heads!=8 || a.rows<128 || !a.extra.data || a.extra.page_tokens!=64 ||
     a.swa.index_width!=128 || a.extra.index_width!=512 ||
     a.swa.page_tokens!=256 || a.swa.blocks<=0 || a.extra.blocks<=0 ||
     !a.workspace || !a.sink || !a.extra.lengths || !a.swa.lengths ||
     reinterpret_cast<uintptr_t>(a.query)%16 || reinterpret_cast<uintptr_t>(a.output)%16)
    return false;
  const size_t main=size_t(a.swa.blocks)*256, extra=size_t(a.extra.blocks)*64;
  if(main+extra>2097152 || (main+extra)*1024+255>a.workspace_bytes)return false;
  Workspace workspace(a.workspace);
  auto* kv=workspace.take<uint16_t>((main+extra)*512);
  const auto stream=static_cast<hipStream_t>(a.stream);
  decode_pages<<<main*2,256,0,stream>>>(static_cast<const uint8_t*>(a.swa.data),
      kv,main,256,a.swa.page_stride);
  decode_pages<<<extra*2,256,0,stream>>>(static_cast<const uint8_t*>(a.extra.data),
      kv+main*512,extra,64,a.extra.page_stride);
  grouped<<<(a.rows+4)/4,256,0,stream>>>(static_cast<const short*>(a.query),
      reinterpret_cast<const short*>(kv),a.swa.indices,a.swa.lengths,
      a.extra.indices,a.extra.lengths,a.sink,a.scale,main,extra,
      static_cast<short*>(a.output),a.rows);
  check(hipGetLastError());
  return true;
}
}  // namespace compact
