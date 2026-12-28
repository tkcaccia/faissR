#pragma once
#include "nn_cagra_merged.hpp"
namespace faissr {
namespace merged_check {
__device__ __forceinline__ void classify(const Audit* a, Hist* h,const float* x,
    Index id, int r, int p, int k) {
  if (id==a->q[r]) return;
  double sum=0;
  for (int d=0;d<p;++d) {
    double u=double(x[d])-double(a->x[r][d]);
    sum=__fma_rn(u,u,sum);
  }
  if (!isfinite(sum)) {atomicExch(&h->bad,1u); return;}
  int lo=0,hi=k;
  while(lo<hi) {
    const int mid=lo+(hi-lo)/2;
    const double y=a->distance[r][mid];
    if(sum<y || (sum==y && id<a->boundary_id[r][mid])) hi=mid;
    else lo=mid+1;
  }
  if(lo<k) atomicAdd(&h->bins[r][lo],1ull);
}
// Compute approximate *direct* squared differences to reject definitely
// distant references. No dot-product subtraction or reduced precision.
// For p <= 128, rounded FP32 subtract + FMA gives relative error well under
// 0.001 on normal values. The additive allowance covers gradual underflow.
// Any overflow, nonfinite input or close comparison goes to double precision.
__global__ void ranks(const float* x, Index base, unsigned count, int p, int k,
                      const Audit* a, Hist* h, int queries) {
  __shared__ float X[16][129],Q[16][65],limit[B];
  int tid=threadIdx.x, row=tid%16, col=tid/16;
  const unsigned start=blockIdx.x*128u;
  if (tid<B) limit[tid]=tid<queries ?
      __double2float_ru(a->distance[tid][k-1]*1.001+1e-30) : -1.f;
  float v[4][8]={};
  for(int d=0;d<p;d+=16) {
    #pragma unroll
    for(int b=0;b<8;++b) {
      int i=16*b+col;
      X[row][i]=(start+i<count && d+row<p) ? x[(size_t(start)+i)*p+d+row] : 0.f;
    }
    #pragma unroll
    for(int b=0;b<4;++b) {
      int j=16*b+col;
      Q[row][j]=(j<queries && d+row<p) ? a->x[j][d+row] : 0.f;
    }
    __syncthreads();
    #pragma unroll 4
    for(int z=0;z<16;++z) {
      float points[8];
      #pragma unroll
      for(int i=0;i<8;++i) points[i]=X[z][row+16*i];
      #pragma unroll
      for(int j=0;j<4;++j) {
        float q=Q[z][col+16*j];
        #pragma unroll
        for(int i=0;i<8;++i) {
          float u=__fsub_rn(points[i],q);
          v[j][i]=__fmaf_rn(u,u,v[j][i]);
        }
      }
    }
    __syncthreads();
  }
  // Compact the few potential matches into a per-thread bitset. Avoid
  // evaluating a slow comparison for every feature vector in the tile.
  unsigned mask=0;
  #pragma unroll
  for(int j=0;j<4;++j) {
    const float cutoff=limit[col+16*j];
    #pragma unroll
    for(int i=0;i<8;++i)
      if(v[j][i]<=cutoff || !isfinite(v[j][i])) mask|=1u<<(8*j+i);
  }
  while(mask) {
    const unsigned bit=__ffs(mask)-1;
    const int q=col+16*(bit/8);
    const unsigned i=start+row+16*(bit%8);
    if(i<count && q<queries) classify(a,h,x+size_t(i)*p,base+i,q,p,k);
    mask&=mask-1;
  }
}
static void checked(cudaError_t rc) { if(rc!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc)); }
void scan(const float* x, Index base,unsigned n,int p,int k,const Audit& audit,Hist& out,void* tmp){
  if(!x||!tmp||!n||n>2147483647u||p<=0||p>MaxP||k<=0||k>K||base>~Index(0)-n)
    throw std::invalid_argument("invalid reference view");
  auto* a=static_cast<Audit*>(tmp);
  auto* h=reinterpret_cast<Hist*>(a+1);
  checked(cudaMemcpy(a,&audit,sizeof(Audit),cudaMemcpyHostToDevice));
  checked(cudaMemset(h,0,sizeof(Hist)));
  ranks<<<(n+127)/128,256>>>(x,base,n,p,k,a,h,B);
  checked(cudaGetLastError());
  checked(cudaMemcpy(&out,h,sizeof(Hist),cudaMemcpyDeviceToHost));
  if(out.bad) throw std::runtime_error("invalid audit distance");
}
} // namespace merged_check
} // namespace faissr
