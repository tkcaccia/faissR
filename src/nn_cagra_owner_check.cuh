#ifndef FAISSR_NN_CAGRA_OWNER_CHECK_CUH
#define FAISSR_NN_CAGRA_OWNER_CHECK_CUH

#include <random>

// Screen an automatic short build before pruning or replica creation.
// This is an internal test for severe under-refinement. It measures recall
// within one unpruned partition, not the requested final recall across all
// partitions. The query sample does not depend on a benchmark or labels.
namespace faissr {
namespace owner_check {
using U = std::uint32_t;
using Key = unsigned long long;
constexpr U full = 0xffffffffu;
constexpr int probes = 64, degree = 64, k = 30;

struct Ranks {
  U q[probes], id[probes][degree];
  Key key[probes][degree];
  U change[probes][k], bad;
};
// These buffers die before allocating the copy for pruning and the pruned
// graph. The owner admission budget includes at least two 4,096-row batches.
static_assert(sizeof(Ranks) < 64 * 1024, "owner probe memory bound");

__device__ __forceinline__ Key distance_key(const float* q,const float* y,
    U id, int p,U lane,U* bad){
  float d=0;
  #pragma unroll
  for(int i=0;i<4;++i){
    U dim=lane+32*i;
    if(dim<p){float delta=q[dim]-y[dim];d=fmaf(delta,delta,d);}
  }
  #pragma unroll
  for(int a=16;a;a>>=1)d+=__shfl_down_sync(full,d,a);
  if(!lane && !isfinite(d))atomicExch(bad,1u);
  return (Key(__float_as_uint(d))<<32) | id;
}
__global__ void cutoffs(const float* x,int p,Ranks* state){
  U r=blockIdx.x,t=threadIdx.x,lane=t%32,warp=t/32;
  auto q=x+size_t(state->q[r])*p;
  __shared__ Key keys[degree];
  for(U j=warp;j<degree;j+=8){
    U z=state->id[r][j];
    Key d=distance_key(q,x+size_t(z)*p,z,p,lane,&state->bad);
    if(!lane)keys[j]=d;
  }
  __syncthreads();
  // Keep all 64 keys. The 30 smallest delimit the rank histogram.
  for(U m=2;m<=degree;m*=2){
    for(U s=m/2;s;s/=2){
      if(t<degree && !(t&s)){
        const U other=t^s;
        if((keys[t]>keys[other])==!(t&m)){
          auto tmp=keys[t];keys[t]=keys[other];keys[other]=tmp;
        }
      }
      __syncthreads();
    }
  }
  if(t<degree)state->key[r][t]=keys[t];
}
// Count references strictly better than each raw candidate by updating
// just the first larger key. Prefix sums on the host give zero-based ranks.
__global__ void count_ranks(const float* x,int n,int p,Ranks* state){
  U r=blockIdx.y,t=threadIdx.x,lane=t%32;
  __shared__ Key bound[k];
  __shared__ float query[128];
  __shared__ U bins[k];
  U q=state->q[r];
  if(t<p)query[t]=x[size_t(q)*p+t];
  if(t<k){bound[t]=state->key[r][t];bins[t]=0;}
  __syncthreads();
  for(size_t i=blockIdx.x*8+t/32;i<size_t(n);i+=size_t(gridDim.x)*8){
    if(i==q)continue;
    Key v=distance_key(query,x+i*p,U(i),p,lane,&state->bad);
    if(!lane && v<bound[k-1]){
      int l=0,h=k-1;
      while(l<h){int m=(l+h)/2;if(v<bound[m])h=m;else l=m+1;}
      atomicAdd(&bins[l],1u);
    }
  }
  __syncthreads();
  if(t<k && bins[t])atomicAdd(&state->change[r][t],bins[t]);
}

inline double score(const float* data, const U* raw, int rows, int p) {
  std::mt19937_64 rng(0x15c938e76e5120dbULL);
  std::uniform_int_distribution<U> get(0, U(rows - 1));
  Ranks a{};
  for (int r = 0; r < probes; ++r) {
    const U q = a.q[r] = get(rng);
    const U* ids = raw + std::size_t(q) * degree;
    for (int j = 0; j < degree; ++j) {
      const auto z = ids[j];
      if (z >= U(rows) || z == q || std::find(ids, ids+j, z) != ids+j)
        throw std::runtime_error("Invalid unpruned neighbor in CAGRA check");
      a.id[r][j] = z;
    }
  }
  auto device = allocate<Ranks>(1);
  check(cudaMemcpy(device.get(), &a, sizeof(a), cudaMemcpyHostToDevice),
        "Upload CAGRA check");
  cutoffs<<<probes, 256>>>(data, p, device.get());
  check(cudaGetLastError(), "Rank sampled CAGRA candidates");
  const dim3 grid(std::min(1024u, 1 + (U(rows) - 1) / 256), probes);
  count_ranks<<<grid, 256>>>(data, rows, p, device.get());
  check(cudaGetLastError(), "Scan CAGRA reference");
  check(cudaMemcpy(&a, device.get(), sizeof(a), cudaMemcpyDeviceToHost),
        "Read CAGRA check");
  if (a.bad) throw std::runtime_error("Non-finite CAGRA check distance");
  U hits = 0;
  for (int r = 0; r < probes; ++r) {
    U rank = 0;
    for (int j = 0; j < k; ++j) {
      rank += a.change[r][j];
      if (rank < U(j) || rank >= U(rows - 1) ||
          (j && a.key[r][j-1] >= a.key[r][j]))
        throw std::runtime_error("Invalid CAGRA candidate rank");
      hits += rank < k;
    }
  }
  return double(hits) / (probes * k);
}
} // namespace owner_check
} // namespace faissr
#endif
