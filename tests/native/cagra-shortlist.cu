// SPDX-License-Identifier: MIT
// Compile with nvcc -std=c++17 -I src tests/native/cagra-shortlist.cu
// Compare every merged position and recovery flag to the original host code.
#include "nn_cagra_shortlist.cuh"
#include "nn_cagra_compact.hpp"
#include "nn_cagra_expand.hpp"
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <iostream>
#include <random>
#include <limits>
using namespace faissr;
using Id=std::uint32_t;
static void ck(cudaError_t code) {
  if(code!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(code));
}
template<class T>struct Data{
  std::vector<T> cpu;
  T*gpu;
  Data(int n):cpu(n){ck(cudaMalloc(&gpu,n*sizeof(T)));}
  ~Data(){cudaFree(gpu);}
  void up(){ck(cudaMemcpy(gpu,cpu.data(),cpu.size()*sizeof(T),cudaMemcpyHostToDevice));}
  void get(){ck(cudaMemcpy(cpu.data(),gpu,cpu.size()*sizeof(T),cudaMemcpyDeviceToHost));}
};
template<int N>void trial(int candidates,int width) {
  assert(candidates+width<=N);
  std::mt19937 rng(46);
  constexpr int nr=1031, chunk=378, first=315;
  Data<Id> ids(nr*candidates),best(nr*width);
  Data<float> scores(nr*candidates),dist(nr*width);
  Data<unsigned char> flags(nr);
  std::vector<unsigned char> missed(nr);
  std::vector<CompactNeighbor> expected(nr*width,{INFINITY,~0u});
  for(int s=0;s<7;++s) {
    int base=s*chunk;
    for(int q=0;q<nr;++q) {
      std::vector<CompactNeighbor> incoming;
      for(int j=0;j<candidates;++j) {
        int at=q*candidates+j;
        Id id=rng()%chunk;float v=1+rng()%15;
        if(q%9==1 && j==6)id=~0u;
        if(q%9==2 && j==1)v=NAN;
        if(q%9==3 && j==0)v=-0.0f;
        if(q%9==4 && j==0)v=-1;
        if(q%9==5 && j==2)v=INFINITY;
        if(q%9==6 && j==0)id=q+first-base;
        if(q%9==7 && j==0)v=std::numeric_limits<float>::max();
        if(q%31==8)id=~0u;
        ids.cpu[at]=id;scores.cpu[at]=v;
        if(id<chunk&&id+base!=Id(q+first)&&std::isfinite(v)&&v>=0)
          incoming.emplace_back(v,id+base);
      }
      std::sort(incoming.begin(),incoming.end());
      compact_merge_shortlist(expected.data()+q*width,width,incoming);
      if(q+first>=base && q+first<base+chunk)
        missed[q]=compact_expand::missed(q+first-base,chunk,
          ids.cpu.data()+q*candidates,scores.cpu.data()+q*candidates,candidates);
    }
    ids.up();scores.up();
    compact_merge::merge_rows<N><<<nr,N>>>(ids.gpu,scores.gpu,candidates,
      width,first,base,chunk,!s,best.gpu,dist.gpu,flags.gpu);
    ck(cudaGetLastError());best.get();dist.get();flags.get();
    assert(missed==flags.cpu);
    for(size_t i=0;i<expected.size();++i){
      assert(expected[i].second==best.cpu[i]);
      if(best.cpu[i]!=~0u)assert(expected[i].first==dist.cpu[i]);
    }
  }
  std::cout<<"PASS slots="<<7*nr*width<<" flags="<<7*nr
    <<" candidates="<<candidates<<" width="<<width<<" block="<<N<<"\n";
}
int main(){
  trial<128>(32,32);trial<128>(64,64);trial<256>(64,96);trial<256>(95,129);
  trial<256>(128,128);trial<512>(129,193);trial<512>(128,256);
}
