// Standalone C++ checks for the recall decision and host-side ranking.
#include "../../src/nn_cagra_merged.hpp"
#include <cassert>
#ifdef __SSE2__
#include <xmmintrin.h>
#endif
#include <iostream>
#include <limits>
#include <cstring>
#include <vector>
using namespace faissr::merged_check;
template<class F> void rejects(F f) {
  bool rejected=false;
  try {f();} catch(const std::exception&){ rejected=true; }
  assert(rejected);
}
struct Source {int n,p;const float* float_data;bool row_major;};
int main(){
  Hist perfect{};
  for(int r=0;r<B;++r) for(int j=1;j<K;++j) perfect.bins[r][j]=1;
  Decision d;
  for(int i=0;i<4;++i)assert(!d.consume(perfect,300,K,.99));
  assert(d.consume(perfect,300,K,.99)&&d.pass&&d.rows==320&&d.hits==9600);
  rejects([&]{d.consume(perfect,300,K,.99);});
  auto poor=perfect;
  poor.bins[4][0]=30;
  d={};
  assert(d.consume(poor,300,K,.99)&&!d.pass&&d.zero);
  rejects([&]{d.consume(perfect,300,K,.99);});
  d={};
  for(int j=0;j<B;++j)poor.bins[j][0]=1;
  for(int i=0;i<31;++i)assert(!d.consume(poor,300,K,.99));
  assert(d.consume(poor,300,K,.99)&&!d.pass&&!d.zero&&d.rows==2048);
  assert(std::strcmp(d.reason(),"sample_limit")==0);
  for(int i=0;i<d.rows;++i)assert(d.row_hits[i]==29);
  d={};
  for(double x : {0.,1.,-1.,std::numeric_limits<double>::quiet_NaN()})
    rejects([&]{ d.consume(perfect,300,K,x); });
  for(double rate : {.90,.95}) {
    Decision a;
    assert(a.consume(perfect,300,K,rate)&&a.pass);
  }
  auto invalid=perfect;invalid.bins[0][1]=~Index(0);
  rejects([&]{Decision z;z.consume(invalid,300,K,.99);});
  invalid=perfect;invalid.bad=1;
  rejects([&]{Decision z;z.consume(invalid,300,K,.99);});
  rejects([&]{Decision z;z.consume(Hist{},300,K,.99);});
  invalid=perfect;invalid.bins[B-1][K-1]=0;
  rejects([&]{Decision z;z.consume(invalid,300,K,.99);});
  invalid=perfect;invalid.bins[0][0]=300-K;
  rejects([&]{Decision z;z.consume(invalid,300,K,.99);});
  invalid=perfect;invalid.bins[B-1][K-1]=2;
  rejects([&]{Decision z;z.consume(invalid,K+1,K,.99);});
  Decision edge;
  assert(!edge.consume(perfect,K+1,K,.99) && edge.hits==B*K);
  assert(std::strcmp(edge.reason(),"in_progress")==0);
  Report report;
  Audit record{};
  for(int r=0;r<B;++r) record.q[r]=B-r;
  for(int i=0;i<5;++i) {
    report.record(record);
    assert(report.consume(perfect,300,K,.99)==(i==4));
  }
  assert(report.queries.size()==std::size_t(report.rows));
  assert(std::strcmp(report.reason(),"accepted")==0);
  for(int i=0;i<report.rows;++i){
    assert(report.queries[i]==B-i%B+1);
    assert(report.row_hits[i]==K);
  }
  invalid=perfect;invalid.bins[0][0]=300-K-1;
  Decision lost;
  assert(lost.consume(invalid,300,K,.99) && lost.zero);
  assert(std::strcmp(lost.reason(),"zero_hits")==0 && lost.row_hits[0]==0);
  constexpr int n=93,p=17;
  std::vector<float> row(n*p),col(n*p);
  std::vector<int> ids(n*K);
  for(int i=0;i<n;++i) {
    for(int j=0;j<K;++j)ids[j*n+i]=(i+K-j)%n+1;
    for(int j=0;j<p;++j)row[i*p+j]=col[j*n+i]=float((i+j)%3);
  }
  Source a{n,p,row.data(),true},b{n,p,col.data(),false};
  auto draw=[](){return 92;};Audit q1{},q2{};
  prepare(q1,a,ids.data(),K,1,draw);
  prepare(q2,b,ids.data(),K,2,draw);
  for(int z=0;z<B;++z) {
    assert(q1.q[z]==92&&q2.q[z]==92);
    for(int i=0;i<K;++i) {
      assert(q1.boundary_id[z][i]==q2.boundary_id[z][i]);
      assert(q1.distance[z][i]==q2.distance[z][i]);
      if(i>0)assert(std::make_pair(q1.distance[z][i-1],q1.boundary_id[z][i-1])<
                    std::make_pair(q1.distance[z][i],q1.boundary_id[z][i]));
    }
  }
  int saved=std::fegetround();
  assert(saved==FE_TONEAREST);
  assert(std::fesetround(FE_DOWNWARD)==0);
  rejects([&]{prepare(q1,a,ids.data(),K,1,draw);});
  assert(std::fegetround()==FE_DOWNWARD);
  assert(std::fesetround(saved)==0);
#ifdef __SSE2__
  const unsigned old_mode=_mm_getcsr();
  _mm_setcsr(old_mode | (1U<<6));
  rejects([&]{prepare(q1,a,ids.data(),K,1,draw);});
  _mm_setcsr(old_mode);
#endif
  for (float value : {std::numeric_limits<float>::quiet_NaN(),
                       std::numeric_limits<float>::infinity()}) {
    for (int i : {92,ids[92]-1,ids[92+n*8]-1}) {
      float old=row[i*p];
      row[i*p]=value;
      rejects([&]{prepare(q1,a,ids.data(),K,2,draw);});
      row[i*p]=old;
    }
  }
  prepare(q1,a,ids.data(),K,2,draw);
  auto bad=[](){return -1;};
  rejects([&]{prepare(q1,a,ids.data(),K,1,bad);});
  for(int id:{-1,0,n,n+1,ids[n+92]}) {
    ids[92]=id;
    rejects([&]{prepare(q1,a,ids.data(),K,1,draw);});
  }
  std::cout<<"PASS positive and negative decisions, bounded stopping, tie order, traces, rank bounds, rounding mode, nonfinite input, query and ID validation, both matrix layouts\n";
}
