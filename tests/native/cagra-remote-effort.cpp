#include "../../src/nn_cagra_owner.hpp"
#include "../../src/nn_cagra_union.hpp"
#include <cassert>
#include <iostream>

namespace {
using namespace faissr;
struct Params {
  std::size_t itopk_size = 384;
  int thread_block_size = 0;
};
void policy() {
  for (int cards = 0; cards <= 9; ++cards) {
    const bool admitted = cards == 2 || cards == 4 || cards == 8;
    assert(owner_union_trial(true,cards,20,false) == admitted);
    assert(!owner_union_trial(true,cards,20,true));
  }
  for (int q : {128,192,256,320,384,512})
    assert(owner_remote_profile(96,30,4096,8,12,0,true,4,q,1,0,0,true) == (q==384));
  assert(!owner_remote_profile(96,30,4096,8,12,0,true,4,384,1,0,128,true));
}
void restoration() {
  Params a, b;
  double completed=0.;
  constexpr std::size_t queue=384;
  for (int n : {4096,4095,1}) {
    const double before=completed;
    a.thread_block_size=owner_remote_threads(n);
    paired_remote_call(a,queue,n,completed,[&] {
      assert(a.itopk_size==queue && b.itopk_size==384);
      assert(a.thread_block_size==(n==4096 ? 256 : 0));
    });
    assert(completed==before+n && a.itopk_size==384);
    {
      OwnerLocalQueue local(a);
      assert(a.itopk_size==128);
    }
    assert(a.itopk_size==384);
    for (bool change : {true,false}) {
      bool caught=false;
      try {
        paired_remote_call(a,queue,n,completed,[&] {
          if (change) a.itopk_size=192;
          else throw std::runtime_error("failed query");
        });
      } catch (const std::exception&) { caught=true; }
      assert(caught && a.itopk_size==384 && completed==before+n);
    }
  }
  for (auto initial : {128u,256u,384u}) for (auto requested : {128u,256u,384u}) {
    a.itopk_size=initial;
    const double before=completed;
    bool caught=false;
    const bool valid=initial==384 && requested==384;
    try { paired_remote_call(a,requested,1,completed,[&] {assert(valid);}); }
    catch (const std::logic_error&) { caught=true; }
    assert(caught!=valid && a.itopk_size==initial && completed==before+valid);
  }
  for (int rows : {-1,0}) {
    bool caught=false;
    try { paired_remote_call(a,384,rows,completed,[] {assert(false);}); }
    catch (const std::logic_error&) { caught=true; }
    assert(caught && a.itopk_size==384);
  }
}
void coverage() {
  // Model one, two or four pairs, including unequal final batches.
  for (int groups : {1,2,4}) for (int tail : {0,1,31,4095}) {
    const int n=4096*40+tail;
    const int split=n/2+n%2;
    std::vector<CagraShard> shards={{0,split},{split,n-split}};
    double total=0.;
    for (int group=0;group<groups;++group) for (int side : {0,1}) {
      const auto range=owner_range(shards,4096,groups,group,1-side);
      Params params;
      double rows=0.;
      for (int i=0;i<range.rows;i+=4096) {
        paired_remote_call(params,384,std::min(4096,range.rows-i),rows,
          [&] { assert(params.itopk_size==384); });
        assert(params.itopk_size==384);
      }
      assert(rows==range.rows);
      total+=rows;
    }
    assert(total==n);
  }
}
} // namespace

int main() {
  policy();
  restoration();
  coverage();
  std::cout<<"remote queue policy, restoration, exceptions and tail coverage passed\n";
}
