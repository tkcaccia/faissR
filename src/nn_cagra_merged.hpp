#ifndef FAISSR_NN_CAGRA_MERGED_HPP
#define FAISSR_NN_CAGRA_MERGED_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cfenv>
#include <cstddef>
#include <limits>
#include <random>
#include <vector>
#include <stdexcept>
#include <utility>

namespace faissr {
namespace merged_check {
using Index = unsigned long long;
constexpr int B=64, K=30, MaxP=128;
struct Audit {
  Index q[B], boundary_id[B][K];
  double distance[B][K];
  float x[B][MaxP];
};
struct Hist { Index bins[B][K]; unsigned bad; };
static_assert(sizeof(Audit)+sizeof(Hist) < 81920, "CAGRA owner check footprint");

void scan(const float*, Index, unsigned, int, int, const Audit&, Hist&, void*);

// The graph must be fixed before the first independent draw. Under mean
// recall <= target the product of row_recall / target is a nonnegative
// supermartingale. Crossing 1/risk is a one-sided check, allowing a look
// after each batch. Each frozen result has its own risk allocation.
// The reported sample is descriptive. It is not the held-out benchmark.
struct Decision {
  int rows=0, hits=0;
  bool zero=false, pass=false;
  long double log_product=0;
  static constexpr int max_rows=2048;
  static constexpr double risk=.05;

  std::array<int,max_rows> row_hits{};
  const char* reason() const {
    return pass ? "accepted" : zero ? "zero_hits" :
      rows==max_rows ? "sample_limit" : "in_progress";
  }

  bool consume(const Hist& bins,int n,int k,double target,double alpha=risk) {
    if (bins.bad || n<=k || k<=0 || k>K || !(target>0. && target<1.) ||
        !(alpha>0. && alpha<1.) || pass || zero || rows>=max_rows)
      throw std::invalid_argument("Invalid merged CAGRA audit");
    for(int r=0;r<B;++r) {
      int count=0;
      Index rank=0;
      for(int j=0;j<k;++j) {
        // Excluding self leaves n-1 reference keys. In sorted (distance,
        // ID) order the previous candidate belongs in this interval, and
        // the current key and all later keys still need positions.
        const Index gap=bins.bins[r][j];
        if ((j && !gap) || gap>Index(n-1-k+j)-rank)
          throw std::logic_error("Invalid merged CAGRA rank");
        rank+=gap;
        count+=rank<Index(k);
      }
      row_hits[rows+r]=count;
      hits+=count;
      if (count==0) zero=true;
      else log_product+=std::log(static_cast<long double>(count)/k)-
                        std::log(static_cast<long double>(target));
    }
    rows+=B;
    pass=!zero && log_product > -std::log(static_cast<long double>(alpha));
    return pass || zero || rows==max_rows;
  }
};

struct Report : Decision {
  std::vector<int> queries;
  Report() { queries.reserve(max_rows); }
  void record(const Audit& a) {
    if (queries.size()!=std::size_t(rows) || rows>max_rows-B)
      throw std::logic_error("Invalid CAGRA audit batch");
    for (Index id : a.q) queries.push_back(static_cast<int>(id)+1);
  }
};

// Query and returned IDs are zero-based internally. Distances are recomputed
// from the features, including the k-th cutoff, using the same double FMA
// order as the device. Repeated draws are permitted.
template<class Source, class Draw>
void prepare(Audit& a,const Source& src,const int* ids,int k,int workers,
             Draw& draw) {
  if (!src.float_data || !ids || src.n<=k || k<1 || k>K ||
      src.p<1 || src.p>MaxP || workers<1)
    throw std::invalid_argument("Invalid merged CAGRA source");
  const auto at=[&](int i,int d) {
    return src.row_major ? src.float_data[std::size_t(i)*src.p+d] :
                           src.float_data[std::size_t(d)*src.n+i];
  };
  for(int z=0;z<B;++z) {
    const int r=draw();
    if (r<0 || r>=src.n) throw std::logic_error("Invalid CAGRA query");
    a.q[z]=r;
    auto* begin=a.boundary_id[z];
    for(int j=0;j<k;++j) {
      int one=ids[std::size_t(j)*src.n+r];
      if(one<=0 || one>src.n || one==r+1 ||
         std::find(begin,begin+j,Index(one-1))!=begin+j)
        throw std::runtime_error("Invalid neighbor in merged CAGRA check");
      begin[j]=Index(one-1);
    }
  }
  int invalid=0;
#ifdef _OPENMP
  #pragma omp parallel for schedule(static) num_threads(workers) reduction(|:invalid)
#endif
  for(int z=0;z<B;++z) {
    // Host cutoffs and CUDA __fma_rn must order ties identically.
    volatile float smallest=std::numeric_limits<float>::denorm_min();
    if(std::fegetround()!=FE_TONEAREST || double(smallest)==0.) {
      invalid|=2;
      continue;
    }
    std::pair<double,Index> ranked[K];
    for(int d=0;d<src.p;++d) a.x[z][d]=at(int(a.q[z]),d);
    for(int j=0;j<k;++j) {
      const auto id=a.boundary_id[z][j];
      double dist=0.;
      for(int d=0;d<src.p;++d) {
        double delta=double(a.x[z][d])-at(int(id),d);
        dist=std::fma(delta,delta,dist);
      }
      // A NaN is not a valid ordering key. Do not throw from an OpenMP
      // worker. Substitute a finite key and reject the whole batch below.
      if (!std::isfinite(dist)) { invalid|=1; dist=0.; }
      ranked[j]={dist,id};
    }
    std::sort(ranked,ranked+k);
    for(int j=0;j<k;++j) {
      a.distance[z][j]=ranked[j].first;
      a.boundary_id[z][j]=ranked[j].second;
    }
  }
  if(invalid & 2)
    throw std::runtime_error("Merged CAGRA check requires round-to-nearest and subnormal inputs");
  if(invalid & 1)
    throw std::runtime_error("Nonfinite distance in merged CAGRA check");
}
} // namespace merged_check
} // namespace faissr
#endif
