#ifndef FAISSR_NN_CAGRA_PILOT_HPP
#define FAISSR_NN_CAGRA_PILOT_HPP

#include "nn_cagra_owner.hpp"
#include "nn_cagra_merged.hpp"
namespace faissr {
namespace owner_pilot {
using namespace faissr::merged_check;
inline void require(bool ok,const char* why){if(!ok)throw std::invalid_argument(why);}

struct Block {
  int side,group,first,rows;
  std::array<int,B> draw;
};
// The production search assigns one CUDA device per worker. Keep the same
// binding for pilot tiles, even when the sampled replica order changes.
// Both tasks borrow the input and write to distinct result slots.
template<class Search>
void search_pair(std::vector<CagraSearchWorker>& workers, int group, Search search) {
  require(group>=0 && static_cast<std::size_t>(group)<workers.size()/2,
          "Missing CAGRA pilot worker pair");
  std::future<CagraBatch> results[2];
  try {
    for(int side=0;side<2;++side) {
      const int rank=group*2+side;
      results[side]=workers[rank].submit([&,side,rank] {
        search(side,rank);
        return CagraBatch{};
      });
    }
    for(auto& result:results) result.get();
  } catch(...) {
    for(auto& result:results) if(result.valid()) result.wait();
    throw;
  }
}

// Preserve production tile boundaries and their assigned replica pair.
// Draw one anchor in each equal-sized global stratum, then sample from its
// actual tile (including partial tails). Selection only, never certification.
template<class Random>
std::vector<Block> blocks(int n,int groups,int batch,Random& rng) {
  require(n>2*K && (groups==1 || groups==2 || groups==4) &&
          batch>=1 && batch<=4096,"schedule");
  const int number=std::min(32,n/batch/16)/(2*groups)*(2*groups);
  if(number<8) return {};
  const int left=n-n/2;
  std::vector<faissr::CagraShard> shards{{0,left},{left,n-left}};
  std::vector<Block> out;
  for(int b=0;b<number;b++) {
    const int lo=int(1LL*b*n/number), hi=int(1LL*(b+1)*n/number);
    const int anchor=std::uniform_int_distribution<int>(lo,hi-1)(rng);
    const int side=anchor>=left;
    const auto shard=shards[side];
    const int start=(anchor-shard.first)/batch*batch;
    const int count=std::min(batch,shard.rows-start);
    int g=0;
    for(;g<groups;g++){
      auto r=faissr::owner_range(shards,batch,groups,g,side);
      if(r.first<=start && start+count<=r.first+r.rows)break;
    }
    require(g!=groups,"owner coverage");
    Block t{side,g,shard.first+start,count,{}};
    for(auto& v:t.draw)v=t.first+std::uniform_int_distribution<int>(0,count-1)(rng);
    out.push_back(t);
  }
  std::shuffle(out.begin(),out.end(),rng);
  return out;
}

struct Split {
  int hits,local_hits,local_miss_min,local_miss_max;
  int remote_min()const{return K-hits-local_miss_max;}
  int remote_max()const{return K-hits-local_miss_min;}
};
// Histograms are the existing exact scan's counts *before* each returned
// key. Keep each shard's histogram until after attribution. At a gap across
// rank k, report an interval instead of guessing the missing IDs' origins.
inline Split split(const Audit& a,const Hist& left,const Hist& right,int r,int n,int cut) {
  require(r>=0 && r<B && n>K && cut>0 && cut<n && a.q[r]<Index(n) &&
          !left.bad && !right.bad,"histogram metadata");
  const bool own_left=a.q[r]<Index(cut);
  const Index size[2]={Index(cut)-own_left,Index(n-cut)-!own_left};
  Index before[2]={0,0},after_good[2]={0,0},crossing[2]={0,0};
  int good=0,own_hits=0;
  bool crossed=false;
  for(int j=0;j<K;j++){
    auto id=a.boundary_id[r][j];
    require(id<Index(n)&&id!=a.q[r]&&std::isfinite(a.distance[r][j])&&a.distance[r][j]>=0 &&
      std::find(a.boundary_id[r],a.boundary_id[r]+j,id)==a.boundary_id[r]+j,"candidate ID");
    if(j)require(std::make_pair(a.distance[r][j-1],a.boundary_id[r][j-1])<
                 std::make_pair(a.distance[r][j],id),"key order");
    const Index gap[2]={left.bins[r][j],right.bins[r][j]};
    const int side=id>=Index(cut);
    for(int i=0;i<2;i++){
      require(gap[i]<=size[i]-before[i],"histogram count");
      if(j && (a.boundary_id[r][j-1]>=Index(cut))==i)require(gap[i]>0,"missing previous ID");
      before[i]+=gap[i];
    }
    require(before[side]<size[side] && before[0]+before[1]<=Index(n-1-K+j),"impossible rank");
    if(before[0]+before[1]<K) {
      good++; own_hits+=side==!own_left;
      for(int i=0;i<2;i++)after_good[i]=before[i]+(i==side);
    } else if(!crossed){
      crossed=true;
      for(int i=0;i<2;i++)crossing[i]=before[i];
    }
  }
  if(!crossed)return {K,own_hits,0,0};
  const int lo=std::max<int>(after_good[!own_left],K-int(crossing[own_left]))-own_hits;
  const int hi=std::min<int>(crossing[!own_left],K-int(after_good[own_left]))-own_hits;
  require(0<=lo && lo<=hi && hi<=K-good,"miss bounds");
  return {good,own_hits,lo,hi};
}

// The screen may adapt to observed errors, but the check after fitting
// always draws fresh rows. Divide the risk budget across at most two fits.
constexpr double graph_risk = Decision::risk / 2;
struct Width {
  static constexpr int remote = int(owner_initial_queue);
  int local = int(owner_initial_queue);
  Width() = default;
  Width(int own, int other) : local(own) {
    require(other == remote && (own == int(owner_local_queue) || strongest()),
            "Unsupported CAGRA owner queues");
  }
  static Width initial(bool strongest_only) {
    return strongest_only ? Width{} : Width{int(owner_local_queue),remote};
  }
  bool strongest() const { return local == int(owner_initial_queue); }
};
struct Summary {
  int rows=0, hits[2]{}, draws[2]{};
  int local_min=0, local_max=0, remote_min=0, remote_max=0;
  bool zero=false;
  long double log_recall=0.;
  void add(Split v) {
    require(v.hits>=0 && v.hits<=K && v.local_hits>=0 && v.local_hits<=v.hits &&
      v.local_miss_min>=0 && v.local_miss_min<=v.local_miss_max &&
      v.local_miss_max<=K-v.hits && rows<Decision::max_rows,"CAGRA pilot hits");
    const int fold=(rows/B)%2;
    draws[fold]++; hits[fold]+=v.hits; rows++;
    local_min+=v.local_miss_min; local_max+=v.local_miss_max;
    remote_min+=v.remote_min(); remote_max+=v.remote_max();
    if (!v.hits) zero=true;
    else log_recall+=std::log(static_cast<long double>(v.hits)/K);
  }
  // Require a pass in both folds and a sufficient log margin to stand
  // a chance of passing the later independent test by its row limit.
  // The clustered screen has no statistical certification role.
  bool ready(double target) const {
    require(rows>=8*B && rows%(2*B)==0 && target>0 && target<1,
            "CAGRA pilot shape or target");
    return !zero && hits[0]>K*target*draws[0] && hits[1]>K*target*draws[1] &&
      log_recall/rows - std::log(static_cast<long double>(target)) >
        -std::log(static_cast<long double>(graph_risk))/Decision::max_rows;
  }
};

} // namespace owner_pilot
} // namespace faissr
#endif
