#include "../../src/nn_cagra_pilot.hpp"
#include <iostream>

using namespace faissr::owner_pilot;
template<class F> void rejects(F f) {
  try { f(); } catch(const std::invalid_argument&){return;}
  throw std::runtime_error("bad input accepted");
}
void schedules(){
  std::mt19937_64 rng(67355),again(67355);
  int count=0,last=0;
  for(int n:{200,133111,529407,773357,987654,1000000,10000001,50000000,1000000000,2147483647})
    for(int groups:{1,2,4})for(int b:{1024,4096}) {
      const auto x=blocks(n,groups,b,rng),y=blocks(n,groups,b,again);
      require(x.size()==y.size() && x.size()<=32 && x.size()*b<=size_t(n)/16,"work cap");
      int cut=n-n/2;
      for(size_t j=0;j<x.size();j++){
        const auto& t=x[j];const int begin=t.side?cut:0,end=t.side?n:cut;
        require(t.first>=begin && t.first<end && (t.first-begin)%b==0 &&
           t.rows==std::min(b,end-t.first) && t.group>=0 && t.group<groups &&
           t.draw==y[j].draw,"invalid sampled block");
        for(auto r:t.draw)require(r>=t.first&&r<t.first+t.rows,"draw escaped tile");
        ++count;last+=t.rows<b;
      }
    }
  for (int draw=0;draw<100;draw++) {
    const int n=527999+draw*2;
    for(const auto& t:blocks(n,4,4096,rng)) {
      const auto end=t.side?n:n-n/2;
      require(t.first+t.rows<=end,"tile tail");
      if(t.rows<4096)last++;
      count++;
    }
  }
  require(last>0,"tail not exercised");
  rejects([&]{blocks(100,3,4096,rng);});
  rejects([&]{blocks(100,2,0,rng);});
  std::cout<<"PASS scheduled "<<count<<" original blocks, "<<last<<" tails, 2/4/8 logical cards, 32-bit limit\n";
}
void attribution() {
  std::mt19937_64 gen(37);
  int comparisons=0,exact=0;
  for(int n:{131,350,701})for(int d:{1,4,16})for(int ties:{0,1}) {
    int cut=n-n/2;
    using Key=std::pair<double,int>;
    std::vector<float> data(n*d);
    for(auto& x:data)x=ties?float(gen()%3):float(int(gen()%1000)-500)*.0625f;
    struct Src {int n,p;const float* float_data;bool row_major;} src{n,d,data.data(),true};
    std::vector<int> cols(n*K,-1);
    std::array<int,B> qs{};
    std::vector<std::vector<Key>> oracle;
    for(int r=0;r<B;r++){
      const int q=qs[r]=r%2?cut+r/2:r/2;
      std::vector<Key> gold;
      auto metric=[&](int i) {
        double s=0.;
        for(int j=0;j<d;j++){double dx=double(data[q*d+j])-data[i*d+j];s=std::fma(dx,dx,s);}
        return s;
      };
      for(int i=0;i<n;i++)if(i!=q)gold.push_back({metric(i),i});
      std::sort(gold.begin(),gold.end());
      oracle.push_back(gold);
      int j=0;
      for(auto e:gold) {
        bool local=(e.second<cut)==(q<cut);
        if((r%4==1 && local) || (r%4==2 && !local) || (r%4==3 && gen()%3==0))continue;
        cols[q+(K-1-j)*n]=e.second+1;
        if(++j==K)break;
      }
      require(j==K,"fixture too small");
    }
    Audit a{};int at=0;auto draw=[&]{return qs[at++];};
    prepare(a,src,cols.data(),K,1,draw);
    Hist h[2]{},total{};
    std::array<Split,B> streams{};
    for(int r=0;r<B;r++){
      // Independent oracle: exact full sort, then count the two shards'
      // IDs strictly before each returned boundary, including exact ties.
      auto& gold=oracle[r];
      int k=0;
      for(int j=0;j<K;j++){
        Key boundary{a.distance[r][j],int(a.boundary_id[r][j])};
        while(k<n-1 && gold[k]<boundary) {
          h[gold[k].second>=cut].bins[r][j]++;total.bins[r][j]++;k++;
        }
      }
      auto v=streams[r]=split(a,h[0],h[1],r,n,cut);
      int missed[2]{},localhits=0;
      for(int j=0;j<K;j++){
        Index id=gold[j].second;
        bool local=(id<Index(cut))==(a.q[r]<Index(cut));
        if(std::find(a.boundary_id[r],a.boundary_id[r]+K,id)==a.boundary_id[r]+K)
          missed[!local]++;
        else localhits+=local;
      }
      require(v.local_hits==localhits && v.hits==K-missed[0]-missed[1] &&
        v.local_miss_min<=missed[0] && missed[0]<=v.local_miss_max &&
        v.remote_min()<=missed[1] && missed[1]<=v.remote_max(),"owner bounds");
      ++comparisons;exact+=v.local_miss_min==v.local_miss_max;
    }
    Decision control;control.consume(total,n,K,.99);
    for(int i=0;i<B;i++)require(control.row_hits[i]==streams[i].hits,"legacy rank mismatch");
    h[0].bad=1;
    rejects([&]{split(a,h[0],h[1],0,n,cut);});
    h[0].bad=0;h[1].bins[0][4]=~Index(0);
    rejects([&]{split(a,h[0],h[1],0,n,cut);});
  }
  std::cout<<"PASS "<<comparisons<<" rows, merged ranks matched production header, both owner intervals covered truth, "<<exact<<" exact splits\n";
}
void policy() {
  const auto base=Width::initial(false);
  auto test=[](Split v){
    Summary s;
    for(int i=0;i<8*B;i++)s.add(v);
    return s;
  };
  const auto good=test({30,15,0,0});
  const auto local=test({29,14,1,1});
  const auto remote=test({29,15,0,0});
  const auto both=test({29,14,0,1});
  auto match=[](Width w,int l,int r){return w.local==l&&w.remote==r;};
  require(good.ready(.99) && local.ready(.95) && remote.ready(.9) &&
    !local.ready(.99) && !both.ready(.99),"target");
  require(match(base,128,384) && !base.strongest() &&
    match(Width::initial(true),384,384) && Width::initial(true).strongest() &&
    match(Width{},384,384) && Width{}.strongest(),"owner escalation");
  for(int l:{128,192,256,384})for(int r:{128,256,384}) {
    if((l==128 || l==384) && r==384) require(match(Width{l,r},l,r),"width");
    else rejects([&]{(void)Width{l,r};});
  }
  Summary fail;
  for(int i=0;i<8*B;i++)fail.add(i==0 ? Split{0,0,0,K} : Split{30,15,0,0});
  require(!fail.ready(.99),"zero hits");
  Summary weak;
  for(int i=0;i<8*B;i++)weak.add(i%4==0 ? Split{29,14,0,1} : Split{30,15,0,0});
  require(!weak.ready(.99),"insufficient final margin");
  rejects([&]{good.ready(1.);});
  rejects([&]{good.ready(NAN);});
  rejects([&]{Summary{}.ready(.99);});
  rejects([&]{Summary{}.add({29,30,0,0});});
  Hist h{};
  for(int i=0;i<B;i++)for(int j=1;j<K;j++)h.bins[i][j]=1;
  Decision a,b;
  for(int i=0;i<5;i++) {
    a.consume(h,100,K,.99);
    b.consume(h,100,K,.99,graph_risk);
  }
  require(a.pass&&!b.pass,"per-attempt risk");
  b.consume(h,100,K,.99,graph_risk);
  require(b.pass && b.rows==384,"second check");
  rejects([&]{Decision{}.consume(h,100,K,.99,0);});
  struct Search {std::size_t itopk_size=384;};
  Search p;
  for(int w:{128,384}) {
    try {
      faissr::OwnerLocalQueue scope(p,w);
      require(p.itopk_size==std::size_t(w),"local width");
      throw 7;
    }catch(int){}
    require(p.itopk_size==384,"queue restoration");
  }
  for(int w:{192,256}) {
    bool rejected=false;
    try {faissr::OwnerLocalQueue scope(p,w);}
    catch(const std::logic_error&){rejected=true;}
    require(rejected && p.itopk_size==384,"invalid queue");
  }
  std::cout<<"PASS queue choice, confidence budget, zero-hit rejection and queue restoration\n";
}
// A device retains one worker across shuffled tiles and changes of effort.
// Draining both tasks on error is essential before reusing staging memory.
void worker_pairs() {
  for(int ranks:{2,4,8}) {
    std::vector<faissr::CagraSearchWorker> workers(ranks);
    std::vector<std::thread::id> seen(ranks);
    std::array<int,2> targets{};
    std::mt19937_64 rng(42);
    const auto tiles=blocks(50000000,ranks/2,4096,rng);
    for(int pass=0;pass<3;pass++) for(const auto& t:tiles) {
      search_pair(workers,t.group,[&](int side,int rank) {
        const auto id=std::this_thread::get_id();
        if(seen[rank]==std::thread::id{}) seen[rank]=id;
        require(seen[rank]==id,"owner worker migrated");
        targets[side]=rank;
      });
      require(targets[0]==2*t.group && targets[1]==2*t.group+1,"owner mapping");
    }
    for(int i=0;i<ranks;i++) {
      require(seen[i]!=std::thread::id{} && seen[i]!=std::this_thread::get_id(),"host lane");
      for(int j=0;j<i;j++) require(seen[i]!=seen[j],"shared thread");
    }
    for(int failed:{0,1}) {
      std::atomic<int> finished{0};
      bool caught=false;
      try {
        search_pair(workers,0,[&](int side,int) {
          if(side==failed) throw std::runtime_error("intentional");
          std::this_thread::sleep_for(std::chrono::milliseconds(5));
          ++finished;
        });
      } catch(const std::runtime_error& ex) {caught=std::string(ex.what())=="intentional";}
      require(caught && finished==1,"pilot worker not drained");
      search_pair(workers,0,[&](int,int){++finished;});
      require(finished==3,"worker could not be reused");
    }
    for(int g:{-1,ranks/2}) rejects([&]{search_pair(workers,g,[](int,int){});});
  }
  std::cout<<"PASS owner worker affinity, dispatch, exception drain and recovery\n";
}
int main() {
  schedules();attribution();policy();worker_pairs();
}
