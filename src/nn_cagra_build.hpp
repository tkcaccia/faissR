#ifndef FAISSR_NN_CAGRA_BUILD_HPP
#define FAISSR_NN_CAGRA_BUILD_HPP

#include <algorithm>
#include <future>
#include <stdexcept>
#include <vector>
#if defined(_OPENMP) && _OPENMP >= 200805
#include <omp.h>
#endif

namespace faissr {

// cuVS creates OpenMP teams on its calling thread. An async task starts
// with its own defaults, so setting the R thread alone is insufficient.
class CagraBuildTeam {
 public:
  static int available(int requested) {
    if (requested < 1)
      throw std::invalid_argument("Invalid CAGRA build worker limit");
#if defined(_OPENMP) && _OPENMP >= 200805
    if (omp_in_parallel()) return 1;
    return active_ ? std::min(requested, active_) : requested;
#else
    throw std::runtime_error("Concurrent CAGRA builds require OpenMP 3.0");
#endif
  }

  explicit CagraBuildTeam(int requested) {
#if defined(_OPENMP) && _OPENMP >= 200805
    previous_ = omp_get_max_threads();
    levels_ = omp_get_max_active_levels();
    outer_ = active_;
    active_ = std::min({available(requested), previous_,
                        omp_get_thread_limit()});
    if (!levels_) active_ = 1;
    omp_set_max_active_levels(std::min(levels_, 1));
    omp_set_num_threads(active_);
    if (omp_get_max_threads() != active_ || omp_get_max_active_levels() > 1) {
      restore();
      throw std::runtime_error("Cannot set the CAGRA build worker limit");
    }
#else
    available(requested);
#endif
  }

  CagraBuildTeam(const CagraBuildTeam&) = delete;
  CagraBuildTeam& operator=(const CagraBuildTeam&) = delete;
  ~CagraBuildTeam() { restore(); }
  int limit() const { return active_; }

 private:
  void restore() const noexcept {
#if defined(_OPENMP) && _OPENMP >= 200805
    omp_set_num_threads(previous_);
    omp_set_max_active_levels(levels_);
    active_ = outer_;
#endif
  }
  inline static thread_local int active_ = 0;
#if defined(_OPENMP) && _OPENMP >= 200805
  int previous_, levels_, outer_;
#endif
};

// Each active GPU needs at least one host worker. Otherwise preserve
// concurrent construction, dividing the remainder among the first ranks.
template<typename Build, typename Collect>
void build_cagra_shards(int count, int workers, Build build, Collect collect) {
  if (count < 1) throw std::invalid_argument("Invalid CAGRA builder count");
  const int total = CagraBuildTeam::available(workers);
  const int batch = std::min(count, total);
  for (int first = 0; first < count;) {
    const int lanes = std::min(count - first, batch);
    using Result = decltype(build(0, 1));
    std::vector<std::future<Result>> tasks;
    tasks.reserve(lanes);
    for (int i = 0; i < lanes; ++i) {
      const int limit = total / lanes + (i < total % lanes);
      tasks.emplace_back(std::async(std::launch::async,
        [&, rank = first + i, limit] {
          CagraBuildTeam guard(limit);
          return build(rank, guard.limit());
        }));
    }
    for (int i = 0; i < lanes; ++i)
      collect(first + i, tasks[i], i + 1 == lanes);
    first += lanes;
  }
}

}  // namespace faissr

#endif
