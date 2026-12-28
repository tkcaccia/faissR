#ifndef FAISSR_NN_CAGRA_OWNER_CUDA_HPP
#define FAISSR_NN_CAGRA_OWNER_CUDA_HPP

// The cuVS 26.06 C++ bridge is compiled in the existing compact CUDA object.
// The C-only and other-version builds retain the standard cuVS route.
#if __has_include(<cuvs/version_config.h>)
#include <cuvs/version_config.h>
#if CUVS_VERSION_MAJOR == 26 && CUVS_VERSION_MINOR == 6
#define FAISSR_CAGRA_OWNER_2606
namespace faissr {
struct OwnerBuildTiming {
  double descent = 0., prepare = 0., prune = 0., upload = 0.;
  double probe = 0., initial = -1., final = -1., retry = 0.;
};
void build_owner_graph(const float*, int, int, std::vector<std::uint32_t>&,
                       std::vector<std::uint32_t>&, OwnerBuildTiming&, int);
cudaError_t rank_owner_graph(const float*, const std::uint32_t*, int, int,
                             int, int, std::int64_t*, float*, bool);
}
#endif
#endif
#endif
