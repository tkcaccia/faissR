#ifndef FAISSR_NN_CUDA_ANCHORS_HPP
#define FAISSR_NN_CUDA_ANCHORS_HPP

#include <cstddef>
#include <cstdint>

namespace faissr {

// The caller provides space for one mask word per group per 32 rows.
// Return (word index, bits) pairs, or UINT32_MAX for a dense result.
// Cutoffs are reusable only for the same queries, slots and exclusions.
struct AnchorScreen {
  // Only for a dedicated worker whose lifetime is bound to a single GPU.
  static void bind_worker(int device);
  AnchorScreen(int device, int max_rows, int columns, int groups,
               const float* row_major_queries, std::uint64_t device_limit);
  ~AnchorScreen();
  AnchorScreen(const AnchorScreen&) = delete;
  AnchorScreen& operator=(const AnchorScreen&) = delete;
  int capacity() const;
  std::uint32_t scan(const float* col_major_data, std::size_t column_stride,
            int rows, int slots, const std::uint32_t* blocked,
            std::uint32_t* survivors, std::uint32_t pair_limit);

 private:
  struct State;
  State* state_;
};

}  // namespace faissr
#endif
