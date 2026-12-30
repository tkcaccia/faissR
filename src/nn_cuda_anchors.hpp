#ifndef FAISSR_NN_CUDA_ANCHORS_HPP
#define FAISSR_NN_CUDA_ANCHORS_HPP

#include <cstddef>
#include <cstdint>

namespace faissr {

namespace anchor {
constexpr int max_batch = 8;
constexpr unsigned max_pairs = 65536;

#ifdef __CUDACC__
__host__ __device__
#endif
inline unsigned mask_index(unsigned group, unsigned words,
                           unsigned first_word, unsigned row) {
  return group * words + first_word + row / 32;
}

// Batch only complete, word-aligned tiles. The final tile may be partial.
// The dense result and the pairs sorted by the host are live together.
inline int borrow_batch(int rows, int tile, int groups, std::uint64_t room) {
  if (tile % 32) return 1;
  const auto words = std::uint64_t(tile / 32);
  for (int b = max_batch; b > 1; --b) {
    if ((b - 1) * tile >= rows) continue;
    const auto dense = b * words * groups;
    const auto pairs = dense / 2 < max_pairs ? dense / 2 : max_pairs;
    if ((dense + b * words + 2 * pairs) * 4 <= room) return b;
  }
  return 1;
}
}  // namespace anchor

// The caller provides space for one mask word per group per 32 rows.
// Return (word index, bits) pairs, or UINT32_MAX for a dense result.
// Cutoffs are reusable only for the same queries, slots and exclusions.
struct AnchorScreen {
  // Only for a dedicated worker whose lifetime is bound to a single GPU.
  static void bind_worker(int device);
  AnchorScreen(int device, int max_rows, int columns, int groups,
               const float* row_major_queries, std::uint64_t device_limit);
  // Borrow PCA input. Tile size controls cutoff updates, batch size only I/O.
  AnchorScreen(int max_rows, int columns, int groups, const float* queries,
               int batch = 1);
  int device() const;
  ~AnchorScreen();
  AnchorScreen(const AnchorScreen&) = delete;
  AnchorScreen& operator=(const AnchorScreen&) = delete;
  int capacity() const;
  int batch_capacity() const;
  std::uint32_t scan(const float* col_major_data, std::size_t column_stride,
            int rows, int slots, const std::uint32_t* blocked,
            std::uint32_t* survivors, std::uint32_t pair_limit,
            bool on_device = false);

 private:
  struct State;
  State* state_;
};

}  // namespace faissr
#endif
