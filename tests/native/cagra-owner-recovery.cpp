// SPDX-License-Identifier: MIT
// Host replay of the same staged and bounded owner-link batches as CUDA.
#include "../../src/nn_cagra_expand.hpp"
#include <iostream>
#include <numeric>

using namespace faissr::compact_expand;

void check(bool ok) {
  if (!ok) throw std::runtime_error("Compact owner recovery mismatch");
}

constexpr int rows = 512, refs = 2 * rows, k = 3;
constexpr std::size_t slots = 4096 * 96, capacity = slots / links;
struct Shard {
  int first;
  struct { int size() const { return rows; } } index;
};

void replay(int first, int count, int misses, bool next) {
  Shard a{0, {}}, b{rows, {}};
  const std::vector<const Shard*> shards{&a, &b};
  std::vector<int> owners(misses);
  std::iota(owners.begin(), owners.end(), first);
  // Equal input vectors, plus differences smaller than a quantization step.
  std::vector<float> x(refs);
  for (int i = 0; i < refs; ++i) x[i] = float((i % 37) / 2) / 1048576;
  std::vector<Id> graph(rows * degree);
  for (int i = 0; i < rows; ++i)
    for (int j = 0; j < degree; ++j)
      graph[i * degree + j] = (i + j + 1) % rows;
  std::vector<Id> buffer(slots + 1, ~Id(0));
  const bool staged = next && can_stage(owners.size(), slots);
  check(staged == (next && misses <= 372));
  int gathered = 0, consumed = 0;
  auto gather = [&](const Shard& s, int n, std::size_t pos, int take, std::size_t offset) {
    check(n == rows && offset + take * links <= slots);
    check(offset == (staged ? pos * links : 0));
    for (int j = 0; j < take; ++j) {
      const auto local = owners[pos + j] - s.first;
      check(local >= 0 && local < n);
      for (int i = 0; i < links; ++i)
        buffer[offset + j * links + i] = link(graph.data(), n, local, i);
    }
    gathered += take;
  };
  if (staged) {
    owner_chunks(owners, first, count, refs, shards, slots, true, gather);
    // Simulate reuse of device staging. No later gather may be needed.
    std::fill(graph.begin(), graph.end(), ~Id(0));
  }
  Pool pool;
  owner_chunks(owners, first, count, refs, shards, slots, staged,
    [&](const Shard& s, int n, std::size_t pos, int take, std::size_t offset) {
      if (!staged) gather(s, n, pos, take, offset);
      for (int j = 0; j < take; ++j) {
        const int q = owners[pos + j];
        check(q == first + consumed++);
        // Each row links to the next 32 rows. The distinct one- and two-hop
        // union is therefore exactly the next 64 local rows, even at wrap.
        faissr::CompactNeighbor initial[k];
        Id ids[k];
        float distances[k];
        std::vector<std::pair<float, Id>> expected;
        for (int i = 0; i < 2 * degree; ++i) {
          const Id id = s.first + (q - s.first + i + 1) % n;
          expected.emplace_back(std::abs(x[id] - x[q]), id);
          if (i < k) initial[i] = {0.f, id};
        }
        std::sort(expected.begin(), expected.begin() + k);
        for (int i = 0; i < k; ++i) {
          ids[i] = expected[i].second + 1;
          distances[i] = expected[i].first;
        }
        std::sort(expected.begin(), expected.end());
        pool.merge(s.first, n, refs, q, buffer.data() + offset + j * links,
                   initial, k, x.data(), &x[q], 1, k, ids, distances);
        for (int i = 0; i < k; ++i)
          check(ids[i] == expected[i].second + 1 && distances[i] == expected[i].first);
      }
    });
  check(gathered == misses && consumed == misses && buffer.back() == ~Id(0));
}

// Count exact links up to k. The reference view is one-based in the
// output and zero-based internally. External rows can belong to another tile.
void duplicate_links(int workers) {
  ExactTies index;
  float x[]{0, 1, -0.f, 1, 0, 1, 0, 2, 4, 3, 1, 2};
  index.build(x, 6, 2, workers, [] {});
  Id ids[]{4, 5, 6};
  float dist[]{1, 2, 3};
  check(index.add(x, 0, x, 2, 3, ids, dist) == 2);
  check(ids[0] == 2 && ids[1] == 3 && ids[2] == 4 &&
        !dist[0] && !dist[1] && dist[2] == 1);
  check(index.add(x, 0, x, 2, 3, ids, dist) == 0);
  check(index.add(x, 9, x, 2, 3, ids, dist) == 1);
  check(ids[0] == 1 && ids[1] == 2 && ids[2] == 3 && !dist[2]);
  Id id = 4;
  float distance = 1;
  check(index.add(x, 1, x + 2, 2, 1, &id, &distance) == 1);
  check(id == 1 && !distance);

  // More than k matches across the interrupt polling boundary. Do not
  // displace a previously selected tie, even when its ID is larger.
  const Id count = 262145;
  std::vector<float> many(count, 1.5f);
  int polls = 0;
  index.build(many.data(), count, 1, workers, [&] { ++polls; });
  check(polls == 2);
  Id z[]{6, 13, 14};
  float scores[]{0, 4, 5};
  check(index.add(many.data(), count - 1, many.data(), 1, 3, z, scores) == 2);
  check(z[0] == 1 && z[1] == 2 && z[2] == 6);
  check(index.add(many.data(), count - 1, many.data(), 1, 3, z, scores) == 0);

  // Rotate a split reference before matching. Only the exact copy
  // across the tile boundary may replace the near copy in physical IDs.
  const float physical[]{0.1f, 1.f, std::nextafter(0.1f, 1.f), 0.1f, 2.f};
  Id view[]{1, 2, 3, 4, 5};
  std::rotate(view, view + 2, view + 5);
  float tile[]{physical[view[0] - 1], physical[view[1] - 1]};
  index.build(tile, 2, 1, workers, [] {});
  id = 1;
  distance = tile[0] - physical[0];
  check(distance > 0 && view[3] == 1);
  check(index.add(tile, 3, physical + view[3] - 1, 1, 1, &id, &distance) == 1);
  check(view[id - 1] == 4 && distance == 0);

  // Construct two different rows with the same lookup key.
  const Id a = 0x3f800000, b = 0x3f900000, c = 0x3f810000;
  const Id d = ((2166136261u ^ a) * 16777619u) ^
               ((2166136261u ^ b) * 16777619u) ^ c;
  const Id bits[]{a, c, b, d, b, d};
  float v[6];
  std::memcpy(v, bits, sizeof(v));
  check(std::isfinite(v[3]));
  index.build(v, 3, 2, workers, [] {});
  id = 3;
  distance = 3;
  check(index.add(v, 0, v, 2, 1, &id, &distance) == 0);
  check(id == 3 && distance == 3);
}

int main() {
  for (int workers : {1, 2, 4}) duplicate_links(workers);
  static_assert(capacity == 372);
  const Id candidates[]{2, 3};
  const float positive[]{1.f, 2.f}, tie[]{0.f, 0.f};
  check(missed(0, rows, candidates, positive, 2));
  check(!missed(2, rows, candidates, positive, 2));
  check(!missed(0, rows, candidates, tie, 2));
  check(can_stage(0, 0) && !can_stage(1, links - 1) && can_stage(1, links));
  check(!can_stage(std::numeric_limits<std::size_t>::max(), slots));
  replay(0, 128, 0, true);
  replay(17, 1, 1, true);
  replay(509, 7, 5, true);    // Partial window crossing a shard boundary.
  replay(350, 400, 372, true);
  replay(16, 400, 373, true); // Two bounded chunks in the same shard.
  replay(509, 7, 5, false);   // Final window, no next search.
  std::cout << "PASS staged and bounded owner recovery, ties and shard offsets\n";
}
