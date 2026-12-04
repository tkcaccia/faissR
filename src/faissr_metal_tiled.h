// SPDX-FileCopyrightText: 2026 Stefano Cacciatore
// SPDX-License-Identifier: MIT
//
// Included by nn_metal_impl.mm.in after the existing Metal buffer helpers.
#include "faissr_metal_tiled_kernels.h"

constexpr std::uint32_t kTiledMinRows = 4096;
constexpr std::uint32_t kTiledMaxRows = 4000000;
constexpr std::uint32_t kTiledDispatchRows = 65536;
constexpr std::uint32_t kTiledJoinWidth = 64;
constexpr std::uint32_t kTiledSortWidth = 256;
constexpr double kTiledReserve = 128.0 * 1024 * 1024;

bool metal_cagra_tiled_enabled(bool file_backed = false) {
  SEXP option = Rf_GetOption1(Rf_install("faissR.metal_cagra_tiled"));
  return Rf_isNull(option) ? file_backed : Rf_asLogical(option) == TRUE;
}

std::uint32_t metal_cagra_tiled_row_limit() {
  SEXP option = Rf_GetOption1(Rf_install("faissR.metal_cagra_tile_rows"));
  if (Rf_isNull(option)) return kTiledMaxRows;
  const double rows = Rf_asReal(option);
  if (!std::isfinite(rows) || rows != std::floor(rows) ||
      rows < kTiledMinRows || rows > kTiledMaxRows) {
    Rcpp::stop("Metal CAGRA tile size must be an integer between 4096 and 4000000");
  }
  return static_cast<std::uint32_t>(rows);
}

struct MetalTiledPlan {
  std::uint32_t tile_rows;
  double bytes;
};

MetalTiledPlan metal_cagra_tiled_plan(id<MTLDevice> device, std::uint32_t rows,
    std::uint32_t columns, std::uint32_t degree, double limit,
    bool required) {
  const auto unavailable = [required](const char* reason) {
    if (required) Rcpp::stop("%s", reason);
    return MetalTiledPlan{};
  };
  if (device == nil) return unavailable("Tiled Metal CAGRA needs a Metal GPU");
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 130000
  if (@available(macOS 13.0, *)) {
    if (![device supportsFamily:MTLGPUFamilyApple8])
      return unavailable("Tiled Metal CAGRA requires an Apple8 or newer GPU");
  } else
#endif
  {
    return unavailable("Tiled Metal CAGRA requires macOS 13 or newer");
  }
  if (rows < kTiledMinRows || columns > 128 || degree == 0 || degree > 64)
    return unavailable("Tiled Metal CAGRA requires at least 4096 rows "
                       "and at most 128 features");

  const auto capped = std::min(limit, static_cast<double>([device recommendedMaxWorkingSetSize])) -
    metal_current_allocated_bytes(device);
  const double array_limit = [device maxBufferLength];
  const double points = 4.0 * rows * columns;
  const double initial = 8.0 * rows * degree;
  const double final = 4.0 * rows * degree;
  // The route vector holds two assignments per row; membership storage holds
  // two row IDs per row. The latter remains live during all tile builds.
  const double membership = 8.0 * rows;
  const double routing = 8.0 * rows + membership;
  const double merge_rows = 2.0 * degree;
  const double proposal = 8.0 * (kTiledSortWidth - merge_rows);
  // Column data are gathered directly into half, with one float norm per row.
  // Four extra bytes cover padding in the random-start permutation.
  const double per_tile_row = 2.0 * columns + 16.0 + 8.0 * merge_rows +
    4.0 * kTiledJoinWidth + proposal;
  const double base = points + initial + membership + kTiledReserve;
  const double other = points + kTiledReserve + std::max({
    routing, initial + final, 2.0 * final + 4.0 * rows,
    final + 128.0 * 1024 * 1024});
  const double biggest_tile_row = std::max(proposal, 4.0 * merge_rows);
  if (!std::isfinite(capped) || capped < other || points > array_limit ||
      initial > array_limit || capped < base + kTiledMinRows * per_tile_row) {
    return unavailable("Tiled Metal CAGRA exceeds the unified memory "
                       "budget or buffer limit");
  }
  const auto max_tile = static_cast<std::uint32_t>(std::min({
    static_cast<double>(rows), static_cast<double>(metal_cagra_tiled_row_limit()),
    std::floor((capped - base) / per_tile_row),
    std::floor(array_limit / biggest_tile_row)}));
  if (max_tile < kTiledMinRows)
    return unavailable("Tiled Metal CAGRA cannot fit a tile under the "
                       "unified memory budget");
  return {max_tile, std::max(other, base + max_tile * per_tile_row)};
}

struct MetalTiledPipelines {
  id<MTLComputePipelineState> route, range, gather, sample, join, update, merge;

  explicit MetalTiledPipelines(id<MTLDevice> device) {
    NSError* error = nil;
    auto* options = [[MTLCompileOptions alloc] init];
    // Keep infinity and NaN tests valid in the input-range pass.
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
    if (@available(macOS 15.0, *)) {
      [options setMathMode:MTLMathModeSafe];
    } else
#endif
    {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
      [options setFastMathEnabled:NO];
#pragma clang diagnostic pop
    }
    [options setLanguageVersion:MTLLanguageVersion3_0];
    auto library = [[device newLibraryWithSource:[NSString stringWithUTF8String:kMetalTiledSource]
      options:options error:&error] autorelease];
    [options release];
    if (!library)
      Rcpp::stop("Failed to compile tiled Metal CAGRA: %s",
        error ? [[error localizedDescription] UTF8String] : "unknown");
    route = [make_pipeline(device, library, @"tiled_route") autorelease];
    range = [make_pipeline(device, library, @"tiled_range") autorelease];
    gather = [make_pipeline(device, library, @"tiled_gather_half") autorelease];
    sample = [make_pipeline(device, library, @"tiled_nnd_sample") autorelease];
    join = [make_pipeline(device, library, @"tiled_nnd_join") autorelease];
    update = [make_pipeline(device, library, @"tiled_nnd_update") autorelease];
    merge = [make_pipeline(device, library, @"tiled_merge_global") autorelease];
  }
};

void metal_tiled_dispatch(MetalKnnState& state, id<MTLComputePipelineState> pipeline,
    std::initializer_list<id<MTLBuffer>> buffers,
    std::initializer_list<std::uint32_t> spec, std::uint32_t groups, std::uint32_t threads) {
  @autoreleasepool {
    auto command = [state.queue commandBuffer];
    auto encoder = [command computeCommandEncoder];
    if (encoder == nil) Rcpp::stop("Cannot encode tiled Metal CAGRA");
    [encoder setComputePipelineState:pipeline];
    NSUInteger slot = 0;
    for (auto buffer : buffers) [encoder setBuffer:buffer offset:0 atIndex:slot++];
    [encoder setBytes:spec.begin() length:spec.size() * sizeof(std::uint32_t) atIndex:slot];
    [encoder dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
      threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    [encoder endEncoding];
    run_and_wait(command);
  }
}

void metal_tiled_fill(MetalKnnState& state,
    std::initializer_list<std::pair<id<MTLBuffer>, std::uint8_t>> buffers) {
  @autoreleasepool {
    auto command = [state.queue commandBuffer];
    auto blit = [command blitCommandEncoder];
    if (blit == nil) Rcpp::stop("Cannot clear tiled Metal CAGRA buffers");
    for (const auto& buffer : buffers)
      [blit fillBuffer:buffer.first range:NSMakeRange(0, [buffer.first length]) value:buffer.second];
    [blit endEncoding];
    run_and_wait(command);
  }
}

std::vector<float> metal_tiled_centroids(const float* data, std::uint32_t n,
    std::uint32_t p, std::uint32_t count) {
  const auto sample_rows = std::min(n, std::max(4096u, 32u * count));
  auto point_at = [&](std::uint32_t i) {
    return data + (std::uint64_t(i) * n / sample_rows) * p;
  };
  std::vector<float> centers(std::size_t(count) * p);
  std::vector<double> sums(centers.size());
  std::vector<std::uint32_t> sizes(count);
  for (std::uint32_t c = 0; c < count; ++c)
    std::copy_n(point_at(std::uint64_t(c) * sample_rows / count), p, centers.data() + std::size_t(c) * p);
  for (int iteration = 0; iteration < 12; ++iteration) {
    Rcpp::checkUserInterrupt();
    std::fill(sums.begin(), sums.end(), 0.0);
    std::fill(sizes.begin(), sizes.end(), 0u);
    for (std::uint32_t i = 0; i < sample_rows; ++i) {
      const auto* point = point_at(i);
      std::uint32_t selected = 0;
      float best = std::numeric_limits<float>::infinity();
      for (std::uint32_t c = 0; c < count; ++c) {
        const auto* center = centers.data() + std::size_t(c) * p;
        const float distance = faissr_metal::squared_l2_distance(point, center, p);
        if (distance < best) { selected = c; best = distance; }
      }
      ++sizes[selected];
      for (std::uint32_t d = 0; d < p; ++d) sums[std::size_t(selected) * p + d] += point[d];
    }
    for (std::uint32_t c = 0; c < count; ++c) {
      if (sizes[c] == 0) continue;
      for (std::uint32_t d = 0; d < p; ++d)
        centers[std::size_t(c) * p + d] = sums[std::size_t(c) * p + d] / sizes[c];
    }
  }
  return centers;
}

std::vector<std::vector<std::uint32_t>> metal_tiled_members(MetalKnnState& state,
    const MetalTiledPipelines& kernels, id<MTLBuffer> points, std::uint32_t n,
    std::uint32_t p, std::uint32_t max_rows) {
  if (n <= max_rows) {
    std::vector<std::vector<std::uint32_t>> members(1);
    members[0].resize(n);
    std::iota(members[0].begin(), members[0].end(), 0u);
    return members;
  }
  const auto count = static_cast<std::uint32_t>(std::min<std::uint64_t>(256,
    (3ull * n + max_rows - 1) / max_rows));
  auto centers = metal_tiled_centroids(static_cast<const float*>([points contents]),
    n, p, count);
  const MetalNndBuffer centroid_buffer([metal_shared_buffer(state.device,
    centers.size() * sizeof(float), centers.data()) retain]);
  const MetalNndBuffer assignment([metal_shared_buffer(state.device,
    2 * std::size_t(n) * sizeof(std::uint32_t)) retain]);
  for (std::uint32_t first = 0; first < n;) {
    Rcpp::checkUserInterrupt();
    const auto batch = std::min(kTiledDispatchRows, n - first);
    metal_tiled_dispatch(state, kernels.route, {points, centroid_buffer.get(), assignment.get()},
      {p, count, first, batch}, (batch + 3u) / 4u, 128);
    first += batch;
  }
  const auto* ids = static_cast<const std::uint32_t*>([assignment.get() contents]);
  std::vector<std::uint32_t> sizes(count, 0);
  for (std::size_t i = 0; i < 2 * std::size_t(n); ++i) {
    if ((i & 0xfffffu) == 0) Rcpp::checkUserInterrupt();
    ++sizes[ids[i]];
  }
  std::vector<std::vector<std::uint32_t>> members(count);
  for (std::uint32_t c = 0; c < count; ++c) members[c].reserve(sizes[c] + 512u);
  for (std::uint32_t i = 0; i < n; ++i) {
    if ((i & 0xfffffu) == 0) Rcpp::checkUserInterrupt();
    const auto base = 2 * std::size_t(i);
    members[ids[base]].push_back(i);
    members[ids[base + 1]].push_back(i);
  }
  return members;
}

void metal_tiled_sort_members(const float* points, std::uint32_t p,
    std::vector<std::uint32_t>& members) {
  // Oversized centroid cells are split into overlapping windows ordered by
  // the sampled coordinate with the widest spread.
  std::array<float, 128> lo, hi;
  lo.fill(std::numeric_limits<float>::infinity());
  hi.fill(-std::numeric_limits<float>::infinity());
  const auto sample = std::min<std::size_t>(members.size(), 2048u);
  for (std::size_t i = 0; i < sample; ++i) {
    const auto* point = points + std::size_t(members[i * members.size() / sample]) * p;
    for (std::uint32_t d = 0; d < p; ++d) {
      lo[d] = std::min(lo[d], point[d]);
      hi[d] = std::max(hi[d], point[d]);
    }
  }
  std::uint32_t dimension = 0;
  for (std::uint32_t d = 1; d < p; ++d)
    if (hi[d] - lo[d] > hi[dimension] - lo[dimension]) dimension = d;
  const auto value = [&](std::uint32_t row) {
    const float x = points[std::size_t(row) * p + dimension];
    return std::isfinite(x) ? x : 0.0f;
  };
  std::sort(members.begin(), members.end(), [&](std::uint32_t a, std::uint32_t b) {
    const float x = value(a), y = value(b);
    return x == y ? a < b : x < y;
  });
}

struct MetalTiledStats {
  std::uint32_t tiles = 0, max_rows = 0;
  std::uint64_t memberships = 0, iterations = 0;
  double build_seconds = 0, merge_seconds = 0, assignment_seconds = 0;
  double owned_peak = 0;
};

void metal_tiled_refine(MetalKnnState& state, const MetalTiledPipelines& kernels,
    id<MTLBuffer> points, id<MTLBuffer> global, const std::uint32_t* members,
    std::uint32_t rows, std::uint32_t n, std::uint32_t p, std::uint32_t degree,
    const MetalNndProfile& profile, MetalTiledStats& stats) {
  @autoreleasepool {
    using Clock = std::chrono::steady_clock;
    const auto started = Clock::now();
    ++stats.tiles;
    stats.max_rows = std::max(stats.max_rows, rows);
    stats.memberships += rows;
    const auto slots = kTiledSortWidth - degree;
    const auto padded_rows = (rows + kTiledJoinWidth - 1) / kTiledJoinWidth * kTiledJoinWidth;
    auto buf = [&](std::size_t bytes) { return metal_nnd_private_buffer(state.device, bytes); };
    id<MTLBuffer> tile = metal_shared_buffer(state.device, std::size_t(rows) * 4, members);
    const auto plane = buf(2 * std::size_t(rows) * p);
    const auto norms = buf(std::size_t(rows) * 4);
    const auto ids = buf(std::size_t(rows) * degree * 4);
    const auto scores = buf(std::size_t(rows) * degree * 4);
    const auto neighbors = buf(std::size_t(rows) * kTiledJoinWidth * 4);
    const auto proposals = buf(std::size_t(rows) * slots * 8);
    id<MTLBuffer> permutation = metal_shared_buffer(state.device, std::size_t(padded_rows) * 4);
    id<MTLBuffer> counter = metal_shared_buffer(state.device, 1024u * 4);
    stats.owned_peak = std::max(stats.owned_peak, metal_live_buffer_bytes({
      points, global, tile, plane.get(), norms.get(), ids.get(), scores.get(),
      neighbors.get(), proposals.get(), permutation, counter}));
    metal_tiled_fill(state, {{counter, 0}, {ids.get(), 255}, {scores.get(), 0}});
    for (std::uint32_t first = 0; first < rows; first += kTiledDispatchRows) {
      Rcpp::checkUserInterrupt();
      const auto groups = (std::min(kTiledDispatchRows, rows - first) + 3) / 4;
      metal_tiled_dispatch(state, kernels.range, {points, tile, counter},
        {p, rows, first, 0}, groups, 128);
    }
    const auto* peaks = static_cast<const float*>([counter contents]);
    const float peak = *std::max_element(peaks, peaks + 1024);
    if (!std::isfinite(peak)) Rcpp::stop("Tiled Metal CAGRA requires finite input");
    // Scale only outside half's useful range. The original float32 rows
    // remain available for the global merge and search.
    const float scale = peak > 1024.0f ? 1024.0f / peak :
      peak > 0.0f && peak < 0.03125f ? 1.0f / std::max(peak, 1.0e-30f) : 1.0f;
    std::uint32_t scale_bits;
    std::memcpy(&scale_bits, &scale, sizeof(scale_bits));
    for (std::uint32_t first = 0; first < rows; first += kTiledDispatchRows) {
      Rcpp::checkUserInterrupt();
      const auto groups = (std::min(kTiledDispatchRows, rows - first) + 3) / 4;
      metal_tiled_dispatch(state, kernels.gather, {points, tile, plane.get(), norms.get()},
        {p, rows, first, scale_bits}, groups, 128);
    }
    std::mt19937 random(42u + stats.tiles);
    auto* order = static_cast<std::uint32_t*>([permutation contents]);
    const auto rounds = profile.seed_passes + profile.iterations;
    for (std::uint32_t round = 0; round < rounds; ++round) {
      Rcpp::checkUserInterrupt();
      const std::uint32_t salt = random();
      const bool seed = round < profile.seed_passes;
      metal_tiled_fill(state, {{proposals.get(), 0}, {counter, 0}});
      if (seed) {
        std::iota(order, order + rows, 0u);
        std::shuffle(order, order + rows, random);
        std::fill(order + rows, order + padded_rows, 0xffffffffu);
      } else {
        metal_tiled_fill(state, {{neighbors.get(), 255}});
        for (std::uint32_t first = 0; first < rows; first += kTiledDispatchRows) {
          Rcpp::checkUserInterrupt();
          const auto count = std::min(kTiledDispatchRows, rows - first);
          metal_tiled_dispatch(state, kernels.sample, {ids.get(), neighbors.get()},
            {rows, degree, first, salt}, (count + 63u) / 64u, 64);
        }
      }
      const auto joins = seed ? padded_rows / kTiledJoinWidth : rows;
      for (std::uint32_t first = 0; first < joins; first += kTiledDispatchRows) {
        Rcpp::checkUserInterrupt();
        metal_tiled_dispatch(state, kernels.join,
          {plane.get(), norms.get(), scores.get(), seed ? permutation : neighbors.get(), proposals.get()},
          {rows, p, degree, slots, first, round, salt},
          std::min(kTiledDispatchRows, joins - first), 256);
      }
      for (std::uint32_t first = 0; first < rows; first += kTiledDispatchRows) {
        Rcpp::checkUserInterrupt();
        metal_tiled_dispatch(state, kernels.update,
          {ids.get(), scores.get(), proposals.get(), counter}, {rows, degree, first, 0},
          std::min(kTiledDispatchRows, rows - first), 256);
      }
      ++stats.iterations;
      const auto* updates = static_cast<const std::uint32_t*>([counter contents]);
      const auto changed = std::accumulate(updates, updates + 1024, std::uint64_t{0});
      if (!seed && changed < 0.001 * rows * degree) break;
    }
    const auto merged = Clock::now();
    stats.build_seconds += std::chrono::duration<double>(merged - started).count();
    for (std::uint32_t first = 0; first < rows; first += kTiledDispatchRows) {
      Rcpp::checkUserInterrupt();
      metal_tiled_dispatch(state, kernels.merge, {points, tile, ids.get(), global},
        {n, p, degree, first}, std::min(kTiledDispatchRows, rows - first), 256);
    }
    stats.merge_seconds += std::chrono::duration<double>(Clock::now() - merged).count();
  }
}

MetalTiledStats metal_cagra_tiled_seed(MetalKnnState& state, id<MTLBuffer> points,
    id<MTLBuffer> global, std::uint32_t n, std::uint32_t p, std::uint32_t degree,
    const MetalNndProfile& profile, const MetalTiledPlan& plan) {
  using Clock = std::chrono::steady_clock;
  const auto started = Clock::now();
  MetalTiledPipelines kernels(state.device);
  auto membership = metal_tiled_members(state, kernels, points, n, p, plan.tile_rows);
  metal_tiled_fill(state, {{global, 255}});
  MetalTiledStats stats;
  stats.assignment_seconds = std::chrono::duration<double>(Clock::now() - started).count();
  const auto* data = static_cast<const float*>([points contents]);
  const auto overlap = plan.tile_rows / 8u;
  for (auto& members : membership) {
    if (members.empty()) continue;
    Rcpp::checkUserInterrupt();
    // Very small centroid cells still get enough candidates to fill a row.
    const auto small = std::min<std::uint32_t>(1024, n);
    if (members.size() < small) {
      const auto original = members.size();
      for (std::uint32_t row = 0; members.size() < small; ++row) {
        if (!std::binary_search(members.begin(), members.begin() + original, row))
          members.push_back(row);
      }
    }
    if (members.size() > plan.tile_rows) metal_tiled_sort_members(data, p, members);
    for (std::size_t first = 0; first < members.size();) {
      const auto count = static_cast<std::uint32_t>(
        std::min<std::size_t>(plan.tile_rows, members.size() - first));
      metal_tiled_refine(state, kernels, points, global, members.data() + first,
        count, n, p, degree, profile, stats);
      if (first + count == members.size()) break;
      first = std::min(first + count - overlap, members.size() - plan.tile_rows);
    }
  }
  return stats;
}
