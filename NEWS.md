# faissR 0.1.3

- Use the OpenMP runtime shipped with CRAN R on macOS even when R
  omits the header. Check the runtime during installation. Fix the
  bundled FAISS format and OpenMP warnings and require registered
  symbol objects for native calls.

- Limit device queries to the hardware needed by each call. CPU model
  selection no longer probes GPUs, and CUDA model selection respects
  the process visibility mask.

- Add a memory-bounded multi-GPU route for file-backed CUDA CAGRA
  searches through fastEmbedR. Use the selected search profile for both
  routing and admission. Share reference caches across each team,
  rerank candidates in parallel and merge disjoint output rows in
  bounded blocks.

- When a file-backed CUDA CAGRA search caches reference rows in RAM,
  each CPU worker now scores and filters a query's candidates in one
  pass. The memory planner accounts for each worker's set of neighbor
  IDs across the GPUs that share the cache. The search reuses uploaded
  reference rows when the cache fits alongside index construction.
  It also checks for missing zero-distance neighbors when the memory
  budget allows an exact duplicate index.

- Use the same CPU NN-descent search for ordinary and float32 matrices.
  Compute each row's random seed with unsigned arithmetic to prevent
  overflow on large inputs.

- Allow new shard output files on macOS. Reject two paths to the same
  file before writing either neighbor IDs or distances.

- Check the duplicate-neighbor repair budget before R can expand
  deferred matrices. Reserve each distinct ALTREP input once, even
  when R may already have cached it. Ordinary matrices need no extra
  reservation.

- For eligible resident CAGRA searches on paired SM120 GPUs, request
  256 threads per block for full batches of 4,096 queries sent to the
  other shard. Partial batches retain the automatic cuVS setting.
  Search timings report the requested block size and the number of
  rows processed with that setting on each device.

- For eligible resident CUDA self-searches on four or eight GPUs,
  build two CAGRA indexes. Each pair searches a different range of
  rows against both indexes. On eight GPUs, stage the features on all
  devices before building the indexes, then copy the pruned graphs.
  The planner checks memory and transfer limits.

- In paired CAGRA searches, choose the search effort on a sample of
  queries. After merging the results, check a fresh sample against the
  full reference. Report the sample and any retry in search_timing.
  Reject the graph if the final check fails.

- Speed up duplicate-neighbor repair for resident float32 inputs. A
  conservative distance bound skips distant candidates while keeping
  final distance comparisons and tie breaking in double precision.

- For eligible resident two-GPU CUDA self-searches, reuse NN-descent
  candidates on the GPU that owns each query and search the other shard
  with CAGRA. Automatic selection checks the recall tier, graph settings
  and memory budgets. This requires the cuVS 26.06 C++ build. The
  distribution plan records whether candidate reuse was selected.

- Split the requested CPU worker budget across concurrent CUDA CAGRA
  index builds. If there are fewer workers than partitions, build
  partitions in successive groups. Report the group sizes and timings.

- Check host RAM and GPU memory limits separately for file-backed
  CUDA CAGRA when the caller supplies both. Include the query buffer
  in the device budget.

- Select bounded CAGRA NN-descent shards for supported file-backed
  single-device CUDA self-search above the signed 32-bit row limit.
  Graph files keep unsigned 32-bit neighbor IDs through 4,294,967,295
  rows and use 64-bit IDs above that limit. Shard merges validate row
  ranges and use wide offsets independently of the stored ID width.

- Admit bounded reference groups in file-backed Metal CAGRA when the
  reference exceeds the current single-index memory allowance.

# faissR 0.1

- Add an internal file-backed CUDA CAGRA routing method. It
  indexes each reference once, searches nearby partitions, and
  merges candidate runs on disk. The active reference can be cached
  for exact float32 reranking within the host budget. Eligible single-device
  file-backed CAGRA calls prefer this route. Admission checks include SSD
  space and partition capacity.

- Add an internal Metal CAGRA NN-descent builder that refines
  overlapping tiles to convergence, merges the candidates in their
  original float32 geometry, and checks the unified-memory budget.
  File-backed Metal CAGRA prefers this builder on supported hardware
  and reports which builder ran.

- Add smaller Metal SIMD teams for NN-descent refinement. The internal
  `faissR.metal_cagra_distance_team` option selects teams of 4, 8, 16,
  or 32 lanes. Native results record the selected width.

- Add the internal file-backed CUDA CAGRA NN-descent route. It bounds
  reference groups using RAM and VRAM, sorts compact candidates in place,
  and reranks on original float32 vectors. Build with
  `FAISSR_USE_CUVS_COMPACT=1` for the required Linux CUDA/cuVS implementation.

- Reference-sharded CUDA CAGRA self-search now prefers 4,096-query batches
  and overlaps CPU merging with GPU search in memory and for file-backed
  input when the available memory admits the additional buffers.

* With cuVS, automatic CUDA Euclidean self-KNN selects CAGRA with NN-descent
  for at least one million rows, 65 to 1,024 features, and 9 to 128 neighbors.
  The downstream file-backed planner can fit smaller CAGRA indexes in
  sequence when a single index exceeds the memory budget.
  The width-two preset honors an explicit NN-descent builder at all
  supported recall targets.

* Batch persistent device-output CUDA searches and report the batch size
  and count. When CUDA runs out of temporary FAISS search memory, retry
  the same query rows in smaller batches.
* Allow private HNSW audit callers to retain an unmet pilot recall using
  `options(faissR.knn.report_recall_miss = TRUE)`. Return the measured
  recall and target status. The default continues to enforce the guard.

* Add private C-callable capacity planning and one-pass float32 file-backed
  Metal IVF search. The route reuses the native Metal index for all query
  rows, checks host and device budgets, and rejects missed recall pilots.
  Bounded exact file-backed Metal batches remain available.

## Initial CRAN submission

* Declare the roxygen2 generator and normalize source and vignette formatting.
* Provide FAISS-backed CPU nearest-neighbour search with optional CUDA and
  cuVS support, capability inspection, and explicit unsupported-route errors.
* Support Euclidean, cosine, and correlation search, float32 input,
  candidate ranking, reusable kNN prediction models, and k-means helpers.
* Provide GPU-resident nearest-neighbour results and a native C-callable
  interface for downstream packages.
* Add version-1 C callables for building an owned CPU FAISS HNSW index once
  and querying it repeatedly with explicit construction, search, and thread
  settings.
* Include reference documentation, installation guidance, and base R dataset
  examples in the vignette and help pages.
* Reject sparse, delayed, file-backed, and other matrix-like inputs before
  conversion, and demonstrate nearest-neighbor search on dense base R data.
* Reconcile the JSS manuscript and replication material with the completed
  comparison, tuned-HNSW, and query-workload audits.
