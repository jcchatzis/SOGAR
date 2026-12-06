//
// recourse_gpu.cpp
// Implementation of the Recourse GPU Task for Actionable-Recourse optimization in STreeD
// IKC (Ioannis Chatzis), 2026
//
#include "tasks/recourse_gpu.h"
#include "tasks/recourse.h"
#include "utils/parameter_handler.h"
#ifdef _OPENMP
#include <omp.h>
#endif
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>

namespace STreeD {
  static constexpr int GPU_NEGATIVE_LABEL = 1;
  // Same statistics as recourse.cpp, read by the solver's progress line
  static int solve_leaf_call_count{0};
  static int leaf_cache_hits{0};
  static std::atomic<size_t> leaf_cache_size{0};  // also set by the look-ahead worker
  static std::atomic<double> solve_leaf_total_time{0.0};
  static std::atomic<double> solve_leaf_gpu_time{0.0};
  static std::atomic<size_t> prefetched_leaves{0};
  static size_t prefetch_batches{0};
  // Profiling: time on the cache-hit path, and the depth-1 batch split into host prep / GPU calls / container build
  static double hit_time{0.0};
  static double prefetch_prep_time{0.0};
  static double prefetch_gpu_wall_time{0.0};
  static double prefetch_build_time{0.0};
  static size_t prefetch_duplicates{0};
  // Threads of the depth-1 batch prep (Recourse::ThreadCount: STREED_NUM_THREADS, else the physical cores), used
  // only for a node with at least PREP_PARALLEL_MIN_WORK instance checks (features x (all + 2 x leaf instances)):
  // german's nodes (at most ~90k) took 0.35 s on 1 thread vs 0.90 s on 24 and slowed the solver around them
  // (2026-11-01, D3 10.5 vs 11.55 s), starting the threads costs more than such a node's work
  static int prep_threads{1};
  static constexpr int64_t PREP_PARALLEL_MIN_WORK = int64_t{1} << 20;
  static size_t prep_parallel_batches{0};
  // Look-ahead (ScheduleDepthOneChildren; on unless STREED_GPU_LOOKAHEAD=0): adult D3 fold 1 226 -> 158 s, german D3
  // 10.55 -> 8.08 s, same solutions (2026-11-01). Its worker preps on one thread fewer than
  // prep_threads, leaving a core to the search. Statistics: depth-2 nodes scheduled, children queued / dropped
  // (still waiting when the next depth-2 node came) / batched by the worker; the search's depth-1 nodes found done,
  // waited for (and the time), taken from the queue, or not queued (run as before)
  static bool lookahead{false};
  // Leaf keys by branch (on unless STREED_LEAF_BRANCH=0; STREED_LEAF_BRANCH_CHECK=1 also hashes the ids and exits on
  // a difference): adult D3 fold 1 68.4 -> 59.4 s, fold 2 47.2 -> 39.1 s (cache-hit path 9.3 -> 0.5 s), same solutions
  // (2026-11-01). SolveLeafNode cache hits found by branch, leaves registered, checked calls
  static bool leaf_branch{false}, leaf_branch_check{false};
  // only leaves with at least this many label-1 instances (STREED_LEAF_BRANCH_MIN, default 256): hashing a few ids is
  // cheaper than the branch map lookup (attrition, 229 train instances: hit path 0.71 -> 2.55 s per fold with every
  // leaf by branch); a leaf's size is known before its ids are collected, and both ways give the same key
  static size_t leaf_branch_min{256};
  static size_t lb_hits{0}, lb_registered{0}, lb_checked{0};
  static size_t la_nodes{0}, la_queued{0}, la_dropped{0}, la_worker{0};
  static size_t la_ready{0}, la_waits{0}, la_taken{0}, la_unknown{0};
  static double la_wait_time{0.0}, la_schedule_time{0.0};
  // Sibling subtraction (the look-ahead worker's splits; on unless STREED_GPU_SUBTRACT=0): adult D3 fold 2 84.6 ->
  // 68.1 s (GPU sums 57.6 -> 15.7 s), german D3 unchanged, same solutions (2026-11-01). Pairs done that way, parent passes,
  // leaf instances summed (smaller children + parents) vs what direct batches would have summed; with
  // STREED_GPU_SUBTRACT_CHECK=1 every pair is also computed directly and its leaves compared bit for bit
  static bool subtract{false}, subtract_check{false};
  static size_t sub_pairs{0}, sub_parents{0}, sub_check_pairs{0}, sub_check_leaves{0}, sub_check_bad{0};
  static double sub_rows{0.0}, sub_rows_direct{0.0};

  int RecourseGPU::GetStaticSolveLeafCallCount() { return solve_leaf_call_count; }
  int RecourseGPU::GetStaticSolveLeafCacheHits() { return leaf_cache_hits; }
  size_t RecourseGPU::GetStaticLeafCacheSize() { return leaf_cache_size.load(); }
  double RecourseGPU::GetStaticSolveLeafTotalTime() { return solve_leaf_total_time.load(); }
  double RecourseGPU::GetStaticSolveLeafMergeTotalTime() { return solve_leaf_gpu_time.load(); }
  size_t RecourseGPU::GetStaticPrefetchedLeaves() { return prefetched_leaves.load(); }

  // Same key as SolveLeafNode: hash of the (ascending) instance ids, seeded with their number
  static size_t LeafKey(const uint32_t* ids, uint32_t n) {
    size_t key = n;
    for (uint32_t i = 0; i < n; ++i) {
      size_t z = (key += 0x9e3779b97f4a7c15ULL + ids[i]);
      z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
      z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
      key = z ^ (z >> 31);
    }
    return key;
  }

  // A depth-1 node's identity for the look-ahead: its instance ids label by label (a view keeps id order within a
  // label), each label closed by its count (above any 32-bit id). A collision would only skip that node's batch: its
  // leaves then come one by one from SolveLeafNode.
  static inline size_t HashStep(size_t key, const size_t value) {
    size_t z = (key += 0x9e3779b97f4a7c15ULL + value);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  static constexpr size_t NODE_KEY_SEED = 0x2545F4914F6CDD1DULL;
  static constexpr size_t NODE_KEY_LABEL_END = size_t{1} << 32;

  RecourseGPU::RecourseGPU(const ParameterHandler& params) : Classification(params), parameters(params) {
    deny_branch_on_features.resize(1000, false);
    std::stringstream ss(parameters.GetStringParameter("deny-branch-on-features"));
    std::string token;
    while (std::getline(ss, token, ',')) {
      if (!token.empty()) deny_branch_on_features[std::stoi(token)] = true;
    }
    solve_leaf_call_count = 0;
    leaf_cache_hits = 0;
    leaf_cache_size = 0;
    solve_leaf_total_time = 0.0;
    solve_leaf_gpu_time = 0.0;
    prefetched_leaves = 0;
    prefetch_batches = 0;
    hit_time = 0.0;
    prefetch_prep_time = 0.0;
    prefetch_gpu_wall_time = 0.0;
    prefetch_build_time = 0.0;
    prefetch_duplicates = 0;
    prep_threads = Recourse::ThreadCount();
    prep_parallel_batches = 0;
    const char* lookahead_env = std::getenv("STREED_GPU_LOOKAHEAD");
    lookahead = lookahead_env == nullptr || std::strcmp(lookahead_env, "0") != 0;
    la_nodes = la_queued = la_dropped = la_worker = 0;
    la_ready = la_waits = la_taken = la_unknown = 0;
    la_wait_time = la_schedule_time = 0.0;
    const char* subtract_env = std::getenv("STREED_GPU_SUBTRACT");
    subtract = subtract_env == nullptr || std::strcmp(subtract_env, "0") != 0;
    const char* check_env = std::getenv("STREED_GPU_SUBTRACT_CHECK");
    subtract_check = subtract && check_env != nullptr && std::strcmp(check_env, "0") != 0;
    sub_pairs = sub_parents = sub_check_pairs = sub_check_leaves = sub_check_bad = 0;
    const char* branch_env = std::getenv("STREED_LEAF_BRANCH");
    leaf_branch = branch_env == nullptr || std::strcmp(branch_env, "0") != 0;
    const char* branch_check_env = std::getenv("STREED_LEAF_BRANCH_CHECK");
    leaf_branch_check = leaf_branch && branch_check_env != nullptr && std::strcmp(branch_check_env, "0") != 0;
    lb_hits = lb_registered = lb_checked = 0;
    const char* branch_min_env = std::getenv("STREED_LEAF_BRANCH_MIN");
    leaf_branch_min = branch_min_env != nullptr && std::atoi(branch_min_env) >= 0 ? size_t(std::atoi(branch_min_env)) : 256;
    sub_rows = sub_rows_direct = 0.0;
  }

  RecourseGPU::~RecourseGPU() {
    StopLookahead();  // before the statistics and before the GPU buffers go
    if (prefetch_batches > 0) {
      std::cout << " Depth-1 batches: " << prefetch_batches << ", leaves prefetched: " << prefetched_leaves << std::endl;
      double sums_ms = 0.0, fronts_ms = 0.0;
      unsigned long long batches = 0, front_points = 0, buckets = 0;
      if (gpu_ready) recourse_gpu_batch_profile(&sums_ms, &fronts_ms, &batches, &front_points, &buckets);
      std::cout << std::fixed << std::setprecision(2)
        << "   prefetch host: prep " << prefetch_prep_time << "s (" << prep_parallel_batches << " batches on "
        << prep_threads << " threads), gpu calls (wall) "
        << prefetch_gpu_wall_time
        << "s, build " << prefetch_build_time << "s" << std::endl
        << "   prefetch device: sums " << sums_ms / 1000.0 << "s, fronts " << fronts_ms / 1000.0 << "s over " << batches
        << " batches (" << (batches ? (sums_ms + fronts_ms) / batches : 0.0) << " ms/batch)" << std::endl
        << "   prefetch children: " << prefetched_leaves << " computed, " << prefetch_duplicates
        << " duplicates dropped, " << front_points << " front points, " << buckets << " buckets" << std::endl
        << "   leaf cache hits: " << leaf_cache_hits << " in " << hit_time << "s" << std::endl;
    }
    if (leaf_branch) {
      std::cout << " Leaf keys by branch (leaves of " << leaf_branch_min << "+ instances): " << lb_hits << " of "
        << leaf_cache_hits << " cache hits, " << lb_registered << " leaves registered";
      if (leaf_branch_check) std::cout << ", " << lb_checked << " checked against the ids' hash, all equal";
      std::cout << std::endl;
    }
    if (lookahead && la_nodes > 0) {
      std::cout << std::fixed << std::setprecision(2)
        << " Look-ahead: " << la_nodes << " depth-2 nodes (" << la_schedule_time << "s), " << la_queued
        << " children queued, " << la_dropped << " dropped, " << la_worker << " batched by the worker; search's depth-1 "
        << "nodes: " << la_ready << " done ahead, " << la_waits << " waited for (" << la_wait_time << "s), " << la_taken
        << " taken from the queue, " << la_unknown << " not queued" << std::endl;
    }
    if (subtract && sub_pairs > 0) {
      std::cout << std::fixed << std::setprecision(1)
        << " Sibling subtraction: " << sub_pairs << " splits, " << sub_parents << " parent passes; summed "
        << sub_rows / 1e6 << "M leaf instances vs " << sub_rows_direct / 1e6 << "M directly ("
        << (sub_rows_direct > 0 ? 100.0 * sub_rows / sub_rows_direct : 0.0) << "%)";
      if (subtract_check) {
        std::cout << "; check: " << sub_check_pairs << " splits, " << sub_check_leaves << " leaves compared, "
          << sub_check_bad << " differ";
      }
      std::cout << std::endl;
    }
    if (gpu_ready) recourse_gpu_free();
  }

  void RecourseGPU::SetGpuCache(const uint16_t* d_packed, const float* table, const uint32_t table_size,
                                const float* d_cost, const uint8_t* d_flip, const uint32_t n_instances,
                                const uint32_t n_actions) {
    gpu_packed = d_packed;
    gpu_cost = d_cost;
    gpu_flip = d_flip;
    h_table.assign(table, table + table_size);
    total_cache_instances = n_instances;
    num_actions = n_actions;
  }

  void RecourseGPU::InformTrainData(const ADataView& train_data, const DataSummary& train_summary) {
    if (gpu_packed != nullptr || gpu_cost != nullptr) {
      // Cache from cache.py, already on the GPU: the solver uses it in place, the host keeps a copy for GetLeafCosts
      const size_t total = static_cast<size_t>(total_cache_instances) * num_actions;
      std::cout << "\n Using the cost-prediction cache on the GPU from cache.py: " << total_cache_instances
        << " instances x " << num_actions << " actions" << std::endl;
      if (gpu_packed != nullptr) {
        h_packed.resize(total);
        gpu_ready = recourse_gpu_download(gpu_packed, h_packed.data(), total * sizeof(uint16_t))
          && recourse_gpu_init_packed(num_actions, total_cache_instances, gpu_packed, h_table.data(),
                                      static_cast<uint32_t>(h_table.size()));
      } else {
        h_cost.resize(total);
        h_flip.resize(total);
        gpu_ready = recourse_gpu_download(gpu_cost, h_cost.data(), total * sizeof(float))
          && recourse_gpu_download(gpu_flip, h_flip.data(), total * sizeof(uint8_t))
          && recourse_gpu_init_float(num_actions, total_cache_instances, gpu_cost, gpu_flip);
      }
      ids.resize(total_cache_instances);
      std::cout << "   Train data : " << train_data.Size() << " instances, " << train_data.NumFeatures() << " features" <<
        std::endl;
      if (!gpu_ready) {
        std::cerr << " Error: GPU setup for recourse-gpu failed (see the CUDA error above), no CPU fallback" << std::endl;
        exit(1);
      }
      return;
    }
    const std::string path = parameters.GetStringParameter("file");
    const std::string cache_file = path.substr(0, path.find_last_of("/\\")) + "/prediction_cache.bin";
    std::cout << "\n Loading binary cost-prediction cache from file: " << cache_file << std::endl;
    std::ifstream bin(cache_file, std::ios::binary);
    if (!bin.is_open()) {
      std::cerr << " Error: Could not open binary cost-prediction file: " << cache_file << std::endl;
      exit(1);
    }
    bin.read(reinterpret_cast<char*>(&total_cache_instances), sizeof(total_cache_instances));
    bin.read(reinterpret_cast<char*>(&num_actions), sizeof(num_actions));
    if (!bin.good() || total_cache_instances == 0 || num_actions == 0) {
      std::cerr << " Error: Invalid header in binary cost-prediction file: " << cache_file << std::endl;
      exit(1);
    }
    const size_t total = static_cast<size_t>(total_cache_instances) * num_actions;
    h_cost.resize(total);
    h_flip.resize(total);
    std::vector<char> row(static_cast<size_t>(num_actions) * sizeof(CacheEntry));
    for (uint32_t i = 0; i < total_cache_instances; ++i) {
      bin.read(row.data(), static_cast<std::streamsize>(row.size()));
      if (!bin.good()) {
        std::cerr << " Error: Failed to read binary cache data at instance " << i << std::endl;
        exit(1);
      }
      const char* p = row.data();
      const size_t base = static_cast<size_t>(i) * num_actions;
      for (uint32_t a = 0; a < num_actions; ++a, p += sizeof(CacheEntry)) {
        std::memcpy(&h_cost[base + a], p, sizeof(float));
        h_flip[base + a] = static_cast<uint8_t>(p[sizeof(float)]);
      }
    }
    ids.resize(total_cache_instances);
    std::cout << "   File header: " << total_cache_instances << " instances x " << num_actions << " actions" <<
      std::endl;
    std::cout << "   Train data : " << train_data.Size() << " instances, " << train_data.NumFeatures() << " features" <<
      std::endl;
    gpu_ready = recourse_gpu_init(num_actions, total_cache_instances, h_cost.data(), h_flip.data());
    if (!gpu_ready) {
      std::cerr << " Error: GPU setup for recourse-gpu failed (see the CUDA error above), no CPU fallback" << std::endl;
      exit(1);
    }
  }

  void RecourseGPU::CollectSortedIds(const ADataView& data, uint32_t* out, uint32_t& n) {
    const std::vector<const AInstance*>& instances = data.GetInstancesForLabel(GPU_NEGATIVE_LABEL);
    n = static_cast<uint32_t>(instances.size());
    for (uint32_t i = 0; i < n; ++i) {
      out[i] = static_cast<uint32_t>(instances[i]->GetID());
    }
    // Already ascending: views are built in id order and ADataView::SplitData keeps the order
    runtime_assert(std::is_sorted(out, out + n));
  }

  RecourseSolution RecourseGPU::GetLeafCosts(const ADataView& data, const BranchContext& context, const int label) const {
    uint32_t n = 0;
    CollectSortedIds(data, ids.data(), n);
    if (n == 0) return {0.0, 0, label};
    double cost = 0.0;
    uint32_t flip = 0;
    for (uint32_t i = 0; i < n; ++i) {
      const size_t idx = static_cast<size_t>(ids[i]) * num_actions + label;
      cost += HostCost(idx);
      flip += HostFlip(idx);
    }
    return {cost, flip, label, n};
  }

  std::shared_ptr<Container<RecourseGPU>> RecourseGPU::SolveLeafNode(
    const ADataView& data,
    const BranchContext& context
  ) const {
    const auto start = std::chrono::steady_clock::now();
    ++solve_leaf_call_count;
    if (leaf_branch && data.GetInstancesForLabel(GPU_NEGATIVE_LABEL).size() >= leaf_branch_min) {
      std::shared_ptr<Container<RecourseGPU>> found;
      size_t found_key = 0;
      {
        std::lock_guard<std::mutex> lock(cache_mutex);
        const auto bk = leaf_branch_key.find(context.GetBranch());
        if (bk != leaf_branch_key.end()) {
          const auto it = leaf_cache.find(bk->second);
          if (it != leaf_cache.end()) {
            found = it->second;
            found_key = bk->second;
          }
        }
      }
      if (found) {
        if (leaf_branch_check) {
          uint32_t n = 0;
          CollectSortedIds(data, ids.data(), n);
          if (n == 0 || LeafKey(ids.data(), n) != found_key) {
            std::cout << " LEAF BRANCH MISMATCH: branch " << context.GetBranch() << "maps to another leaf (" << n
              << " leaf instances)" << std::endl;
            std::exit(1);
          }
          ++lb_checked;
        }
        ++leaf_cache_hits;
        ++lb_hits;
        hit_time += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        return found;
      }
    }
    auto container = std::make_shared<Container<RecourseGPU>>();
    // the key in the search's own buffer: the GPU ids buffer may be in use by the look-ahead worker
    uint32_t n = 0;
    CollectSortedIds(data, ids.data(), n);
    if (n == 0) {
      return container;
    }
    const size_t key = LeafKey(ids.data(), n);
    {
      std::lock_guard<std::mutex> lock(cache_mutex);
      const auto it = leaf_cache.find(key);
      if (it != leaf_cache.end()) {
        ++leaf_cache_hits;
        hit_time += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        return it->second;  // Cache hit - return early
      }
    }

    {
      std::lock_guard<std::mutex> gpu_lock(batch_mutex);
      std::copy(ids.data(), ids.data() + n, recourse_gpu_ids_buffer());
      const uint32_t* act = nullptr;
      const double* cost = nullptr;
      const uint32_t* flip = nullptr;
      const auto start_gpu = std::chrono::steady_clock::now();
      const uint32_t m = recourse_gpu_leaf_front(n, &act, &cost, &flip);
      solve_leaf_gpu_time += std::chrono::duration<double>(std::chrono::steady_clock::now() - start_gpu).count();
      auto& solutions = container->GetMutableSolutions();
      solutions.reserve(m);
      for (uint32_t i = 0; i < m; ++i) {
        const int label = static_cast<int>(act[i]);
        solutions.emplace_back(label, RecourseSolution{cost[i], flip[i], label, n});
      }
    }
    {
      std::lock_guard<std::mutex> lock(cache_mutex);
      leaf_cache.emplace(key, container);
      leaf_cache_size = leaf_cache.size();
    }
    solve_leaf_total_time += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    return container;
  }

  void RecourseGPU::PrefetchDepthOneLeaves(
    const ADataView& data, const Branch& branch, const std::vector<int>& features,
    const int min_leaf_node_size
  ) const {
    if (!recourse_gpu_exact() || features.empty()) {
      return;
    }
    InstanceLists labels(data.NumLabels());
    for (int k = 0; k < data.NumLabels(); ++k) {
      labels[k] = &data.GetInstancesForLabel(k);
    }
    if (lookahead) {
      size_t key = NODE_KEY_SEED;
      for (const auto* instances : labels) {
        for (const AInstance* instance : *instances) key = HashStep(key, static_cast<uint32_t>(instance->GetID()));
        key = HashStep(key, NODE_KEY_LABEL_END + instances->size());
      }
      std::unique_lock<std::mutex> lock(lookahead_mutex);
      const auto it = lookahead_state.find(key);
      if (it == lookahead_state.end()) {
        ++la_unknown;
      } else if (it->second == LookaheadState::Done) {
        ++la_ready;
        return;
      } else if (it->second == LookaheadState::Running) {
        ++la_waits;
        const auto start = std::chrono::steady_clock::now();
        lookahead_done.wait(lock, [&] {
          const auto state = lookahead_state.find(key);
          return state == lookahead_state.end() || state->second == LookaheadState::Done;
        });
        la_wait_time += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        return;
      } else {
        // still queued: take it, the worker skips it (the worker meanwhile goes on with the next child)
        ++la_taken;
        it->second = LookaheadState::Running;
        lock.unlock();
        RunDepthOneBatch(labels, data.Size(), features, min_leaf_node_size, prep_threads, &branch);
        lock.lock();
        lookahead_state[key] = LookaheadState::Done;
        return;
      }
    }
    RunDepthOneBatch(labels, data.Size(), features, min_leaf_node_size, prep_threads, &branch);
  }

  RecourseGPU::DepthOnePlan RecourseGPU::PlanDepthOneBatch(const InstanceLists& labels, const int data_size,
                                                             const std::vector<int>& features,
                                                             const int min_leaf_node_size, const int max_threads,
                                                             const Branch* branch) const {
    DepthOnePlan plan;
    const auto start = std::chrono::steady_clock::now();
    // The leaf instances (label 1) in ascending id order: each child's sum then adds its instances in the same
    // order as SolveLeafNode would (exact sums are order-independent anyway), and the child keys match.
    // (already ascending: views are built in id order and ADataView::SplitData keeps the order)
    plan.neg = labels[GPU_NEGATIVE_LABEL];
    const std::vector<const AInstance*>& neg = *plan.neg;
    const auto n = static_cast<uint32_t>(neg.size());
    if (n == 0 || features.empty()) {
      return plan;
    }
    runtime_assert(std::is_sorted(neg.begin(), neg.end(), [](const AInstance* x, const AInstance* y) { return x->GetID() < y->GetID(); }));
    // Each feature's children (sizes, keys) depend only on this node's instances, not on the other features or the
    // search: computed on the prep threads, then checked against the leaf cache and kept in feature order
    const auto nf = static_cast<int>(features.size());
    std::vector<DepthOneChild> sides(2 * static_cast<size_t>(nf));  // [2j] absent, [2j + 1] present, of features[j]
    std::vector<char> valid(nf, 0);
    const int64_t work = static_cast<int64_t>(nf) * (data_size + 2 * static_cast<int64_t>(n));
    const int threads = work >= PREP_PARALLEL_MIN_WORK ? max_threads : 1;
    plan.threads = threads;
    #pragma omp parallel num_threads(threads) if (threads > 1)
    {
      std::vector<uint32_t> child_ids;
      child_ids.reserve(n);
      #pragma omp for schedule(dynamic, 1)
      for (int j = 0; j < nf; ++j) {
        const int f = features[j];
        int present = 0;  // all labels, for the minimum leaf size (as SatisfiesMinimumLeafNodeSize on the split)
        for (const auto* instances : labels) {
          for (const AInstance* instance : *instances) {
            present += instance->IsFeaturePresent(f);
          }
        }
        if (present < min_leaf_node_size || data_size - present < min_leaf_node_size) {
          continue;
        }
        DepthOneChild* side = &sides[2 * static_cast<size_t>(j)];
        for (int s = 0; s < 2; ++s) {
          child_ids.clear();
          for (const AInstance* instance : neg) {
            if (instance->IsFeaturePresent(f) == (s == 1)) {
              child_ids.push_back(static_cast<uint32_t>(instance->GetID()));
            }
          }
          side[s].n = static_cast<uint32_t>(child_ids.size());
          side[s].key = LeafKey(child_ids.data(), side[s].n);
        }
        valid[j] = 1;
      }
    }
    // the children's leaves by branch: the node's branch plus (feature, side); leaves without label-1 instances are
    // not registered (SolveLeafNode returns an empty front for them)
    std::vector<std::pair<Branch, size_t>> by_branch;
    if (leaf_branch && branch != nullptr) {
      by_branch.reserve(2 * static_cast<size_t>(nf));
      for (int j = 0; j < nf; ++j) {
        if (!valid[j]) continue;
        for (int s = 0; s < 2; ++s) {
          const DepthOneChild& side = sides[2 * static_cast<size_t>(j) + s];
          if (side.n == 0 || side.n < leaf_branch_min) continue;
          Branch child;
          if (s == 1) Branch::RightChildBranch(*branch, features[j], child);
          else Branch::LeftChildBranch(*branch, features[j], child);
          by_branch.emplace_back(std::move(child), side.key);
        }
      }
    }
    {
      std::lock_guard<std::mutex> lock(cache_mutex);
      for (auto& [child, key] : by_branch) {
        lb_registered += leaf_branch_key.emplace(std::move(child), key).second;
      }
      for (int j = 0; j < nf; ++j) {
        if (!valid[j]) continue;
        DepthOneChild* side = &sides[2 * static_cast<size_t>(j)];
        for (int s = 0; s < 2; ++s) {
          side[s].needed = side[s].n > 0 && leaf_cache.find(side[s].key) == leaf_cache.end();
        }
        if (side[0].needed || side[1].needed) {
          plan.selected.push_back(features[j]);
          plan.children.push_back(side[0]);
          plan.children.push_back(side[1]);
        }
      }
    }
    plan.prep_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    return plan;
  }

  // The bits of a sums pass: per instance of `neg`, bit k = feats[k] present; one row per instance (independent)
  static std::vector<uint32_t> BuildBits(const std::vector<const AInstance*>& neg, const std::vector<int>& feats,
                                         const int threads, uint32_t& words) {
    const auto n = static_cast<uint32_t>(neg.size());
    const auto nsel = static_cast<uint32_t>(feats.size());
    words = (nsel + 31) / 32;
    std::vector<uint32_t> bits(static_cast<size_t>(n) * words, 0);
    #pragma omp parallel for schedule(static) num_threads(threads) if (threads > 1)
    for (int64_t i = 0; i < static_cast<int64_t>(n); ++i) {
      uint32_t* row = &bits[static_cast<size_t>(i) * words];
      for (uint32_t k = 0; k < nsel; ++k) {
        if (neg[i]->IsFeaturePresent(feats[k])) {
          row[k / 32] |= 1u << (k % 32);
        }
      }
    }
    return bits;
  }

  // The fronts of `nchild` children after a sums call (children with child_n 0 are not needed), as leaves; plans[p]
  // holds children [first[p], first[p] + plans[p]->children.size()) of the call. Caller holds batch_mutex.
  static void BuildFronts(const std::vector<const RecourseGPU::DepthOnePlan*>& plans, const std::vector<uint32_t>& child_n,
                          RecourseGPU::BuiltLeaves& built) {
    const unsigned long long* key = nullptr;
    const double* cost = nullptr;
    const uint32_t* flip = nullptr;
    const auto nchild = static_cast<uint32_t>(child_n.size());
    const uint32_t m = recourse_gpu_split_fronts(child_n.data(), nchild, &key, &cost, &flip);
    // m points grouped by child (ascending), sorted by action within a child; children with an empty front get none
    uint32_t j = 0, c = 0;
    for (const RecourseGPU::DepthOnePlan* plan : plans) {
      for (const RecourseGPU::DepthOneChild& child : plan->children) {
        if (child.needed) {
          auto container = std::make_shared<Container<RecourseGPU>>();
          auto& solutions = container->GetMutableSolutions();
          while (j < m && static_cast<uint32_t>(key[j] >> 32) == c) {
            const int label = static_cast<int>(key[j] & 0xFFFFFFFFu);
            solutions.emplace_back(label, RecourseSolution{cost[j], flip[j], label, child.n});
            ++j;
          }
          built.emplace_back(child.key, std::move(container));
        }
        ++c;
      }
    }
  }

  RecourseGPU::BuiltLeaves RecourseGPU::ComputeDirect(const DepthOnePlan& plan) const {
    BuiltLeaves built;
    if (plan.selected.empty()) {
      return built;
    }
    const std::vector<const AInstance*>& neg = *plan.neg;
    const auto n = static_cast<uint32_t>(neg.size());
    const auto start = std::chrono::steady_clock::now();
    uint32_t words = 0;
    const std::vector<uint32_t> bits = BuildBits(neg, plan.selected, plan.threads, words);
    const auto nsel = static_cast<uint32_t>(plan.selected.size());
    std::lock_guard<std::mutex> gpu_lock(batch_mutex);  // the GPU's buffers and the batch statistics
    const auto start_gpu = std::chrono::steady_clock::now();
    uint32_t* inst = recourse_gpu_ids_buffer();
    for (uint32_t i = 0; i < n; ++i) {
      inst[i] = static_cast<uint32_t>(neg[i]->GetID());
    }
    if (!recourse_gpu_split_sums(n, bits.data(), words, nsel)) {
      return built;
    }
    std::vector<uint32_t> child_n(2 * nsel);
    for (uint32_t c = 0; c < 2 * nsel; ++c) {
      child_n[c] = plan.children[c].needed ? plan.children[c].n : 0;
    }
    BuildFronts({&plan}, child_n, built);
    const auto end = std::chrono::steady_clock::now();
    prefetch_prep_time += plan.prep_seconds + std::chrono::duration<double>(start_gpu - start).count();
    prefetch_gpu_wall_time += std::chrono::duration<double>(end - start_gpu).count();
    solve_leaf_gpu_time += std::chrono::duration<double>(end - start_gpu).count();
    solve_leaf_total_time += plan.prep_seconds + std::chrono::duration<double>(end - start).count();
    prep_parallel_batches += plan.threads > 1;
    ++prefetch_batches;
    return built;
  }

  void RecourseGPU::InsertLeaves(BuiltLeaves& built) const {
    if (built.empty()) {
      return;
    }
    {
      std::lock_guard<std::mutex> lock(cache_mutex);
      for (auto& [child_key, container] : built) {
        if (!leaf_cache.emplace(child_key, std::move(container)).second) ++prefetch_duplicates;
      }
      leaf_cache_size = leaf_cache.size();
    }
    prefetched_leaves += built.size();
  }

  void RecourseGPU::RunDepthOneBatch(const InstanceLists& labels, const int data_size, const std::vector<int>& features,
                                     const int min_leaf_node_size, const int max_threads, const Branch* branch) const {
    const DepthOnePlan plan = PlanDepthOneBatch(labels, data_size, features, min_leaf_node_size, max_threads, branch);
    BuiltLeaves built = ComputeDirect(plan);
    InsertLeaves(built);
  }

  // Same leaves, bit for bit (the subtraction check)
  static size_t CompareLeaves(const RecourseGPU::BuiltLeaves& a, const RecourseGPU::BuiltLeaves& b) {
    if (a.size() != b.size()) return std::max(a.size(), b.size());
    size_t bad = 0;
    for (size_t i = 0; i < a.size(); ++i) {
      const auto& x = a[i].second->GetSolutions();
      const auto& y = b[i].second->GetSolutions();
      bool same = a[i].first == b[i].first && x.size() == y.size();
      for (size_t k = 0; same && k < x.size(); ++k) {
        same = x[k].label == y[k].label && std::memcmp(&x[k].solution.cost, &y[k].solution.cost, sizeof(double)) == 0
          && x[k].solution.flip_failure_rate == y[k].solution.flip_failure_rate
          && x[k].solution.action_id == y[k].solution.action_id
          && x[k].solution.num_instances == y[k].solution.num_instances;
      }
      bad += !same;
    }
    return bad;
  }

  void RecourseGPU::RunPairBatch(const LookaheadNode& node, const int feature, const bool claimed[2],
                                 const int max_threads) const {
    const auto start = std::chrono::steady_clock::now();
    // both children's instances (the smaller is summed even when it is not ours), and their plans
    std::vector<std::vector<const AInstance*>> child[2];
    InstanceLists labels[2];
    int size[2] = {0, 0};
    for (int s = 0; s < 2; ++s) {
      child[s].resize(node.labels.size());
      labels[s].resize(node.labels.size());
      for (size_t k = 0; k < node.labels.size(); ++k) {
        for (const AInstance* instance : node.labels[k]) {
          if (instance->IsFeaturePresent(feature) == (s == 1)) child[s][k].push_back(instance);
        }
        labels[s][k] = &child[s][k];
        size[s] += static_cast<int>(child[s][k].size());
      }
    }
    std::vector<int> features;
    for (int f : node.features) {
      if (f != feature) features.push_back(f);
    }
    DepthOnePlan plan[2];
    for (int s = 0; s < 2; ++s) {
      if (claimed[s]) {
        Branch child_branch;
        if (s == 1) Branch::RightChildBranch(node.branch, feature, child_branch);
        else Branch::LeftChildBranch(node.branch, feature, child_branch);
        plan[s] = PlanDepthOneBatch(labels[s], size[s], features, node.min_leaf_node_size, max_threads, &child_branch);
      } else {
        plan[s].neg = labels[s][GPU_NEGATIVE_LABEL];
      }
    }
    const int sm = plan[0].neg->size() <= plan[1].neg->size() ? 0 : 1, bg = 1 - sm;
    const auto n_small = static_cast<uint32_t>(plan[sm].neg->size());
    const std::vector<const AInstance*>& pneg = node.labels[GPU_NEGATIVE_LABEL];
    const auto n_parent = static_cast<uint32_t>(pneg.size());
    const auto direct = [&] {
      for (int s = 0; s < 2; ++s) {
        BuiltLeaves built = ComputeDirect(plan[s]);
        InsertLeaves(built);
      }
    };
    if (plan[bg].selected.empty() || n_small == 0 || !recourse_gpu_subtract_ready()) {
      direct();
      return;
    }
    // the features the smaller child is summed over: its own selected and the larger child's, in feature order
    std::vector<int> pos_in_node(node.features.empty() ? 0 : *std::max_element(node.features.begin(), node.features.end()) + 1, -1);
    for (size_t r = 0; r < node.features.size(); ++r) pos_in_node[node.features[r]] = static_cast<int>(r);
    std::vector<char> in_union(pos_in_node.size(), 0);
    for (int s = 0; s < 2; ++s) {
      for (int f : plan[s].selected) in_union[f] = 1;
    }
    std::vector<int> u;
    std::vector<int> pos_in_u(pos_in_node.size(), -1);
    for (int f : features) {
      if (in_union[f]) {
        pos_in_u[f] = static_cast<int>(u.size());
        u.push_back(f);
      }
    }
    const int threads = plan[0].threads > 1 || plan[1].threads > 1 ? max_threads : 1;
    uint32_t words_u = 0, words_p = 0;
    const std::vector<uint32_t> bits_u = BuildBits(*plan[sm].neg, u, threads, words_u);
    std::vector<uint32_t> bits_p;
    if (parent_on_gpu != node.id) {
      bits_p = BuildBits(pneg, node.features, max_threads, words_p);
    }
    // slots: the smaller child's selected features (its own sums), then the larger child's (parent - smaller)
    const auto ns = static_cast<uint32_t>(plan[sm].selected.size()), nb = static_cast<uint32_t>(plan[bg].selected.size());
    const uint32_t nslots = ns + nb;
    std::vector<uint32_t> src(2 * static_cast<size_t>(nslots));
    for (uint32_t k = 0; k < ns; ++k) {
      src[k] = 0xFFFFFFFFu;
      src[nslots + k] = static_cast<uint32_t>(pos_in_u[plan[sm].selected[k]]);
    }
    for (uint32_t k = 0; k < nb; ++k) {
      const int f = plan[bg].selected[k];
      src[ns + k] = static_cast<uint32_t>(pos_in_node[f]);
      src[nslots + ns + k] = static_cast<uint32_t>(pos_in_u[f]);
    }
    std::vector<uint32_t> child_n;
    child_n.reserve(2 * static_cast<size_t>(nslots));
    for (const int s : {sm, bg}) {
      for (const DepthOneChild& c : plan[s].children) child_n.push_back(c.needed ? c.n : 0);
    }
    BuiltLeaves built;
    bool ok = true;
    {
      std::lock_guard<std::mutex> gpu_lock(batch_mutex);
      const auto start_gpu = std::chrono::steady_clock::now();
      uint32_t* inst = recourse_gpu_ids_buffer();
      if (parent_on_gpu != node.id) {
        for (uint32_t i = 0; i < n_parent; ++i) inst[i] = static_cast<uint32_t>(pneg[i]->GetID());
        ok = recourse_gpu_parent_sums(n_parent, bits_p.data(), words_p, static_cast<uint32_t>(node.features.size()));
        parent_on_gpu = ok ? node.id : 0;
        if (ok) {
          ++sub_parents;
          sub_rows += n_parent;
        }
      }
      if (ok) {
        const std::vector<const AInstance*>& sneg = *plan[sm].neg;
        for (uint32_t i = 0; i < n_small; ++i) inst[i] = static_cast<uint32_t>(sneg[i]->GetID());
        ok = recourse_gpu_pair_sums(n_small, bits_u.data(), words_u, static_cast<uint32_t>(u.size()), src.data(),
                                    nslots, n_parent);
      }
      if (ok) {
        BuildFronts({&plan[sm], &plan[bg]}, child_n, built);
        const auto end = std::chrono::steady_clock::now();
        prefetch_prep_time += std::chrono::duration<double>(start_gpu - start).count();  // the plans and bits
        prefetch_gpu_wall_time += std::chrono::duration<double>(end - start_gpu).count();
        solve_leaf_gpu_time += std::chrono::duration<double>(end - start_gpu).count();
        solve_leaf_total_time += std::chrono::duration<double>(end - start).count();
        prep_parallel_batches += threads > 1;
        ++prefetch_batches;
        ++sub_pairs;
        sub_rows += n_small;
        sub_rows_direct += (plan[sm].selected.empty() ? 0.0 : static_cast<double>(n_small))
          + static_cast<double>(plan[bg].neg->size());
      }
    }
    if (!ok) {
      direct();
      return;
    }
    if (subtract_check) {
      BuiltLeaves ref = ComputeDirect(plan[sm]);
      BuiltLeaves ref_bg = ComputeDirect(plan[bg]);
      for (auto& leaf : ref_bg) ref.push_back(std::move(leaf));
      const size_t bad = CompareLeaves(built, ref);
      ++sub_check_pairs;
      sub_check_leaves += built.size();
      if (bad > 0 && sub_check_bad == 0) {
        std::cout << " SUBTRACTION MISMATCH: split on feature " << feature << ", " << bad << " of " << built.size()
          << " leaves differ (n parent " << n_parent << ", small " << n_small << ")" << std::endl;
      }
      sub_check_bad += bad;
    }
    InsertLeaves(built);
  }

  void RecourseGPU::ScheduleDepthOneChildren(const ADataView& data, const Branch& branch, const std::vector<int>& features,
                                             const int min_leaf_node_size) const {
    if (!lookahead || !recourse_gpu_exact() || features.size() < 2) {
      return;
    }
    const auto start = std::chrono::steady_clock::now();
    auto node = std::make_shared<LookaheadNode>();
    node->labels.resize(data.NumLabels());
    for (int k = 0; k < data.NumLabels(); ++k) {
      node->labels[k] = data.GetInstancesForLabel(k);
    }
    node->features = features;
    node->min_leaf_node_size = min_leaf_node_size;
    node->branch = branch;
    // per feature: does the split meet the minimum leaf size, and the keys of its two children (the larger first:
    // the search solves the larger child first, the absent one on a tie)
    const int data_size = data.Size();
    const auto nf = static_cast<int>(features.size());
    struct Split { bool valid = false; bool present_first = false; size_t key[2] = {0, 0}; };  // key[present]
    std::vector<Split> splits(nf);
    const int64_t work = 3 * static_cast<int64_t>(nf) * data_size;
    const int threads = work >= PREP_PARALLEL_MIN_WORK ? prep_threads : 1;
    #pragma omp parallel for schedule(dynamic, 1) num_threads(threads) if (threads > 1)
    for (int j = 0; j < nf; ++j) {
      const int f = features[j];
      int present = 0;
      for (const auto& instances : node->labels) {
        for (const AInstance* instance : instances) present += instance->IsFeaturePresent(f);
      }
      if (present < min_leaf_node_size || data_size - present < min_leaf_node_size) {
        continue;
      }
      Split& split = splits[j];
      split.valid = true;
      split.present_first = present > data_size - present;
      for (int s = 0; s < 2; ++s) {
        size_t key = NODE_KEY_SEED;
        for (const auto& instances : node->labels) {
          size_t count = 0;
          for (const AInstance* instance : instances) {
            if (instance->IsFeaturePresent(f) == (s == 1)) {
              key = HashStep(key, static_cast<uint32_t>(instance->GetID()));
              ++count;
            }
          }
          key = HashStep(key, NODE_KEY_LABEL_END + count);
        }
        split.key[s] = key;
      }
    }
    {
      std::lock_guard<std::mutex> lock(lookahead_mutex);
      node->id = ++la_nodes;
      // the previous depth-2 node is done: its children still waiting are not needed
      for (const LookaheadItem& item : lookahead_queue) {
        for (int s = 0; s < 2; ++s) {
          if (!item.owned[s]) continue;
          const auto it = lookahead_state.find(item.key[s]);
          if (it != lookahead_state.end() && it->second == LookaheadState::Queued) {
            lookahead_state.erase(it);
            ++la_dropped;
          }
        }
      }
      lookahead_queue.clear();
      for (int j = 0; j < nf; ++j) {
        if (!splits[j].valid) continue;
        LookaheadItem item{node, features[j], splits[j].present_first, {splits[j].key[0], splits[j].key[1]}, {false, false}};
        for (int s = 0; s < 2; ++s) {
          // known (done, running or queued by an earlier split): not this split's
          item.owned[s] = lookahead_state.emplace(item.key[s], LookaheadState::Queued).second;
          la_queued += item.owned[s];
        }
        if (item.owned[0] || item.owned[1]) lookahead_queue.push_back(std::move(item));
      }
      if (!lookahead_thread.joinable()) {
        lookahead_stop = false;
        lookahead_thread = std::thread([this] { LookaheadWorker(); });
      }
    }
    lookahead_work.notify_one();
    la_schedule_time += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  }

  void RecourseGPU::LookaheadWorker() const {
    const int threads = std::max(1, prep_threads - 1);
    std::vector<std::vector<const AInstance*>> child;
    std::vector<int> child_features;
    std::unique_lock<std::mutex> lock(lookahead_mutex);
    while (true) {
      lookahead_work.wait(lock, [&] { return lookahead_stop || !lookahead_queue.empty(); });
      if (lookahead_stop) {
        return;
      }
      LookaheadItem item = std::move(lookahead_queue.front());
      lookahead_queue.pop_front();
      bool claimed[2] = {false, false};
      for (int s = 0; s < 2; ++s) {
        if (!item.owned[s]) continue;
        const auto it = lookahead_state.find(item.key[s]);
        if (it != lookahead_state.end() && it->second == LookaheadState::Queued) {  // else taken by the search
          it->second = LookaheadState::Running;
          claimed[s] = true;
        }
      }
      if (!claimed[0] && !claimed[1]) {
        continue;
      }
      lock.unlock();
      const LookaheadNode& node = *item.node;
      if (subtract) {
        RunPairBatch(node, item.feature, claimed, threads);
      } else {
        // the larger child first, as the search
        for (const int s : {item.present_first ? 1 : 0, item.present_first ? 0 : 1}) {
          if (!claimed[s]) continue;
          child.resize(node.labels.size());
          InstanceLists labels(node.labels.size());
          int size = 0;
          for (size_t k = 0; k < node.labels.size(); ++k) {
            child[k].clear();
            for (const AInstance* instance : node.labels[k]) {
              if (instance->IsFeaturePresent(item.feature) == (s == 1)) child[k].push_back(instance);
            }
            labels[k] = &child[k];
            size += static_cast<int>(child[k].size());
          }
          child_features.clear();
          for (int f : node.features) {
            if (f != item.feature) child_features.push_back(f);
          }
          Branch child_branch;
          if (s == 1) Branch::RightChildBranch(node.branch, item.feature, child_branch);
          else Branch::LeftChildBranch(node.branch, item.feature, child_branch);
          RunDepthOneBatch(labels, size, child_features, node.min_leaf_node_size, threads, &child_branch);
          std::lock_guard<std::mutex> done_lock(lookahead_mutex);
          lookahead_state[item.key[s]] = LookaheadState::Done;
          ++la_worker;
          lookahead_done.notify_all();
        }
        lock.lock();
        continue;
      }
      lock.lock();
      for (int s = 0; s < 2; ++s) {
        if (!claimed[s]) continue;
        lookahead_state[item.key[s]] = LookaheadState::Done;
        ++la_worker;
      }
      lookahead_done.notify_all();
    }
  }

  void RecourseGPU::StopLookahead() const {
    {
      std::lock_guard<std::mutex> lock(lookahead_mutex);
      lookahead_stop = true;
      lookahead_queue.clear();
    }
    lookahead_work.notify_all();
    if (lookahead_thread.joinable()) {
      lookahead_thread.join();
    }
  }

  std::shared_ptr<Container<RecourseGPU>> RecourseGPU::ComputeLowerBound(
    const ADataView& data, const Branch& branch, int depth, int num_nodes) const {
    auto lb = std::make_shared<Container<RecourseGPU>>();
    if (data.Size() == 0) {
      lb->Add(Node<RecourseGPU>(RecourseSolution{0.0, 0, -1, 0}));
      return lb;
    }
    double total_min_cost = 0.0;
    uint32_t total_min_flips = 0;
    for (const AInstance* instance : data.GetInstancesForLabel(GPU_NEGATIVE_LABEL)) {
      const auto id = static_cast<uint32_t>(instance->GetID());
      if (id >= total_cache_instances) continue;
      const size_t base = static_cast<size_t>(id) * num_actions;
      double min_cost = std::numeric_limits<double>::max();
      uint32_t min_flip = std::numeric_limits<uint32_t>::max();
      for (uint32_t a = 0; a < num_actions; ++a) {
        const double c = HostCost(base + a);
        if (const uint32_t f = HostFlip(base + a); c < min_cost || (c == min_cost && f < min_flip)) {
          min_cost = c;
          min_flip = f;
        }
      }
      if (min_cost < std::numeric_limits<double>::max()) {
        total_min_cost += min_cost;
        total_min_flips += min_flip;
      }
    }
    lb->Add(Node<RecourseGPU>(RecourseSolution{
      total_min_cost, total_min_flips, -1, static_cast<uint32_t>(data.Size())
    }));
    return lb;
  }
}
