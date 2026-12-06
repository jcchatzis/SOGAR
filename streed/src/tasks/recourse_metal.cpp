//
// recourse_metal.cpp
// Implementation of the Recourse Metal Task for Actionable-Recourse optimization in STreeD
// IKC (Ioannis Chatzis), 2026
//
#include "tasks/recourse_metal.h"
#include "tasks/recourse_front.h"
#include "utils/parameter_handler.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <bit>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <utility>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace STreeD {
  static constexpr int METAL_NEGATIVE_LABEL = 1;
  static constexpr uint32_t kCostIndexMask = 0x7FFFu;
  // A leaf below this many (instances x actions) entries is summed on the CPU (STREED_METAL_MIN_ENTRIES). 0: every leaf
  // on the GPU, the fastest on an Apple M5 (attrition depth 2: 13.3 s, 13.8 s with 2^22, 24.5 s all on the CPU)
  static constexpr size_t kDefaultMetalMinEntries = 0;
  // Same statistics as recourse.cpp, read by the solver's progress line
  static int solve_leaf_call_count{0};
  static int leaf_cache_hits{0};
  static std::atomic<size_t> leaf_cache_size{0};  // also set by the look-ahead worker
  static std::atomic<double> solve_leaf_total_time{0.0};
  static std::atomic<double> solve_leaf_gpu_time{0.0};
  static size_t gpu_leaves{0};
  static size_t cpu_leaves{0};
  static double leaf_gpu_time{0.0};  // single-leaf GPU calls (solve_leaf_gpu_time also counts the depth-1 batches)
  static size_t prefetched_leaves{0};
  static size_t prefetch_batches{0};
  static size_t prefetch_calls{0};
  static size_t prefetch_duplicates{0};
  static double prefetch_gpu_time{0.0};
  static double prefetch_total_time{0.0};
  static size_t prefetch_candidates{0};  // GPU fronts: candidates read back, over prefetch_front_children children
  static size_t prefetch_front_children{0};
  static size_t prefetch_runs{0};      // pattern runs sent, over prefetch_run_rows (rows x 8-feature groups)
  static size_t prefetch_run_rows{0};
  static int num_threads = 1;
  static size_t grainsize = 256;
  // The prep of a depth-1 batch (children's sizes and keys, bits) runs on several threads only for a node with at
  // least this many instance checks (features x (all + 2 x leaf instances)), as recourse-gpu: for smaller nodes
  // starting the threads costs more than the work (german on CUDA: 0.35 s on 1 thread vs 0.90 s on 24)
  static constexpr int64_t PREP_PARALLEL_MIN_WORK = int64_t{1} << 20;
  // One row order for all feature groups of a depth-1 call (STREED_METAL_COMMON_ORDER, see BuildPatternRuns) only for
  // calls whose rows hold at least this many MB of packed entries (n x num_actions x 2 B; STREED_METAL_COMMON_MIN_MB):
  // those come from main memory once per group otherwise (adult on an M5: 70-83% of the depth-1 kernel time), while a
  // small call's rows stay in the GPU's caches and an order per group has fewer runs (attrition: at most 55 MB a call,
  // 0.23 runs per row and group in orders of their own, 0.49 in a common one)
  static constexpr size_t kDefaultCommonMinMB = 64;
  static size_t common_calls{0};   // depth-1 calls (with pattern runs) given one row order
  static size_t group16_calls{0};  // ... given 16 features per thread
  static size_t prep_parallel_batches{0};
  // Look-ahead (ScheduleDepthOneChildren; on unless STREED_METAL_LOOKAHEAD=0), as recourse-gpu (adult D3 fold 1 on CUDA
  // 226 -> 158 s). The worker uses one thread fewer than the search, leaving it a core. Statistics: depth-2 nodes
  // scheduled, children queued / dropped (still waiting when the next depth-2 node came) / batched by the worker; the
  // search's depth-1 nodes found done, waited for (and the time), taken from the queue, or not queued (run as before)
  static bool lookahead{false};
  static size_t la_nodes{0}, la_queued{0}, la_dropped{0}, la_worker{0};
  static size_t la_ready{0}, la_waits{0}, la_taken{0}, la_unknown{0};
  static double la_wait_time{0.0}, la_schedule_time{0.0};
  // Sibling subtraction (the look-ahead worker's splits, with the leaf results on the GPU; on unless
  // STREED_METAL_SUBTRACT=0), as recourse-gpu (adult fold 2 D3 on CUDA 84.6 -> 68.1 s). Splits done that way, node
  // passes, leaf instances summed (smaller children + nodes) vs what direct batches would have summed; with
  // STREED_METAL_SUBTRACT_CHECK=1 every split is also computed directly and its leaves compared bit for bit
  static bool subtract{false}, subtract_check{false};
  static size_t sub_pairs{0}, sub_parents{0}, sub_check_pairs{0}, sub_check_leaves{0}, sub_check_bad{0};
  static double sub_rows{0.0}, sub_rows_direct{0.0};

  int RecourseMetal::GetStaticSolveLeafCallCount() { return solve_leaf_call_count; }
  int RecourseMetal::GetStaticSolveLeafCacheHits() { return leaf_cache_hits; }
  size_t RecourseMetal::GetStaticLeafCacheSize() { return leaf_cache_size.load(); }
  double RecourseMetal::GetStaticSolveLeafTotalTime() { return solve_leaf_total_time.load(); }
  double RecourseMetal::GetStaticSolveLeafMergeTotalTime() { return solve_leaf_gpu_time.load(); }

  // Hash of the (ascending) instance ids, seeded with their number, as recourse_gpu.cpp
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

  // A depth-1 node's identity for the look-ahead, as recourse_gpu.cpp: its instance ids label by label (a view keeps id
  // order within a label), each label closed by its count (above any 32-bit id). A collision would only skip that
  // node's batch: its leaves then come one by one from SolveLeafNode.
  static inline size_t HashStep(size_t key, const size_t value) {
    size_t z = (key += 0x9e3779b97f4a7c15ULL + value);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  static constexpr size_t NODE_KEY_SEED = 0x2545F4914F6CDD1DULL;
  static constexpr size_t NODE_KEY_LABEL_END = size_t{1} << 32;

  // t * 2^Q rounded to nearest double (ties to even): the exact sum rounded once (as recourse_gpu.cu)
  static double FixedToDouble(const unsigned __int128 t, int Q) {
    if (t == 0) {
      return 0.0;
    }
    const auto th = static_cast<unsigned long long>(t >> 64), tl = static_cast<unsigned long long>(t);
    const int msb = th ? 127 - __builtin_clzll(th) : 63 - __builtin_clzll(tl);
    if (msb < 53) {
      return std::ldexp(static_cast<double>(tl), Q);
    }
    const int shift = msb - 52;
    unsigned __int128 m = t >> shift;
    const unsigned __int128 rem = t - (m << shift);
    const unsigned __int128 half = static_cast<unsigned __int128>(1) << (shift - 1);
    if (rem > half || (rem == half && (m & 1))) {
      ++m;
    }
    return std::ldexp(static_cast<double>(static_cast<unsigned long long>(m)), shift + Q);
  }

  // (hs * 2^L + ls) * 2^Q rounded to nearest double
  static inline double FixedSumToDouble(uint64_t hs, uint64_t ls, int L, int Q) {
    return FixedToDouble((static_cast<unsigned __int128>(hs) << L) + ls, Q);
  }

  RecourseMetal::RecourseMetal(const ParameterHandler& params) : Classification(params), parameters(params) {
    deny_branch_on_features.resize(1000, false);
    std::stringstream ss(parameters.GetStringParameter("deny-branch-on-features"));
    std::string token;
    while (std::getline(ss, token, ',')) {
      if (!token.empty()) deny_branch_on_features[std::stoi(token)] = true;
    }
    #ifdef _OPENMP
    // all cores, as recourse.cpp (OMP_NUM_THREADS is ignored); STREED_NUM_THREADS limits it
    const char* threads_env = std::getenv("STREED_NUM_THREADS");
    num_threads = threads_env != nullptr && std::atoi(threads_env) > 0 ? std::atoi(threads_env) : omp_get_num_procs();
    #endif
    const char* min_env = std::getenv("STREED_METAL_MIN_ENTRIES");
    metal_min_entries = min_env != nullptr ? std::strtoull(min_env, nullptr, 10) : kDefaultMetalMinEntries;
    const char* prefetch_env = std::getenv("STREED_METAL_PREFETCH");
    metal_prefetch = prefetch_env == nullptr || std::strcmp(prefetch_env, "0") != 0;
    const char* front_env = std::getenv("STREED_FAST_FRONT");
    fast_front = front_env == nullptr || std::strcmp(front_env, "0") != 0;
    const char* gpu_fronts_env = std::getenv("STREED_METAL_GPU_FRONTS");
    gpu_fronts = gpu_fronts_env == nullptr || std::strcmp(gpu_fronts_env, "0") != 0;
    const char* runs_env = std::getenv("STREED_METAL_RUNS");
    metal_runs = runs_env == nullptr || std::strcmp(runs_env, "0") != 0;
    const char* fast_rows_env = std::getenv("STREED_METAL_FAST_ROWS");
    metal_fast_rows = fast_rows_env == nullptr || std::strcmp(fast_rows_env, "0") != 0;
    const char* fast_offer_env = std::getenv("STREED_METAL_FAST_OFFER");
    metal_fast_offer = fast_offer_env == nullptr || std::strcmp(fast_offer_env, "0") != 0;
    const char* common_env = std::getenv("STREED_METAL_COMMON_ORDER");
    common_order = common_env == nullptr || std::strcmp(common_env, "0") != 0;
    const char* common_min_env = std::getenv("STREED_METAL_COMMON_MIN_MB");
    common_min_bytes = (common_min_env != nullptr && std::atoi(common_min_env) >= 0 ? size_t(std::atoi(common_min_env))
                                                                                    : kDefaultCommonMinMB) << 20;
    common_calls = 0;
    group16_calls = 0;
    const char* group16_env = std::getenv("STREED_METAL_GROUP16");  // the .mm reads it too (builds no 16-wide kernels)
    group16 = group16_env == nullptr || std::strcmp(group16_env, "0") != 0;
    const char* lookahead_env = std::getenv("STREED_METAL_LOOKAHEAD");
    lookahead = lookahead_env == nullptr || std::strcmp(lookahead_env, "0") != 0;
    const char* subtract_env = std::getenv("STREED_METAL_SUBTRACT");
    subtract = lookahead && (subtract_env == nullptr || std::strcmp(subtract_env, "0") != 0);
    const char* check_env = std::getenv("STREED_METAL_SUBTRACT_CHECK");
    subtract_check = subtract && check_env != nullptr && std::strcmp(check_env, "0") != 0;
    la_nodes = la_queued = la_dropped = la_worker = 0;
    la_ready = la_waits = la_taken = la_unknown = 0;
    la_wait_time = la_schedule_time = 0.0;
    sub_pairs = sub_parents = sub_check_pairs = sub_check_leaves = sub_check_bad = 0;
    sub_rows = sub_rows_direct = 0.0;
    prep_parallel_batches = 0;
    prefetch_runs = 0;
    prefetch_run_rows = 0;
    prefetch_candidates = 0;
    prefetch_front_children = 0;
    prefetched_leaves = 0;
    prefetch_batches = 0;
    prefetch_calls = 0;
    prefetch_duplicates = 0;
    prefetch_gpu_time = 0.0;
    prefetch_total_time = 0.0;
    leaf_gpu_time = 0.0;
    solve_leaf_call_count = 0;
    leaf_cache_hits = 0;
    leaf_cache_size = 0;
    solve_leaf_total_time = 0.0;
    solve_leaf_gpu_time = 0.0;
    gpu_leaves = 0;
    cpu_leaves = 0;
  }

  RecourseMetal::~RecourseMetal() {
    StopLookahead();  // before the statistics and before the GPU buffers go
    if (gpu_leaves + cpu_leaves > 0) {
      std::cout << " Metal leaves: " << gpu_leaves << " on the GPU (" << std::fixed << std::setprecision(2)
        << leaf_gpu_time << "s), " << cpu_leaves << " on the CPU, " << leaf_cache_hits
        << " leaf cache hits" << std::endl;
    }
    if (prefetch_batches > 0) {
      double kernel_seconds = 0.0, setup_seconds = 0.0;
      if (metal_ready) recourse_metal_split_times(&kernel_seconds, &setup_seconds);
      std::cout << " Metal depth-1 batches: " << prefetch_batches << " (" << prefetch_calls << " GPU calls, "
        << std::fixed << std::setprecision(2) << prefetch_gpu_time << "s on the GPU: kernels " << kernel_seconds
        << "s, setup " << setup_seconds << "s, launch and wait " << prefetch_gpu_time - kernel_seconds - setup_seconds
        << "s; " << prefetch_total_time << "s in all), " << prefetched_leaves << " leaves computed, "
        << prefetch_duplicates << " duplicates dropped";
      if (prefetch_front_children > 0) {
        std::cout << "; leaf results on the GPU, " << std::setprecision(1)
          << static_cast<double>(prefetch_candidates) / static_cast<double>(prefetch_front_children)
          << " candidates per leaf of " << num_actions << " actions";
      }
      if (prefetch_run_rows > 0) {
        std::cout << "; " << std::setprecision(3)
          << static_cast<double>(prefetch_runs) / static_cast<double>(prefetch_run_rows)
          << " pattern runs per row and feature group; calls of " << (common_min_bytes >> 20) << "+ MB: "
          << group16_calls << " with 16 features per thread, " << common_calls << " in one row order";
      }
      std::cout << std::endl;
      if (metal_ready) {
        RecourseMetalKernelTimes kt{};
        recourse_metal_kernel_times(&kt);
        static const char* const kinds[4] = {"split sums", "split fronts", "node sums", "pair fronts"};
        std::cout << " Metal kernels by call:" << std::setprecision(2);
        for (int k = 0; k < 4; ++k) {
          if (kt.calls[k] > 0) {
            std::cout << " " << kinds[k] << " " << kt.seconds[k] << "s (" << kt.calls[k] << " calls)";
          }
        }
        std::cout << std::endl;
        if (kt.diag_every > 0) {
          // the stripped kernels on the sampled calls: the offers (pair: and the larger child's subtraction), the
          // packed reads and the rest are the differences
          std::cout << " Metal diagnostic (STREED_METAL_DIAG=" << kt.diag_every << ", every " << kt.diag_every
            << "-th call run again):";
          static const char* const diag_kinds[2] = {"split fronts", "pair fronts"};
          for (int j = 0; j < 2; ++j) {
            if (kt.diag_calls[j] == 0) continue;
            const double all = kt.diag_seconds[j];
            const auto share = [&](double x) { return all > 0 ? 100.0 * x / all : 0.0; };
            std::cout << " " << diag_kinds[j] << ", " << kt.diag_calls[j] << " calls " << all << "s: offers "
              << all - kt.no_offers[j] << "s (" << std::setprecision(0) << share(all - kt.no_offers[j])
              << "%), packed reads " << std::setprecision(2) << kt.no_offers[j] - kt.no_reads[j] << "s (" << std::setprecision(0)
              << share(kt.no_offers[j] - kt.no_reads[j]) << "%), the rest " << std::setprecision(2) << kt.no_reads[j]
              << "s (" << std::setprecision(0) << share(kt.no_reads[j]) << "%);" << std::setprecision(2);
          }
          std::cout << " (the GPU time above includes these runs)" << std::endl;
        }
      }
    }
    if (lookahead && la_nodes > 0) {
      std::cout << std::fixed << std::setprecision(2)
        << " Metal look-ahead: " << la_nodes << " depth-2 nodes (" << la_schedule_time << "s), " << la_queued
        << " children queued, " << la_dropped << " dropped, " << la_worker << " batched by the worker; search's depth-1 "
        << "nodes: " << la_ready << " done ahead, " << la_waits << " waited for (" << la_wait_time << "s), " << la_taken
        << " taken from the queue, " << la_unknown << " not queued; " << prep_parallel_batches
        << " batches prepared on several threads" << std::endl;
    }
    if (subtract && sub_pairs > 0) {
      std::cout << std::fixed << std::setprecision(1)
        << " Metal sibling subtraction: " << sub_pairs << " splits, " << sub_parents << " node passes; summed "
        << sub_rows / 1e6 << "M leaf instances vs " << sub_rows_direct / 1e6 << "M directly ("
        << (sub_rows_direct > 0 ? 100.0 * sub_rows / sub_rows_direct : 0.0) << "%)";
      if (subtract_check) {
        std::cout << "; check: " << sub_check_pairs << " splits, " << sub_check_leaves << " leaves compared, "
          << sub_check_bad << " differ";
      }
      std::cout << std::endl;
    }
    if (metal_ready) recourse_metal_free();
  }

  void RecourseMetal::SetPackedCostCache(const uint16_t* packed_cache, const float* cost_table, const uint32_t table_size,
                                         const uint32_t n_instances, const uint32_t n_actions) {
    if (n_instances == 0 || n_actions == 0 || table_size == 0) {
      throw std::invalid_argument("RecourseMetal::SetPackedCostCache: empty cost-prediction cache");
    }
    if (table_size > 0x8000u) {
      throw std::invalid_argument("RecourseMetal::SetPackedCostCache: " + std::to_string(table_size) + " costs do not fit a 15-bit index");
    }
    const size_t total = static_cast<size_t>(n_instances) * n_actions;
    uint32_t max_index = 0;
    #ifdef _OPENMP
    #pragma omp parallel for reduction(max:max_index) num_threads(num_threads)
    #endif
    for (size_t i = 0; i < total; ++i) {
      max_index = std::max<uint32_t>(max_index, packed_cache[i] & kCostIndexMask);
    }
    if (max_index >= table_size) {
      throw std::invalid_argument("RecourseMetal::SetPackedCostCache: an entry indexes cost " + std::to_string(max_index) + " of a " + std::to_string(table_size) + "-cost table");
    }
    packed = packed_cache;
    table.assign(cost_table, cost_table + table_size);
    total_cache_instances = n_instances;
    num_actions = n_actions;
  }

  // Fixed-point form of the cost table, as recourse_gpu.cu's setup_exact: Q = lowest set bit over all values,
  // V = value / 2^Q split as hi = V >> L, lo = V mod 2^L. lo sums < n * 2^L <= 2^64 and hi sums < n * 2^(E - Q - L)
  // <= 2^64 for up to total_cache_instances instances.
  bool RecourseMetal::SetupExact() {
    int Q = std::numeric_limits<int>::max(), E = std::numeric_limits<int>::min();
    for (float v : table) {
      // on the bits: -ffast-math lets the compiler assume costs are finite and not NaN (isfinite -> true)
      const auto b = std::bit_cast<uint32_t>(v);
      if ((b & 0x7F800000u) == 0x7F800000u || ((b >> 31) != 0 && b != 0x80000000u)) {
        std::cout << "   Exact sums: off (negative or non-finite cost), all leaves on the CPU" << std::endl;
        return false;
      }
      if (v == 0.0f) continue;
      int e;
      const double m = std::frexp(static_cast<double>(v), &e); // v = m * 2^e, m in [0.5, 1)
      const auto mant = static_cast<uint32_t>(std::ldexp(m, 24)); // v = mant * 2^(e - 24), exact
      Q = std::min(Q, e - 24 + __builtin_ctz(mant));
      E = std::max(E, e);
    }
    if (E == std::numeric_limits<int>::min()) {
      Q = 0;
      E = 0;
    } // all costs zero
    int nbits = 0;
    while ((1ull << nbits) <= total_cache_instances) ++nbits; // n <= total_cache_instances < 2^nbits
    const int L = 64 - nbits;
    if (E - Q > 128 - 2 * nbits) {
      std::cout << "   Exact sums: off (costs span " << E - Q << " bits, at most " << 128 - 2 * nbits << " fit for "
        << total_cache_instances << " instances), all leaves on the CPU" << std::endl;
      return false;
    }
    fixed_hi.assign(table.size(), 0);
    fixed_lo.assign(table.size(), 0);
    for (size_t k = 0; k < table.size(); ++k) {
      const float v = table[k];
      unsigned __int128 V = 0;
      if (v != 0.0f) {
        int e;
        const double m = std::frexp(static_cast<double>(v), &e);
        const auto mant = static_cast<uint32_t>(std::ldexp(m, 24));
        const int tz = __builtin_ctz(mant); // e - 24 + tz >= Q; e - 24 alone can be below Q
        V = static_cast<unsigned __int128>(mant >> tz) << (e - 24 + tz - Q);
      }
      fixed_hi[k] = static_cast<uint64_t>(V >> L);
      fixed_lo[k] = static_cast<uint64_t>(V & ((static_cast<unsigned __int128>(1) << L) - 1));
      if (FixedSumToDouble(fixed_hi[k], fixed_lo[k], L, Q) != static_cast<double>(v)) {
        std::cout << "   Exact sums: off (fixed-point round trip failed for " << v << "), all leaves on the CPU" << std::endl;
        return false;
      }
    }
    fixed_L = L;
    fixed_Q = Q;
    std::cout << "   Exact sums: on (fixed point 2^" << Q << ", " << E - Q << "-bit costs split at bit " << L << ")" << std::endl;
    return true;
  }

  void RecourseMetal::InformTrainData(const ADataView& train_data, const DataSummary& train_summary) {
    if (packed == nullptr) {
      throw std::runtime_error("recourse-metal takes the packed cache (cache_metal.py or cache_cpu.py); "
                               "prediction_cache.bin and unpacked costs/flips are not supported");
    }
    std::cout << "\n Using in-memory packed cost-prediction cache: " << total_cache_instances << " instances × " << num_actions
      << " actions, " << table.size() << " distinct costs" << std::endl;
    std::cout << "   Train data : " << train_data.Size() << " instances, " << train_data.NumFeatures() << " features" << std::endl;
    exact = SetupExact();
    if (exact) {
      std::vector<uint64_t> fixed(2 * table.size());
      for (size_t k = 0; k < table.size(); ++k) {
        fixed[2 * k] = fixed_hi[k];
        fixed[2 * k + 1] = fixed_lo[k];
      }
      char message[4096] = {0};
      metal_ready = recourse_metal_init(packed, num_actions, total_cache_instances, fixed.data(),
                                        static_cast<uint32_t>(table.size()), gpu_fronts && fast_front, metal_runs,
                                        metal_fast_rows, metal_fast_offer, message, sizeof(message));
      if (metal_ready) {
        pattern_runs = recourse_metal_pattern_runs();
        row_offsets = recourse_metal_row_offsets();
        batch_ready = metal_prefetch && (recourse_metal_front_features() > 0 || recourse_metal_split_features() > 0);
        pair_ready = batch_ready && subtract && recourse_metal_front_features() > 0 && recourse_metal_subtract_ready();
        const char* runs_note = pattern_runs ? ", pattern runs" : !metal_runs ? ", STREED_METAL_RUNS=0" : "";
        std::cout << "   Metal: " << message << "; leaves of at least " << metal_min_entries << " entries on the GPU" << std::endl;
        if (!metal_prefetch) {
          std::cout << "   Metal depth-1 batches: off (STREED_METAL_PREFETCH=0)" << std::endl;
        } else if (recourse_metal_front_features() > 0) {
          std::cout << "   Metal depth-1 batches: on (" << recourse_metal_front_features()
            << " features per GPU call, leaf results on the GPU" << runs_note << ")" << std::endl;
        } else if (recourse_metal_split_features() == 0) {
          std::cout << "   Metal depth-1 batches: off (see the Metal line)" << std::endl;
        } else {
          std::cout << "   Metal depth-1 batches: on (" << recourse_metal_split_features() << " features per GPU call"
            << (!fast_front ? ", STREED_FAST_FRONT=0" : !gpu_fronts ? ", STREED_METAL_GPU_FRONTS=0" : "") << runs_note
            << ")" << std::endl;
        }
        if (batch_ready) {
          std::cout << "   Metal look-ahead: " << (lookahead ? "on (a worker thread runs the depth-1 batches ahead)"
                                                             : "off (STREED_METAL_LOOKAHEAD=0)")
            << "; sibling subtraction: "
            << (!lookahead ? "off (it needs the look-ahead)" : !subtract ? "off (STREED_METAL_SUBTRACT=0)"
                : recourse_metal_front_features() == 0 ? "off (it needs the leaf results on the GPU)"
                : !pair_ready ? "unavailable (see the Metal line)"
                : subtract_check ? "on, every split also checked (STREED_METAL_SUBTRACT_CHECK=1)" : "on")
            << std::endl;
        }
      } else {
        std::cout << "   Metal: not available (" << message << "), all leaves on the CPU" << std::endl;
      }
    }
    std::cout << "   Use OpenMP, Max Threads: " << num_threads << std::endl;
    ids.resize(total_cache_instances);
    rows.resize(total_cache_instances);
    grainsize = std::max(64, static_cast<int>(num_actions / (num_threads * 2)));
  }

  void RecourseMetal::CollectSortedIds(const ADataView& data, uint32_t* out, uint32_t& n) {
    const std::vector<const AInstance*>& instances = data.GetInstancesForLabel(METAL_NEGATIVE_LABEL);
    n = static_cast<uint32_t>(instances.size());
    for (uint32_t i = 0; i < n; ++i) {
      out[i] = static_cast<uint32_t>(instances[i]->GetID());
    }
    // Already ascending: views are built in id order and ADataView::SplitData keeps the order
    runtime_assert(std::is_sorted(out, out + n));
  }

  RecourseSolution RecourseMetal::GetLeafCosts(const ADataView& data, const BranchContext& context, const int label) const {
    uint32_t n = 0;
    CollectSortedIds(data, ids.data(), n);
    if (n == 0) return {0.0, 0, label};
    double cost = 0.0;
    uint32_t flip = 0;
    for (uint32_t i = 0; i < n; ++i) {
      const uint16_t entry = packed[static_cast<size_t>(ids[i]) * num_actions + label];
      cost += table[entry & kCostIndexMask];
      flip += entry >> 15;
    }
    return {cost, flip, label, n};
  }

  template <class CostFlipAt>
  void RecourseMetal::BuildLeafFront(Container<RecourseMetal>& front, const uint32_t n, CostFlipAt cost_flip_at) const {
    if (fast_front) {
      BuildParetoFront(front, n, num_actions, num_threads, cost_flip_at);
      return;
    }
    const size_t num_blocks = (num_actions + grainsize - 1) / grainsize;
    std::vector<Container<RecourseMetal>> block_fronts(num_blocks);
    #ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 1) num_threads(num_threads)
    #endif
    for (size_t block = 0; block < num_blocks; ++block) {
      auto& block_front = block_fronts[block];
      const int end = static_cast<int>(std::min<size_t>(num_actions, (block + 1) * grainsize));
      for (int action_idx = static_cast<int>(block * grainsize); action_idx < end; ++action_idx) {
        const auto [cost, flip] = cost_flip_at(action_idx);
        if (cost == 0.0) continue;
        block_front.Add(Node<RecourseMetal>(action_idx, {cost, flip, action_idx, n}));
      }
    }
    for (const auto& block_front : block_fronts) {
      front.Add(block_front);
    }
  }

  std::shared_ptr<Container<RecourseMetal>> RecourseMetal::SolveLeafNode(const ADataView& data, const BranchContext& context) const {
    const auto start = std::chrono::steady_clock::now();
    ++solve_leaf_call_count;
    auto container = std::make_shared<Container<RecourseMetal>>();
    uint32_t n = 0;
    CollectSortedIds(data, ids.data(), n);
    if (n == 0) {
      return container;
    }
    const size_t key = LeafKey(ids.data(), n);
    {
      std::lock_guard<std::mutex> lock(cache_mutex);
      if (const auto it = leaf_cache.find(key); it != leaf_cache.end()) {
        ++leaf_cache_hits;
        return it->second;  // Cache hit - return early
      }
    }

    bool done = false;
    if (metal_ready && static_cast<size_t>(n) * num_actions >= metal_min_entries) {
      const uint64_t* hi = nullptr;
      const uint64_t* lo = nullptr;
      const uint32_t* flip = nullptr;
      // the GPU's buffers are shared with the look-ahead worker's batches: held until the sums are read
      std::lock_guard<std::mutex> gpu_lock(batch_mutex);
      const auto start_gpu = std::chrono::steady_clock::now();
      if (metal_ready && recourse_metal_leaf_sums(ids.data(), n, &hi, &lo, &flip)) {
        const double gpu_time = std::chrono::duration<double>(std::chrono::steady_clock::now() - start_gpu).count();
        solve_leaf_gpu_time += gpu_time;
        leaf_gpu_time += gpu_time;
        const int L = fixed_L, Q = fixed_Q;
        BuildLeafFront(*container, n, [&](int a) {
          return std::pair<double, uint32_t>{FixedSumToDouble(hi[a], lo[a], L, Q), flip[a]};
        });
        ++gpu_leaves;
        done = true;
      } else if (metal_ready) {
        std::cerr << " Metal: the GPU leaf sums failed, the remaining leaves run on the CPU" << std::endl;
        metal_ready = false;
      }
    }
    if (!done) {
      for (uint32_t i = 0; i < n; ++i) {
        rows[i] = packed + static_cast<size_t>(ids[i]) * num_actions;
      }
      const uint16_t* const* row = rows.data();
      if (exact) {
        const uint64_t* fh = fixed_hi.data();
        const uint64_t* fl = fixed_lo.data();
        const int L = fixed_L, Q = fixed_Q;
        BuildLeafFront(*container, n, [&](int a) {
          uint64_t hs = 0, ls = 0;
          uint32_t f = 0;
          for (uint32_t i = 0; i < n; ++i) {
            const uint16_t entry = row[i][a];
            hs += fh[entry & kCostIndexMask];
            ls += fl[entry & kCostIndexMask];
            f += entry >> 15;
          }
          return std::pair<double, uint32_t>{FixedSumToDouble(hs, ls, L, Q), f};
        });
      } else {
        const float* costs = table.data();
        BuildLeafFront(*container, n, [&](int a) {
          double c = 0.0;
          uint32_t f = 0;
          for (uint32_t i = 0; i < n; ++i) {
            const uint16_t entry = row[i][a];
            c += costs[entry & kCostIndexMask];
            f += entry >> 15;
          }
          return std::pair<double, uint32_t>{c, f};
        });
      }
      ++cpu_leaves;
    }
    {
      std::lock_guard<std::mutex> lock(cache_mutex);
      leaf_cache.emplace(key, container);
      leaf_cache_size = leaf_cache.size();
    }
    solve_leaf_total_time += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    return container;
  }

  // Pattern runs of a depth-1 call (RecourseMetalRuns): per group of `group` (8 or 16) selected features, the instances
  // sorted by which of them they have (a group-bit pattern), and the group's runs = the stretches of equal pattern.
  // order holds id * stride (stride num_actions: row offsets, see recourse_metal_row_offsets). common (8-wide only):
  // one order for all groups, the instances sorted by their patterns of group 0, then 1, ... (stable counting sorts
  // from the last group to the first), so all groups read the cache rows in the same order (the GPU reads an entry once
  // for all the groups of a threadgroup); a group then has more runs than in an order of its own (adult nodes:
  // 0.03-0.17 instead of 0.001-0.015 per instance). Else each group has its own order: 8-wide, ascending ids within a
  // pattern; 16-wide, two stable 8-bit passes (low byte, then high byte). The sums are exact integers, so the order
  // changes nothing in them.
  static void BuildPatternRuns(const uint32_t* bits, const uint32_t words, const uint32_t* ids, const uint32_t n,
                               const uint32_t k0, const uint32_t nk, const uint32_t stride, const uint32_t group,
                               const bool common, std::vector<uint32_t>& order, std::vector<uint32_t>& runs,
                               std::vector<uint32_t>& run_off) {
    const uint32_t groups = (nk + group - 1) / group;
    order.resize(static_cast<size_t>(groups) * n);
    runs.clear();
    run_off.assign(groups + 1, 0);
    std::vector<uint16_t> pattern(static_cast<size_t>(groups) * n);
    for (uint32_t g = 0; g < groups; ++g) {
      const uint32_t first = k0 + group * g;  // a multiple of the group width: the group's bits share a word
      const uint32_t mask = (1u << std::min<uint32_t>(group, nk - group * g)) - 1;
      uint16_t* p = pattern.data() + static_cast<size_t>(g) * n;
      for (uint32_t i = 0; i < n; ++i) {
        p[i] = static_cast<uint16_t>((bits[static_cast<size_t>(i) * words + first / 32] >> (first % 32)) & mask);
      }
    }
    // the runs of group g in the order perm (instance positions): the stretches of equal pattern
    const auto add_runs = [&](const uint32_t g, const std::vector<uint32_t>& perm) {
      const uint16_t* p = pattern.data() + static_cast<size_t>(g) * n;
      uint32_t* group_order = order.data() + static_cast<size_t>(g) * n;
      for (uint32_t j = 0; j < n; ++j) {
        group_order[j] = ids[perm[j]] * stride;  // below 2^32 when stride > 1 (checked by the GPU side)
        if (j + 1 == n || p[perm[j + 1]] != p[perm[j]]) runs.push_back(((j + 1) << group) | p[perm[j]]);
      }
      run_off[g + 1] = static_cast<uint32_t>(runs.size());
    };
    // stable counting sort of perm by byte `shift` of group g's pattern
    std::vector<uint32_t> perm(n), next(n);
    const auto sort_by = [&](const uint32_t g, const uint32_t shift) {
      const uint16_t* p = pattern.data() + static_cast<size_t>(g) * n;
      uint32_t start[257] = {0};
      for (uint32_t i = 0; i < n; ++i) ++start[((p[i] >> shift) & 0xFFu) + 1];
      for (uint32_t v = 0; v < 256; ++v) start[v + 1] += start[v];
      for (uint32_t j = 0; j < n; ++j) next[start[(p[perm[j]] >> shift) & 0xFFu]++] = perm[j];
      perm.swap(next);
    };
    if (common && group == 8) {
      for (uint32_t i = 0; i < n; ++i) perm[i] = i;
      for (uint32_t g = groups; g-- > 0;) sort_by(g, 0);
      for (uint32_t g = 0; g < groups; ++g) add_runs(g, perm);
      return;
    }
    for (uint32_t g = 0; g < groups; ++g) {
      for (uint32_t i = 0; i < n; ++i) perm[i] = i;
      sort_by(g, 0);
      if (group == 16) sort_by(g, 8);
      add_runs(g, perm);
    }
  }

  // The bits of a sums pass: per instance of `neg`, bit k = feats[k] present; one row per instance (independent)
  static std::vector<uint32_t> BuildBits(const std::vector<const AInstance*>& neg, const std::vector<int>& feats,
                                         const int threads, uint32_t& words) {
    const auto n = static_cast<uint32_t>(neg.size());
    const auto nsel = static_cast<uint32_t>(feats.size());
    words = (nsel + 31) / 32;
    std::vector<uint32_t> bits(static_cast<size_t>(n) * words, 0);
    #ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(threads) if (threads > 1)
    #endif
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

  RecourseMetalRuns RecourseMetal::Layout(const uint32_t n, const bool pair) const {
    RecourseMetalRuns layout{nullptr, nullptr, nullptr, 8, 0};
    if (static_cast<size_t>(n) * num_actions * sizeof(uint16_t) < common_min_bytes) {
      return layout;  // a small call: its rows stay in the GPU's caches
    }
    if (group16 && n < (1u << 16) && recourse_metal_group16(pair)) {
      layout.group = 16;
      ++group16_calls;  // the caller holds batch_mutex
    } else if (common_order) {
      layout.common = 1;
      ++common_calls;
    }
    return layout;
  }

  void RecourseMetal::PrefetchDepthOneLeaves(const ADataView& data, const std::vector<int>& features,
                                             const int min_leaf_node_size) const {
    if (!metal_ready || !batch_ready || features.empty()) {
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
        RunDepthOneBatch(labels, data.Size(), features, min_leaf_node_size, num_threads);
        lock.lock();
        lookahead_state[key] = LookaheadState::Done;
        return;
      }
    }
    RunDepthOneBatch(labels, data.Size(), features, min_leaf_node_size, num_threads);
  }

  RecourseMetal::DepthOnePlan RecourseMetal::PlanDepthOneBatch(const InstanceLists& labels, const int data_size,
                                                               const std::vector<int>& features,
                                                               const int min_leaf_node_size, const int max_threads) const {
    DepthOnePlan plan;
    const auto start = std::chrono::steady_clock::now();
    // The leaf instances (label 1) in ascending id order, so each child's ids and key are those SolveLeafNode builds
    // (already ascending: views are built in id order and ADataView::SplitData keeps the order)
    plan.neg = labels[METAL_NEGATIVE_LABEL];
    const std::vector<const AInstance*>& neg = *plan.neg;
    const auto n = static_cast<uint32_t>(neg.size());
    if (n == 0 || features.empty()) {
      return plan;
    }
    runtime_assert(std::is_sorted(neg.begin(), neg.end(), [](const AInstance* x, const AInstance* y) { return x->GetID() < y->GetID(); }));
    // Each feature's children (sizes, keys) depend only on this node's instances, not on the other features or the
    // search: computed on the prep threads, then checked against the leaf cache and kept in feature order. A feature
    // is skipped when its split misses the minimum leaf size (all labels, as SatisfiesMinimumLeafNodeSize on the
    // split) or neither child is still needed; children [2k] without and [2k + 1] with selected feature k
    const auto nf = static_cast<int>(features.size());
    std::vector<DepthOneChild> sides(2 * static_cast<size_t>(nf));  // [2j] absent, [2j + 1] present, of features[j]
    std::vector<char> valid(nf, 0);
    const int64_t work = static_cast<int64_t>(nf) * (data_size + 2 * static_cast<int64_t>(n));
    const int threads = work >= PREP_PARALLEL_MIN_WORK ? max_threads : 1;
    plan.threads = threads;
    #ifdef _OPENMP
    #pragma omp parallel num_threads(threads) if (threads > 1)
    #endif
    {
      std::vector<uint32_t> child_ids;
      child_ids.reserve(n);
      #ifdef _OPENMP
      #pragma omp for schedule(dynamic, 1)
      #endif
      for (int j = 0; j < nf; ++j) {
        const int f = features[j];
        int present = 0;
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
    {
      std::lock_guard<std::mutex> lock(cache_mutex);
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

  void RecourseMetal::FrontsFromCandidates(const RecourseMetalCandidate* candidates, const uint32_t* count,
                                           const std::vector<std::pair<uint32_t, uint32_t>>& wanted,
                                           const int max_threads,
                                           std::vector<std::shared_ptr<Container<RecourseMetal>>>& fronts) const {
    // the cheapest action per flip count (ties: the lowest action, as KeepCheapest) over the candidates, then the front
    // (ParetoFrontFromBuckets), as BuildParetoFront does over all actions
    const int Q = fixed_Q;
    fronts.assign(wanted.size(), nullptr);
    #ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 1) num_threads(max_threads)
    #endif
    for (size_t j = 0; j < wanted.size(); ++j) {
      const uint32_t c = wanted[j].first;
      const uint32_t nc = wanted[j].second;
      std::vector<double> best_cost(static_cast<size_t>(nc) + 1, 0.0);
      std::vector<int> best_action(static_cast<size_t>(nc) + 1, -1);
      const RecourseMetalCandidate* list = candidates + static_cast<size_t>(c) * num_actions;
      for (uint32_t i = 0; i < count[c]; ++i) {
        runtime_assert(list[i].flip <= nc);
        KeepCheapest(best_cost.data(), best_action.data(), static_cast<int>(list[i].action),
                     std::ldexp(std::bit_cast<double>(list[i].key), Q), list[i].flip);
      }
      fronts[j] = std::make_shared<Container<RecourseMetal>>();
      ParetoFrontFromBuckets(*fronts[j], nc, 1, best_cost.data(), best_action.data(), static_cast<size_t>(nc) + 1);
    }
  }

  RecourseMetal::BuiltLeaves RecourseMetal::ComputeDirect(const DepthOnePlan& plan, const int max_threads) const {
    BuiltLeaves built;
    if (plan.selected.empty()) {
      return built;
    }
    const auto start = std::chrono::steady_clock::now();
    const std::vector<const AInstance*>& neg = *plan.neg;
    const auto n = static_cast<uint32_t>(neg.size());
    std::vector<uint32_t> batch_ids(n);
    for (uint32_t i = 0; i < n; ++i) {
      batch_ids[i] = static_cast<uint32_t>(neg[i]->GetID());
    }
    uint32_t words = 0;
    const std::vector<uint32_t> bits = BuildBits(neg, plan.selected, plan.threads, words);
    const auto nsel = static_cast<uint32_t>(plan.selected.size());
    const int L = fixed_L, Q = fixed_Q;
    std::vector<uint32_t> run_order, run_list, run_off;
    std::lock_guard<std::mutex> gpu_lock(batch_mutex);  // the GPU's buffers and the batch statistics
    const uint32_t front_chunk = metal_ready ? recourse_metal_front_features() : 0;
    const uint32_t chunk = front_chunk > 0 ? front_chunk : metal_ready ? recourse_metal_split_features() : 0;
    if (chunk == 0) {
      return built;
    }
    for (uint32_t k0 = 0; k0 < nsel; k0 += chunk) {
      const uint32_t nk = std::min(chunk, nsel - k0);
      RecourseMetalRuns runs{nullptr, nullptr, nullptr, 8, 0};
      if (pattern_runs) {
        runs = Layout(n, false);
        BuildPatternRuns(bits.data(), words, batch_ids.data(), n, k0, nk, row_offsets ? num_actions : 1, runs.group,
                         runs.common != 0, run_order, run_list, run_off);
        runs.order = run_order.data();
        runs.runs = run_list.data();
        runs.run_off = run_off.data();
        prefetch_runs += run_list.size();
        prefetch_run_rows += static_cast<size_t>(n) * ((nk + runs.group - 1) / runs.group);
      }
      if (front_chunk > 0) {
        // leaf results on the GPU: per needed child the candidates of its front
        const uint32_t local = 2 * nk;
        std::vector<uint8_t> needed_flags(local, 0);
        std::vector<uint32_t> bucket_off(local + 1, 0);
        std::vector<std::pair<uint32_t, uint32_t>> wanted;
        std::vector<size_t> keys;
        for (uint32_t c = 0; c < local; ++c) {
          const DepthOneChild& child = plan.children[2 * k0 + c];
          needed_flags[c] = child.needed ? 1 : 0;
          bucket_off[c + 1] = bucket_off[c] + (child.needed ? child.n + 1 : 0);
          if (child.needed) {
            wanted.emplace_back(c, child.n);
            keys.push_back(child.key);
          }
        }
        const RecourseMetalCandidate* candidates = nullptr;
        const uint32_t* count = nullptr;
        const auto start_gpu = std::chrono::steady_clock::now();
        if (!recourse_metal_split_fronts(batch_ids.data(), n, bits.data(), words, k0, nk, pattern_runs ? &runs : nullptr,
                                         static_cast<uint32_t>(L), needed_flags.data(), bucket_off.data(),
                                         &candidates, &count)) {
          std::cerr << " Metal: the GPU depth-1 fronts failed, the remaining leaves run on the CPU" << std::endl;
          metal_ready = false;
          return built;
        }
        prefetch_gpu_time += std::chrono::duration<double>(std::chrono::steady_clock::now() - start_gpu).count();
        ++prefetch_calls;
        std::vector<std::shared_ptr<Container<RecourseMetal>>> fronts;
        FrontsFromCandidates(candidates, count, wanted, max_threads, fronts);
        for (size_t j = 0; j < wanted.size(); ++j) {
          prefetch_candidates += count[wanted[j].first];
          built.emplace_back(keys[j], std::move(fronts[j]));
        }
        prefetch_front_children += wanted.size();
        continue;
      }
      const uint64_t* hi = nullptr;
      const uint64_t* lo = nullptr;
      const uint32_t* flip = nullptr;
      const auto start_gpu = std::chrono::steady_clock::now();
      if (!recourse_metal_split_sums(batch_ids.data(), n, bits.data(), words, k0, nk, pattern_runs ? &runs : nullptr,
                                     &hi, &lo, &flip)) {
        std::cerr << " Metal: the GPU depth-1 sums failed, the remaining leaves run on the CPU" << std::endl;
        metal_ready = false;
        return built;
      }
      prefetch_gpu_time += std::chrono::duration<double>(std::chrono::steady_clock::now() - start_gpu).count();
      ++prefetch_calls;
      std::vector<uint32_t> needed;
      for (uint32_t c = 2 * k0; c < 2 * (k0 + nk); ++c) {
        if (plan.children[c].needed) needed.push_back(c);
      }
      const auto child_at = [&](uint32_t c) {
        const size_t base = static_cast<size_t>(c - 2 * k0) * num_actions;
        return [=](int a) {
          return std::pair<double, uint32_t>{FixedSumToDouble(hi[base + a], lo[base + a], L, Q), flip[base + a]};
        };
      };
      std::vector<std::shared_ptr<Container<RecourseMetal>>> fronts(needed.size());
      if (fast_front) {
        // one child per thread: a front of ~100k actions is too short to split across threads
        #ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic, 1) num_threads(max_threads)
        #endif
        for (size_t j = 0; j < needed.size(); ++j) {
          fronts[j] = std::make_shared<Container<RecourseMetal>>();
          BuildParetoFront(*fronts[j], plan.children[needed[j]].n, num_actions, 1, child_at(needed[j]));
        }
      } else {
        for (size_t j = 0; j < needed.size(); ++j) {
          fronts[j] = std::make_shared<Container<RecourseMetal>>();
          BuildLeafFront(*fronts[j], plan.children[needed[j]].n, child_at(needed[j]));
        }
      }
      for (size_t j = 0; j < needed.size(); ++j) {
        built.emplace_back(plan.children[needed[j]].key, std::move(fronts[j]));
      }
    }
    ++prefetch_batches;
    prep_parallel_batches += plan.threads > 1;
    const double elapsed = plan.prep_seconds + std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    prefetch_total_time += elapsed;
    solve_leaf_gpu_time += elapsed;
    solve_leaf_total_time += elapsed;
    return built;
  }

  void RecourseMetal::InsertLeaves(BuiltLeaves& built) const {
    if (built.empty()) {
      return;
    }
    std::lock_guard<std::mutex> lock(cache_mutex);
    for (auto& [child_key, container] : built) {
      if (!leaf_cache.emplace(child_key, std::move(container)).second) ++prefetch_duplicates;
      ++prefetched_leaves;
    }
    leaf_cache_size = leaf_cache.size();
  }

  void RecourseMetal::RunDepthOneBatch(const InstanceLists& labels, const int data_size, const std::vector<int>& features,
                                       const int min_leaf_node_size, const int max_threads) const {
    const DepthOnePlan plan = PlanDepthOneBatch(labels, data_size, features, min_leaf_node_size, max_threads);
    BuiltLeaves built = ComputeDirect(plan, max_threads);
    InsertLeaves(built);
  }

  // The same leaves, bit for bit, keyed by leaf (the subtraction check); the number that differ
  static size_t CompareLeaves(const RecourseMetal::BuiltLeaves& a, const RecourseMetal::BuiltLeaves& b) {
    std::map<size_t, const Container<RecourseMetal>*> x, y;
    for (const auto& [key, front] : a) x.emplace(key, front.get());
    for (const auto& [key, front] : b) y.emplace(key, front.get());
    size_t bad = x.size() > y.size() ? x.size() - y.size() : y.size() - x.size();
    for (const auto& [key, front] : x) {
      const auto it = y.find(key);
      if (it == y.end()) continue;  // counted above
      const auto& p = front->GetSolutions();
      const auto& q = it->second->GetSolutions();
      bool same = p.size() == q.size();
      for (size_t k = 0; same && k < p.size(); ++k) {
        same = p[k].label == q[k].label && std::memcmp(&p[k].solution.cost, &q[k].solution.cost, sizeof(double)) == 0
          && p[k].solution.flip_failure_rate == q[k].solution.flip_failure_rate
          && p[k].solution.action_id == q[k].solution.action_id
          && p[k].solution.num_instances == q[k].solution.num_instances;
      }
      bad += !same;
    }
    return bad;
  }

  void RecourseMetal::RunPairBatch(const LookaheadNode& node, const int feature, const bool claimed[2],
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
        plan[s] = PlanDepthOneBatch(labels[s], size[s], features, node.min_leaf_node_size, max_threads);
      } else {
        plan[s].neg = labels[s][METAL_NEGATIVE_LABEL];
      }
    }
    const int sm = plan[0].neg->size() <= plan[1].neg->size() ? 0 : 1, bg = 1 - sm;
    const auto n_small = static_cast<uint32_t>(plan[sm].neg->size());
    const std::vector<const AInstance*>& pneg = node.labels[METAL_NEGATIVE_LABEL];
    const auto n_parent = static_cast<uint32_t>(pneg.size());
    const auto direct = [&] {
      for (int s = 0; s < 2; ++s) {
        BuiltLeaves built = ComputeDirect(plan[s], max_threads);
        InsertLeaves(built);
      }
    };
    if (!pair_ready || plan[bg].selected.empty() || n_small == 0) {
      direct();
      return;
    }
    // the features the smaller child is summed over: its own selected and the larger child's, in feature order; the
    // node's sums cover all its features (row r: node.features[r], then the total)
    const int max_feature = *std::max_element(node.features.begin(), node.features.end());
    std::vector<int> pos_in_node(max_feature + 1, -1);
    for (size_t r = 0; r < node.features.size(); ++r) pos_in_node[node.features[r]] = static_cast<int>(r);
    std::vector<int> pos_in_plan[2] = {std::vector<int>(max_feature + 1, -1), std::vector<int>(max_feature + 1, -1)};
    for (int s = 0; s < 2; ++s) {
      for (size_t k = 0; k < plan[s].selected.size(); ++k) pos_in_plan[s][plan[s].selected[k]] = static_cast<int>(k);
    }
    std::vector<int> u;
    for (int f : features) {
      if (pos_in_plan[0][f] >= 0 || pos_in_plan[1][f] >= 0) u.push_back(f);
    }
    const int threads = plan[0].threads > 1 || plan[1].threads > 1 ? max_threads : 1;
    const std::vector<const AInstance*>& sneg = *plan[sm].neg;
    std::vector<uint32_t> small_ids(n_small), parent_ids;
    for (uint32_t i = 0; i < n_small; ++i) small_ids[i] = static_cast<uint32_t>(sneg[i]->GetID());
    uint32_t words_u = 0, words_p = 0;
    const std::vector<uint32_t> bits_u = BuildBits(sneg, u, threads, words_u);
    std::vector<uint32_t> bits_p;
    const auto nf = static_cast<uint32_t>(node.features.size());
    if (parent_on_gpu != node.id) {
      parent_ids.resize(n_parent);
      for (uint32_t i = 0; i < n_parent; ++i) parent_ids[i] = static_cast<uint32_t>(pneg[i]->GetID());
      bits_p = BuildBits(pneg, node.features, max_threads, words_p);
    }
    const int L = fixed_L;
    const auto nu = static_cast<uint32_t>(u.size());
    std::vector<uint32_t> run_order, run_list, run_off;
    BuiltLeaves built;
    bool ok = true;
    {
      std::lock_guard<std::mutex> gpu_lock(batch_mutex);
      ok = metal_ready;
      if (ok && parent_on_gpu != node.id) {
        RecourseMetalRuns runs{nullptr, nullptr, nullptr, 8, 0};
        if (pattern_runs) {
          runs = Layout(n_parent, true);
          BuildPatternRuns(bits_p.data(), words_p, parent_ids.data(), n_parent, 0, nf, row_offsets ? num_actions : 1,
                           runs.group, runs.common != 0, run_order, run_list, run_off);
          runs.order = run_order.data();
          runs.runs = run_list.data();
          runs.run_off = run_off.data();
        }
        const auto start_gpu = std::chrono::steady_clock::now();
        ok = recourse_metal_parent_sums(parent_ids.data(), n_parent, bits_p.data(), words_p, 0, nf,
                                        pattern_runs ? &runs : nullptr, nf);
        prefetch_gpu_time += std::chrono::duration<double>(std::chrono::steady_clock::now() - start_gpu).count();
        parent_on_gpu = ok ? node.id : 0;
        if (ok) {
          ++sub_parents;
          sub_rows += n_parent;
          ++prefetch_calls;
        }
      }
      const uint32_t chunk = recourse_metal_pair_features();
      for (uint32_t k0 = 0; ok && k0 < nu; k0 += chunk) {
        const uint32_t nk = std::min(chunk, nu - k0);
        // children of the call: [2j], [2j + 1] the smaller child's split on u[k0 + j], [2 nk + 2j], [2 nk + 2j + 1] the
        // larger child's
        const uint32_t local = 4 * nk;
        std::vector<uint8_t> needed_flags(local, 0);
        std::vector<uint32_t> bucket_off(local + 1, 0), parent_row(nk);
        std::vector<const DepthOneChild*> at(local, nullptr);
        for (uint32_t j = 0; j < nk; ++j) {
          const int f = u[k0 + j];
          parent_row[j] = static_cast<uint32_t>(pos_in_node[f]);
          for (int t = 0; t < 2; ++t) {
            const int s = t == 0 ? sm : bg;
            const int p = pos_in_plan[s][f];
            if (p < 0) continue;
            for (int h = 0; h < 2; ++h) at[2 * nk * t + 2 * j + h] = &plan[s].children[2 * static_cast<size_t>(p) + h];
          }
        }
        std::vector<std::pair<uint32_t, uint32_t>> wanted;
        std::vector<size_t> keys;
        for (uint32_t c = 0; c < local; ++c) {
          const bool needed = at[c] != nullptr && at[c]->needed;
          needed_flags[c] = needed ? 1 : 0;
          bucket_off[c + 1] = bucket_off[c] + (needed ? at[c]->n + 1 : 0);
          if (needed) {
            wanted.emplace_back(c, at[c]->n);
            keys.push_back(at[c]->key);
          }
        }
        if (wanted.empty()) continue;
        RecourseMetalRuns runs{nullptr, nullptr, nullptr, 8, 0};
        if (pattern_runs) {
          runs = Layout(n_small, true);
          BuildPatternRuns(bits_u.data(), words_u, small_ids.data(), n_small, k0, nk, row_offsets ? num_actions : 1,
                           runs.group, runs.common != 0, run_order, run_list, run_off);
          runs.order = run_order.data();
          runs.runs = run_list.data();
          runs.run_off = run_off.data();
          prefetch_runs += run_list.size();
          prefetch_run_rows += static_cast<size_t>(n_small) * ((nk + runs.group - 1) / runs.group);
        }
        const RecourseMetalCandidate* candidates = nullptr;
        const uint32_t* count = nullptr;
        const auto start_gpu = std::chrono::steady_clock::now();
        ok = recourse_metal_pair_fronts(small_ids.data(), n_small, bits_u.data(), words_u, k0, nk,
                                        pattern_runs ? &runs : nullptr, static_cast<uint32_t>(L), needed_flags.data(),
                                        bucket_off.data(), parent_row.data(), nf, &candidates, &count);
        prefetch_gpu_time += std::chrono::duration<double>(std::chrono::steady_clock::now() - start_gpu).count();
        if (!ok) break;
        ++prefetch_calls;
        std::vector<std::shared_ptr<Container<RecourseMetal>>> fronts;
        FrontsFromCandidates(candidates, count, wanted, max_threads, fronts);
        for (size_t j = 0; j < wanted.size(); ++j) {
          prefetch_candidates += count[wanted[j].first];
          built.emplace_back(keys[j], std::move(fronts[j]));
        }
        prefetch_front_children += wanted.size();
      }
      if (ok) {
        const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        prefetch_total_time += elapsed;
        solve_leaf_gpu_time += elapsed;
        solve_leaf_total_time += elapsed;
        prep_parallel_batches += threads > 1;
        ++prefetch_batches;
        ++sub_pairs;
        sub_rows += n_small;
        sub_rows_direct += (plan[sm].selected.empty() ? 0.0 : static_cast<double>(n_small))
          + static_cast<double>(plan[bg].neg->size());
      } else if (metal_ready) {
        // a buffer that could not be allocated or a GPU error: the remaining splits as direct batches
        std::cerr << " Metal: sibling subtraction failed, the remaining splits run as direct batches" << std::endl;
        pair_ready = false;
        parent_on_gpu = 0;
      }
    }
    if (!ok) {
      direct();
      return;
    }
    if (subtract_check) {
      BuiltLeaves ref = ComputeDirect(plan[sm], max_threads);
      BuiltLeaves ref_bg = ComputeDirect(plan[bg], max_threads);
      for (auto& leaf : ref_bg) ref.push_back(std::move(leaf));
      const size_t bad = CompareLeaves(built, ref);
      ++sub_check_pairs;
      sub_check_leaves += built.size();
      if (bad > 0 && sub_check_bad == 0) {
        std::cout << " SUBTRACTION MISMATCH: split on feature " << feature << ", " << bad << " of " << built.size()
          << " leaves differ (node " << n_parent << ", smaller child " << n_small << " leaf instances)" << std::endl;
      }
      sub_check_bad += bad;
    }
    InsertLeaves(built);
  }

  void RecourseMetal::ScheduleDepthOneChildren(const ADataView& data, const Branch& branch,
                                               const std::vector<int>& features, const int min_leaf_node_size) const {
    if (!lookahead || !metal_ready || !batch_ready || features.size() < 2) {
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
    // per feature: does the split meet the minimum leaf size, and the keys of its two children (the larger first:
    // the search solves the larger child first, the absent one on a tie)
    const int data_size = data.Size();
    const auto nf = static_cast<int>(features.size());
    struct Split { bool valid = false; bool present_first = false; size_t key[2] = {0, 0}; };  // key[present]
    std::vector<Split> splits(nf);
    const int64_t work = 3 * static_cast<int64_t>(nf) * data_size;
    const int threads = work >= PREP_PARALLEL_MIN_WORK ? num_threads : 1;
    #ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 1) num_threads(threads) if (threads > 1)
    #endif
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

  void RecourseMetal::LookaheadWorker() const {
    const int threads = std::max(1, num_threads - 1);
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
      if (subtract && pair_ready) {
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
          RunDepthOneBatch(labels, size, child_features, node.min_leaf_node_size, threads);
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

  void RecourseMetal::StopLookahead() const {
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

  std::shared_ptr<Container<RecourseMetal>> RecourseMetal::ComputeLowerBound(
    const ADataView& data, const Branch& branch, int depth, int num_nodes) const {
    auto lb = std::make_shared<Container<RecourseMetal>>();
    if (data.Size() == 0) {
      lb->Add(Node<RecourseMetal>(RecourseSolution{0.0, 0, -1, 0}));
      return lb;
    }
    double total_min_cost = 0.0;
    uint32_t total_min_flips = 0;
    for (const AInstance* instance : data.GetInstancesForLabel(METAL_NEGATIVE_LABEL)) {
      const auto id = static_cast<uint32_t>(instance->GetID());
      if (id >= total_cache_instances) continue;
      const uint16_t* row = packed + static_cast<size_t>(id) * num_actions;
      double min_cost = std::numeric_limits<double>::max();
      uint32_t min_flip = std::numeric_limits<uint32_t>::max();
      for (uint32_t a = 0; a < num_actions; ++a) {
        const double c = table[row[a] & kCostIndexMask];
        if (const uint32_t f = row[a] >> 15; c < min_cost || (c == min_cost && f < min_flip)) {
          min_cost = c;
          min_flip = f;
        }
      }
      if (min_cost < std::numeric_limits<double>::max()) {
        total_min_cost += min_cost;
        total_min_flips += min_flip;
      }
    }
    lb->Add(Node<RecourseMetal>(RecourseSolution{
      total_min_cost, total_min_flips, -1, static_cast<uint32_t>(data.Size())
    }));
    return lb;
  }
}
