//
// recourse.cpp
// Implementation of the Recourse Task for Actionable-Recourse optimization in STreeD
// IKC (Ioannis Chatzis), 2026
//
#include "tasks/recourse.h"
#include "tasks/recourse_front.h"
#include <memory>
#include <iostream>
#include <fstream>
#include <sstream>
#include <utils/debug.h>
#include <chrono>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <iomanip>
#include <stdexcept>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <thread>
#include <set>
#include <string>
#if defined(__linux__)
#include <sched.h>
#elif defined(__APPLE__)
#include <sys/sysctl.h>
#endif

#include <algorithm>
#include <limits>
#include <vector>
#include <utility>
#include <numeric>
#include <span>
#include <limits>
#include <cmath>
#include <bit>

using namespace std;
namespace STreeD {
    static const int NEGATIVE_LABEL = 1;
    std::unordered_map<Recourse::LeafKey, Recourse::LeafValue> Recourse::leaf_cache;
    static int solve_leaf_call_count{0};
    static int actual_leaf_nodes_count{0};
    static std::atomic<double> solve_leaf_total_time{0.0};
    static std::atomic<double> solve_leaf_parallel_time{0.0};
    static std::atomic<double> solve_leaf_merge_time{0.0};

    static int compute_lb_call_count{0};
    static std::atomic<double> compute_lb_total_time{0.0};

    static uint32_t deny_features_num = 0;
    static size_t leaf_cache_hits = 0;
    static size_t leaf_cache_misses = 0;
    static std::unordered_map<uint64_t, size_t> leaf_cache_hit_counts;
    static int num_threads = 1;
    static size_t grainsize = 256;
    // Depth-1 batches: the output arrays hold this many bytes at most (12 bytes per feature and action). A thread takes
    // blocks of kSplitTile actions and accumulates them a tile at a time for every feature of the batch: the largest
    // tile (kSplitTile down to kSplitMinTile, halving) whose sums fit in kSplitL1Bytes, an E-core's L1 on the
    // i9-14900KS (attrition D2 passes: 2.10 s with tiles of 256 actions, 1.91 s 128, 1.54 s 64, 1.32-1.50 s 32,
    // 1.34 s 16 at 65 features)
    static constexpr size_t kSplitBytes = size_t(256) << 20;
    static constexpr uint32_t kSplitTile = 256;
    static constexpr uint32_t kSplitMinTile = 16;
    static constexpr size_t kSplitL1Bytes = size_t(32) << 10;
    // Fused depth-1 fronts: every thread keeps (instances + 1) flip buckets per child (12 bytes each), at most this much
    // in all, else the sums are written out and the fronts built after the pass
    static constexpr size_t kFusedBucketBytes = size_t(64) << 20;
    static size_t prefetch_batches = 0;
    static size_t prefetched_leaves = 0;
    static size_t prefetch_duplicates = 0;
    static size_t prefetch_chunks = 0;
    static size_t prefetch_fused_chunks = 0;
    static double prefetch_sums_time = 0.0;
    static double prefetch_total_time = 0.0;

    // The leaf cache key of ascending instance ids, seeded with their number
    // The physical cores among the CPUs this process may run on (Linux: distinct SMT sibling sets; macOS:
    // hw.physicalcpu), 0 when unknown
    [[maybe_unused]] static int PhysicalCores();

    int Recourse::ThreadCount(const char** why) {
        const char* unused = "";
        const char*& reason = why != nullptr ? *why : unused;
        reason = "";
        #ifdef _OPENMP
        // one thread per physical core, whatever OMP_NUM_THREADS says (modules/util.py sets it to 1 for the Python
        // libraries); STREED_NUM_THREADS sets it. The depth-1 passes are memory-bound: on the i9-14900KS (24 cores,
        // 32 threads) attrition D2 solves in 3.3-3.5 s on 24 threads vs 3.7-3.8 s on 32; capping only the passes at 24
        // in a 32-thread pool was slower (4.2-4.4 s)
        const char* threads_env = std::getenv("STREED_NUM_THREADS");
        if (threads_env != nullptr && std::atoi(threads_env) > 0) {
            reason = " (STREED_NUM_THREADS)";
            return std::atoi(threads_env);
        }
        const int cores = PhysicalCores();
        if (cores > 0) {
            reason = " (physical cores)";
            return std::min(omp_get_num_procs(), cores);
        }
        return omp_get_num_procs();
        #else
        return 1;
        #endif
    }

    [[maybe_unused]] static int PhysicalCores() {
        #if defined(__linux__)
        cpu_set_t allowed;
        CPU_ZERO(&allowed);
        if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0) return 0;
        std::set<std::string> cores;
        for (int c = 0; c < CPU_SETSIZE; ++c) {
            if (!CPU_ISSET(c, &allowed)) continue;
            std::ifstream in("/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/thread_siblings_list");
            std::string siblings;
            if (!std::getline(in, siblings) || siblings.empty()) return 0;
            cores.insert(siblings);
        }
        return static_cast<int>(cores.size());
        #elif defined(__APPLE__)
        int cores = 0;
        size_t size = sizeof(cores);
        return sysctlbyname("hw.physicalcpu", &cores, &size, nullptr, 0) == 0 ? cores : 0;
        #else
        return 0;
        #endif
    }

    static size_t LeafKeyOf(const uint32_t* ids, uint32_t n) {
        size_t key = n;
        for (uint32_t i = 0; i < n; i++) {
            key ^= ids[i] + 0x9e3779b9 + (key << 6) + (key >> 2);
        }
        return key;
    }

    // A packed entry: the index of its cost in the table | 0x8000 when it flips
    static inline float PackedCost(const float* table, uint16_t entry) { return table[entry & 0x7FFFu]; }
    static inline uint32_t PackedFlip(uint16_t entry) { return entry >> 15; }

    // The leaf instances' cache rows (in SolveLeafNode's instance order), float or packed
    struct FloatRows {
        const CacheEntry* const* rows;
        inline float Cost(uint32_t inst, int action) const { return rows[inst][action].cost; }
        inline uint32_t Flip(uint32_t inst, int action) const { return rows[inst][action].flip; }
    };
    struct PackedRows {
        const uint16_t* const* rows;
        const float* table;
        inline float Cost(uint32_t inst, int action) const { return PackedCost(table, rows[inst][action]); }
        inline uint32_t Flip(uint32_t inst, int action) const { return PackedFlip(rows[inst][action]); }
    };

    // fixed blocks of grainsize actions, each front built in action-id order
    template <class Rows>
    static void SolveLeafBlocks(const Rows& rows, uint32_t num_instances, uint32_t num_actions,
                                std::vector<Container<Recourse>>& block_fronts) {
        #ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic, 1) num_threads(num_threads)
        #endif
        for (size_t block = 0; block < block_fronts.size(); ++block) {
            auto& block_front = block_fronts[block];
            const int end = static_cast<int>(std::min<size_t>(num_actions, (block + 1) * grainsize));
            for (int action_idx = static_cast<int>(block * grainsize); action_idx < end; ++action_idx) {
                double total_mps_cost = 0.0;
                uint32_t unflip_count = 0;
                #ifdef _OPENMP
                #pragma omp simd reduction(+:total_mps_cost, unflip_count)
                #endif
                for (uint32_t inst_idx = 0; inst_idx < num_instances; ++inst_idx) {
                    total_mps_cost += rows.Cost(inst_idx, action_idx);
                    unflip_count += rows.Flip(inst_idx, action_idx);
                }
                if (total_mps_cost == 0.0) continue;
                block_front.Add(Node<Recourse>(action_idx, {total_mps_cost, unflip_count, action_idx, num_instances}));
            }
        }
    }

    Recourse::Recourse(const ParameterHandler& params): Classification(params),
    parameters(params)
    {
        std::string deny_on_features = parameters.GetStringParameter("deny-branch-on-features");
        deny_branch_on_features.resize(1000, false);
        deny_features_num = 0;
        if (!deny_on_features.empty()) {
            std::stringstream ss(deny_on_features);
            std::string token;
            while (std::getline(ss, token, ',')) {
                if (!token.empty()) {
                    if (!deny_branch_on_features[std::stoi(token)]) {
                        deny_branch_on_features[std::stoi(token)] = true;
                        deny_features_num++;
                    }
                }
            }
        }
        #ifdef _OPENMP
        const char* why = "";
        num_threads = ThreadCount(&why);
        cout << "Use OpenMP, Max Threads: " << num_threads << why << endl;
        #endif
        const char* prefetch_env = std::getenv("STREED_PREFETCH");
        prefetch_enabled = prefetch_env == nullptr || std::strcmp(prefetch_env, "0") != 0;
        const char* front_env = std::getenv("STREED_FAST_FRONT");
        fast_front = front_env == nullptr || std::strcmp(front_env, "0") != 0;
        const char* fused_env = std::getenv("STREED_FUSED_FRONTS");
        fused_fronts = fused_env == nullptr || std::strcmp(fused_env, "0") != 0;
        // Exact sums (and with them the depth-1 batches and fast fronts); STREED_EXACT=0: the old leaf path
        // (Container::Add on double sums), the reference metal_check.py compares with
        const char* exact_env = std::getenv("STREED_EXACT");
        exact_enabled = exact_env == nullptr || std::strcmp(exact_env, "0") != 0;
        prefetch_batches = 0;
        prefetched_leaves = 0;
        prefetch_duplicates = 0;
        prefetch_sums_time = 0.0;
        prefetch_chunks = 0;
        prefetch_fused_chunks = 0;
        prefetch_total_time = 0.0;
    }

    Recourse::~Recourse() {
        if (prefetch_batches > 0) {
            cout << " Depth-1 batches: " << prefetch_batches << ", " << prefetched_leaves << " leaves computed ("
                 << prefetch_duplicates << " duplicates dropped), " << std::fixed << std::setprecision(2)
                 << prefetch_sums_time << "s in the passes over the rows, " << prefetch_total_time << "s in all; "
                 << prefetch_fused_chunks << " of " << prefetch_chunks << " passes with fused fronts" << endl;
        }
    }

    int Recourse::GetStaticSolveLeafCallCount() {
        return solve_leaf_call_count;
    }

    int Recourse::GetStaticActualLeafNodesCount() {
        return actual_leaf_nodes_count;
    }

    void Recourse::IncrementActualLeafNodesCount() {
        ++actual_leaf_nodes_count;
    }

    int Recourse::GetStaticSolveLeafCacheHits() {
        return leaf_cache_hits;
    }

    double Recourse::GetStaticSolveLeafMergeTotalTime() {
        return solve_leaf_merge_time;
    }

    double Recourse::GetStaticSolveLeafTotalTime() {
        return solve_leaf_total_time.load();
    }

    RecourseSolution Recourse::GetLeafCosts(const ADataView& data, const BranchContext& context, int label) const {
        return MyGetLeafCosts(data, label);
    }

   RecourseSolution Recourse::MyGetLeafCosts(const ADataView& data, int label) const {
        const uint32_t num_instances = data.NumInstancesForLabel(NEGATIVE_LABEL);
        if (num_instances == 0) {
            return {0.0,0, label};
        }
        const std::vector<const AInstance*>& instances = data.GetInstancesForLabel(NEGATIVE_LABEL);
        #pragma GCC ivdep
        for (int i = 0; i < num_instances; i++) {
            IDs[i] = instances[i]->GetID();
        }
        std::ranges::sort(IDs.begin(), IDs.begin() + num_instances);
        double total_mps_cost = 0.0;
        uint32_t total_loss = 0;
        if (packed_cost_cache != nullptr) {
            const float* table = packed_cost_table.data();
            #ifdef _OPENMP
            #pragma omp simd reduction(+:total_mps_cost, total_loss)
            #endif
            for (int inst_idx = 0; inst_idx < num_instances; inst_idx++) {
                const uint16_t entry = packed_cost_cache[static_cast<size_t>(IDs[inst_idx]) * num_actions + label];
                total_mps_cost += PackedCost(table, entry);
                total_loss += PackedFlip(entry);
            }
            return {total_mps_cost, total_loss, label, num_instances};
        }
        auto& cache = *INST_COST_PREDICTION_CACHE;
        #ifdef _OPENMP
        #pragma omp simd reduction(+:total_mps_cost, total_loss)
        #endif
        for (int inst_idx = 0; inst_idx < num_instances; inst_idx++) {
            const auto& cache_entry = cache[IDs[inst_idx]][label];
            total_mps_cost += cache_entry.cost;
            total_loss += cache_entry.flip;
        }
        return {total_mps_cost, total_loss, label, num_instances};
    }

    size_t Recourse::GetStaticLeafCacheSize() {
        return leaf_cache.size();
    }

    double Recourse::ComputeTrainScore(const RecourseSolution& train_value) const {
        double penalized = train_value.cost + train_value.flip_failure_rate;
        return penalized;
    }

    double Recourse::ComputeTrainTestScore(const RecourseSolution& train_value) const {
        return ComputeTrainScore(train_value);
    }

    double Recourse::ComputeTestTestScore(const RecourseSolution& test_value) const {
        return ComputeTrainScore(test_value);
    }

    void Recourse::GetInstanceLeafD2Costs(const AInstance* instance, int org_label, int label, RecourseSolution& costs, int multiplier) const {}

    void Recourse::SetCostCache(const float* costs, const uint8_t* flips, uint32_t n_instances, uint32_t n_actions) {
        if (n_instances == 0 || n_actions == 0) {
            throw std::invalid_argument("Recourse::SetCostCache: empty cost-prediction cache");
        }
        total_cache_instances = n_instances;
        num_actions = n_actions;
        packed_cost_cache = nullptr;
        std::vector<uint16_t>().swap(owned_packed_cache);
        packed_cost_table.clear();
        owned_cost_cache = std::make_unique<std::vector<std::vector<CacheEntry>>>(n_instances, std::vector<CacheEntry>(n_actions));
        for (uint32_t i = 0; i < n_instances; ++i) {
            auto* row_data = (*owned_cost_cache)[i].data();
            const size_t base = static_cast<size_t>(i) * n_actions;
            for (uint32_t a = 0; a < n_actions; ++a) {
                row_data[a].cost = costs[base + a];
                row_data[a].flip = flips[base + a];
            }
        }
    }

    void Recourse::SetPackedCostCache(const uint16_t* packed, const float* table, uint32_t table_size,
                                      uint32_t n_instances, uint32_t n_actions) {
        if (n_instances == 0 || n_actions == 0 || table_size == 0) {
            throw std::invalid_argument("Recourse::SetPackedCostCache: empty cost-prediction cache");
        }
        if (table_size > 0x8000u) {
            throw std::invalid_argument("Recourse::SetPackedCostCache: " + std::to_string(table_size) + " costs do not fit a 15-bit index");
        }
        const size_t total = static_cast<size_t>(n_instances) * n_actions;
        uint32_t max_index = 0;
        #ifdef _OPENMP
        #pragma omp parallel for reduction(max:max_index) num_threads(num_threads)
        #endif
        for (size_t i = 0; i < total; ++i) {
            max_index = std::max<uint32_t>(max_index, packed[i] & 0x7FFFu);
        }
        if (max_index >= table_size) {
            throw std::invalid_argument("Recourse::SetPackedCostCache: an entry indexes cost " + std::to_string(max_index) + " of a " + std::to_string(table_size) + "-cost table");
        }
        total_cache_instances = n_instances;
        num_actions = n_actions;
        owned_cost_cache.reset();
        std::vector<uint16_t>().swap(owned_packed_cache);
        packed_cost_cache = packed;
        packed_cost_table.assign(table, table + table_size);
    }

    // prediction_cache.bin: total_cache_instances and num_actions, then per entry a float32 cost and a uint8 flip,
    // row-major. Read in chunks and packed as it is read, as cache.py's GpuCacheBuilder: an entry first holds a
    // provisional id (the order in which its cost's bit pattern was first seen) and the flip bit; the ids are renumbered
    // at the end to ranks in the table sorted by value then bit pattern. Switches to a float cache when a flip is above 1
    // or there are more distinct costs than a 15-bit index holds.
    void Recourse::LoadCostCacheFile(const std::string& path) {
        std::ifstream bin(path, std::ios::binary);
        if (!bin.is_open()) {
            throw std::runtime_error("Could not open binary cost-prediction file: " + path);
        }
        bin.read(reinterpret_cast<char*>(&total_cache_instances), sizeof(total_cache_instances));
        bin.read(reinterpret_cast<char*>(&num_actions), sizeof(num_actions));
        if (!bin.good() || total_cache_instances <= 0 || num_actions <= 0) {
            throw std::runtime_error("Invalid header in binary cost-prediction file: " + path);
        }
        cout << "   File header: " << total_cache_instances << " instances × " << num_actions << " actions" << endl;
        const size_t row_bytes = static_cast<size_t>(num_actions) * sizeof(CacheEntry);
        const uint32_t chunk_rows = static_cast<uint32_t>(
            std::clamp<size_t>((size_t(64) << 20) / row_bytes, 1, total_cache_instances));
        std::vector<char> buffer(chunk_rows * row_bytes);
        std::vector<int32_t> pos(static_cast<size_t>(chunk_rows) * num_actions);
        std::vector<uint16_t> packed(static_cast<size_t>(total_cache_instances) * num_actions);
        std::vector<uint32_t> keys;         // provisional table: cost bit patterns by first appearance
        std::vector<uint32_t> sorted_keys;  // the same keys sorted, for the lookup
        std::vector<uint16_t> sorted_ids;   // provisional id of each sorted key
        owned_cost_cache.reset();
        std::vector<uint16_t>().swap(owned_packed_cache);
        packed_cost_cache = nullptr;

        auto key_at = [&](size_t i) {
            uint32_t key;
            std::memcpy(&key, buffer.data() + i * sizeof(CacheEntry), sizeof(key));
            return key;
        };
        auto flip_at = [&](size_t i) { return static_cast<uint8_t>(buffer[i * sizeof(CacheEntry) + sizeof(float)]); };
        auto as_float = [](uint32_t key) {
            float value;
            std::memcpy(&value, &key, sizeof(value));
            return value;
        };
        // pos of the chunk's entries [0, n): the index of the entry's key in sorted_keys, -1 when it is not there yet
        auto lookup = [&](size_t n) {
            size_t n_missing = 0;
            #ifdef _OPENMP
            #pragma omp parallel for reduction(+:n_missing) num_threads(num_threads)
            #endif
            for (size_t i = 0; i < n; ++i) {
                const uint32_t key = key_at(i);
                const auto it = std::lower_bound(sorted_keys.begin(), sorted_keys.end(), key);
                const bool found = it != sorted_keys.end() && *it == key;
                pos[i] = found ? static_cast<int32_t>(it - sorted_keys.begin()) : -1;
                n_missing += !found;
            }
            return n_missing;
        };
        // decode the rows packed so far with the provisional table, then keep cost + flip
        auto to_float = [&](uint32_t rows_done, const std::string& reason) {
            owned_cost_cache = std::make_unique<std::vector<std::vector<CacheEntry>>>(total_cache_instances, std::vector<CacheEntry>(num_actions));
            #ifdef _OPENMP
            #pragma omp parallel for num_threads(num_threads)
            #endif
            for (uint32_t r = 0; r < rows_done; ++r) {
                CacheEntry* row = (*owned_cost_cache)[r].data();
                const uint16_t* src = packed.data() + static_cast<size_t>(r) * num_actions;
                for (uint32_t a = 0; a < num_actions; ++a) {
                    row[a].cost = as_float(keys[src[a] & 0x7FFFu]);
                    row[a].flip = static_cast<uint8_t>(PackedFlip(src[a]));
                }
            }
            std::vector<uint16_t>().swap(packed);
            cout << "   Not packed (" << reason << ")" << endl;
        };

        for (uint32_t row0 = 0; row0 < total_cache_instances; row0 += chunk_rows) {
            const uint32_t rows = std::min(chunk_rows, total_cache_instances - row0);
            const size_t n = static_cast<size_t>(rows) * num_actions;
            bin.read(buffer.data(), static_cast<std::streamsize>(n * sizeof(CacheEntry)));
            if (static_cast<size_t>(bin.gcount()) != n * sizeof(CacheEntry)) {
                throw std::runtime_error("Binary cost-prediction file ends inside instance row " + std::to_string(row0 + bin.gcount() / row_bytes)
                                         + " of " + std::to_string(total_cache_instances) + ": " + path);
            }
            if (owned_cost_cache == nullptr) {
                uint32_t max_flip = 0;
                #ifdef _OPENMP
                #pragma omp parallel for reduction(max:max_flip) num_threads(num_threads)
                #endif
                for (size_t i = 0; i < n; ++i) {
                    max_flip = std::max<uint32_t>(max_flip, flip_at(i));
                }
                if (max_flip > 1) {
                    to_float(row0, "flip values above 1");
                } else if (lookup(n) > 0) {
                    std::vector<uint32_t> new_keys;
                    for (size_t i = 0; i < n; ++i) {
                        if (pos[i] < 0) new_keys.push_back(key_at(i));
                    }
                    std::sort(new_keys.begin(), new_keys.end());
                    new_keys.erase(std::unique(new_keys.begin(), new_keys.end()), new_keys.end());
                    if (keys.size() + new_keys.size() > 0x8000u) {
                        to_float(row0, "more than 32768 distinct costs");
                    } else {
                        keys.insert(keys.end(), new_keys.begin(), new_keys.end());
                        std::vector<uint16_t> order(keys.size());
                        std::iota(order.begin(), order.end(), uint16_t(0));
                        std::sort(order.begin(), order.end(), [&](uint16_t x, uint16_t y) { return keys[x] < keys[y]; });
                        sorted_keys.resize(keys.size());
                        for (size_t k = 0; k < order.size(); ++k) sorted_keys[k] = keys[order[k]];
                        sorted_ids = std::move(order);
                        lookup(n);  // all of them again: the positions found before moved with the new keys
                    }
                }
            }
            if (owned_cost_cache == nullptr) {
                uint16_t* out = packed.data() + static_cast<size_t>(row0) * num_actions;
                #ifdef _OPENMP
                #pragma omp parallel for num_threads(num_threads)
                #endif
                for (size_t i = 0; i < n; ++i) {
                    out[i] = static_cast<uint16_t>(sorted_ids[pos[i]] | (flip_at(i) ? 0x8000u : 0u));
                }
            } else {
                #ifdef _OPENMP
                #pragma omp parallel for num_threads(num_threads)
                #endif
                for (uint32_t r = 0; r < rows; ++r) {
                    CacheEntry* row = (*owned_cost_cache)[row0 + r].data();
                    for (uint32_t a = 0; a < num_actions; ++a) {
                        const size_t i = static_cast<size_t>(r) * num_actions + a;
                        row[a].cost = as_float(key_at(i));
                        row[a].flip = flip_at(i);
                    }
                }
            }
        }
        if (owned_cost_cache != nullptr) return;

        // by value, then bit pattern (+0.0 before -0.0, NaN last), as cache.py; NaN tested on the bits (-ffast-math)
        auto is_nan = [](uint32_t key) { return (key & 0x7F800000u) == 0x7F800000u && (key & 0x007FFFFFu) != 0; };
        std::vector<uint16_t> order(keys.size());
        std::iota(order.begin(), order.end(), uint16_t(0));
        std::sort(order.begin(), order.end(), [&](uint16_t x, uint16_t y) {
            const bool nan_x = is_nan(keys[x]), nan_y = is_nan(keys[y]);
            if (nan_x != nan_y) return nan_y;
            if (!nan_x && as_float(keys[x]) != as_float(keys[y])) return as_float(keys[x]) < as_float(keys[y]);
            return keys[x] < keys[y];
        });
        std::vector<uint16_t> rank(keys.size());
        packed_cost_table.resize(keys.size());
        for (size_t k = 0; k < order.size(); ++k) {
            rank[order[k]] = static_cast<uint16_t>(k);
            packed_cost_table[k] = as_float(keys[order[k]]);
        }
        const size_t total = packed.size();
        #ifdef _OPENMP
        #pragma omp parallel for num_threads(num_threads)
        #endif
        for (size_t i = 0; i < total; ++i) {
            packed[i] = static_cast<uint16_t>(rank[packed[i] & 0x7FFFu] | (packed[i] & 0x8000u));
        }
        owned_packed_cache = std::move(packed);
        packed_cost_cache = owned_packed_cache.data();
        cout << "   Packed: " << packed_cost_table.size() << " distinct costs, "
             << owned_packed_cache.size() * sizeof(uint16_t) / (1024.0 * 1024.0) << " MB" << endl;
    }

    // An exact sum hi * 2^L + lo of fixed-point values, times 2^Q (scale, exact), rounded once to double (the integer
    // to double conversions round to nearest, ties to even); narrow sums have no hi part
    template <bool Wide>
    static inline double FixedSumToDouble(uint64_t hi, uint64_t lo, int L, double scale) {
        if constexpr (Wide) {
            return static_cast<double>((static_cast<unsigned __int128>(hi) << L) + lo) * scale;
        } else {
            return static_cast<double>(lo) * scale;
        }
    }

    // A leaf's exact (cost, flip) per action over its rows (the instances' packed cache rows)
    template <bool Wide>
    static auto ExactLeafSums(const uint16_t* const* rows, uint32_t n, const uint64_t* lo_of, const uint64_t* hi_of, int L,
                              double scale) {
        return [=](int a) {
            uint64_t lo = 0, hi = 0;
            uint32_t flips = 0;
            #ifdef _OPENMP
            #pragma omp simd reduction(+:lo, hi, flips)
            #endif
            for (uint32_t i = 0; i < n; ++i) {
                const uint16_t entry = rows[i][a];
                lo += lo_of[entry & 0x7FFFu];
                if constexpr (Wide) hi += hi_of[entry & 0x7FFFu];
                flips += PackedFlip(entry);
            }
            return std::pair<double, uint32_t>{FixedSumToDouble<Wide>(hi, lo, L, scale), flips};
        };
    }

    // Fixed-point form of the packed cost table (recourse-gpu's exact sums): Q = the lowest set bit over all costs,
    // V = cost / 2^Q < 2^(E - Q); n < 2^nbits instances sum below 2^(E - Q + nbits). Narrow when that fits 64 bits;
    // wide (as recourse-gpu) when E - Q <= 128 - 2 * nbits: hi = V >> L, lo = V mod 2^L with L = 64 - nbits. A leaf's
    // cost is its integer sum rounded once to double, whatever the order of the additions.
    bool Recourse::SetupExact() {
        int Q = std::numeric_limits<int>::max(), E = std::numeric_limits<int>::min();
        for (float v : packed_cost_table) {
            // on the bits: -ffast-math lets the compiler assume costs are finite and not NaN (isfinite -> true)
            const auto b = std::bit_cast<uint32_t>(v);
            if ((b & 0x7F800000u) == 0x7F800000u || ((b >> 31) != 0 && b != 0x80000000u)) {
                cout << "   Exact sums: off (negative or non-finite cost)" << endl;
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
        const bool wide = E - Q + nbits > 64;
        if (wide && E - Q > 128 - 2 * nbits) {
            cout << "   Exact sums: off (costs span " << E - Q << " bits, at most " << 128 - 2 * nbits << " fit for "
                 << total_cache_instances << " instances)" << endl;
            return false;
        }
        const int L = wide ? 64 - nbits : 64;
        const double scale = std::ldexp(1.0, Q);
        fixed_lo.assign(packed_cost_table.size(), 0);
        fixed_hi.assign(wide ? packed_cost_table.size() : 0, 0);
        for (size_t k = 0; k < packed_cost_table.size(); ++k) {
            const float v = packed_cost_table[k];
            unsigned __int128 V = 0;
            if (v != 0.0f) {
                int e;
                const double m = std::frexp(static_cast<double>(v), &e);
                const auto mant = static_cast<uint32_t>(std::ldexp(m, 24));
                const int tz = __builtin_ctz(mant); // e - 24 + tz >= Q; e - 24 alone can be below Q
                V = static_cast<unsigned __int128>(mant >> tz) << (e - 24 + tz - Q);
            }
            if (wide) {
                fixed_hi[k] = static_cast<uint64_t>(V >> L);
                fixed_lo[k] = static_cast<uint64_t>(V & ((static_cast<unsigned __int128>(1) << L) - 1));
            } else {
                fixed_lo[k] = static_cast<uint64_t>(V);
            }
            const double back = wide ? FixedSumToDouble<true>(fixed_hi[k], fixed_lo[k], L, scale)
                                     : FixedSumToDouble<false>(0, fixed_lo[k], L, scale);
            if (back != static_cast<double>(v)) {
                cout << "   Exact sums: off (fixed-point round trip failed for " << v << ")" << endl;
                return false;
            }
        }
        exact_wide = wide;
        fixed_L = L;
        fixed_scale = scale;
        cout << "   Exact sums: on (fixed point 2^" << Q << ", " << E - Q << "-bit costs, "
             << (wide ? "two 64-bit words" : "one 64-bit word") << "); depth-1 batches "
             << (prefetch_enabled ? "on" : "off (STREED_PREFETCH=0)") << ", fast fronts "
             << (fast_front ? "on" : "off (STREED_FAST_FRONT=0)") << ", fused "
             << (fused_fronts ? "when they fit" : "off (STREED_FUSED_FRONTS=0)") << endl;
        return true;
    }

    template <class CostFlipAt>
    void Recourse::BuildLeafFront(Container<Recourse>& front, const uint32_t n, CostFlipAt cost_flip_at) const {
        if (fast_front) {
            BuildParetoFront(front, n, num_actions, num_threads, cost_flip_at);
            return;
        }
        // fixed blocks of grainsize actions, each front built in action-id order, merged in block order
        const size_t num_blocks = (num_actions + grainsize - 1) / grainsize;
        std::vector<Container<Recourse>> block_fronts(num_blocks);
        #ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic, 1) num_threads(num_threads)
        #endif
        for (size_t block = 0; block < num_blocks; ++block) {
            auto& block_front = block_fronts[block];
            const int end = static_cast<int>(std::min<size_t>(num_actions, (block + 1) * grainsize));
            for (int action_idx = static_cast<int>(block * grainsize); action_idx < end; ++action_idx) {
                const auto [cost, flip] = cost_flip_at(action_idx);
                if (cost == 0.0) continue;
                block_front.Add(Node<Recourse>(action_idx, {cost, flip, action_idx, n}));
            }
        }
        for (const auto& block_front : block_fronts) {
            front.Add(block_front);
        }
    }

    void Recourse::InformTrainData(const ADataView& train_data, const DataSummary& train_summary) {
        if (packed_cost_cache != nullptr) {
            cout << "\n Using in-memory packed cost-prediction cache: " << total_cache_instances << " instances × " << num_actions
                 << " actions, " << packed_cost_table.size() << " distinct costs" << endl;
        } else if (owned_cost_cache == nullptr) {
            std::string data_file_path = parameters.GetStringParameter("file");
            std::string cost_prediction_file = data_file_path.substr(0, data_file_path.find_last_of("/\\")) + "/prediction_cache.bin";

            cout << "\n Loading binary cost-prediction cache from file: " << cost_prediction_file << endl;
            LoadCostCacheFile(cost_prediction_file);
        } else {
            cout << "\n Using in-memory cost-prediction cache: " << total_cache_instances << " instances × " << num_actions << " actions" << endl;
        }
        // TODO large datasets entries -> long
        cout << "   Cache Size : " << total_cache_instances * num_actions << " entries" << endl;
        cout << "   Train data : " << train_data.Size() << " instances" << endl;
        cout << "   Test data  : " << total_cache_instances - train_data.Size() << " instances" << endl;
        cout << "   Features   : " << train_data.NumFeatures() << " (deny branch on " << deny_features_num << ")" << endl;
        cout << "   Actions available: " << num_actions << endl;
        auto* inst_cache = owned_cost_cache.get();
        INST_COST_PREDICTION_CACHE = inst_cache;
        exact = packed_cost_cache != nullptr && exact_enabled && SetupExact();
        if (packed_cost_cache != nullptr && !exact_enabled) {
            cout << "   Exact sums: off (STREED_EXACT=0); no depth-1 batches, leaf fronts by Container::Add" << endl;
        }

        IDs.resize(total_cache_instances);

        grainsize = std::max(64, static_cast<int>(num_actions / (num_threads * 2)));
        int max_depth = parameters.GetIntegerParameter("max-depth");
        if (max_depth == 2) {
            leaf_cache.reserve(50000);
        } else if (max_depth == 3) {
            leaf_cache.reserve(1000000);
        } else if (max_depth == 4) {
            leaf_cache.reserve(5000000);
        }
    }

    void Recourse::InformTestData(const ADataView& test_data, const DataSummary& test_summary) { }

    std::shared_ptr<Container<Recourse>> Recourse::SolveLeafNode(const ADataView& data, const BranchContext& branch_context) const {
        auto start = std::chrono::steady_clock::now();
        ++solve_leaf_call_count;
        const uint32_t num_instances = data.NumInstancesForLabel(NEGATIVE_LABEL);
        const std::vector<const AInstance*>& instances = data.GetInstancesForLabel(NEGATIVE_LABEL);
        auto container = std::make_shared<Container<Recourse>>();
        if (num_instances == 0) {
            return container;
        }
        for (uint32_t i = 0; i < num_instances; i++) {
            IDs[i] = instances[i]->GetID();
        }
        LeafKey key = LeafKeyOf(IDs.data(), num_instances);
        auto it = leaf_cache.find(key);
        if (it != leaf_cache.end()) {
            leaf_cache_hits++;
            return it->second;  // Cache hit - return early
        }
        if (exact) {
            packed_row_ptrs.resize(num_instances);
            for (uint32_t i = 0; i < num_instances; ++i) {
                packed_row_ptrs[i] = packed_cost_cache + static_cast<size_t>(IDs[i]) * num_actions;
            }
            const uint16_t* const* rows = packed_row_ptrs.data();
            if (exact_wide) {
                BuildLeafFront(*container, num_instances,
                               ExactLeafSums<true>(rows, num_instances, fixed_lo.data(), fixed_hi.data(), fixed_L, fixed_scale));
            } else {
                BuildLeafFront(*container, num_instances,
                               ExactLeafSums<false>(rows, num_instances, fixed_lo.data(), nullptr, fixed_L, fixed_scale));
            }
        } else {
            const size_t num_blocks = (num_actions + grainsize - 1) / grainsize;
            std::vector<Container<Recourse>> block_fronts(num_blocks);
            if (packed_cost_cache != nullptr) {
                packed_row_ptrs.resize(num_instances);
                for (int i = 0; i < num_instances; ++i) {
                    packed_row_ptrs[i] = packed_cost_cache + static_cast<size_t>(IDs[i]) * num_actions;
                }
                SolveLeafBlocks(PackedRows{packed_row_ptrs.data(), packed_cost_table.data()}, num_instances, num_actions, block_fronts);
            } else {
                auto& __restrict inst_cache = *INST_COST_PREDICTION_CACHE;
                row_ptrs.resize(num_instances);
                for (int i = 0; i < num_instances; ++i) {
                    row_ptrs[i] = inst_cache[IDs[i]].data();
                }
                SolveLeafBlocks(FloatRows{row_ptrs.data()}, num_instances, num_actions, block_fronts);
            }
            // merging the block fronts in block order gives the same front, ties and solution order as adding every
            // action serially in action-id order, independent of thread scheduling
            for (const auto& block_front : block_fronts) {
                container->Add(block_front);
            }
        }
        
        // Keep only best 200 Pareto-optimal solutions
        // Select solutions evenly distributed across the Pareto front
        // constexpr size_t MAX_SOLUTIONS = 200;
        // if (container->Size() > MAX_SOLUTIONS) {
        //     auto& solutions = container->GetMutableSolutions();
        //     // Sort by cost to get ordered Pareto front
        //     std::sort(solutions.begin(), solutions.end(),
        //         [](const Node<Recourse>& a, const Node<Recourse>& b) {
        //             if (a.solution.cost != b.solution.cost) return a.solution.cost < b.solution.cost;
        //             return a.solution.flip_failure_rate < b.solution.flip_failure_rate;
        //         });
        //
        //     // Select evenly spaced solutions from the Pareto front
        //     std::vector<Node<Recourse>> selected;
        //     selected.reserve(MAX_SOLUTIONS);
        //     double step = static_cast<double>(solutions.size()) / MAX_SOLUTIONS;
        //     for (size_t i = 0; i < MAX_SOLUTIONS; ++i) {
        //         size_t idx = static_cast<size_t>(i * step);
        //         selected.push_back(solutions[idx]);
        //     }
        //     solutions = std::move(selected);
        // }
        leaf_cache.emplace(std::move(key), container);
        solve_leaf_total_time += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        return container;
    }

    template <bool Wide, class TileDone>
    void Recourse::SplitPass(const uint32_t n, const uint32_t* bits, const uint32_t words, const uint32_t k0,
                             const uint32_t nk, TileDone tile_done) const {
        const size_t na = num_actions;
        const size_t blocks = (na + kSplitTile - 1) / kSplitTile;
        const uint64_t* lo_of = fixed_lo.data();
        const uint64_t* hi_of = fixed_hi.data();
        const uint32_t w0 = k0 / 32, w1 = (k0 + nk + 31) / 32;  // k0 is a multiple of 32
        const uint32_t last_bits = (k0 + nk) % 32;
        // the tile: the sums of every feature of the batch for it within kSplitL1Bytes (12 or, wide, 20 bytes each)
        const size_t entry_bytes = Wide ? 20 : 12;
        uint32_t tile = kSplitTile;
        while (tile > kSplitMinTile && static_cast<size_t>(nk) * tile * entry_bytes > kSplitL1Bytes) tile /= 2;
        #ifdef _OPENMP
        #pragma omp parallel num_threads(num_threads)
        #endif
        {
            // per thread: the sums of a tile of actions for every feature of the batch (features `tile` apart), and
            // the decoded row
            std::vector<uint64_t> side_lo(static_cast<size_t>(nk) * tile);
            std::vector<uint64_t> side_hi(Wide ? static_cast<size_t>(nk) * tile : 0);
            std::vector<uint32_t> side_flip(static_cast<size_t>(nk) * tile);
            uint64_t total_lo[kSplitTile], total_hi[kSplitTile], lo[kSplitTile], hi[kSplitTile];
            uint32_t total_flip[kSplitTile], flip[kSplitTile];
            #ifdef _OPENMP
            const auto thread = static_cast<size_t>(omp_get_thread_num());
            #pragma omp for schedule(dynamic, 1)
            #else
            const size_t thread = 0;
            #endif
            for (size_t b = 0; b < blocks; ++b) {
                // the tiles of a block in order: a row's cache lines that a tile shares with the next one are still
                // in this thread's cache
                const size_t block_end = std::min(na, (b + 1) * kSplitTile);
                for (size_t a0 = b * kSplitTile; a0 < block_end; a0 += tile) {
                    const auto len = static_cast<uint32_t>(std::min<size_t>(tile, block_end - a0));
                    std::fill(side_lo.begin(), side_lo.end(), 0);
                    std::fill(side_hi.begin(), side_hi.end(), 0);
                    std::fill(side_flip.begin(), side_flip.end(), 0);
                    std::fill_n(total_lo, len, 0);
                    std::fill_n(total_hi, len, 0);
                    std::fill_n(total_flip, len, 0);
                    for (uint32_t i = 0; i < n; ++i) {
                        const uint16_t* row = packed_cost_cache + static_cast<size_t>(IDs[i]) * na + a0;
                        for (uint32_t j = 0; j < len; ++j) {
                            const uint16_t entry = row[j];
                            lo[j] = lo_of[entry & 0x7FFFu];
                            if constexpr (Wide) hi[j] = hi_of[entry & 0x7FFFu];
                            flip[j] = PackedFlip(entry);
                            total_lo[j] += lo[j];
                            if constexpr (Wide) total_hi[j] += hi[j];
                            total_flip[j] += flip[j];
                        }
                        // the features whose bit is set on instance i: add the row to their accumulated side
                        const uint32_t* bw = bits + static_cast<size_t>(i) * words;
                        for (uint32_t w = w0; w < w1; ++w) {
                            uint32_t m = bw[w];
                            if (w == w1 - 1 && last_bits != 0) m &= (1u << last_bits) - 1;
                            while (m != 0) {
                                const uint32_t k = w * 32 + static_cast<uint32_t>(__builtin_ctz(m)) - k0;
                                m &= m - 1;
                                uint64_t* sl = side_lo.data() + static_cast<size_t>(k) * tile;
                                uint32_t* sf = side_flip.data() + static_cast<size_t>(k) * tile;
                                for (uint32_t j = 0; j < len; ++j) {
                                    sl[j] += lo[j];
                                    sf[j] += flip[j];
                                }
                                if constexpr (Wide) {
                                    uint64_t* sh = side_hi.data() + static_cast<size_t>(k) * tile;
                                    for (uint32_t j = 0; j < len; ++j) sh[j] += hi[j];
                                }
                            }
                        }
                    }
                    tile_done(thread, a0, len, tile, side_lo.data(), side_hi.data(), side_flip.data(), total_lo,
                              total_hi, total_flip);
                }
            }
        }
    }

    void Recourse::PrefetchDepthOneLeaves(const ADataView& data, const std::vector<int>& features,
                                          const int min_leaf_node_size) const {
        if (!exact || !prefetch_enabled || features.empty()) {
            return;
        }
        const auto start = std::chrono::steady_clock::now();
        // The leaf instances (label 1) in ascending id order, so each child's ids and key are those SolveLeafNode builds
        const std::vector<const AInstance*>& neg = data.GetInstancesForLabel(NEGATIVE_LABEL);
        const auto n = static_cast<uint32_t>(neg.size());
        if (n == 0) {
            return;
        }
        for (uint32_t i = 0; i < n; ++i) {
            IDs[i] = static_cast<uint32_t>(neg[i]->GetID());
        }
        runtime_assert(std::is_sorted(IDs.begin(), IDs.begin() + n));
        // As recourse_gpu.cpp: the features whose split meets the minimum leaf size and has a child not in the leaf
        // cache; children [2k] without and [2k + 1] with selected feature k
        struct Child { uint32_t n; size_t key; bool needed; };
        std::vector<int> selected;
        std::vector<Child> children;
        std::vector<uint32_t> child_ids;
        child_ids.reserve(n);
        const int data_size = data.Size();
        for (int f : features) {
            int present = 0;  // all labels, for the minimum leaf size (as SatisfiesMinimumLeafNodeSize on the split)
            for (int k = 0; k < data.NumLabels(); ++k) {
                for (const AInstance* instance : data.GetInstancesForLabel(k)) {
                    present += instance->IsFeaturePresent(f);
                }
            }
            if (present < min_leaf_node_size || data_size - present < min_leaf_node_size) {
                continue;
            }
            Child side[2];
            for (int s = 0; s < 2; ++s) {
                child_ids.clear();
                for (const AInstance* instance : neg) {
                    if (instance->IsFeaturePresent(f) == (s == 1)) {
                        child_ids.push_back(static_cast<uint32_t>(instance->GetID()));
                    }
                }
                side[s].n = static_cast<uint32_t>(child_ids.size());
                side[s].key = LeafKeyOf(child_ids.data(), side[s].n);
                side[s].needed = side[s].n > 0 && leaf_cache.find(side[s].key) == leaf_cache.end();
            }
            if (!side[0].needed && !side[1].needed) {
                continue;
            }
            selected.push_back(f);
            children.push_back(side[0]);
            children.push_back(side[1]);
        }
        if (selected.empty()) {
            return;
        }
        const auto nsel = static_cast<uint32_t>(selected.size());
        const uint32_t words = (nsel + 31) / 32;
        // SplitSums accumulates the smaller side of each feature (the bit set on it): the side with the feature when it
        // is on at most half the instances, else the side without (complemented); the other side is the total minus it
        std::vector<bool> complemented(nsel);
        for (uint32_t k = 0; k < nsel; ++k) {
            complemented[k] = 2 * children[2 * k + 1].n > n;
        }
        std::vector<uint32_t> bits(static_cast<size_t>(n) * words, 0);
        for (uint32_t i = 0; i < n; ++i) {
            for (uint32_t k = 0; k < nsel; ++k) {
                if (neg[i]->IsFeaturePresent(selected[k]) != complemented[k]) {
                    bits[static_cast<size_t>(i) * words + k / 32] |= 1u << (k % 32);
                }
            }
        }
        // features per pass: the output arrays within kSplitBytes (12 or, wide, 20 bytes per feature and action), a
        // multiple of 32 (whole bit words)
        const size_t entry_bytes = exact_wide ? 20 : 12;
        const auto chunk = static_cast<uint32_t>(std::max<size_t>(
            32, std::min<size_t>(512, kSplitBytes / (entry_bytes * static_cast<size_t>(num_actions))) / 32 * 32));
        const double scale = fixed_scale;
        const int L = fixed_L;
        const bool wide = exact_wide;
        const size_t na = num_actions;
        const int threads = std::max(1, num_threads);
        std::vector<double> bucket_cost;
        std::vector<int> bucket_action;
        for (uint32_t k0 = 0; k0 < nsel; k0 += chunk) {
            const uint32_t nk = std::min(chunk, nsel - k0);
            std::vector<uint32_t> needed;
            for (uint32_t c = 2 * k0; c < 2 * (k0 + nk); ++c) {
                if (children[c].needed) needed.push_back(c);
            }
            // a child's sums are those of its feature's accumulated side, or the node total minus them (exact,
            // integers: each part of the other side is the total's part minus the accumulated one)
            const auto accumulated = [&](uint32_t c) { return (c % 2 == 1) != complemented[c / 2]; };
            std::vector<std::shared_ptr<Container<Recourse>>> fronts(needed.size());
            // fused: the children's flip buckets (BuildParetoFront's), every thread its own set, arena entries apart
            std::vector<size_t> offset(needed.size());
            size_t arena = 0;
            for (size_t j = 0; j < needed.size(); ++j) {
                offset[j] = arena;
                arena += static_cast<size_t>(children[needed[j]].n) + 1;
            }
            const bool fused = fast_front && fused_fronts
                && static_cast<size_t>(threads) * arena * (sizeof(double) + sizeof(int)) <= kFusedBucketBytes;
            const auto start_sums = std::chrono::steady_clock::now();
            ++prefetch_chunks;
            prefetch_fused_chunks += fused;
            if (fused) {
                bucket_cost.assign(static_cast<size_t>(threads) * arena, 0.0);  // empty: action -1
                bucket_action.assign(static_cast<size_t>(threads) * arena, -1);
                const auto fill_buckets = [&](auto wide_tag) {
                    constexpr bool W = decltype(wide_tag)::value;
                    return [&](size_t thread, size_t a0, uint32_t len, uint32_t stride, const uint64_t* side_lo,
                               const uint64_t* side_hi, const uint32_t* side_flip, const uint64_t* total_lo,
                               const uint64_t* total_hi, const uint32_t* total_flip) {
                        double* cost_t = bucket_cost.data() + thread * arena;
                        int* action_t = bucket_action.data() + thread * arena;
                        for (size_t j = 0; j < needed.size(); ++j) {
                            const size_t k = needed[j] / 2 - k0;
                            const bool acc = accumulated(needed[j]);
                            const uint64_t* sl = side_lo + k * stride;
                            const uint64_t* sh = W ? side_hi + k * stride : nullptr;
                            const uint32_t* sf = side_flip + k * stride;
                            double* bc = cost_t + offset[j];
                            int* ba = action_t + offset[j];
                            for (uint32_t i = 0; i < len; ++i) {
                                const uint64_t lo = acc ? sl[i] : total_lo[i] - sl[i];
                                uint64_t hi = 0;
                                if constexpr (W) hi = acc ? sh[i] : total_hi[i] - sh[i];
                                const uint32_t f = acc ? sf[i] : total_flip[i] - sf[i];
                                KeepCheapest(bc, ba, static_cast<int>(a0 + i), FixedSumToDouble<W>(hi, lo, L, scale), f);
                            }
                        }
                    };
                };
                if (wide) {
                    SplitPass<true>(n, bits.data(), words, k0, nk, fill_buckets(std::true_type{}));
                } else {
                    SplitPass<false>(n, bits.data(), words, k0, nk, fill_buckets(std::false_type{}));
                }
                prefetch_sums_time += std::chrono::duration<double>(std::chrono::steady_clock::now() - start_sums).count();
                #ifdef _OPENMP
                #pragma omp parallel for schedule(dynamic, 1) num_threads(num_threads)
                #endif
                for (size_t j = 0; j < needed.size(); ++j) {
                    fronts[j] = std::make_shared<Container<Recourse>>();
                    ParetoFrontFromBuckets(*fronts[j], children[needed[j]].n, threads, bucket_cost.data() + offset[j],
                                           bucket_action.data() + offset[j], arena);
                }
            } else {
                // the sums written out (split_*, node_*), the fronts built from them after the pass
                split_lo.resize(static_cast<size_t>(nk) * na);
                split_hi.resize(wide ? static_cast<size_t>(nk) * na : 0);
                split_flip.resize(static_cast<size_t>(nk) * na);
                node_lo.resize(na);
                node_hi.resize(wide ? na : 0);
                node_flip.resize(na);
                const auto copy_out = [&](auto wide_tag) {
                    constexpr bool W = decltype(wide_tag)::value;
                    return [&](size_t, size_t a0, uint32_t len, uint32_t stride, const uint64_t* side_lo,
                               const uint64_t* side_hi, const uint32_t* side_flip, const uint64_t* total_lo,
                               const uint64_t* total_hi, const uint32_t* total_flip) {
                        for (uint32_t k = 0; k < nk; ++k) {
                            const size_t src = static_cast<size_t>(k) * stride, dst = k * na + a0;
                            std::copy_n(side_lo + src, len, split_lo.data() + dst);
                            if constexpr (W) std::copy_n(side_hi + src, len, split_hi.data() + dst);
                            std::copy_n(side_flip + src, len, split_flip.data() + dst);
                        }
                        std::copy_n(total_lo, len, node_lo.data() + a0);
                        if constexpr (W) std::copy_n(total_hi, len, node_hi.data() + a0);
                        std::copy_n(total_flip, len, node_flip.data() + a0);
                    };
                };
                if (wide) {
                    SplitPass<true>(n, bits.data(), words, k0, nk, copy_out(std::true_type{}));
                } else {
                    SplitPass<false>(n, bits.data(), words, k0, nk, copy_out(std::false_type{}));
                }
                prefetch_sums_time += std::chrono::duration<double>(std::chrono::steady_clock::now() - start_sums).count();
                const uint64_t* total_lo = node_lo.data();
                const uint64_t* total_hi = node_hi.data();
                const uint32_t* total_flip = node_flip.data();
                const auto child_at = [&](uint32_t c) {
                    const size_t base = static_cast<size_t>(c / 2 - k0) * na;
                    const uint64_t* side_lo = split_lo.data() + base;
                    const uint64_t* side_hi = wide ? split_hi.data() + base : nullptr;
                    const uint32_t* side_flip = split_flip.data() + base;
                    const bool acc = accumulated(c);
                    return [=](int a) {
                        uint64_t lo = side_lo[a], hi = wide ? side_hi[a] : 0;
                        uint32_t flip = side_flip[a];
                        if (!acc) {
                            lo = total_lo[a] - lo;
                            if (wide) hi = total_hi[a] - hi;
                            flip = total_flip[a] - flip;
                        }
                        const double cost = wide ? FixedSumToDouble<true>(hi, lo, L, scale) : FixedSumToDouble<false>(0, lo, L, scale);
                        return std::pair<double, uint32_t>{cost, flip};
                    };
                };
                if (fast_front) {
                    // one child per thread: a front of ~100k actions is too short to split across threads
                    #ifdef _OPENMP
                    #pragma omp parallel for schedule(dynamic, 1) num_threads(num_threads)
                    #endif
                    for (size_t j = 0; j < needed.size(); ++j) {
                        fronts[j] = std::make_shared<Container<Recourse>>();
                        BuildParetoFront(*fronts[j], children[needed[j]].n, num_actions, 1, child_at(needed[j]));
                    }
                } else {
                    for (size_t j = 0; j < needed.size(); ++j) {
                        fronts[j] = std::make_shared<Container<Recourse>>();
                        BuildLeafFront(*fronts[j], children[needed[j]].n, child_at(needed[j]));
                    }
                }
            }
            for (size_t j = 0; j < needed.size(); ++j) {
                if (!leaf_cache.emplace(children[needed[j]].key, fronts[j]).second) ++prefetch_duplicates;
                ++prefetched_leaves;
            }
        }
        ++prefetch_batches;
        const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        prefetch_total_time += elapsed;
        solve_leaf_total_time += elapsed;
    }

    bool Recourse::MayBranchOnFeature(int feature) const {
        return !deny_branch_on_features[feature];
        //return true;
    }

    void Recourse::PrintLeafCacheHitDistribution() {
        if (leaf_cache_hit_counts.empty()) {
            std::cout << "No cache hits recorded." << std::endl;
            return;
        }

        std::map<size_t, size_t> distribution;  // hits -> count of entries with that many hits
        size_t max_hits = 0;

        for (const auto& [key, hits] : leaf_cache_hit_counts) {
            distribution[hits]++;
            max_hits = std::max(max_hits, hits);
        }

        std::cout << "\n=== Leaf Cache Hit Distribution ===" << std::endl;
        std::cout << "Entries with hits:" << std::endl;
        for (const auto& [hits, count] : distribution) {
            std::cout << "  " << hits << " hit(s): " << count << " entries" << std::endl;
        }
        std::cout << "Max hits on single entry: " << max_hits << std::endl;
        std::cout << "Entries never re-hit: " << (leaf_cache.size() - leaf_cache_hit_counts.size()) << std::endl;
    }

    void Recourse::ClearLeafCache() {
        leaf_cache.clear();
        leaf_cache_hits = 0;
        leaf_cache_misses = 0;
        leaf_cache_hit_counts.clear();
    }

    std::shared_ptr<Container<Recourse>> Recourse::ComputeLowerBound(const ADataView& data, const Branch& branch, int depth, int num_nodes) const {
        // Simple lower bound: For any tree, the best possible solution is at least
        // the minimum cost achievable if we could assign the optimal action to each instance
        // independently (ignoring tree structure constraints).
        
        auto lb = std::make_shared<Container<Recourse>>();
        
        if (data.Size() == 0) {
            lb->Add(Node<Recourse>(RecourseSolution{0.0, 0, -1, 0}));
            return lb;
        }

        // For each instance, find the minimum cost action
        double total_min_cost = 0.0;
        uint32_t total_min_flips = 0;

        const std::vector<const AInstance*>& instances = data.GetInstancesForLabel(NEGATIVE_LABEL);
        for (int i = 0; i < instances.size(); i++) {
            const auto* instance = instances[i];
            int instance_id = instance->GetID();
            
            if (static_cast<uint32_t>(instance_id) >= total_cache_instances) {
                continue;
            }

            // Find minimum cost action for this instance
            double min_cost = std::numeric_limits<double>::max();
            uint32_t min_flip = std::numeric_limits<uint32_t>::max();
            auto keep_min = [&](double cost, uint32_t flip) {
                if (cost < min_cost || (cost == min_cost && flip < min_flip)) {
                    min_cost = cost;
                    min_flip = flip;
                }
            };
            if (packed_cost_cache != nullptr) {
                const uint16_t* row = packed_cost_cache + static_cast<size_t>(instance_id) * num_actions;
                for (uint32_t a = 0; a < num_actions; ++a) {
                    keep_min(PackedCost(packed_cost_table.data(), row[a]), PackedFlip(row[a]));
                }
            } else {
                for (const auto& entry : (*INST_COST_PREDICTION_CACHE)[instance_id]) {
                    keep_min(entry.cost, entry.flip);
                }
            }
            
            if (min_cost < std::numeric_limits<double>::max()) {
                total_min_cost += min_cost;
                total_min_flips += min_flip;
            }
        }

        lb->Add(Node<Recourse>(RecourseSolution{total_min_cost, total_min_flips, -1, static_cast<uint32_t>(data.Size())}));
        return lb;
    }
}
