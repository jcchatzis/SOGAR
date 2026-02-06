#include "tasks/recourse.h"
#include <memory>
#include <iostream>
#include <fstream>
#include <sstream>
#include <utils/debug.h>
#include <chrono>
#include <atomic>
#include <cstdlib>
#include <ctime>
#include <iomanip>
#ifdef USE_CUDA
#include <cuda_runtime.h>
#endif
#ifndef DISABLE_TBB
#include <tbb/parallel_for.h>
#include <tbb/blocked_range.h>
#include <tbb/enumerable_thread_specific.h>
#include <tbb/global_control.h>
#include <tbb/task_arena.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif
#include <thread>

#include <algorithm>
#include <limits>
#include <vector>
#include <utility>
#include <numeric>
#include <span>
#include <limits>
#include <cmath>

using namespace std;
namespace STreeD {
    static const int NEGATIVE_LABEL = 1;
    std::unordered_map<Recourse::LeafKey, Recourse::LeafValue> Recourse::leaf_cache;
    static int solve_leaf_call_count{0};
    static std::atomic<double> solve_leaf_total_time{0.0};
    static std::atomic<double> solve_leaf_parallel_time{0.0};
    static std::atomic<double> solve_leaf_merge_time{0.0};

    static int compute_lb_call_count{0};
    static std::atomic<double> compute_lb_total_time{0.0};

    static uint32_t deny_features_num = 0;
    static size_t leaf_cache_hits = 0;
    static size_t leaf_cache_misses = 0;
    static std::unordered_map<uint64_t, size_t> leaf_cache_hit_counts;
    #ifndef DISABLE_TBB
    static tbb::affinity_partitioner ap;
    static int tbb_threads = tbb::this_task_arena::max_concurrency();
    static size_t grainsize = 256;
    static tbb::task_arena arena;
    #endif

    #ifdef USE_CUDA
    static uint32_t blocks;
    static uint32_t threads_per_block;
    #endif

    Recourse::Recourse(const ParameterHandler& params): Classification(params),
    parameters(params)
    {
        std::string deny_on_features = parameters.GetStringParameter("deny-branch-on-features");
        deny_branch_on_features.resize(1000, false);
        if (!deny_on_features.empty()) {
            std::stringstream ss(deny_on_features);
            std::string token;
            while (std::getline(ss, token, ',')) {
                if (!token.empty()) {
                    deny_branch_on_features[std::stoi(token)] = true;
                    deny_features_num++;
                }
            }
        }
        #ifndef DISABLE_TBB
        const char* tbb_threads_env = std::getenv("TBB_NUM_THREADS");
        int requested_threads = tbb_threads_env ? std::atoi(tbb_threads_env) : 0;
        int actual_threads = tbb::this_task_arena::max_concurrency();
        tbb_threads = requested_threads == 0 ? actual_threads : requested_threads;
        tbb::global_control global_limit(tbb::global_control::max_allowed_parallelism, tbb_threads);
        tbb::task_arena::constraints my_constraints;
        my_constraints.set_max_concurrency(tbb_threads);
        arena.initialize(my_constraints);
        cout << "Use oneTBB, Max Threads: " << tbb_threads;
        cout << endl;
        #endif
        #ifdef _OPENMP
        cout << "OPENMP enabled" << endl;
        #endif
    }
    
#ifdef USE_CUDA
    Recourse::~Recourse() {
        FreeCudaCache();
    }

    void Recourse::FreeCudaCache() {
        if (d_instance_ids != nullptr) { cudaFree(d_instance_ids); d_instance_ids = nullptr; }
        if (h_instance_ids_pinned) { cudaFreeHost(h_instance_ids_pinned); h_instance_ids_pinned = nullptr; }
        if (d_cost_flip) { cudaFree(d_cost_flip); d_cost_flip = nullptr; }
        if (d_cost_flip_fp32) { cudaFree(d_cost_flip_fp32); d_cost_flip_fp32 = nullptr; }
        if (d_cost_flip_cache_entry) { cudaFree(d_cost_flip_cache_entry); d_cost_flip_cache_entry = nullptr; }
        if (d_action_cost_flip_fp32) { cudaFree(d_action_cost_flip_fp32); d_action_cost_flip_fp32 = nullptr; }
        if (d_action_cost_flip_dbl) { cudaFree(d_action_cost_flip_dbl); d_action_cost_flip_dbl = nullptr; }
        if (h_action_cost_flip_fp32) { cudaFreeHost(h_action_cost_flip_fp32); h_action_cost_flip_fp32 = nullptr; }
        if (h_action_cost_flip_dbl) { cudaFreeHost(h_action_cost_flip_dbl); h_action_cost_flip_dbl = nullptr; }
        if (d_action_cost_flip) { cudaFree(d_action_cost_flip); d_action_cost_flip = nullptr; }
        if (h_action_cost_flip) { cudaFreeHost(h_action_cost_flip); h_action_cost_flip = nullptr; }
        cudaStreamDestroy(persistent_stream);
    }
#endif

#ifdef USE_METAL
    Recourse::~Recourse() {
        FreeMetalCache();
    }

    void Recourse::FreeMetalCache() {
        if (metal_ctx != nullptr) {
            streed_metal_destroy(metal_ctx);
            metal_ctx = nullptr;
        }
    }
#endif
    
    int Recourse::GetStaticSolveLeafCallCount() {
        return solve_leaf_call_count;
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

    void Recourse::InformTrainData(const ADataView& train_data, const DataSummary& train_summary) {
        std::string data_file_path = parameters.GetStringParameter("file");
        std::string cost_prediction_file = data_file_path.substr(0, data_file_path.find_last_of("/\\")) + "/prediction_cache.bin";

        cout << "\n Loading binary cost-prediction cache from file: " << cost_prediction_file << endl;
        std::ifstream bin(cost_prediction_file, std::ios::binary);
        if (!bin.is_open()) {
            cerr << " Error: Could not open binary cost-prediction file: " << cost_prediction_file << endl;
            exit(1);
        }
        bin.read(reinterpret_cast<char*>(&total_cache_instances), sizeof(total_cache_instances));
        bin.read(reinterpret_cast<char*>(&num_actions), sizeof(num_actions));
        if (!bin.good() || total_cache_instances <= 0 || num_actions <= 0) {
            cerr << " Error: Invalid header in binary cost-prediction file: " << cost_prediction_file << endl;
            exit(1);
        }
        cout << "   File header: " << total_cache_instances << " instances × " << num_actions << " actions" << endl;
        // TODO large datasets entries -> long
        cout << "   Cache Size : " << total_cache_instances * num_actions << " entries" << endl;
        cout << "   Train data : " << train_data.Size() << " instances" << endl;
        cout << "   Test data  : " << total_cache_instances - train_data.Size() << " instances" << endl;
        cout << "   Features   : " << train_data.NumFeatures() << " (deny branch on " << deny_features_num << ")" << endl;
        std::vector<std::vector<CacheEntry>>* inst_cache = new std::vector(
            total_cache_instances,
            std::vector<CacheEntry>(num_actions)
        );
        const size_t buffer_size = (static_cast<size_t>(total_cache_instances) * num_actions) * (sizeof(CacheEntry));
        if (buffer_size > static_cast<size_t>(std::numeric_limits<std::streamsize>::max())) {
            cerr << " Error: Binary cache size exceeds streamsize limit: " << buffer_size << " bytes" << endl;
            exit(1);
        }
        std::vector<char> buffer(buffer_size);
        bin.read(buffer.data(), static_cast<std::streamsize>(buffer_size));
        if (!bin.good() && !bin.eof()) {
            cerr << " Error: Failed to read binary cache data" << endl;
            exit(1);
        }
        bin.close();
        const char* ptr = buffer.data();
        for (uint32_t i = 0; i < total_cache_instances; ++i) {
            auto& row = (*inst_cache)[i];
            auto* row_data = row.data();
            for (uint32_t a = 0; a < num_actions; ++a) {
                float cost;
                std::memcpy(&cost, ptr, sizeof(float));
                ptr += sizeof(float);
                row_data[a].cost = cost;
                uint8_t loss_val;
                std::memcpy(&loss_val, ptr, sizeof(uint8_t));
                ptr += sizeof(uint8_t);
                row_data[a].flip = loss_val;
            }
        }
        cout << "   Actions available: " << num_actions << endl;
        INST_COST_PREDICTION_CACHE = inst_cache;

        IDs.resize(total_cache_instances);
        #ifdef USE_CUDA
            const uint32_t total_entries = total_cache_instances * num_actions;
            cout << "   CUDA Memory required: " << total_entries * sizeof(CacheEntry) / 1024.0 / 1024.0 << " MB" << endl;
            cout << "   Copying cache data to GPU memory..." << endl;

            CacheEntry* h_cost_flip_fp32 = new CacheEntry[total_entries];
            for (uint32_t inst = 0; inst < total_cache_instances; ++inst) {
                const size_t base = static_cast<size_t>(inst) * num_actions;
                const auto& src_row = (*inst_cache)[inst];
                for (uint32_t act = 0; act < num_actions; ++act) {
                    const uint32_t idx = base + act;
                    const auto& entry = src_row[act];
                    h_cost_flip_fp32[idx].cost = entry.cost;
                    h_cost_flip_fp32[idx].flip = entry.flip;
                }
            }
            cudaMalloc(&d_cost_flip_cache_entry, total_entries * sizeof(CacheEntry));
            cudaMemcpy(d_cost_flip_cache_entry, h_cost_flip_fp32, total_entries * sizeof(CacheEntry), cudaMemcpyHostToDevice);
            delete[] h_cost_flip_fp32;
            cudaMalloc(&d_instance_ids, total_cache_instances * sizeof(uint32_t));
            cudaHostAlloc(&h_instance_ids_pinned, total_cache_instances * sizeof(uint32_t), cudaHostAllocDefault);
            cudaHostAlloc(&h_action_cost_flip_dbl, num_actions * sizeof(double2), cudaHostAllocMapped);
            cudaHostGetDevicePointer(&d_action_cost_flip_dbl, h_action_cost_flip_dbl, 0);
            cudaStreamCreateWithFlags(&persistent_stream, cudaStreamNonBlocking);
            threads_per_block = 256;    // tune once
            uint32_t tile_size = std::max(static_cast<uint32_t>(threads_per_block), std::max(4096u, static_cast<uint32_t>(train_data.Size() / 4)));
            cout << "Tile size " << tile_size << ", " << train_data.Size() / 4 << endl;
            set_num_actions(num_actions, total_cache_instances, tile_size);
            int device_id = 0;
            cudaGetDevice(&device_id);
            cudaDeviceProp props{};
            cudaGetDeviceProperties(&props, device_id);
            max_shared_mem_per_block = props.sharedMemPerBlock;
            printf("Max shared memory per block: %lu bytes\n", max_shared_mem_per_block);
            max_shared_mem_per_block = max_shared_mem_per_block / sizeof(uint32_t);
            blocks = 128 * 4;
            cout << "   GPU cache ready for accelerated access (blocks = " << blocks << ", threads_per_block = " << threads_per_block << ")" << endl;
        #endif

        #ifdef USE_METAL
            const uint32_t total_entries = total_cache_instances * num_actions;
            cout << "   Metal cache upload: " << (total_entries * sizeof(CacheEntry) / 1024.0 / 1024.0) << " MB (packed)" << endl;
            metal_ctx = streed_metal_create(num_actions, total_cache_instances);
            if (metal_ctx == nullptr) {
                cerr << " Error: Failed to create Metal context" << endl;
                exit(1);
            }
            std::vector<CacheEntry> flat;
            flat.resize(static_cast<size_t>(total_entries));
            for (uint32_t inst = 0; inst < total_cache_instances; ++inst) {
                const size_t base = static_cast<size_t>(inst) * num_actions;
                const auto& src_row = (*inst_cache)[inst];
                for (uint32_t act = 0; act < num_actions; ++act) {
                    flat[base + act] = src_row[act];
                }
            }
            if (!streed_metal_upload_cache(metal_ctx, flat.data(), flat.size())) {
                cerr << " Error: Failed to upload cache to Metal" << endl;
                exit(1);
            }
            cout << "   Metal cache ready for accelerated access" << endl;
        #endif
        #ifndef DISABLE_TBB
        grainsize = std::max(64, static_cast<int>(num_actions / (tbb_threads * 2)));
        #endif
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
        LeafKey key = num_instances;  // Seed with size
        auto container = std::make_shared<Container<Recourse>>();
        #ifdef DISABLE_TBB
            for (uint32_t i = 0; i < num_instances; i++) {
                IDs[i] = instances[i]->GetID();
                key ^= IDs[i] + 0x9e3779b9 + (key << 6) + (key >> 2);  // <-- HASH HERE
            }
            auto it = leaf_cache.find(key);  // <-- Uses hash key
            if (it != leaf_cache.end()) {
                leaf_cache_hits++;
                return it->second;  // Cache hit - return early
            }
            auto& __restrict inst_cache = *INST_COST_PREDICTION_CACHE;
            for (int action_idx = 0; action_idx < num_actions; ++action_idx) {
                double total_mps_cost = 0.0;
                uint32_t total_loss = 0;
                #ifdef _OPENMP
                #pragma omp simd reduction(+:total_mps_cost, total_loss)
                #endif
                for (int inst_idx = 0; inst_idx < num_instances; inst_idx++) {
                    const auto& cache_entry = inst_cache[IDs[inst_idx]][action_idx];
                    total_mps_cost += cache_entry.cost;
                    total_loss += cache_entry.flip;
                }
                if (total_mps_cost == 0.0) continue;
                const RecourseSolution solution = {total_mps_cost, total_loss, action_idx, num_instances};
                Node<Recourse> action_node(static_cast<int>(action_idx), solution);
                container->Add(action_node);
            }
        #else
            std::vector<std::shared_ptr<Container<Recourse>>> thread_paretos(tbb_threads);
            if (num_instances == 0) {
                return container;
            }
            tbb::enumerable_thread_specific<std::shared_ptr<Container<Recourse>>> tls_paretos(
                [] { return std::make_shared<Container<Recourse>>(); }
            );
            #ifdef USE_CUDA
                #pragma GCC ivdep
                for (uint32_t i = 0; i < num_instances; i++) {
					h_instance_ids_pinned[i] = instances[i]->GetID();
                    key ^= h_instance_ids_pinned[i] + 0x9e3779b9 + (key << 6) + (key >> 2);  // <-- HASH HERE
                }
                auto it = leaf_cache.find(key);  // <-- Uses hash key
                if (it != leaf_cache.end()) {
                    leaf_cache_hits++;
                    //leaf_cache_hit_counts[key]++;
                    return it->second;  // Cache hit - return early
                }
                auto start2 = std::chrono::steady_clock::now();
                cudaMemcpyAsync(d_instance_ids, h_instance_ids_pinned, num_instances * sizeof(uint32_t), cudaMemcpyHostToDevice, persistent_stream);
                launch_compute_action_costs_opt_dbl3(
                    d_cost_flip_cache_entry,
                    d_instance_ids,
                    num_instances,
                    d_action_cost_flip_dbl,
                    blocks,
                    threads_per_block,
                    persistent_stream
                );
                cudaStreamSynchronize(persistent_stream);
                solve_leaf_merge_time += std::chrono::duration<double>(std::chrono::steady_clock::now() - start2).count();
                arena.execute([&] {
                    tbb::parallel_for(
                        tbb::blocked_range<int>(0, num_actions, 64),
                        [&](const tbb::blocked_range<int>& r) {
                            auto& local_pareto = *tls_paretos.local();
                            for (int k = r.begin(); k < r.end(); ++k) {
                                const double2& entry = h_action_cost_flip_dbl[k];
                                const double cost = entry.x;
                                if (cost > 0.0) {
                                    local_pareto.Add(Node<Recourse>(k, {cost, static_cast<uint32_t>(entry.y), k, num_instances}));
                                }
                            }
                        },
                        ap
                    );
                });
            #elif defined(USE_METAL)
                #pragma GCC ivdep
                for (uint32_t i = 0; i < num_instances; i++) {
                    IDs[i] = instances[i]->GetID();
                    key ^= IDs[i] + 0x9e3779b9 + (key << 6) + (key >> 2);  // <-- HASH HERE
                }
                auto it = leaf_cache.find(key);
                if (it != leaf_cache.end()) {
                    leaf_cache_hits++;
                    return it->second;
                }
                auto start2 = std::chrono::steady_clock::now();
                if (!streed_metal_compute(metal_ctx, IDs.data(), num_instances)) {
                    cerr << " Error: Metal compute failed" << endl;
                    exit(1);
                }
                const MetalCostFlip* out = streed_metal_output_ptr(metal_ctx);
                solve_leaf_merge_time += std::chrono::duration<double>(std::chrono::steady_clock::now() - start2).count();
                arena.execute([&] {
                    tbb::parallel_for(
                        tbb::blocked_range<int>(0, num_actions, 64),
                        [&](const tbb::blocked_range<int>& r) {
                            auto& local_pareto = *tls_paretos.local();
                            for (int k = r.begin(); k < r.end(); ++k) {
                                const float cost = out[k].cost;
                                if (cost > 0.0f) {
                                    local_pareto.Add(Node<Recourse>(k, {static_cast<double>(cost), out[k].flip, k, num_instances}));
                                }
                            }
                        },
                        ap
                    );
                });
            #else
                for (uint32_t i = 0; i < num_instances; i++) {
                    IDs[i] = instances[i]->GetID();
                    key ^= IDs[i] + 0x9e3779b9 + (key << 6) + (key >> 2);  // <-- HASH HERE
                }
                auto it = leaf_cache.find(key);  // <-- Uses hash key
                if (it != leaf_cache.end()) {
                    leaf_cache_hits++;
                    return it->second;  // Cache hit - return early
                }
                auto& __restrict inst_cache = *INST_COST_PREDICTION_CACHE;
                row_ptrs.resize(num_instances);
                for (int i = 0; i < num_instances; ++i) {
                    row_ptrs[i] = inst_cache[IDs[i]].data();
                }
                arena.execute([&] {
                    tbb::parallel_for(
                        tbb::blocked_range<int>(0, num_actions, grainsize),
                        [&](const tbb::blocked_range<int>& r) {
                            auto& local_pareto = *tls_paretos.local();
                            for (int action_idx = r.begin(); action_idx < r.end(); ++action_idx) {
                                double total_mps_cost = 0.0;
                                uint32_t unflip_count = 0;
                                #ifdef _OPENMP
                                #pragma omp simd reduction(+:total_mps_cost, unflip_count)
                                #endif
                                for (uint32_t inst_idx = 0; inst_idx < num_instances; ++inst_idx) {
                                    const CacheEntry* __restrict row = row_ptrs[inst_idx];
                                    const CacheEntry &entry = row[action_idx];
                                    total_mps_cost += entry.cost;
                                    unflip_count += entry.flip;
                                }
                                if (total_mps_cost == 0.0) continue;
                                local_pareto.Add(Node<Recourse>(action_idx, {total_mps_cost, unflip_count, action_idx, num_instances}));
                            }
                        }
                    );
                });
        #endif
        for (const auto& local_pareto : tls_paretos) {
            container->Add(*local_pareto);
        }
        #endif
        leaf_cache.emplace(std::move(key), container);
        solve_leaf_total_time += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        return container;
    }

    bool Recourse::MayBranchOnFeature(int feature) const {
        return !deny_branch_on_features[feature];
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
}
