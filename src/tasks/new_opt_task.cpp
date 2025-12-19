//
// new_opt_task.cpp
// Implementation of the New Optimization Task for Actionable-Recourse optimization in STreeD
// Created by John Chatzis on 2025-07-31.
//
/*───────────────────────────────────────────────────────────────────────────
  New Optimization Task – Actionable-Recourse implementation following the plan
 ───────────────────────────────────────────────────────────────────────────*/

// ═══════════════════════════════════════════════════════════════════════════
// GPU KERNEL CONFIGURATION (Toggle here)
// ═══════════════════════════════════════════════════════════════════════════


#include "tasks/new_opt_task.h"
#include <memory>
#include <iostream>
#include <fstream>
#include <sstream>
#include <utils/debug.h>
#include <chrono>
#include <atomic>
#include <cstdlib>  // For setenv, getenv
#include <ctime>    // For time formatting
#include <iomanip>  // For put_time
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
#include <omp.h>              // for OpenMP SIMD directives
#endif
#include <thread>             // for hardware_concurrency

#include <algorithm>          // for std::sort, std::min
#include <limits>             // for std::numeric_limits
#include <vector>             // for std::vector
#include <utility>            // for std::pair
#include <numeric>
#include <span>
#include <limits>
#include <cmath>

using namespace std;
//source /opt/intel/oneapi/setvars.sh
namespace STreeD {
    // The solver merges left×right solutions, so keeping frontiers small is critical
    // CRITICAL: With max_depth=3, each split merges left×right frontiers (size×size combinations)
    // Reducing from 20 to 10 cuts merge cost by 4x (10×10=100 vs 20×20=400)
    // NOTE: MAX_PARETO_SIZE is now configurable via --max-pareto-size parameter (default: 20)
    static const int NEGATIVE_LABEL = 1;  // Instances that need recourse (TARGET LABEL, not action index)
    std::unordered_map<NewOptTask::LeafKey, NewOptTask::LeafValue> NewOptTask::leaf_cache;
    // 🔍 DEBUG: Global counters for SolveLeafNode performance tracking
    static int solve_leaf_call_count{0};
    static std::atomic<double> solve_leaf_total_time{0.0};
    static std::atomic<double> solve_leaf_parallel_time{0.0};
    static std::atomic<double> solve_leaf_merge_time{0.0};

    // 🔍 DEBUG: Global counters for ComputeLowerBound performance tracking
    static int compute_lb_call_count{0};
    static std::atomic<double> compute_lb_total_time{0.0};

    static uint32_t deny_features_num = 0;
    static size_t size_of_actions;
    static size_t leaf_cache_hits = 0;
    static size_t leaf_cache_misses = 0;
    static std::unordered_map<uint64_t, size_t> leaf_cache_hit_counts;
    #ifndef DISABLE_TBB
    // export TBB_NUM_THREADS=$(nproc)        # Use all physical cores
    // export TBB_MALLOC_USE_HUGE_PAGES=1     # Huge pages (less TLB misses)
    // export TBB_BIND_THREADS=1              # Pin threads to cores (best NUMA locality)
    // export TBB_TASK_ARENA_CONCURRENCY=0    # Auto (best)
    // NUMA
    // export TBB_ARENA_PRIORITY_MODE=2
    // export TBB_USE_PER_CORE_LOCAL_ARENA=1
    // source /opt/intel/oneapi/setvars.sh
    static tbb::affinity_partitioner ap;
    static int tbb_threads = tbb::this_task_arena::max_concurrency();
    static size_t grainsize = 256;
    static tbb::task_arena arena;
    #endif

    #ifdef USE_CUDA
    static uint32_t blocks;
    static uint32_t threads_per_block;
    #endif

    // DEBUG helper function to print RecourseSolution details
    void DebugPrintRecourseSolution(const char* label, const RecourseSolution& sol) {
        std::cout << label << " [cost:" << sol.cost 
                  << ", flip:" << sol.flip_failure_rate 
                  << ", action:" << sol.action_id 
                  << ", instances:" << sol.num_instances << "]" << std::endl;
    }

    NewOptTask::NewOptTask(const ParameterHandler& params): Classification(params),
      gamma(params.GetFloatParameter("gamma")),
      max_pareto_size(params.GetIntegerParameter("max-pareto-size")),
      parameters(params)  // Store reference to parameters
    {
        // Validate max_pareto_size: if specified (non-zero), must be at least 20
        if (max_pareto_size > 0 && max_pareto_size < 10) {
            std::cerr << "ERROR: max-pareto-size must be 0 (unlimited) or >= 10. Got: " << max_pareto_size << std::endl;
            std::cerr << "Setting max-pareto-size to minimum value: 10" << std::endl;
            max_pareto_size = 10;
        }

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
        // Check if TBB_NUM_THREADS environment variable is set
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
    // Destructor to free CUDA unified memory
    NewOptTask::~NewOptTask() {
        FreeCudaCache();
    }

    // Free CUDA cache memory
    void NewOptTask::FreeCudaCache() {
        if (d_instance_ids != nullptr) { cudaFree(d_instance_ids); d_instance_ids = nullptr; }
        if (h_instance_ids_pinned) { cudaFreeHost(h_instance_ids_pinned); h_instance_ids_pinned = nullptr; }
        if (d_cost_flip) { cudaFree(d_cost_flip); d_cost_flip = nullptr; }
        if (d_cost_flip_fp32) { cudaFree(d_cost_flip_fp32); d_cost_flip_fp32 = nullptr; }
        if (d_action_cost_flip_fp32) { cudaFree(d_action_cost_flip_fp32); d_action_cost_flip_fp32 = nullptr; }
        if (d_action_cost_flip_dbl) { cudaFree(d_action_cost_flip_dbl); d_action_cost_flip_dbl = nullptr; }
        if (h_action_cost_flip_fp32) { cudaFreeHost(h_action_cost_flip_fp32); h_action_cost_flip_fp32 = nullptr; }
        if (h_action_cost_flip_dbl) { cudaFreeHost(h_action_cost_flip_dbl); h_action_cost_flip_dbl = nullptr; }
        if (d_action_cost_flip) { cudaFree(d_action_cost_flip); d_action_cost_flip = nullptr; }
        if (h_action_cost_flip) { cudaFreeHost(h_action_cost_flip); h_action_cost_flip = nullptr; }
        cudaStreamDestroy(persistent_stream);
    }
#endif
    
    // Get current static solve_leaf_call_count value
    int NewOptTask::GetStaticSolveLeafCallCount() {
        return solve_leaf_call_count;
    }

    int NewOptTask::GetStaticSolveLeafCacheHits() {
        return leaf_cache_hits;
    }

    double NewOptTask::GetStaticSolveLeafMergeTotalTime() {
        return solve_leaf_merge_time;
    }

    // Get current static solve_leaf_total_time value
    double NewOptTask::GetStaticSolveLeafTotalTime() {
        return solve_leaf_total_time.load();
    }
    
    // 🔍 DEBUG: Print SolveLeafNode statistics
    void NewOptTask::PrintSolveLeafNodeStats() {
        double total = solve_leaf_total_time.load();
        double parallel = solve_leaf_parallel_time.load();
        double merge = solve_leaf_merge_time.load();
        double other = total - parallel - merge;
        
        double lb_total = compute_lb_total_time.load();
        
        std::cout << "\n═══════════════════════════════════════════════════════════" << std::endl;
        std::cout << "🔍 SolveLeafNode Performance Statistics" << std::endl;
        std::cout << "═══════════════════════════════════════════════════════════" << std::endl;
        std::cout << "Total calls:           " << solve_leaf_call_count << std::endl;
        std::cout << "Total time:            " << total << " seconds" << std::endl;
        
        if (solve_leaf_call_count > 0) {
            std::cout << "\nTime Breakdown:" << std::endl;
            std::cout << "  Parallel evaluation: " << parallel << "s (" 
                      << (parallel/total*100) << "%) - Avg: " 
                      << (parallel/solve_leaf_call_count*1000) << "ms/call" << std::endl;
            std::cout << "  Sequential merge:    " << merge << "s (" 
                      << (merge/total*100) << "%) - Avg: " 
                      << (merge/solve_leaf_call_count*1000) << "ms/call" << std::endl;
            std::cout << "  Other overhead:      " << other << "s (" 
                      << (other/total*100) << "%) - Avg: " 
                      << (other/solve_leaf_call_count*1000) << "ms/call" << std::endl;
            
            std::cout << "\nAverage per call:      " << (total/solve_leaf_call_count*1000) << " ms" << std::endl;
        }
        std::cout << "═══════════════════════════════════════════════════════════" << std::endl;
        
        std::cout << "\n═══════════════════════════════════════════════════════════" << std::endl;
        std::cout << "🔍 ComputeLowerBound Performance Statistics" << std::endl;
        std::cout << "═══════════════════════════════════════════════════════════" << std::endl;
        std::cout << "Total calls:           " << compute_lb_call_count << std::endl;
        std::cout << "Total time:            " << lb_total << " seconds" << std::endl;
        
        if (compute_lb_call_count > 0) {
            std::cout << "Average per call:      " << (lb_total/compute_lb_call_count*1000) << " ms" << std::endl;
        }
        
        if (solve_leaf_call_count > 0 && compute_lb_call_count > 0) {
            std::cout << "\n📊 Call Frequency Comparison:" << std::endl;
            std::cout << "  SolveLeafNode:       " << solve_leaf_call_count << " calls" << std::endl;
            std::cout << "  ComputeLowerBound:   " << compute_lb_call_count << " calls" << std::endl;
            std::cout << "  Ratio (LB/Leaf):     " << (static_cast<double>(compute_lb_call_count)/solve_leaf_call_count) << "x" << std::endl;
            std::cout << "\n💡 ComputeLowerBound is called " << (static_cast<double>(compute_lb_call_count)/solve_leaf_call_count) 
                      << "x as often as SolveLeafNode" << std::endl;
        }
        std::cout << "═══════════════════════════════════════════════════════════\n" << std::endl;
    }

    RecourseSolution NewOptTask::GetLeafCosts(const ADataView& data, const BranchContext& context, int label) const {
        return MyGetLeafCosts(data, label);
    }

    // CORE METHOD: Evaluate specific action (label = action_id) on leaf data
    // NOTE: This method is NOT called when custom_leaf = true (SolveLeafNode is used instead and called from there)
   RecourseSolution NewOptTask::MyGetLeafCosts(const ADataView& data, int label) const {
        const uint32_t num_instances = data.NumInstancesForLabel(NEGATIVE_LABEL);
        if (num_instances == 0) {
            return {0.0,0.0, label};
        }
        const std::vector<const AInstance*>& instances = data.GetInstancesForLabel(NEGATIVE_LABEL);
        #pragma GCC ivdep
        for (int i = 0; i < num_instances; i++) {
            IDs[i] = instances[i]->GetID();
        }
        std::ranges::sort(IDs.begin(), IDs.begin() + num_instances);
        double total_mps_cost = 0.0;
        double total_loss = 0.0;
        auto& cache = *INST_COST_PREDICTION_CACHE;
        #ifdef _OPENMP
        #pragma omp simd reduction(+:total_mps_cost, total_loss)
        #endif
        for (int inst_idx = 0; inst_idx < num_instances; inst_idx++) {
            const auto& cache_entry = cache[IDs[inst_idx]][label];
            total_mps_cost += cache_entry.first;
            total_loss += cache_entry.second;  // loss is now float, not prediction
        }
        return {total_mps_cost, total_loss, label, num_instances};
    }

    size_t NewOptTask::GetStaticLeafCacheSize() {
        return leaf_cache.size();
    }

    double NewOptTask::ComputeTrainScore(const RecourseSolution& train_value) const {
        // Costs are stored as raw values (not scaled), convert to double for scoring
        double penalized = train_value.cost + train_value.flip_failure_rate;
        // cout << "ComputeTrainScore: cost=" << train_value.cost / train_value.num_instances
        //  << " flip=" << train_value.flip_failure_rate / train_value.num_instances
        //  << " gamma=" << gamma
        //  << " score=" << train_value.cost / train_value.num_instances + train_value.flip_failure_rate / train_value.num_instances << endl;
        return penalized;
    }

    double NewOptTask::ComputeTrainTestScore(const RecourseSolution& train_value) const {
        return ComputeTrainScore(train_value);
    }

    double NewOptTask::ComputeTestTestScore(const RecourseSolution& test_value) const {
        return ComputeTrainScore(test_value);
    }

    // D2 solver support (if needed later)
     void NewOptTask::GetInstanceLeafD2Costs(const AInstance* instance, int org_label, int label, RecourseSolution& costs, int multiplier) const {
     }

    void NewOptTask::InformTrainData(const ADataView& train_data, const DataSummary& train_summary) {
        std::string data_file_path = parameters.GetStringParameter("file");
        std::string cost_prediction_file = data_file_path.substr(0, data_file_path.find_last_of("/\\")) + "/prediction_cache.bin";

        cout << "\n📦 Loading binary cost-prediction cache from file: " << cost_prediction_file << endl;
        std::ifstream bin(cost_prediction_file, std::ios::binary);
        if (!bin.is_open()) {
            cerr << "❌ Error: Could not open binary cost-prediction file: " << cost_prediction_file << endl;
            exit(1);
        }
        bin.read(reinterpret_cast<char*>(&total_cache_instances), sizeof(total_cache_instances));
        bin.read(reinterpret_cast<char*>(&num_actions), sizeof(num_actions));
        if (!bin.good() || total_cache_instances <= 0 || num_actions <= 0) {
            cerr << "❌ Error: Invalid header in binary cost-prediction file: " << cost_prediction_file << endl;
            exit(1);
        }
        cout << "   File header: " << total_cache_instances << " instances × " << num_actions << " actions" << endl;
        // TODO large datasets entries -> long
        cout << "   Cache Size : " << total_cache_instances * num_actions << " entries" << endl;
        cout << "   Train data : " << train_data.Size() << " instances" << endl;
        cout << "   Test data  : " << total_cache_instances - train_data.Size() << " instances" << endl;
        cout << "   Features   : " << train_data.NumFeatures() << " (deny branch on " << deny_features_num << ")" << endl;
        std::vector<std::vector<std::pair<float, float>>>* inst_cache = new std::vector(
            total_cache_instances,
            std::vector<std::pair<float, float>>(num_actions)
        );
        // std::vector<std::vector<std::pair<double, uint8_t>>>* inst_cache_fp64 = new std::vector(
        //     total_cache_instances,
        //     std::vector<std::pair<double, uint8_t>>(num_actions)
        // );
        const size_t buffer_size = (static_cast<size_t>(total_cache_instances) * num_actions) * (sizeof(float) + sizeof(float));
        if (buffer_size > static_cast<size_t>(std::numeric_limits<std::streamsize>::max())) {
            cerr << "❌ Error: Binary cache size exceeds streamsize limit: " << buffer_size << " bytes" << endl;
            exit(1);
        }
        std::vector<char> buffer(buffer_size);
        bin.read(buffer.data(), static_cast<std::streamsize>(buffer_size));
        if (!bin.good() && !bin.eof()) {
            cerr << "❌ Error: Failed to read binary cache data" << endl;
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
                row_data[a].first = cost;
                float loss_val;
                std::memcpy(&loss_val, ptr, sizeof(float));
                ptr += sizeof(float);
                row_data[a].second = loss_val;
            }
        }
        // for (uint32_t i = 0; i < total_cache_instances; ++i) {
        //     auto& row = (*inst_cache_fp64)[i];
        //     auto* row_data = row.data();
        //     for (uint32_t a = 0; a < num_actions; ++a) {
        //         double cost;
        //         std::memcpy(&cost, ptr, sizeof(double));
        //         ptr += sizeof(double);
        //         const auto prediction = static_cast<uint8_t>(*ptr);
        //         ptr += sizeof(uint8_t);
        //         row_data[a].first = cost;
        //         row_data[a].second = prediction;
        //     }
        // }
        // Keep all actions from cache (already stored in inst_cache)
        cout << "   Actions available: " << num_actions << endl;
        INST_COST_PREDICTION_CACHE = inst_cache;
        //INST_COST_PREDICTION_CACHE_FP64 = inst_cache_fp64;


        IDs.resize(total_cache_instances);
        #ifdef USE_CUDA
            const uint32_t total_entries = total_cache_instances * num_actions;
            cout << "   CUDA Memory required: " << total_entries * sizeof(uint2) / 1024.0 / 1024.0 << " MB" << endl;
            cout << "   📥 Copying cache data to GPU memory..." << endl;
            // Build fixed-point host buffer and upload to device buffer for kernel
            // uint2* h_cost_flip = new uint2[total_entries];
            // for (uint32_t inst = 0; inst < total_cache_instances; ++inst) {
            //     const size_t base = static_cast<size_t>(inst) * num_actions;
            //     const auto& src_row = (*inst_cache)[inst];
            //     for (uint32_t act = 0; act < num_actions; ++act) {
            //         const uint32_t idx = base + act;
            //         const auto& entry = src_row[act];
            //         h_cost_flip[idx].x = entry.first;
            //         h_cost_flip[idx].y = entry.second;
            //     }
            // }
            float2* h_cost_flip_fp32 = new float2[total_entries];
            for (uint32_t inst = 0; inst < total_cache_instances; ++inst) {
                const size_t base = static_cast<size_t>(inst) * num_actions;
                const auto& src_row = (*inst_cache)[inst];
                for (uint32_t act = 0; act < num_actions; ++act) {
                    const uint32_t idx = base + act;
                    const auto& entry = src_row[act];
                    h_cost_flip_fp32[idx].x = entry.first;
                    h_cost_flip_fp32[idx].y = entry.second;
                }
            }
            cudaMalloc(&d_cost_flip_fp32, total_entries * sizeof(float2));
            cudaMemcpy(d_cost_flip_fp32, h_cost_flip_fp32, total_entries * sizeof(float2), cudaMemcpyHostToDevice);
            // copy cache to gpu
            // cudaMalloc(&d_cost_flip, total_entries * sizeof(uint2));
            // cudaMemcpy(d_cost_flip, h_cost_flip, total_entries * sizeof(uint2), cudaMemcpyHostToDevice);
            // delete[] h_cost_flip;
            delete[] h_cost_flip_fp32;
            // Allocate device memory for kernel computation
            // the instances of leaf
            cudaMalloc(&d_instance_ids, total_cache_instances * sizeof(uint32_t));
            cudaHostAlloc(&h_instance_ids_pinned, total_cache_instances * sizeof(uint32_t), cudaHostAllocDefault);
            // the result (solution)
            // cudaHostAlloc(&h_action_cost_flip, num_actions * sizeof(uint2), cudaHostAllocMapped);
            // cudaHostGetDevicePointer(&d_action_cost_flip, h_action_cost_flip, 0);
            //cudaHostAlloc(&h_action_cost_flip_fp32, num_actions * sizeof(float2), cudaHostAllocMapped);
            //cudaHostGetDevicePointer(&d_action_cost_flip_fp32, h_action_cost_flip_fp32, 0);
            //cudaMalloc(&d_action_cost_flip_dbl, num_actions * sizeof(double2));

            cudaHostAlloc(&h_action_cost_flip_dbl, num_actions * sizeof(double2), cudaHostAllocMapped);
            cudaHostGetDevicePointer(&d_action_cost_flip_dbl, h_action_cost_flip_dbl, 0);
            // Create persistent stream for kernel
            cudaStreamCreateWithFlags(&persistent_stream, cudaStreamNonBlocking);
            // init global kernel variables
            uint32_t tile_size = std::max(static_cast<uint32_t>(threads_per_block), std::max(4096u, static_cast<uint32_t>(train_data.Size() / 4)));
            cout << "Tile size " << tile_size << ", " << train_data.Size() / 4 << endl;
            set_num_actions(num_actions, total_cache_instances, tile_size);
            // compute blocks for kernel
            int device_id = 0;
            cudaGetDevice(&device_id);
            cudaDeviceProp props{};
            cudaGetDeviceProperties(&props, device_id);
            max_shared_mem_per_block = props.sharedMemPerBlock;
            printf("Max shared memory per block: %lu bytes\n", max_shared_mem_per_block);
            max_shared_mem_per_block = max_shared_mem_per_block/sizeof(uint32_t);
            threads_per_block = 256;    // tune once
            blocks = compute_optimized_block_count_for_cost_kernel(threads_per_block, num_actions);
            cout << "   🎯 GPU cache ready for accelerated access (blocks = " << blocks << ", threads_per_block = " << threads_per_block << ")" << endl;
        #endif
        #ifndef DISABLE_TBB
        grainsize = std::max(64, static_cast<int>(num_actions / (tbb_threads * 2)));
        cout << "oneTBB grainsize " << grainsize << endl;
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

    void NewOptTask::InformTestData(const ADataView& test_data, const DataSummary& test_summary) { }

    // Custom leaf node solver: evaluates ALL actions and returns Pareto frontier
    std::shared_ptr<Container<NewOptTask>> NewOptTask::SolveLeafNode(const ADataView& data, const BranchContext& branch_context) const {
        auto start = std::chrono::steady_clock::now();
        ++solve_leaf_call_count;
        const uint32_t num_instances = data.NumInstancesForLabel(NEGATIVE_LABEL);
        const std::vector<const AInstance*>& instances = data.GetInstancesForLabel(NEGATIVE_LABEL);
        #pragma GCC ivdep
        for (int i = 0; i < num_instances; i++) {
            IDs[i] = instances[i]->GetID();
        }
        std::ranges::sort(IDs.begin(), IDs.begin() + num_instances);
        //int current_depth = branch_context.GetBranch().Depth();
        LeafKey key = num_instances;  // Seed with size
        for (uint32_t i = 0; i < num_instances; i++) {
            key ^= IDs[i] + 0x9e3779b9 + (key << 6) + (key >> 2);  // <-- HASH HERE
        }
        auto it = leaf_cache.find(key);  // <-- Uses hash key
        if (it != leaf_cache.end()) {
            leaf_cache_hits++;
            leaf_cache_hit_counts[key]++;
            return it->second;  // Cache hit - return early
        }
        auto container = std::make_shared<Container<NewOptTask>>();
        // if (max_pareto_size > 0) container->Reserve(max_pareto_size);
        // else container->Reserve(50);
        #ifdef DISABLE_TBB
            auto& __restrict inst_cache = *INST_COST_PREDICTION_CACHE;
            for (int action_idx = 0; action_idx < num_actions; ++action_idx) {
                double total_mps_cost = 0.0;
                double total_loss = 0.0;
                #ifdef _OPENMP
                #pragma omp simd reduction(+:total_mps_cost, total_loss)
                #endif
                for (int inst_idx = 0; inst_idx < num_instances; inst_idx++) {
                    const auto& cache_entry = inst_cache[IDs[inst_idx]][action_idx];
                    total_mps_cost += cache_entry.first;
                    total_loss += cache_entry.second;  // loss is now float
                }
                if (total_mps_cost == 0.0) continue;
                const RecourseSolution solution = {total_mps_cost, total_loss, action_idx, num_instances};
                Node<NewOptTask> action_node(static_cast<int>(action_idx), solution);
                max_pareto_size > 0 ? container->AddOrMerge(action_node, max_pareto_size) : container->Add(action_node);
            }
        #else
            std::vector<std::shared_ptr<Container<NewOptTask>>> thread_paretos(tbb_threads);
            if (num_instances == 0) {
                return container;
            }
            tbb::enumerable_thread_specific<std::shared_ptr<Container<NewOptTask>>> tls_paretos(
                [cap = max_pareto_size]() {
                    auto ptr = std::make_shared<Container<NewOptTask>>();
                    //if (cap > 0) ptr->Reserve(cap); else ptr->Reserve(50);
                    return ptr;
                }
            );
            // load in vector the instances ID
            #ifdef USE_CUDA
                #pragma GCC ivdep
                for (int i = 0; i < num_instances; ++i) h_instance_ids_pinned[i] = IDs[i];
                auto start2 = std::chrono::steady_clock::now();
                cudaMemcpyAsync(d_instance_ids, h_instance_ids_pinned, num_instances * sizeof(uint32_t), cudaMemcpyHostToDevice, persistent_stream);
                launch_compute_action_costs_opt_dbl(
                    d_cost_flip_fp32,
                    d_instance_ids,
                    num_instances,
                    d_action_cost_flip_dbl,
                    blocks,
                    threads_per_block,
                    persistent_stream
                );
                cudaStreamSynchronize(persistent_stream);
                solve_leaf_merge_time += std::chrono::duration<double>(std::chrono::steady_clock::now() - start2).count();
                // TBB processes results from pinned host memory
                arena.execute([&] {
                    tbb::parallel_for(
                        tbb::blocked_range<int>(0, num_actions, grainsize),
                        [&](const tbb::blocked_range<int>& r) {
                            auto& local_pareto = *tls_paretos.local();
                            for (int k = r.begin(); k < r.end(); ++k) {
                                const double2& entry = h_action_cost_flip_dbl[k];
                                const double cost = entry.x;
                                if (cost > 0.0) {
                                    local_pareto.Add(Node<NewOptTask>(k, {cost, entry.y, k, num_instances}));
                                }
                            }
                        },
                        ap
                    );
                });
            #else
                // CPU-only parallel loop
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
                                double unflip_count = 0;
                                #ifdef _OPENMP
                                #pragma omp simd reduction(+:total_mps_cost, unflip_count)
                                #endif
                                for (uint32_t inst_idx = 0; inst_idx < num_instances; ++inst_idx) {
                                    const CacheEntry* __restrict row = row_ptrs[inst_idx];
                                    const CacheEntry &entry = row[action_idx];
                                    //const auto& cache_entry = inst_cache[IDs[inst_idx]][action_idx];
                                    total_mps_cost += entry.first;
                                    unflip_count += entry.second;
                                }
                                if (total_mps_cost == 0.0) continue;
                                local_pareto.Add(Node<NewOptTask>(action_idx, {total_mps_cost, static_cast<double>(unflip_count), action_idx, num_instances}));
                            }
                        }
                    );
                });
        #endif
        // Merge in deterministic order
        // std::vector<std::pair<int, std::shared_ptr<Container<NewOptTask>>>> sorted_paretos;
        // //sorted_paretos.reserve(tls_paretos.size());
        // for (const auto& local_ptr : tls_paretos) {
        //     if (local_ptr && local_ptr->Size() > 0) {
        //         //Use the minimum action_id in this container as sort key
        //         // int min_action_id = std::numeric_limits<int>::max();
        //         // for (const auto& node : local_ptr->GetSolutions()) {
        //         //     min_action_id = std::min(min_action_id, node.solution.action_id);
        //         // }
        //         const auto& solutions = local_ptr->GetSolutions();
        //         // Use std::min_element instead of manual loop
        //         int min_action_id = std::min_element(
        //             solutions.begin(), solutions.end(),
        //             [](const auto& a, const auto& b) {
        //                 return a.solution.action_id < b.solution.action_id;
        //             }
        //         )->solution.action_id;
        //         sorted_paretos.emplace_back(min_action_id, local_ptr);
        //     }
        // }
        // std::sort(sorted_paretos.begin(), sorted_paretos.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        // if (max_pareto_size > 0) {
        //     // Sort by minimum action_id to ensure deterministic merge order
        //     for (const auto& [_, local_ptr] : sorted_paretos) {
        //         container->AddOrMerge(*local_ptr, max_pareto_size);
        //     }
        // } else {
        //     for (const auto& [_, local_ptr] : sorted_paretos) {
        //         container->Add(*local_ptr);
        //     }
        // }
        if (max_pareto_size > 0) {
            // Sort by minimum action_id to ensure deterministic merge order
            for (const auto& local_ptr : tls_paretos) {
                container->AddOrMerge(*local_ptr, max_pareto_size);
            }
        } else {
            for (const auto& local_ptr : tls_paretos) {
                container->Add(*local_ptr);
            }
        }
        //container->GetMutableSolutions().shrink_to_fit();
        #endif
        //if (current_depth <= 3) {
            leaf_cache.emplace(std::move(key), container);
        //}
        solve_leaf_total_time += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        return container;
    }

    bool NewOptTask::MayBranchOnFeature(int feature) const {
        return !deny_branch_on_features[feature];
    }

    void NewOptTask::PrintLeafCacheHitDistribution() {
        if (leaf_cache_hit_counts.empty()) {
            std::cout << "No cache hits recorded." << std::endl;
            return;
        }

        // Count distribution: how many entries have 1 hit, 2 hits, etc.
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

    void NewOptTask::ClearLeafCache() {
        leaf_cache.clear();
        leaf_cache_hits = 0;
        leaf_cache_misses = 0;
        leaf_cache_hit_counts.clear();
    }
} // namespace STreeD
