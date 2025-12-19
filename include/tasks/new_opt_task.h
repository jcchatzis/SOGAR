#pragma once
#include "tasks/optimization_task.h"
#include "model/container.h"
#include <sstream>
#include <cmath>
#include <optional>
#include <vector>
#include <memory>
#include <string>
#include <limits>
#include <cstdint>  // at top with other includes
#include <unordered_map>
#ifndef DISABLE_TBB
#include <tbb/parallel_for.h>
#include <tbb/blocked_range.h>
#include <tbb/enumerable_thread_specific.h>
#include <thread>             // for hardware_concurrency
#include <tbb/global_control.h>
#endif
#ifdef USE_CUDA
// Avoid pulling CUDA headers into every TU; forward-declare stream type
typedef struct CUstream_st* cudaStream_t;
struct uint2;
struct float2;
struct double2;
#endif
// Forward declare types used by CUDA prototypes
namespace STreeD { struct CostFlip;}

// CUDA support for GPU-accelerated cache
#ifdef USE_CUDA
    extern "C" void set_num_actions(uint32_t, uint32_t, uint32_t);
    extern "C" void launch_compute_action_costs_opt_dbl(
        const float2* d_cost_flip,
        const uint32_t* d_instance_ids,
        const uint32_t num_instances,
        double2* d_action_cost_flip,
        uint32_t blocks,
        uint32_t threads_per_block,
        cudaStream_t stream
    );
    extern "C" uint32_t compute_optimized_block_count_for_cost_kernel(
        uint32_t threads_per_block,
        uint32_t num_actions
    );
#endif

namespace STreeD {
    // Forward declarations for types referenced in this header
        class AInstance;
    class ParameterHandler;

    // Global epsilon tolerance for Pareto frontier reconstruction with large action spaces
    // Use float precision since cost and flip_failure_rate are float
    // Values have 4 decimal precision (0.0001), so epsilon should be at that scale
    static double RECOURSE_EPSILON = 1e-6;  // Strict tolerance for equality matching (matches 4 decimal precision)
    static double RECOURSE_DOMINANCE_EPSILON = 1e-4;  // Relaxed tolerance for dominance filtering (0.0005)

    struct alignas(8) CostFlip {
        uint32_t cost;
        uint32_t flip;
    };

    // A custom solution class for Actionable Recourse
    // tracking the cost of actions and flip failure rate
    struct LeafCostInfo {
        int action_id{ -1 };
        double cost{ 0.0 };                    // Per-instance average cost
        double flip_failure_rate{ 0.0 };       // Per-instance average flip failure rate
        uint32_t num_instances{ 0 };                // Number of instances in this leaf
    };

    // Helper function to create shared pointer for leaf costs
    inline std::shared_ptr<const std::vector<LeafCostInfo>> MakeLeafPtr(std::vector<LeafCostInfo>&& costs) {
        return std::make_shared<const std::vector<LeafCostInfo>>(std::move(costs));
    }

    struct RecourseSolution {
        double cost{ 0.0 };                // total action cost
        double flip_failure_rate{ 0.0 };   // Rate of failed label flips
        int action_id{ -1 };               // ID of the action for explainability (not used in comparisons)
        uint32_t num_instances{ 0 };            // Number of instances (for weighted aggregation)
        //float weighted_cost{ 0.0f };                // Normalized total action cost
        //float weighted_flip_failure_rate{ 0.0f };   // Rate of failed label flips
        std::shared_ptr<const std::vector<LeafCostInfo>> leaf_costs{};     // Per-leaf cost information

        // Explicit destructor to help compiler (fixes ICE on some GCC versions)
        ~RecourseSolution() = default;

        // Equality operator (with epsilon tolerance for floating point comparison)
        inline bool operator==(const RecourseSolution& other) const {
            // Use relative tolerance for better handling of different value scales
            // return std::abs(cost - other.cost) < RECOURSE_EPSILON &&
            //        std::abs(flip_failure_rate - other.flip_failure_rate) < RECOURSE_EPSILON;
            return cost == other.cost && flip_failure_rate == other.flip_failure_rate;
        }

        // Inequality operator
        inline bool operator!=(const RecourseSolution& other) const {
            return !(*this == other);
        }

        // Less than operator - prioritize lower cost, then lower flip failure rate
        bool operator<(const RecourseSolution& other) const {
            // // Compare using weighted (per-instance) values, not raw totals
            // if (std::abs(cost - other.cost) >= RECOURSE_EPSILON) {
            //     return cost < other.cost;
            // }
            // return flip_failure_rate < other.flip_failure_rate;
            if (cost != other.cost) {
                return cost < other.cost;
            }
            return flip_failure_rate < other.flip_failure_rate;
        }

        // Greater than operator
        bool operator>(const RecourseSolution& other) const {
            return other < *this;
        }

        // Less than or equal operator
        bool operator<=(const RecourseSolution& other) const {
            return !(other < *this);
        }

        // Greater than or equal operator
        bool operator>=(const RecourseSolution& other) const {
            return !(*this < other);
        }

        // Comparison with double (for framework compatibility)
        bool operator>=(double value) const {
            return cost >= value;
        }

        bool operator<(double value) const {
            return cost < value;
        }

        bool operator>(double value) const {
            return cost > value;
        }

        bool operator<=(double value) const {
            return cost <= value;
        }

        // Arithmetic operators with scalar values (for framework compatibility)
        RecourseSolution operator-(int value) const {
            return RecourseSolution{cost - value, flip_failure_rate, action_id};
        }

        RecourseSolution operator-(double value) const {
            return RecourseSolution{cost - value, flip_failure_rate, action_id};
        }

        RecourseSolution operator+(int value) const {
            return RecourseSolution{cost + value, flip_failure_rate, action_id};
        }

        RecourseSolution operator+(double value) const {
            return RecourseSolution{cost + value, flip_failure_rate, action_id};
        }

        inline const RecourseSolution& operator+=(const RecourseSolution& v2) {
            cost += v2.cost;
            flip_failure_rate += v2.flip_failure_rate;
            return *this;
        }

        inline const RecourseSolution& operator-=(const RecourseSolution& v2) {
            cost -= v2.cost;
            flip_failure_rate -= v2.flip_failure_rate;
            return *this;
        }

        inline RecourseSolution operator+(const RecourseSolution& v2) const { return RecourseSolution(*this) += v2; }
        inline RecourseSolution operator-(const RecourseSolution& v2) const { return RecourseSolution(*this) -= v2; }

        inline RecourseSolution operator*(const int multiplier) {
            return RecourseSolution({ cost * multiplier, flip_failure_rate * multiplier, action_id });
        }
    };

    class NewOptTask : public Classification {
    public:
        using SolType = RecourseSolution;
        using SolD2Type = RecourseSolution;
        using TestSolType = RecourseSolution;
        using SolLabelType = int;  // Label type for action ID

        // True if the solution values are element-wise additive.
        // This means STreeD can use its similarity lower bound.
        // False disables the similarity lower bound.
        static const bool element_additive = true;
        static const bool total_order = false; // Multi-objective optimization
        static const bool custom_leaf = true;   // Use custom leaf implementation to evaluate ALL actions
        static const bool check_unique = false;
        static const bool use_terminal = false; // Disable terminal solver to avoid CostCalculator issues
        static const bool expensive_leaf = true; // Mark as expensive since we do complex computations
        static const bool terminal_zero_costs_true_label = false;
        static constexpr int minimum_difference = 0;
        static const bool has_branching_costs = false;
        static const bool custom_lower_bound = false;  // Enable custom ComputeLowerBound method
        static constexpr int worst_label = -1;  // Invalid action ID marker for non-leaf nodes
        inline static const RecourseSolution worst = { std::numeric_limits<double>::max(), std::numeric_limits<double>::max()};
        inline static const RecourseSolution best = { };

        explicit NewOptTask(const ParameterHandler& parameters);

        // Destructor - defined in .cpp for CUDA cleanup
        #ifdef USE_CUDA
        ~NewOptTask();
        #else
        ~NewOptTask() = default;
        #endif
        #ifndef DISABLE_TBB
        std::unique_ptr<tbb::global_control> tbb_control_;
        #endif
        // Override method to initialize external components and feature statistics
        void InformTrainData(const ADataView& train_data, const DataSummary& train_summary);
        void InformTestData(const ADataView& test_data, const DataSummary& test_summary);

        // 🔍 DEBUG: Print SolveLeafNode statistics
        static void PrintSolveLeafNodeStats();

        // Get current static solve_leaf_call_count value
        static int GetStaticSolveLeafCallCount();
        static int GetStaticSolveLeafCacheHits();
        static size_t GetStaticLeafCacheSize();
        static void PrintLeafCacheHitDistribution();
        static void ClearLeafCache();
        // Get current static solve_leaf_total_time value
        static double GetStaticSolveLeafTotalTime();
        static double GetStaticSolveLeafMergeTotalTime();
        // Core method: evaluate specific action (label = action_id) on leaf data
        RecourseSolution GetLeafCosts(const ADataView& data, const BranchContext& context, int label) const;

        RecourseSolution MyGetLeafCosts(const ADataView& data, int label) const;

        // Custom leaf node solver: evaluates ALL actions and returns best solution
        std::shared_ptr<Container<NewOptTask>> SolveLeafNode(const ADataView& data, const BranchContext& context) const;

        inline RecourseSolution GetTestLeafCosts(const ADataView& data, const BranchContext& context, int label) const {
            //cout << "GetTestLeafCosts " << label << " data size = " << data.Size() << endl;
            return GetLeafCosts(data, context, label);
        }

        // Get the number of times SolveLeafNode was called
        int GetSolveLeafNodeCallCount() const {
            return solve_leaf_node_call_count;
        }

        // Print performance timing summary for MyGetLeafCosts
        static void PrintTimingSummary();

        // D2 solver support (if needed later)
        void GetInstanceLeafD2Costs(const AInstance* instance, int org_label, int label, RecourseSolution& costs, int multiplier) const;

        inline bool IsD2ZeroCost(const RecourseSolution& d2costs) const {
            return std::abs(d2costs.cost) < RECOURSE_EPSILON && std::abs(d2costs.flip_failure_rate) < RECOURSE_EPSILON;
        }

        void ComputeD2Costs(const RecourseSolution& d2costs, int count, RecourseSolution& costs) const {
            costs = d2costs;
        }

        inline RecourseSolution GetWorstPerLabel(int label) const {
            return RecourseSolution({ 1.0, 1.0, label });
        }

        // Score computation methods
        double ComputeTrainScore(const RecourseSolution& train_value) const;
        double ComputeTrainTestScore(const RecourseSolution& train_value) const;
        double ComputeTestTestScore(const RecourseSolution& test_value) const;

        // Multi-objective optimization methods (required by framework)
        inline static RecourseSolution Add(const RecourseSolution& left, const RecourseSolution& right) {
            // if (left.action_id == -1 || right.action_id == -1) {
            //     std::cout << "Add: left.action_id = " << left.action_id << ", right.action_id = " << right.action_id << std::endl;
            // }
            // Weighted aggregation: compute weighted average to keep values in [0,1]
            uint32_t total_instances = left.num_instances + right.num_instances;
            if (total_instances == 0) {
                return {  };
            }
            // CRITICAL: Use weighted_cost (per-instance avg), NOT cost (absolute total)
            // cost is already summed across instances, so multiplying by num_instances double-counts!
            //float weighted_cost = (left.cost + right.cost) / total_instances;
            //float weighted_fail = (left.flip_failure_rate + right.flip_failure_rate) / total_instances;

            //float weighted_cost = (left.weighted_cost * left.num_instances + right.weighted_cost * right.num_instances) / total_instances;
            //float weighted_fail = (left.weighted_flip_failure_rate * left.num_instances + right.weighted_flip_failure_rate * right.num_instances) / total_instances;

            // Merge leaf costs from both subtrees
            std::vector<LeafCostInfo> merged_leaf_costs;
            // Check if shared_ptrs are valid before dereferencing
            size_t left_size = (left.leaf_costs && left.leaf_costs->size() > 0) ? left.leaf_costs->size() : 0;
            size_t right_size = (right.leaf_costs && right.leaf_costs->size() > 0) ? right.leaf_costs->size() : 0;
            merged_leaf_costs.reserve(left_size + right_size);

            if (left.leaf_costs && left.leaf_costs->size() > 0) {
                merged_leaf_costs = *left.leaf_costs;
            } else if (left.action_id > -1) {
                merged_leaf_costs.push_back({ left.action_id, left.cost, left.flip_failure_rate, left.num_instances });
            }
            if (right.leaf_costs && right.leaf_costs->size() > 0) {
                merged_leaf_costs.insert(merged_leaf_costs.end(), right.leaf_costs->cbegin(), right.leaf_costs->cend());
            } else  if (right.action_id > -1) {
                merged_leaf_costs.push_back({ right.action_id, right.cost, right.flip_failure_rate, right.num_instances });
            }

            return { left.cost + right.cost,left.flip_failure_rate + right.flip_failure_rate, -1, total_instances, MakeLeafPtr(std::move(merged_leaf_costs)) };
        }

        inline static RecourseSolution TestAdd(const RecourseSolution& left, const RecourseSolution& right) {
            return Add(left, right);
        }

        inline static void Add(const RecourseSolution& left, const RecourseSolution& right, RecourseSolution& out) {
            // CRITICAL: Must match the 2-parameter Add() for reconstruction to work!
            // Use simple addition, NOT weighted average
            // if (left.action_id == -1 || right.action_id == -1) {
            //     std::cout << "Add: left.action_id = " << left.action_id << ", right.action_id = " << right.action_id << std::endl;
            // }
            out.cost = left.cost + right.cost;
            out.flip_failure_rate = left.flip_failure_rate + right.flip_failure_rate;
            out.action_id = -1;
            out.num_instances = left.num_instances + right.num_instances;
            //out.weighted_cost = left.weighted_cost + right.weighted_cost;
            //out.weighted_flip_failure_rate = left.weighted_flip_failure_rate + right.weighted_flip_failure_rate;

            // Merge leaf costs - create new vector and shared_ptr
            std::vector<STreeD::LeafCostInfo> merged_leaf_costs;
            // Check if shared_ptrs are valid before dereferencing
            size_t left_size = (left.leaf_costs && left.leaf_costs->size() > 0) ? left.leaf_costs->size() : 0;
            size_t right_size = (right.leaf_costs && right.leaf_costs->size() > 0) ? right.leaf_costs->size() : 0;
            merged_leaf_costs.reserve(left_size + right_size);

            if (left.leaf_costs && left.leaf_costs->size() > 0) {
                merged_leaf_costs.insert(merged_leaf_costs.end(), left.leaf_costs->begin(), left.leaf_costs->end());
            }
            if (right.leaf_costs && right.leaf_costs->size() > 0) {
                merged_leaf_costs.insert(merged_leaf_costs.end(), right.leaf_costs->begin(), right.leaf_costs->end());
            }
            out.leaf_costs = MakeLeafPtr(std::move(merged_leaf_costs));
        }

        inline static void Subtract(const RecourseSolution& left, const RecourseSolution& right, RecourseSolution& out) {
            out = RecourseSolution({ std::max(0.0, left.cost - right.cost),
                                    std::max(0.0, left.flip_failure_rate - right.flip_failure_rate)});
        }

        // Pareto dominance relation (critical for multi-objective optimization)
        inline static bool Dominates(const RecourseSolution& s1, const RecourseSolution& s2) {
            // s1 dominates s2 if s1 is better or equal in all objectives
            return (s1.cost <= s2.cost && s1.flip_failure_rate <= s2.flip_failure_rate);
            //&& (s1.cost < s2.cost || s1.flip_failure_rate < s2.flip_failure_rate);
            // bool cost_better_or_equal = (s1.cost <= s2.cost + RECOURSE_DOMINANCE_EPSILON);
            // bool flip_better_or_equal = (s1.flip_failure_rate <= s2.flip_failure_rate + RECOURSE_DOMINANCE_EPSILON);
            // bool cost_strictly_better = (s1.cost < s2.cost - RECOURSE_DOMINANCE_EPSILON);
            // bool flip_strictly_better = (s1.flip_failure_rate < s2.flip_failure_rate - RECOURSE_DOMINANCE_EPSILON);
            //
            // return cost_better_or_equal && flip_better_or_equal &&
            //        (cost_strictly_better || flip_strictly_better);
        }

        inline static bool DominatesInv(const RecourseSolution& s1, const RecourseSolution& s2) {
            // Inverse dominance: s1 dominates s2 if s1 is worse or equal in all objectives
            return (s1.cost >= s2.cost && s1.flip_failure_rate >= s2.flip_failure_rate);
                //&&  (s1.cost > s2.cost || s1.flip_failure_rate > s2.flip_failure_rate);
            // bool cost_worse_or_equal = (s1.cost >= s2.cost - RECOURSE_DOMINANCE_EPSILON);
            // bool flip_worse_or_equal = (s1.flip_failure_rate >= s2.flip_failure_rate - RECOURSE_DOMINANCE_EPSILON);
            // bool cost_strictly_worse = (s1.cost > s2.cost + RECOURSE_DOMINANCE_EPSILON);
            // bool flip_strictly_worse = (s1.flip_failure_rate > s2.flip_failure_rate + RECOURSE_DOMINANCE_EPSILON);
            //
            // return cost_worse_or_equal && flip_worse_or_equal &&
            //        (cost_strictly_worse || flip_strictly_worse);
        }

        inline static bool FrontLT(const RecourseSolution& s1, const RecourseSolution& s2) {
            return (s1.cost < s2.cost || (s1.cost == s2.cost && s1.flip_failure_rate < s2.flip_failure_rate));
            // // Use epsilon tolerance for cost comparison to handle floating-point precision
            // if (std::abs(s1.cost - s2.cost) >= RECOURSE_EPSILON) {
            //     return s1.cost < s2.cost;
            // }
            // // Costs are equal within epsilon, use flip_failure_rate as tie-breaker
            // return s1.flip_failure_rate < s2.flip_failure_rate;
        }

        // inline bool DominatesD0(const RecourseSolution& s1, const RecourseSolution& s2) const {
        //     return (ComputeTrainScore(s1) >= ComputeTrainScore(s2));
        // }
        //
        // inline bool DominatesD0Inv(const RecourseSolution& s1, const RecourseSolution& s2) const {
        //     return (ComputeTrainScore(s1) <= ComputeTrainScore(s2));
        // }

        inline bool DominatesD0(const RecourseSolution& s1, const RecourseSolution& s2) const {
            // Use Pareto dominance for multi-objective optimization
            return Dominates(s1, s2);
        }

        inline bool DominatesD0Inv(const RecourseSolution& s1, const RecourseSolution& s2) const {
            // Use inverse Pareto dominance for multi-objective optimization
            return DominatesInv(s1, s2);
        }

        inline static double CalcDiff(const RecourseSolution& s1, const RecourseSolution& s2) {
            return (s1.cost - s2.cost) * (s1.cost - s2.cost)
                + (s1.flip_failure_rate - s2.flip_failure_rate) * (s1.flip_failure_rate - s2.flip_failure_rate);
        }

        inline static void Merge(const RecourseSolution& s1, const RecourseSolution& s2, RecourseSolution& out) {
            out = { std::min(s1.cost, s2.cost), std::min(s1.flip_failure_rate, s2.flip_failure_rate)};
        }

        inline static void MergeInv(const RecourseSolution& s1, const RecourseSolution& s2, RecourseSolution& out) {
            out = { std::max(s1.cost, s2.cost), std::max(s1.flip_failure_rate, s2.flip_failure_rate) };
        }

        inline static std::vector<RecourseSolution> ExtremePoints() {
            return { {0.0, std::numeric_limits<double>::max()}, {std::numeric_limits<double>::max()} };
        }

        // String representation for debugging/output
        inline static std::string SolToString(const RecourseSolution& sol) {
            return "[cost:" + std::to_string(sol.cost) + ", flip_fail:" + std::to_string(sol.flip_failure_rate) + ", action_id:" + std::to_string(sol.action_id) + "]";
        }

        bool MayBranchOnFeature(int feature) const;

    private:
        // Hyperparameters
        double gamma;    // penalty weight hyper-parameter for flip failure
        size_t max_pareto_size;  // Maximum number of non-dominated solutions in Pareto frontier
        uint32_t num_actions = 0;
        uint32_t total_cache_instances; // Total instances in the cache file for graph recording
        std::vector<bool> deny_branch_on_features;
        // Store parameters for later access
        const ParameterHandler& parameters;
        // Call counter for SolveLeafNode method
        mutable int solve_leaf_node_call_count = 0;
        using CacheEntry = std::pair<float, float>;
        mutable std::vector<const CacheEntry*> row_ptrs;
        #ifdef USE_CUDA
        // Persistent GPU memory buffers for kernel computation (reused across all SolveLeafNode calls)
        mutable uint32_t* d_instance_ids = nullptr;          // Device memory for instance IDs
        mutable uint32_t* h_instance_ids_pinned = nullptr;           // Pinned host memory for fast transfers
        mutable cudaStream_t persistent_stream;
        uint2* h_action_cost_flip;
        float2* h_action_cost_flip_fp32;
        double2* h_action_cost_flip_dbl;
        uint2* d_cost_flip;
        float2* d_cost_flip_fp32;
        uint2* d_action_cost_flip;
        float2* d_action_cost_flip_fp32;
        double2* d_action_cost_flip_dbl;
        size_t max_shared_mem_per_block;
        void FreeCudaCache();
        #endif
        mutable std::vector<uint32_t> IDs;
        // CPU-only cache (fallback when CUDA not available)
        const std::vector<std::vector<std::pair<float, float>>>* __restrict INST_COST_PREDICTION_CACHE = nullptr;
        //using LeafKey   = ADataViewBitSet;
        using LeafKey   = size_t;
        using LeafValue = std::shared_ptr<Container<NewOptTask>>;
        static std::unordered_map<LeafKey, LeafValue> leaf_cache;
    };
}

namespace std {
    template <>
    struct hash<STreeD::RecourseSolution> {
        size_t operator()(const STreeD::RecourseSolution& sol) const noexcept {
            using std::size_t;
            using std::hash;
            size_t seed = hash<double>()(sol.cost);
            seed ^= hash<double>()(sol.flip_failure_rate) + 0x9e3779b9 + (seed << 6) + (seed >> 2);
            return seed;
        }
    };
}
