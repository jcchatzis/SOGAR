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
#include <cstdint>
#include <unordered_map>
#ifndef DISABLE_TBB
#include <tbb/parallel_for.h>
#include <tbb/blocked_range.h>
#include <tbb/enumerable_thread_specific.h>
#include <thread>
#include <tbb/global_control.h>
#endif
#ifdef USE_CUDA
typedef struct CUstream_st* cudaStream_t;
struct uint2;
struct float2;
struct double2;
#endif
namespace STreeD { struct CostFlip;}
struct __attribute__((packed)) CacheEntry {
    float cost;
    uint8_t flip;
};
#ifdef USE_CUDA
    extern "C" void set_num_actions(uint32_t, uint32_t, uint32_t);
    extern "C" void launch_compute_action_costs_opt_dbl3(
        const CacheEntry* d_cost_flip,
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
#ifdef USE_METAL
    struct alignas(8) MetalCostFlip {
        float cost;
        uint32_t flip;
    };
    extern "C" void* streed_metal_create(uint32_t num_actions, uint32_t total_instances);
    extern "C" void streed_metal_destroy(void* ctx);
    extern "C" bool streed_metal_upload_cache(void* ctx, const CacheEntry* host_cache, size_t total_entries);
    extern "C" bool streed_metal_compute(void* ctx, const uint32_t* instance_ids, uint32_t num_instances);
    extern "C" const MetalCostFlip* streed_metal_output_ptr(void* ctx);
#endif

namespace STreeD {
    class AInstance;
    class ParameterHandler;

    static double RECOURSE_EPSILON = 1e-4;
    static double RECOURSE_DOMINANCE_EPSILON = 1e-4;

    struct alignas(8) CostFlip {
        uint32_t cost;
        uint32_t flip;
    };

    struct LeafCostInfo {
        int action_id{ -1 };
        double cost{ 0.0 };
        double flip_failure_rate{ 0.0 };
        uint32_t num_instances{ 0 };
    };

    inline std::shared_ptr<const std::vector<LeafCostInfo>> MakeLeafPtr(std::vector<LeafCostInfo>&& costs) {
        return std::make_shared<const std::vector<LeafCostInfo>>(std::move(costs));
    }

    struct RecourseSolution {
        double cost{ 0.0 };
        uint32_t flip_failure_rate{ 0 };
        int action_id{ -1 };
        uint32_t num_instances{ 0 };

        ~RecourseSolution() = default;

        inline bool operator==(const RecourseSolution& other) const {
            return cost == other.cost && flip_failure_rate == other.flip_failure_rate;
        }

        inline bool operator!=(const RecourseSolution& other) const {
            return !(*this == other);
        }

        bool operator<(const RecourseSolution& other) const {
            if (cost != other.cost) {
                return cost < other.cost;
            }
            return flip_failure_rate < other.flip_failure_rate;
        }

        bool operator>(const RecourseSolution& other) const {
            return other < *this;
        }

        bool operator<=(const RecourseSolution& other) const {
            return !(other < *this);
        }

        bool operator>=(const RecourseSolution& other) const {
            return !(*this < other);
        }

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

    class Recourse : public Classification {
    public:
        using SolType = RecourseSolution;
        using SolD2Type = RecourseSolution;
        using TestSolType = RecourseSolution;
        using SolLabelType = int;

        static const bool element_additive = true;
        static const bool total_order = false;
        static const bool custom_leaf = true;
        static const bool check_unique = false;
        static const bool use_terminal = false;
        static const bool expensive_leaf = true;
        static const bool terminal_zero_costs_true_label = false;
        static constexpr int minimum_difference = 0;
        static const bool has_branching_costs = false;
        static const bool custom_lower_bound = false;
        static constexpr int worst_label = -1;
        inline static const RecourseSolution worst = { std::numeric_limits<double>::max(), std::numeric_limits<uint32_t>::max()};
        inline static const RecourseSolution best = { };

        explicit Recourse(const ParameterHandler& parameters);

        #if defined(USE_CUDA) || defined(USE_METAL)
        ~Recourse();
        #else
        ~Recourse() = default;
        #endif
        #ifndef DISABLE_TBB
        std::unique_ptr<tbb::global_control> tbb_control_;
        #endif
        void InformTrainData(const ADataView& train_data, const DataSummary& train_summary);
        void InformTestData(const ADataView& test_data, const DataSummary& test_summary);

        static int GetStaticSolveLeafCallCount();
        static int GetStaticSolveLeafCacheHits();
        static size_t GetStaticLeafCacheSize();
        static void PrintLeafCacheHitDistribution();
        static void ClearLeafCache();
        static double GetStaticSolveLeafTotalTime();
        static double GetStaticSolveLeafMergeTotalTime();
        RecourseSolution GetLeafCosts(const ADataView& data, const BranchContext& context, int label) const;

        RecourseSolution MyGetLeafCosts(const ADataView& data, int label) const;

        std::shared_ptr<Container<Recourse>> SolveLeafNode(const ADataView& data, const BranchContext& context) const;

        inline RecourseSolution GetTestLeafCosts(const ADataView& data, const BranchContext& context, int label) const {
            return GetLeafCosts(data, context, label);
        }

        int GetSolveLeafNodeCallCount() const {
            return solve_leaf_node_call_count;
        }

        static void PrintTimingSummary();

        void GetInstanceLeafD2Costs(const AInstance* instance, int org_label, int label, RecourseSolution& costs, int multiplier) const;

        inline bool IsD2ZeroCost(const RecourseSolution& d2costs) const {
            return std::abs(d2costs.cost) < RECOURSE_EPSILON && d2costs.flip_failure_rate < RECOURSE_EPSILON;
        }

        void ComputeD2Costs(const RecourseSolution& d2costs, int count, RecourseSolution& costs) const {
            costs = d2costs;
        }

        inline RecourseSolution GetWorstPerLabel(int label) const {
            return RecourseSolution({ 1.0, 1, label });
        }

        double ComputeTrainScore(const RecourseSolution& train_value) const;
        double ComputeTrainTestScore(const RecourseSolution& train_value) const;
        double ComputeTestTestScore(const RecourseSolution& test_value) const;

        inline static RecourseSolution Add(const RecourseSolution& left, const RecourseSolution& right) {
            uint32_t total_instances = left.num_instances + right.num_instances;
            if (total_instances == 0) {
                return {  };
            }
            return { left.cost + right.cost,left.flip_failure_rate + right.flip_failure_rate, -1, total_instances };
        }

        inline static RecourseSolution TestAdd(const RecourseSolution& left, const RecourseSolution& right) {
            return Add(left, right);
        }

        inline static void Add(const RecourseSolution& left, const RecourseSolution& right, RecourseSolution& out) {
            out.cost = left.cost + right.cost;
            out.flip_failure_rate = left.flip_failure_rate + right.flip_failure_rate;
            out.action_id = -1;
            out.num_instances = left.num_instances + right.num_instances;
        }

        inline static void Subtract(const RecourseSolution& left, const RecourseSolution& right, RecourseSolution& out) {
            out = RecourseSolution({ std::max(0.0, left.cost - right.cost),
                                    std::max<uint32_t>(0, left.flip_failure_rate - right.flip_failure_rate)});
        }

        inline static bool Dominates(const RecourseSolution& s1, const RecourseSolution& s2) {
            return (s1.cost <= s2.cost && s1.flip_failure_rate <= s2.flip_failure_rate);
        }

        inline static bool DominatesInv(const RecourseSolution& s1, const RecourseSolution& s2) {
            return (s1.cost >= s2.cost && s1.flip_failure_rate >= s2.flip_failure_rate);
        }

        inline static bool FrontLT(const RecourseSolution& s1, const RecourseSolution& s2) {
            return (s1.cost < s2.cost || (s1.cost == s2.cost && s1.flip_failure_rate < s2.flip_failure_rate));
        }

        inline bool DominatesD0(const RecourseSolution& s1, const RecourseSolution& s2) const {
            return Dominates(s1, s2);
        }

        inline bool DominatesD0Inv(const RecourseSolution& s1, const RecourseSolution& s2) const {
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
            return { {0.0, std::numeric_limits<uint32_t>::max()}, {std::numeric_limits<double>::max()} };
        }

        inline static std::string SolToString(const RecourseSolution& sol) {
            return "[cost:" + std::to_string(sol.cost) + ", flip_fail:" + std::to_string(sol.flip_failure_rate) + ", action_id:" + std::to_string(sol.action_id) + "]";
        }

        bool MayBranchOnFeature(int feature) const;

    private:
        double gamma;
        size_t max_pareto_size;
        uint32_t num_actions = 0;
        uint32_t total_cache_instances;
        std::vector<bool> deny_branch_on_features;
        const ParameterHandler& parameters;
        mutable int solve_leaf_node_call_count = 0;
        mutable std::vector<const CacheEntry*> row_ptrs;
        #ifdef USE_CUDA
        mutable uint32_t* d_instance_ids = nullptr;
        mutable uint32_t* h_instance_ids_pinned = nullptr;
        mutable cudaStream_t persistent_stream;
        uint2* h_action_cost_flip;
        float2* h_action_cost_flip_fp32;
        double2* h_action_cost_flip_dbl;
        uint2* d_cost_flip;
        float2* d_cost_flip_fp32;
        CacheEntry* d_cost_flip_cache_entry;
        uint2* d_action_cost_flip;
        float2* d_action_cost_flip_fp32;
        double2* d_action_cost_flip_dbl;
        size_t max_shared_mem_per_block;
        void FreeCudaCache();
        #endif

        #ifdef USE_METAL
        mutable void* metal_ctx = nullptr;
        void FreeMetalCache();
        #endif
        mutable std::vector<uint32_t> IDs;
        const std::vector<std::vector<CacheEntry>>* __restrict INST_COST_PREDICTION_CACHE = nullptr;
        using LeafKey   = size_t;
        using LeafValue = std::shared_ptr<Container<Recourse>>;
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
