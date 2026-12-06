//
// recourse.h
// Part of the Recourse Task for Actionable-Recourse optimization in STreeD
// IKC (Ioannis Chatzis), 2026
//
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
namespace STreeD { struct CostFlip;}
struct __attribute__((packed)) CacheEntry {
    float cost;
    uint8_t flip;
};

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
        static const bool custom_lower_bound = true;
        static constexpr int worst_label = -1;
        inline static const RecourseSolution worst = { std::numeric_limits<double>::max(), std::numeric_limits<uint32_t>::max()};
        inline static const RecourseSolution best = { };

        explicit Recourse(const ParameterHandler& parameters);

        ~Recourse();
        void InformTrainData(const ADataView& train_data, const DataSummary& train_summary);
        void InformTestData(const ADataView& test_data, const DataSummary& test_summary);
        // Provide the cost-prediction cache from memory (row-major [n_instances x n_actions]) instead of prediction_cache.bin.
        // Rows are indexed by instance ID: train instances first, followed by the test instances.
        void SetCostCache(const float* costs, const uint8_t* flips, uint32_t n_instances, uint32_t n_actions);
        // The packed cache of cache.py / cache_cpu.py, read in place (the caller keeps it alive during the solve): per
        // entry the index of its cost in `table` | 0x8000 when the entry flips, same row order as SetCostCache
        void SetPackedCostCache(const uint16_t* packed, const float* table, uint32_t table_size, uint32_t n_instances, uint32_t n_actions);

        static int GetStaticSolveLeafCallCount();
        // The OpenMP threads of the recourse tasks (also recourse-gpu's depth-1 batch prep): STREED_NUM_THREADS when
        // set, else one per physical core; 1 without OpenMP. why (optional): " (STREED_NUM_THREADS)", " (physical
        // cores)" or ""
        static int ThreadCount(const char** why = nullptr);
        static int GetStaticActualLeafNodesCount();
        static void IncrementActualLeafNodesCount();
        static int GetStaticSolveLeafCacheHits();
        static size_t GetStaticLeafCacheSize();
        static void PrintLeafCacheHitDistribution();
        static void ClearLeafCache();
        static double GetStaticSolveLeafTotalTime();
        static double GetStaticSolveLeafMergeTotalTime();
        RecourseSolution GetLeafCosts(const ADataView& data, const BranchContext& context, int label) const;

        RecourseSolution MyGetLeafCosts(const ADataView& data, int label) const;

        std::shared_ptr<Container<Recourse>> SolveLeafNode(const ADataView& data, const BranchContext& context) const;
        // Depth-1 node (exact sums only): the leaves of both children of each of `features` from one pass over the
        // node's rows, stored in the leaf cache, so the solver's SolveLeafNode calls on those children are cache hits
        // (as recourse-gpu). Children below min_leaf_node_size instances are skipped, as the solver skips those splits.
        // STREED_PREFETCH=0 turns it off.
        void PrefetchDepthOneLeaves(const ADataView& data, const std::vector<int>& features, int min_leaf_node_size) const;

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
        std::shared_ptr<Container<Recourse>> ComputeLowerBound(const ADataView& data, const Branch& branch, int depth, int num_nodes) const;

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
            // flip_failure_rate is unsigned: compare first, a plain a - b wraps to ~4.29e9 when b > a
            out = RecourseSolution({ std::max(0.0, left.cost - right.cost),
                              left.flip_failure_rate > right.flip_failure_rate
                                  ? left.flip_failure_rate - right.flip_failure_rate : 0u });
            // out = RecourseSolution({ std::max(0.0, left.cost - right.cost),
            //                         std::max<uint32_t>(0, left.flip_failure_rate - right.flip_failure_rate)});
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
        // prediction_cache.bin, packed as it is read (a float cache when it cannot be packed)
        void LoadCostCacheFile(const std::string& path);
        // Exact sums on the packed cache (see fixed_lo)
        bool SetupExact();
        // The leaf front of n instances from cost_flip_at(a): BuildParetoFront, or with STREED_FAST_FRONT=0 the block
        // fronts merged in block order (Container::Add in action-id order)
        template <class CostFlipAt>
        void BuildLeafFront(Container<Recourse>& front, uint32_t n, CostFlipAt cost_flip_at) const;
        // Depth-1 node: one pass over the node's rows, a tile of actions at a time per thread (sized to the L1 cache,
        // see kSplitL1Bytes). The tile's sums of the node (total_*) and, for each selected feature k0 .. k0 + nk - 1, of
        // the instances whose bit k is set (side_*, features `stride` apart) go to tile_done(thread, a0, len, stride,
        // side_lo, side_hi, side_flip, total_lo, total_hi, total_flip) while they are in the thread's cache; Wide:
        // with the hi parts
        template <bool Wide, class TileDone>
        void SplitPass(uint32_t n, const uint32_t* bits, uint32_t words, uint32_t k0, uint32_t nk, TileDone tile_done) const;

        double gamma;
        size_t max_pareto_size;
        uint32_t num_actions = 0;
        uint32_t total_cache_instances;
        std::vector<bool> deny_branch_on_features;
        const ParameterHandler& parameters;
        mutable int solve_leaf_node_call_count = 0;
        mutable std::vector<const CacheEntry*> row_ptrs;
        mutable std::vector<const uint16_t*> packed_row_ptrs;

        mutable std::vector<uint32_t> IDs;
        std::unique_ptr<std::vector<std::vector<CacheEntry>>> owned_cost_cache;
        const std::vector<std::vector<CacheEntry>>* __restrict INST_COST_PREDICTION_CACHE = nullptr;
        // the packed cache: [n_instances x n_actions] entries (SetPackedCostCache: not owned; LoadCostCacheFile: in
        // owned_packed_cache) and the costs they index; nullptr otherwise
        const uint16_t* __restrict packed_cost_cache = nullptr;
        std::vector<uint16_t> owned_packed_cache;
        std::vector<float> packed_cost_table;
        // Exact sums: per packed index the cost / 2^Q as an integer V = hi * 2^L + lo, summed as integers and rounded
        // once to double (what recourse-gpu and recourse-metal compute). Narrow, when a leaf's sum of V fits 64 bits:
        // lo = V and no hi. Wide: L = 64 - bits of the largest leaf, so the sums of neither part overflow.
        bool exact = false;
        bool exact_wide = false;
        int fixed_L = 64;
        std::vector<uint64_t> fixed_lo, fixed_hi;
        double fixed_scale = 1.0;  // 2^Q
        bool exact_enabled = true;  // STREED_EXACT=0: off (the old leaf path)
        bool prefetch_enabled = true;
        bool fast_front = true;
        bool fused_fronts = true;  // depth-1 fronts filled during the pass over the rows (STREED_FUSED_FRONTS=0: after)
        mutable std::vector<uint64_t> split_lo, split_hi, node_lo, node_hi;
        mutable std::vector<uint32_t> split_flip, node_flip;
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
