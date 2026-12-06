//
// recourse_metal.h
// Part of the Recourse Task for Actionable-Recourse optimization in STreeD
// IKC (Ioannis Chatzis), 2026
//
#pragma once
#include "tasks/recourse.h"
#include "tasks/recourse_metal_api.h"
#include <atomic>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>

namespace STreeD {

    /*
    * Recourse task with the leaf sums computed on an Apple GPU (Metal).
    * Same objective, dominance and solutions as Recourse: the per-action sums of a leaf are exact (every cost is an
    * integer multiple of 2^Q, summed as integers and rounded once to double, as recourse-gpu), so they do not depend
    * on where or in which order they are computed; the leaf front is built on the CPU in action-id order, as Recourse
    * does. Every leaf goes to the GPU by default; STREED_METAL_MIN_ENTRIES (instances x actions) keeps smaller leaves
    * on the CPU, and all leaves stay there when Metal is not available. Takes the packed cache (cache_metal.py or
    * cache_cpu.py) only.
    */
    class RecourseMetal : public Classification {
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
        inline static const RecourseSolution worst = { std::numeric_limits<double>::max(), std::numeric_limits<uint32_t>::max() };
        inline static const RecourseSolution best = { };

        explicit RecourseMetal(const ParameterHandler& parameters);
        ~RecourseMetal();

        void InformTrainData(const ADataView& train_data, const DataSummary& train_summary);
        void InformTestData(const ADataView& test_data, const DataSummary& test_summary) {}
        // The packed cache, read in place (the caller keeps it alive during the solve): per entry the index of its
        // cost in `table` | 0x8000 when the entry flips; row-major [n_instances x n_actions], train rows first
        void SetPackedCostCache(const uint16_t* packed, const float* table, uint32_t table_size, uint32_t n_instances, uint32_t n_actions);

        RecourseSolution GetLeafCosts(const ADataView& data, const BranchContext& context, int label) const;
        inline RecourseSolution GetTestLeafCosts(const ADataView& data, const BranchContext& context, int label) const {
            return GetLeafCosts(data, context, label);
        }

        std::shared_ptr<Container<RecourseMetal>> SolveLeafNode(const ADataView& data, const BranchContext& context) const;
        // Depth-1 node (on the GPU only): computes the leaves of both children of each of `features` in a few GPU
        // calls and stores them in the leaf cache, so the solver's SolveLeafNode calls on those children are cache
        // hits (as recourse-gpu). Children below min_leaf_node_size instances are skipped, as the solver skips those
        // splits. STREED_METAL_PREFETCH=0 turns it off.
        void PrefetchDepthOneLeaves(const ADataView& data, const std::vector<int>& features, int min_leaf_node_size) const;
        // Depth-2 node, look-ahead (on unless STREED_METAL_LOOKAHEAD=0), as recourse-gpu: queues its depth-1 children
        // (features in order, the larger child first, as the search visits them) for a worker thread that runs their
        // depth-1 batches while the search works; children of the previous depth-2 node still waiting are dropped. A
        // leaf front depends only on its instances, so who computes it and when does not change the results. With
        // sibling subtraction (on unless STREED_METAL_SUBTRACT=0) the worker sums only the smaller child of each split
        // and gets the larger one's sums as the node's minus the smaller's. `branch` is not used (the solver's hook
        // passes it).
        void ScheduleDepthOneChildren(const ADataView& data, const Branch& branch, const std::vector<int>& features,
                                      int min_leaf_node_size) const;
        std::shared_ptr<Container<RecourseMetal>> ComputeLowerBound(const ADataView& data, const Branch& branch, int depth, int num_nodes) const;

        void GetInstanceLeafD2Costs(const AInstance* instance, int org_label, int label, RecourseSolution& costs, int multiplier) const {}
        inline bool IsD2ZeroCost(const RecourseSolution& d2costs) const {
            return std::abs(d2costs.cost) < RECOURSE_EPSILON && d2costs.flip_failure_rate < RECOURSE_EPSILON;
        }
        void ComputeD2Costs(const RecourseSolution& d2costs, int count, RecourseSolution& costs) const { costs = d2costs; }
        inline RecourseSolution GetWorstPerLabel(int label) const { return RecourseSolution({ 1.0, 1, label }); }

        double ComputeTrainScore(const RecourseSolution& train_value) const { return train_value.cost + train_value.flip_failure_rate; }
        double ComputeTrainTestScore(const RecourseSolution& train_value) const { return ComputeTrainScore(train_value); }
        double ComputeTestTestScore(const RecourseSolution& test_value) const { return ComputeTrainScore(test_value); }

        bool MayBranchOnFeature(int feature) const { return !deny_branch_on_features[feature]; }

        static int GetStaticSolveLeafCallCount();
        static int GetStaticSolveLeafCacheHits();
        static size_t GetStaticLeafCacheSize();
        static double GetStaticSolveLeafTotalTime();
        static double GetStaticSolveLeafMergeTotalTime();  // time in the GPU leaf sums (recourse_metal_leaf_sums)

        inline static RecourseSolution Add(const RecourseSolution& left, const RecourseSolution& right) { return Recourse::Add(left, right); }
        inline static RecourseSolution TestAdd(const RecourseSolution& left, const RecourseSolution& right) { return Recourse::Add(left, right); }
        inline static void Add(const RecourseSolution& left, const RecourseSolution& right, RecourseSolution& out) { Recourse::Add(left, right, out); }
        inline static void Subtract(const RecourseSolution& left, const RecourseSolution& right, RecourseSolution& out) { Recourse::Subtract(left, right, out); }
        inline static bool Dominates(const RecourseSolution& s1, const RecourseSolution& s2) { return Recourse::Dominates(s1, s2); }
        inline static bool DominatesInv(const RecourseSolution& s1, const RecourseSolution& s2) { return Recourse::DominatesInv(s1, s2); }
        inline static bool FrontLT(const RecourseSolution& s1, const RecourseSolution& s2) { return Recourse::FrontLT(s1, s2); }
        inline bool DominatesD0(const RecourseSolution& s1, const RecourseSolution& s2) const { return Dominates(s1, s2); }
        inline bool DominatesD0Inv(const RecourseSolution& s1, const RecourseSolution& s2) const { return DominatesInv(s1, s2); }
        inline static double CalcDiff(const RecourseSolution& s1, const RecourseSolution& s2) { return Recourse::CalcDiff(s1, s2); }
        inline static void Merge(const RecourseSolution& s1, const RecourseSolution& s2, RecourseSolution& out) { Recourse::Merge(s1, s2, out); }
        inline static void MergeInv(const RecourseSolution& s1, const RecourseSolution& s2, RecourseSolution& out) { Recourse::MergeInv(s1, s2, out); }
        inline static std::vector<RecourseSolution> ExtremePoints() { return Recourse::ExtremePoints(); }
        inline static std::string SolToString(const RecourseSolution& sol) { return Recourse::SolToString(sol); }

        // plain data, also used by the batch helpers in recourse_metal.cpp
        using InstanceLists = std::vector<const std::vector<const AInstance*>*>;  // a node's instances, per label
        struct DepthOneChild { uint32_t n = 0; size_t key = 0; bool needed = false; };
        struct DepthOnePlan {  // a depth-1 node's batch: its leaf instances, the features with a child still needed
            const std::vector<const AInstance*>* neg = nullptr;
            std::vector<int> selected;               // in feature order
            std::vector<DepthOneChild> children;     // 2 per selected feature: [2k] absent, [2k + 1] present
            int threads = 1;                         // for its prep and bits
            double prep_seconds = 0.0;
        };
        using BuiltLeaves = std::vector<std::pair<size_t, std::shared_ptr<Container<RecourseMetal>>>>;

    private:
        static void CollectSortedIds(const ADataView& data, uint32_t* ids, uint32_t& n);
        bool SetupExact();
        // The prep of a depth-1 node's batch: `labels` its instances per label (id order), `data_size` their number;
        // on up to max_threads threads (for a node with enough work)
        DepthOnePlan PlanDepthOneBatch(const InstanceLists& labels, int data_size, const std::vector<int>& features,
                                       int min_leaf_node_size, int max_threads) const;
        // Its GPU calls and fronts, directly (the leaves, not yet in the cache); fronts on up to max_threads threads
        BuiltLeaves ComputeDirect(const DepthOnePlan& plan, int max_threads) const;
        void InsertLeaves(BuiltLeaves& built) const;
        void RunDepthOneBatch(const InstanceLists& labels, int data_size, const std::vector<int>& features,
                              int min_leaf_node_size, int max_threads) const;
        // The fronts of the needed children of a fronts call (wanted: per child its index in the call and its
        // instances) from the call's candidates, on up to max_threads threads
        void FrontsFromCandidates(const RecourseMetalCandidate* candidates, const uint32_t* count,
                                  const std::vector<std::pair<uint32_t, uint32_t>>& wanted, int max_threads,
                                  std::vector<std::shared_ptr<Container<RecourseMetal>>>& fronts) const;
        struct LookaheadNode {  // a depth-2 node's instances per label and its candidate features
            uint64_t id = 0;    // unique per scheduled node (its sums on the GPU are tagged with it)
            std::vector<std::vector<const AInstance*>> labels;
            std::vector<int> features;
            int min_leaf_node_size = 0;
        };
        // Both children of a split of a depth-2 node (sibling subtraction: the smaller one summed, the larger one =
        // node - smaller); claimed[s] = side s (0 absent, 1 present) is the worker's to compute
        void RunPairBatch(const LookaheadNode& node, int feature, const bool claimed[2], int max_threads) const;
        void LookaheadWorker() const;
        void StopLookahead() const;
        struct LookaheadItem {  // one split of `node`: its children (side 0 absent, 1 present), owned = queued by it
            std::shared_ptr<const LookaheadNode> node;
            int feature = 0;
            bool present_first = false;  // the search's order: the larger child first
            size_t key[2] = {0, 0};
            bool owned[2] = {false, false};
        };
        enum class LookaheadState : uint8_t { Queued, Running, Done };
        // The leaf front of `n` instances from per-action (cost, flip): built in fixed blocks of actions (action-id
        // order inside a block) merged in block order, which gives Recourse's front, ties and solution order
        template <class CostFlipAt>
        void BuildLeafFront(Container<RecourseMetal>& front, uint32_t n, CostFlipAt cost_flip_at) const;

        const ParameterHandler& parameters;
        std::vector<bool> deny_branch_on_features;
        uint32_t num_actions = 0;
        uint32_t total_cache_instances = 0;
        const uint16_t* packed = nullptr;   // not owned
        std::vector<float> table;           // cost by packed index
        // Exact sums: per cost index the value / 2^Q as hi * 2^L + lo (see SetupExact)
        bool exact = false;
        int fixed_L = 0;
        int fixed_Q = 0;
        std::vector<uint64_t> fixed_hi;
        std::vector<uint64_t> fixed_lo;
        mutable std::atomic<bool> metal_ready{false};  // set off for the rest of the solve when a GPU call fails
        size_t metal_min_entries = 0;
        bool metal_prefetch = true;
        bool fast_front = true;   // BuildParetoFront; STREED_FAST_FRONT=0: Container::Add per action
        bool gpu_fronts = true;   // depth-1 leaf results on the GPU (with fast_front); STREED_METAL_GPU_FRONTS=0: off
        bool metal_runs = true;   // depth-1 rows in pattern runs (RecourseMetalRuns); STREED_METAL_RUNS=0: off
        bool pattern_runs = false;  // the depth-1 kernel in use takes pattern runs (set after recourse_metal_init)
        bool metal_fast_rows = true;   // STREED_METAL_FAST_ROWS=0: the run loop one row at a time, masked run adds
        bool metal_fast_offer = true;  // STREED_METAL_FAST_OFFER=0: every offer rounds its sum
        bool row_offsets = false;      // the run order holds id * num_actions (set after recourse_metal_init)
        bool common_order = true;      // one row order for all groups of a depth-1 call; STREED_METAL_COMMON_ORDER=0: off
        size_t common_min_bytes = 0;   // calls of at least this many bytes of packed rows are "large"
        bool group16 = true;           // large calls: 16 features per thread; STREED_METAL_GROUP16=0: off
        // The pattern-run layout of a depth-1 call over n instances (pair: a parent or pair call): 16 features per
        // thread for a large call when the 16-wide kernels are there (n < 2^16), else 8 per thread in one common row
        // order for a large call (common_order), else 8 per thread in an order per group. Only group and common set.
        RecourseMetalRuns Layout(uint32_t n, bool pair) const;
        bool batch_ready = false;      // depth-1 batches available (set after recourse_metal_init)
        mutable bool pair_ready = false;  // sibling subtraction available (worker only after the setup)
        mutable std::vector<uint32_t> ids;            // the search's (SolveLeafNode, GetLeafCosts) only
        mutable std::vector<const uint16_t*> rows;    // the search's only
        mutable std::unordered_map<size_t, std::shared_ptr<Container<RecourseMetal>>> leaf_cache;
        // Look-ahead, as recourse-gpu: cache_mutex guards leaf_cache; batch_mutex the Metal calls (their shared GPU
        // buffers) and the batch statistics, one batch or single leaf at a time; lookahead_mutex the queue and the
        // children's states (by node key; Done stays, so a repeated child is not batched again)
        mutable std::mutex cache_mutex;
        mutable std::mutex batch_mutex;
        mutable std::mutex lookahead_mutex;
        mutable std::condition_variable lookahead_work;  // the worker: a child queued, or stop
        mutable std::condition_variable lookahead_done;  // the search: a child it waits for is done
        mutable std::deque<LookaheadItem> lookahead_queue;
        mutable std::unordered_map<size_t, LookaheadState> lookahead_state;
        mutable std::thread lookahead_thread;
        mutable bool lookahead_stop = false;
        mutable uint64_t parent_on_gpu = 0;  // the LookaheadNode whose sums are on the GPU (worker only)
    };
}
