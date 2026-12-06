//
// recourse_gpu.h
// Part of the Recourse Task for Actionable-Recourse optimization in STreeD
// IKC (Ioannis Chatzis), 2026
//
#pragma once
#include "tasks/recourse.h"
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>

extern "C" bool recourse_gpu_init(uint32_t num_actions, uint32_t num_instances, const float* h_cost, const uint8_t* h_flip);
extern "C" bool recourse_gpu_init_packed(uint32_t num_actions, uint32_t num_instances, const uint16_t* d_packed,
                                         const float* h_table, uint32_t table_size);
extern "C" bool recourse_gpu_init_float(uint32_t num_actions, uint32_t num_instances, const float* d_cost,
                                        const uint8_t* d_flip);
extern "C" bool recourse_gpu_download(const void* d_src, void* h_dst, size_t bytes);
extern "C" void recourse_gpu_free();
extern "C" uint32_t* recourse_gpu_ids_buffer();
extern "C" uint32_t recourse_gpu_leaf_front(uint32_t n, const uint32_t** out_act, const double** out_cost,
                                            const uint32_t** out_flip);
extern "C" bool recourse_gpu_exact();
extern "C" bool recourse_gpu_split_sums(uint32_t n, const uint32_t* h_bits, uint32_t words, uint32_t nsel);
extern "C" uint32_t recourse_gpu_split_fronts(const uint32_t* child_n, uint32_t nchild, const unsigned long long** out_key,
                                              const double** out_cost, const uint32_t** out_flip);
extern "C" bool recourse_gpu_subtract_ready();
extern "C" bool recourse_gpu_parent_sums(uint32_t n, const uint32_t* h_bits, uint32_t words, uint32_t nf);
extern "C" bool recourse_gpu_pair_sums(uint32_t n, const uint32_t* h_bits, uint32_t words, uint32_t nu,
                                       const uint32_t* h_src, uint32_t nslots, uint32_t n_parent);
extern "C" void recourse_gpu_batch_profile(double* sums_ms, double* fronts_ms, unsigned long long* batches,
                                           unsigned long long* front_points, unsigned long long* buckets);

namespace STreeD {

    /*
    * Recourse task with the leaf Pareto front computed on the GPU.
    * Same objective, dominance and solutions as Recourse; only SolveLeafNode differs:
    * the per-action sums and the (cost, flip) Pareto filter run on the GPU and only the front is copied back.
    */
    class RecourseGPU : public Classification {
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

        explicit RecourseGPU(const ParameterHandler& parameters);
        ~RecourseGPU();

        void InformTrainData(const ADataView& train_data, const DataSummary& train_summary);
        void InformTestData(const ADataView& test_data, const DataSummary& test_summary) {}
        // Use a cache built on the GPU by cache.py instead of reading prediction_cache.bin: either packed (per entry the
        // rank of its cost in the sorted `table` | flip bit 0x8000) or float (d_cost / d_flip). Row-major
        // [n_instances x n_actions], train rows first; the caller keeps the device buffers alive until the solve ends.
        void SetGpuCache(const uint16_t* d_packed, const float* table, uint32_t table_size,
                         const float* d_cost, const uint8_t* d_flip, uint32_t n_instances, uint32_t n_actions);

        RecourseSolution GetLeafCosts(const ADataView& data, const BranchContext& context, int label) const;
        inline RecourseSolution GetTestLeafCosts(const ADataView& data, const BranchContext& context, int label) const {
            return GetLeafCosts(data, context, label);
        }

        std::shared_ptr<Container<RecourseGPU>> SolveLeafNode(const ADataView& data, const BranchContext& context) const;
        // Depth-1 node (exact sums only): computes the leaves of both children of each of `features` in one GPU pass
        // and stores them in the leaf cache, so the solver's SolveLeafNode calls on those children are cache hits.
        // Children below min_leaf_node_size instances are skipped, as the solver skips those splits.
        // `branch`: the node's branch (with STREED_LEAF_BRANCH, its children's leaves are registered by branch)
        void PrefetchDepthOneLeaves(const ADataView& data, const Branch& branch, const std::vector<int>& features,
                                    int min_leaf_node_size) const;
        // Depth-2 node, look-ahead (on unless STREED_GPU_LOOKAHEAD=0): queues its depth-1 children (features in order, the larger
        // child first, as the search visits them) for a worker thread that runs their PrefetchDepthOneLeaves batches
        // while the search works; children of the previous depth-2 node still waiting are dropped. A leaf front depends
        // only on its instances, so who computes it and when does not change the results.
        void ScheduleDepthOneChildren(const ADataView& data, const Branch& branch, const std::vector<int>& features,
                                      int min_leaf_node_size) const;
        std::shared_ptr<Container<RecourseGPU>> ComputeLowerBound(const ADataView& data, const Branch& branch, int depth, int num_nodes) const;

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
        static double GetStaticSolveLeafMergeTotalTime();  // time in the GPU leaf front (recourse_gpu_leaf_front)
        static size_t GetStaticPrefetchedLeaves();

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

    private:
        static void CollectSortedIds(const ADataView& data, uint32_t* ids, uint32_t& n);
        using InstanceLists = std::vector<const std::vector<const AInstance*>*>;  // a node's instances, per label
    public:  // plain data, also used by the batch helpers in recourse_gpu.cpp
        struct DepthOneChild { uint32_t n = 0; size_t key = 0; bool needed = false; };
        struct DepthOnePlan {  // a depth-1 node's batch: its leaf instances, the features with a child still needed
            const std::vector<const AInstance*>* neg = nullptr;
            std::vector<int> selected;               // in feature order
            std::vector<DepthOneChild> children;     // 2 per selected feature: [2k] absent, [2k + 1] present
            int threads = 1;                         // for its bits
            double prep_seconds = 0.0;
        };
        using BuiltLeaves = std::vector<std::pair<size_t, std::shared_ptr<Container<RecourseGPU>>>>;
    private:
        // The prep of a depth-1 node's batch: `labels` its instances per label (id order), `data_size` their number;
        // on up to max_threads threads (above PREP_PARALLEL_MIN_WORK)
        // branch (optional): the node's branch, to register its children's leaf keys by branch (STREED_LEAF_BRANCH)
        DepthOnePlan PlanDepthOneBatch(const InstanceLists& labels, int data_size, const std::vector<int>& features,
                                       int min_leaf_node_size, int max_threads, const Branch* branch = nullptr) const;
        // Its GPU sums + fronts, directly (the leaves, not yet in the cache)
        BuiltLeaves ComputeDirect(const DepthOnePlan& plan) const;
        void InsertLeaves(BuiltLeaves& built) const;
        void RunDepthOneBatch(const InstanceLists& labels, int data_size, const std::vector<int>& features,
                              int min_leaf_node_size, int max_threads, const Branch* branch = nullptr) const;
        struct LookaheadNode {  // a depth-2 node's instances per label and its candidate features
            uint64_t id = 0;    // unique per scheduled node (its parent sums on the GPU are tagged with it)
            Branch branch;      // its branch: the children's leaves are registered by branch
            std::vector<std::vector<const AInstance*>> labels;
            std::vector<int> features;
            int min_leaf_node_size = 0;
        };
        // Both children of a split of a depth-2 node (sibling subtraction: the smaller one summed, the larger one =
        // parent - smaller); claimed[s] = side s (0 absent, 1 present) is the worker's to compute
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
        // Host copy of the cache (GetLeafCosts, ComputeLowerBound): packed entries + table, or h_cost / h_flip
        inline float HostCost(size_t idx) const { return h_packed.empty() ? h_cost[idx] : h_table[h_packed[idx] & 0x7FFFu]; }
        inline uint32_t HostFlip(size_t idx) const { return h_packed.empty() ? h_flip[idx] : h_packed[idx] >> 15; }

        const ParameterHandler& parameters;
        std::vector<bool> deny_branch_on_features;
        uint32_t num_actions = 0;
        uint32_t total_cache_instances = 0;
        std::vector<float> h_cost;
        std::vector<uint8_t> h_flip;
        std::vector<uint16_t> h_packed;
        std::vector<float> h_table;
        const uint16_t* gpu_packed = nullptr; // cache from cache.py (SetGpuCache), packed or float
        const float* gpu_cost = nullptr;
        const uint8_t* gpu_flip = nullptr;
        mutable std::vector<uint32_t> ids;
        bool gpu_ready = false;
        mutable std::unordered_map<size_t, std::shared_ptr<Container<RecourseGPU>>> leaf_cache;
        // Leaf keys by branch (on unless STREED_LEAF_BRANCH=0): a node's data is the training instances its branch's decisions
        // (sorted, so canonical) select, so the branch determines the leaf and its key. Registered by the depth-1
        // batches' plans, which hash each child leaf's ids anyway; SolveLeafNode then finds the key by the branch
        // (a few codes) instead of collecting and hashing the leaf's ids. Guarded by cache_mutex.
        struct LeafBranchHash {
            size_t operator()(const Branch& b) const {
                size_t h = 0x9e3779b97f4a7c15ULL + static_cast<size_t>(b.Depth());
                for (int i = 0; i < b.Depth(); ++i) {
                    h ^= static_cast<size_t>(b[i]) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
                }
                return h * 0xbf58476d1ce4e5b9ULL;
            }
        };
        mutable std::unordered_map<Branch, size_t, LeafBranchHash> leaf_branch_key;
        // Look-ahead: cache_mutex guards leaf_cache; batch_mutex the GPU (its ids and output buffers) and the batch
        // statistics, one batch or single leaf at a time; lookahead_mutex the queue and the children's states (by
        // NodeKey; Done stays, so a repeated child is not batched again)
        mutable std::mutex cache_mutex;
        mutable std::mutex batch_mutex;
        mutable std::mutex lookahead_mutex;
        mutable std::condition_variable lookahead_work;  // the worker: a child queued, or stop
        mutable std::condition_variable lookahead_done;  // the search: a child it waits for is done
        mutable std::deque<LookaheadItem> lookahead_queue;
        mutable std::unordered_map<size_t, LookaheadState> lookahead_state;
        mutable std::thread lookahead_thread;
        mutable bool lookahead_stop = false;
        mutable uint64_t parent_on_gpu = 0;  // the LookaheadNode whose parent sums are on the GPU (worker only)
    };
}
