//
// recourse_front.h
// Part of the Recourse Task for Actionable-Recourse optimization in STreeD
// IKC (Ioannis Chatzis), 2026
//
#pragma once
#include "model/container.h"
#include "tasks/recourse.h"
#include "utils/debug.h"
#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace STreeD {

    // The leaf front of a recourse task from per-action (cost, flip), cost_flip_at(a) -> std::pair<double, uint32_t>,
    // for a leaf of n instances with 0/1 flips (so flip <= n) and no NaN costs. The same front, ties and order as
    // adding Node(a, {cost, flip, a, n}) for every action with a non-zero cost to an empty Container in action-id order:
    // Container::Add rejects a point that a kept one weakly dominates and removes the points a new one dominates, so the
    // result is the non-dominated points, each once with the lowest action id of that point, in action-id order.
    // O(actions) instead of a dominance scan per action: the cheapest action per flip count (ties: the lowest id), then
    // the flip counts whose cost is below that of every smaller flip count.
    // One flip bucket of BuildParetoFront: keeps the cheapest action (ties: the lowest action id, whatever order the
    // actions come in), skipping zero costs as the recourse leaves do. Empty buckets: action -1 (their cost is not
    // read). No +inf sentinels anywhere: the build uses -ffast-math, under which Apple clang may fold a comparison
    // with +inf (cost < inf) to false, so every bucket stayed empty and every front came out empty on macOS.
    inline void KeepCheapest(double* best_cost, int* best_action, const int a, const double cost, const uint32_t flip) {
        if (cost == 0.0) return;
        const int kept = best_action[flip];
        if (kept < 0 || cost < best_cost[flip] || (cost == best_cost[flip] && a < kept)) {
            best_cost[flip] = cost;
            best_action[flip] = a;
        }
    }

    // The front from `copies` sets of flip buckets 0..n (set t at t * stride): merged (lowest cost, then lowest
    // action), then the flip counts whose cost is below that of every smaller flip count, in action-id order
    template <class OT>
    void ParetoFrontFromBuckets(Container<OT>& front, const uint32_t n, const int copies, const double* best_cost,
                                const int* best_action, const size_t stride) {
        struct Point { int action; uint32_t flip; double cost; };
        std::vector<Point> kept;
        double running = 0.0;  // the cost of the last kept point (none kept yet: kept.empty())
        for (uint32_t f = 0; f <= n; ++f) {
            double cost = 0.0;
            int action = -1;
            for (size_t t = 0; t < static_cast<size_t>(copies); ++t) {
                const double c = best_cost[t * stride + f];
                const int a = best_action[t * stride + f];
                if (a >= 0 && (action < 0 || c < cost || (c == cost && a < action))) {
                    cost = c;
                    action = a;
                }
            }
            if (action >= 0 && (kept.empty() || cost < running)) {
                kept.push_back({action, f, cost});
                running = cost;
            }
        }
        std::sort(kept.begin(), kept.end(), [](const Point& x, const Point& y) { return x.action < y.action; });
        auto& solutions = front.GetMutableSolutions();
        solutions.reserve(solutions.size() + kept.size());
        for (const Point& p : kept) {
            solutions.emplace_back(p.action, RecourseSolution{p.cost, p.flip, p.action, n});
        }
    }

    // num_threads 1: no parallel region (for fronts built in parallel by the caller, one per thread)
    template <class OT, class CostFlipAt>
    void BuildParetoFront(Container<OT>& front, const uint32_t n, const uint32_t num_actions, const int num_threads,
                          CostFlipAt cost_flip_at) {
        const size_t buckets = static_cast<size_t>(n) + 1;
        const int threads = std::max(1, num_threads);
        std::vector<double> best_cost(static_cast<size_t>(threads) * buckets, 0.0);
        std::vector<int> best_action(static_cast<size_t>(threads) * buckets, -1);
        // the cheapest action per flip count over actions [begin, end) into one thread's buckets
        const auto scan = [&](size_t t, int begin, int end) {
            double* cost_t = best_cost.data() + t * buckets;
            int* action_t = best_action.data() + t * buckets;
            for (int a = begin; a < end; ++a) {
                const auto [cost, flip] = cost_flip_at(a);
                runtime_assert(flip <= n);
                KeepCheapest(cost_t, action_t, a, cost, flip);
            }
        };
        if (threads == 1) {
            scan(0, 0, static_cast<int>(num_actions));
        } else {
            // dynamic blocks: the faster cores of a hybrid CPU take more of them
            const int block = std::max(64, static_cast<int>(num_actions / (static_cast<uint32_t>(threads) * 4)));
            const int num_blocks = (static_cast<int>(num_actions) + block - 1) / block;
            #ifdef _OPENMP
            #pragma omp parallel num_threads(threads)
            #endif
            {
                #ifdef _OPENMP
                const size_t t = static_cast<size_t>(omp_get_thread_num());
                #pragma omp for schedule(dynamic, 1)
                #else
                const size_t t = 0;
                #endif
                for (int b = 0; b < num_blocks; ++b) {
                    scan(t, b * block, std::min(static_cast<int>(num_actions), (b + 1) * block));
                }
            }
        }
        ParetoFrontFromBuckets(front, n, threads, best_cost.data(), best_action.data(), buckets);
    }
}
