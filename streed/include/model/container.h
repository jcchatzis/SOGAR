#pragma once
#include "base.h"
#include "model/node.h"

namespace STreeD {
	// Timing statistics for StrictDominates optimization
	struct StrictDominatesStats {
		static inline double total_time_binary_search = 0.0;
		static inline double total_time_linear_scan = 0.0;
		static inline size_t count_binary_search = 0;
		static inline size_t count_linear_scan = 0;

		static void PrintStats() {
			std::cout << "StrictDominates Stats:" << std::endl;
			std::cout << "  Binary search: " << count_binary_search << " calls, "
			          << total_time_binary_search << "s total, "
			          << (count_binary_search > 0 ? total_time_binary_search / count_binary_search * 1000000 : 0)
			          << " µs avg" << std::endl;
			std::cout << "  Linear scan: " << count_linear_scan << " calls, "
			          << total_time_linear_scan << "s total, "
			          << (count_linear_scan > 0 ? total_time_linear_scan / count_linear_scan * 1000000 : 0)
			          << " µs avg" << std::endl;
		}
	};

	typedef std::make_signed_t<std::size_t> ssize_t;

    /*
    * Container for solutions of type Node<OT>
    * Only necessary for partially ordered Optimization tasks
    */
	template <class OT>
	class Container {
	public:

		Container() = default;
		Container(const Container<OT>& other) : solutions(other.solutions), max_num_nodes(other.max_num_nodes), max_depth(other.max_depth) {}

        // Add a node and use OT::Dominates to check for dominance and remove dominated solutions
		inline void Add(const Node<OT>& node) { InternalAdd<false>(node); }
		
        // Same as `if (StrictDominates(node)) return false; Add(node); return true;` in one pass over the solutions
        bool AddUnlessStrictlyDominated(const Node<OT>& node) {
            if constexpr (OT::check_unique) {
                if (StrictDominates(node)) return false;
                Add(node);
                return true;
            } else {
                // Most nodes are rejected, so the first pass only looks for a dominating solution (as StrictDominates and
                // Add do). Solutions built from a SolType have no tree nodes, so Container::Dominates is OT::Dominates here
                bool equal_found = false; // a solution equal to node: Add would not change the container
                for (const auto& n : solutions) {
                    if (OT::Dominates(n.solution, node.solution)) {
                        if (n.solution != node.solution) return false;
                        equal_found = true;
                    }
                }
                if (equal_found) return true;
                solutions.erase(std::remove_if(solutions.begin(), solutions.end(),
                    [&node](const Node<OT>& n) -> bool { return OT::Dominates(node.solution, n.solution); }),
                    solutions.end());
                solutions.push_back(node);
                return true;
            }
        }

        // Add a node and use OT::DominatesInv to check for reverse dominance and remove reverse dominated solutions
        inline void AddInv(const Node<OT>& node) { InternalAdd<true>(node); }

        // Add a node and use OT::DominatesD0 to check for root node dominance and remove dominated solutions
		inline void AddD0(OT* task, const Node<OT>& node) { InternalAddD0<false>(task, node); }
		
        // Add a node and use OT::DominatesD0Inv to check for root node reverse dominance and remove reverse dominated solutions
        inline void AddInvD0(OT* task, const Node<OT>& node) { InternalAddD0<true>(task, node); }

        // Add a solution using Add, except if a maximum size is exceeded. Then merge with the most similar solution
		inline void AddOrMerge(const Node<OT>& node, size_t max_size) { MapUniques u{ uniques }; InternalAddOrMerge<false, false>(node, max_size, u); }
		
        // Add a solution using Add, except if a maximum size is exceeded. Then inverse merge with the most similar solution
        inline void AddOrInvMerge(const Node<OT>& node, size_t max_size) { MapUniques u{ uniques }; InternalAddOrMerge<false, true>(node, max_size, u); }
		
        // Add a solution using AddInv, except if a maximum size is exceeded. Then merge with the most similar solution
        inline void AddInvOrMerge(const Node<OT>& node, size_t max_size) { MapUniques u{ uniques }; InternalAddOrMerge<true, false>(node, max_size, u); }
		
        // Add a solution using AddInv, except if a maximum size is exceeded. Then inverse merge with the most similar solution
        inline void AddInvOrInvMerge(const Node<OT>& node, size_t max_size) { MapUniques u{ uniques }; InternalAddOrMerge<true, true>(node, max_size, u); }
		
        // Iteratively add solutions
		inline void Add(const Container<OT>& container) { for (const auto& node : container.solutions) Add(node); }
		
        // Iteratively inverse add solutions
        inline void AddInv(const Container<OT>& container) { for (const auto& node : container.solutions) AddInv(node); }
		
        // Iteratively add solutions using AddD0
        inline void AddD0(OT* task, const Container<OT>& container) { for (const auto& node : container.solutions) AddD0(task, node); }

        // Iteratively AddOrMerge solutions
		inline void AddOrMerge(const Container<OT>& container, size_t max_size) { for (const auto& node : container.solutions) AddOrMerge(node, max_size); }
		
        // Iteratively AddOrInvMerge solutions
        inline void AddOrInvMerge(const Container<OT>& container, size_t max_size) { for (const auto& node : container.solutions) AddOrInvMerge(node, max_size); }

        // Same result as AddOrInvMerge(container, max_size) on an empty container (after Clear()), with the unique check
        // in a flat vector instead of the map: no allocation per solution, fast for small containers
        void AddOrInvMergeIntoEmpty(const Container<OT>& container, size_t max_size) {
            thread_local FlatUniques flat;
            flat.Reset(container.solutions.size());
            for (const auto& node : container.solutions) InternalAddOrMerge<false, true>(node, max_size, flat);
        }
		
        // Iteratively AddInvOrMerge solutions
        inline void AddInvOrMerge(const Container<OT>& container, size_t max_size) { for (const auto& node : container.solutions) AddInvOrMerge(node, max_size); }
		
        // Iteratively AddInvOrInvMerge solutions
        inline void AddInvOrInvMerge(const Container<OT>& container, size_t max_size) { for (const auto& node : container.solutions) AddInvOrInvMerge(node, max_size); }

        // Get the number of solutions in this container
		inline size_t Size() const { return solutions.size(); }
		
        // Get the solutions in this container
        inline const std::vector<Node<OT>>& GetSolutions() const { return solutions; }
		
		// Get mutable access to solutions (for batch operations)
		inline std::vector<Node<OT>>& GetMutableSolutions() { return solutions; }

        // Get the ith solution in this container
        inline const Node<OT>& Get(size_t ix) const { return solutions[ix]; }
		
        // Get a mutable reference to the solution at index ix 
        inline Node<OT>& GetMutable(size_t ix) { return solutions[ix]; }

        // Remove all solutions from the container with more than num_nodes nodes
		void FilterOnNumberOfNodes(int num_nodes) {
			solutions.erase(std::remove_if(solutions.begin(), solutions.end(),
            [num_nodes, this](const Node<OT>& n) -> bool {
            return n.NumNodes() > num_nodes;
        }), solutions.end());
		}

        // Checks if this container dominates node
        // If the number of nodes should also be compared, use node_compare = true
		bool Dominates(const Node<OT>& node, bool node_compare = true) const {
			for (size_t i = 0; i < Size(); i++) {
				if (Container<OT>::Dominates(solutions[i], node, node_compare)) return true;
			}
			return false;
		}

        // Checks if this container reverse dominates node
        // If the number of nodes should also be compared, use node_compare = true
        bool DominatesInv(const Node<OT>& node, bool node_compare = true) const {
			for (size_t i = 0; i < Size(); i++) {
				if (Container<OT>::DominatesInv(solutions[i], node, node_compare)) return true;
			}
			return false;
		}

        // Checks if this container stritcly dominates node
		bool StrictDominates(const Node<OT>& node) const {
			for (size_t i = 0; i < Size(); i++) {
				if (Container<OT>::StrictDominates(solutions[i], node)) return true;
			}
			return false;
		}

        // Checks if this container stritcly reverse dominates node
        bool StrictDominatesInv(const Node<OT>& node) const {
			for (size_t i = 0; i < Size(); i++) {
				if (Container<OT>::StrictDominatesInv(solutions[i], node)) return true;
			}
			return false;
		}

        // Checks if node n1 dominates node n2
        // If the number of nodes should also be compared, use node_compare = true
		static bool Dominates(const Node<OT>& n1, const Node<OT>& n2, bool node_compare = true) {
			return OT::Dominates(n1.solution, n2.solution)
				&& (!node_compare
					|| !(n1.solution == n2.solution)
					|| n1.NumNodes() <= n2.NumNodes());
		}

        // Checks if node n1 reverse dominates node n2
        // If the number of nodes should also be compared, use node_compare = true
		static bool DominatesInv(const Node<OT>& n1, const Node<OT>& n2, bool node_compare = true) {
			return OT::DominatesInv(n1.solution, n2.solution)
				&& (!node_compare
					|| !(n1.solution == n2.solution)
					|| n1.NumNodes() <= n2.NumNodes());
		}
		
        // Checks if node n1 strictly dominates node n2
		inline static bool StrictDominates(const Node<OT>& n1, const Node<OT>& n2) {
			return n1.solution != n2.solution && OT::Dominates(n1.solution, n2.solution);
		}

        // Checks if node n1 strictly reverse dominates node n2
		inline static bool StrictDominatesInv(const Node<OT>& n1, const Node<OT>& n2) {
			return n1.solution != n2.solution && OT::DominatesInv(n1.solution, n2.solution);
		}

        // Remove all solutions and the unique map (keeps the vector's capacity, for reuse as scratch space)
		inline void Clear() { solutions.clear(); uniques.clear(); }

        // remove temporary data from the container (such as the unique map)
        // This is useful to reduce memory usage and copy time when storing a container in the cache
		inline void RemoveTempData() { uniques.clear(); }

        // Set the size budget that was used to obtain this solution container
        // currently not used
		inline void SetSizeBudget(int max_depth, int max_num_nodes) { this->max_depth = max_depth; this->max_num_nodes = max_num_nodes; }

	private:

        // Add a node to the container
		template <bool inv>
		void InternalAdd(const Node<OT>& node) {
            
            // Add the node if the container is empty
            if (Size() == 0) {
                solutions.push_back(node);
                if constexpr (OT::check_unique) uniques[node.solution] = node.NumNodes();
                return;
            }

            // Test if the solution is already in the unique map
            // If so, compare the number of nodes and return if it is worse 
            if constexpr (OT::check_unique) {
                auto it = uniques.find(node.solution);
                if (it != uniques.end() && it->second <= node.NumNodes()) return;
                else if (it != uniques.end()) it->second = node.NumNodes();
                else uniques[node.solution] = node.NumNodes();
            }

            if constexpr (true) {
                // Only add it if the node is not dominated by this container.
                // The same pass finds the first solution the node dominates: the removal below only runs from there
                const auto node_dominates = [&node](const Node<OT>& n) -> bool {
                    if constexpr(inv) return Container<OT>::DominatesInv(node.solution, n.solution);
                    else return Container<OT>::Dominates(node.solution, n.solution);
                };
                const size_t size = Size();
                size_t first_dominated = size;
                for (size_t i = 0; i < size; i++) {
                    if constexpr(inv) {
                        if (Container<OT>::DominatesInv(solutions[i].solution, node.solution, 0)) return;
                    } else {
                        if (Container<OT>::Dominates(solutions[i].solution, node.solution, 0)) return;
                    }
                    if (first_dominated == size && node_dominates(solutions[i])) first_dominated = i;
                }

                // Remove dominated solutions from the container
                if (first_dominated != size) {
                    solutions.erase(std::remove_if(solutions.begin() + first_dominated, solutions.end(), node_dominates),
                        solutions.end());
                }

                // Add this solution to the container
                solutions.push_back(node);
            } else {
                // Add the node using binary search, to result in a sorted container.
                // Currently not used. Might be useful for some optimization tasks? ]
                ssize_t l = 0;
                ssize_t u = Size() - 1;
                ssize_t m;

                while (l <= u) {
                    m = (l + u) / 2;
                    if (node.solution == solutions[m].solution) return;
                    if (OT::FrontLT(node.solution, solutions[m].solution)) {
                        u = m - 1;
                    } else {
                        l = m + 1;
                    }
                }

                /* at the end of loop u is position just less than p, l is next position and > p */
                /* if the new point is dominated dont add */
                if (u >= 0 && Container<OT>::Dominates<inv>(solutions[u].solution, node.solution, 0)) return;

                /* Move past dominated points */
                for (; l < Size() && Container<OT>::Dominates<inv>(node.solution, solutions[l].solution, 0); l++);

                /* no points dominated if u+1 == l */
                if (u + 1 == l) {
                    solutions.insert(solutions.begin() + l, node);
                    return;
                }
                /* 1 point dominated if u+2 == l, simply replace */
                if (u + 2 == l) {
                    solutions[u + 1] = node;
                    return;
                }
                solutions[u + 1] = node;
                for (ssize_t i = u + 2; i < Size() && i < (Size() + u - l + 2); i++)
                    solutions[i] = solutions[i + l - u - 2];
                solutions.resize(Size() + u - l + 2);// ->length += u - l + 2;        
            }
        
	    }

		template <bool inv>
		void InternalAddD0(OT* task, const Node<OT>& node) {
			if (Size() == 0) {
				solutions.push_back(node);
				uniques[node.solution] = node.NumNodes();
				return;
			}

			//Test Unique
			auto it = uniques.find(node.solution);
			if (it != uniques.end() && it->second <= node.NumNodes()) return;
			else if (it != uniques.end()) it->second = node.NumNodes();
			else uniques[node.solution] = node.NumNodes();

			for (size_t i = 0; i < Size(); i++) {
                if constexpr(inv) {
                    if (task->DominatesD0Inv(solutions[i].solution, node.solution)) return;
                } else {
                    if (task->DominatesD0(solutions[i].solution, node.solution)) return;
                }
			}

			size_t old_size = solutions.size();
			if constexpr(inv) {
                solutions.erase(std::remove_if(solutions.begin(), solutions.end(),
                    [&node, &task, this](const Node<OT>& n) -> bool {
                    return task->DominatesD0Inv(node.solution, n.solution);
                }), solutions.end());
            } else {
                solutions.erase(std::remove_if(solutions.begin(), solutions.end(),
                    [&node, &task, this](const Node<OT>& n) -> bool {
                    return task->DominatesD0(node.solution, n.solution);
                }), solutions.end());
            }

			solutions.push_back(node);
		}

        // Unique-map stores for InternalAddOrMerge: Find returns the stored node count of a solution (nullptr if absent)
        struct MapUniques {
            std::unordered_map<typename OT::SolType, int>& map;
            int* Find(const typename OT::SolType& sol) { auto it = map.find(sol); return it == map.end() ? nullptr : &it->second; }
            void Set(const typename OT::SolType& sol, int num_nodes) { map[sol] = num_nodes; }
        };
        // FlatUniques: the values in insertion order; above kLinearMax inputs also a hash index (open addressing over
        // `values`, std::hash<SolType> as MapUniques, equality as the linear search), on unless STREED_UNIQUES_HASH=0:
        // the linear Find made the UB reduction quadratic in the UB size (adult D3 UBs of 165-325 points; UB subtracting
        // fold 1 10.3 -> 5.6 s, fold 2 6.3 -> 4.4 s, same solutions, 2026-11-01). Find returns
        // the first stored entry of an equal solution either way (probing visits the earlier entry first), so the
        // results are the same. STREED_UNIQUES_CHECK=1 runs both and compares every Find.
        static bool UniquesHashOn() {
            static const bool on = [] { const char* e = std::getenv("STREED_UNIQUES_HASH"); return e == nullptr || std::strcmp(e, "0") != 0; }();
            return on;
        }
        static bool UniquesCheckOn() {
            static const bool on = [] { const char* e = std::getenv("STREED_UNIQUES_CHECK"); return e != nullptr && std::strcmp(e, "0") != 0; }();
            return on;
        }
        struct FlatUniques {
            static constexpr size_t kLinearMax = 32;
            std::vector<std::pair<typename OT::SolType, int>> values;
            std::vector<int32_t> slots;  // index into values, -1 empty; power-of-2 size
            size_t mask = 0;
            bool hashed = false;
            // for up to n Set calls
            void Reset(size_t n) {
                values.clear();
                hashed = UniquesHashOn() && n > kLinearMax;
                if (!hashed) return;
                size_t cap = 64;
                while (cap < 2 * n) cap <<= 1;
                if (slots.size() != cap) slots.assign(cap, -1);
                else std::fill(slots.begin(), slots.end(), -1);
                mask = cap - 1;
            }
            int* FindLinear(const typename OT::SolType& sol) {
                for (auto& v : values) if (v.first == sol) return &v.second;
                return nullptr;
            }
            int* Find(const typename OT::SolType& sol) {
                if (!hashed) return FindLinear(sol);
                int* found = nullptr;
                for (size_t h = std::hash<typename OT::SolType>()(sol) & mask; slots[h] >= 0; h = (h + 1) & mask) {
                    auto& v = values[slots[h]];
                    if (v.first == sol) { found = &v.second; break; }
                }
                if (UniquesCheckOn() && found != FindLinear(sol)) {
                    std::cout << "UNIQUES MISMATCH: hashed and linear Find differ (" << values.size() << " values)" << std::endl;
                    std::exit(1);
                }
                return found;
            }
            void Set(const typename OT::SolType& sol, int num_nodes) {
                if (hashed) {
                    if (2 * (values.size() + 1) > slots.size()) {  // more Sets than Reset expected: rehash larger
                        slots.assign(2 * slots.size(), -1);
                        mask = slots.size() - 1;
                        for (size_t i = 0; i < values.size(); ++i) {
                            size_t h = std::hash<typename OT::SolType>()(values[i].first) & mask;
                            while (slots[h] >= 0) h = (h + 1) & mask;
                            slots[h] = static_cast<int32_t>(i);
                        }
                    }
                    size_t h = std::hash<typename OT::SolType>()(sol) & mask;
                    while (slots[h] >= 0) h = (h + 1) & mask;
                    slots[h] = static_cast<int32_t>(values.size());
                }
                values.emplace_back(sol, num_nodes);
            }
        };

		template <bool inv, bool merge_inv, class Uniques>
		void InternalAddOrMerge(const Node<OT>& node, size_t max_size, Uniques& uniq) {
        // When the merge goes the same way as the dominance (inv == merge_inv), every node added so far stays dominated
        // by some node in the container (a merge only makes the kept node dominate more), so the dominance loop below
        // rejects a repeated solution anyway and the unique map is not needed
        constexpr bool use_uniques = OT::check_unique || inv != merge_inv;
        if (Size() == 0) {
            solutions.push_back(node);
            if constexpr (use_uniques) uniq.Set(node.solution, node.NumNodes());
            return;
        }

        //Test Unique
        if constexpr (use_uniques) {
            int* seen = uniq.Find(node.solution);
            if (seen != nullptr && *seen <= node.NumNodes()) return;
            else if (seen != nullptr) *seen = node.NumNodes();
            else uniq.Set(node.solution, node.NumNodes());
        }


        for (size_t i = 0; i < Size(); i++) {
            if constexpr(inv) {
                if (Container<OT>::DominatesInv(solutions[i].solution, node.solution, 0)) return;
            } else {
                if (Container<OT>::Dominates(solutions[i].solution, node.solution, 0)) return;
            }
            
        }

        size_t old_size = solutions.size();
        if constexpr(inv) {
            solutions.erase(std::remove_if(solutions.begin(), solutions.end(),
                [&node](const Node<OT>& n) -> bool {
                return Container<OT>::DominatesInv(node.solution, n.solution);
            }), solutions.end());
        } else {
            solutions.erase(std::remove_if(solutions.begin(), solutions.end(),
                [&node](const Node<OT>& n) -> bool {
                return Container<OT>::Dominates(node.solution, n.solution);
        }), solutions.end());
        }
        

        if (solutions.size() < max_size) {
            solutions.push_back(node);
        } else {
            size_t most_similar = 0;
            double min_diff = DBL_MAX;
            double diff;
            for (size_t i = 0; i < Size(); i++) {
                diff = OT::CalcDiff(solutions[i].solution, node.solution);
                if (diff < min_diff) {
                    most_similar = i;
                    min_diff = diff;
                }
            }
            auto& sim_node = solutions[most_similar];
            if constexpr(merge_inv) {
                OT::MergeInv(node.solution, sim_node.solution, sim_node.solution);
            } else {
                OT::Merge(node.solution, sim_node.solution, sim_node.solution);
            }
            
            
            if constexpr(inv) {
                solutions.erase(std::remove_if(solutions.begin(), solutions.end(),
                    [&node, this](const Node<OT>& n) -> bool {
                    return Container<OT>::StrictDominatesInv(node.solution, n.solution);
            }), solutions.end());
            } else {
                solutions.erase(std::remove_if(solutions.begin(), solutions.end(),
                    [&node, this](const Node<OT>& n) -> bool {
                    return Container<OT>::StrictDominates(node.solution, n.solution);
            }), solutions.end());
            }
            
        }
    }

        // The list of all solutions
		std::vector<Node<OT>> solutions;
        
        // A map of solutions to node count. For quick checking if an equivalent solution is already
        // part of this container, and how many nodes were used for this solution
        // Only relevant if OT::check_unique is true
		std::unordered_map<typename OT::SolType, int> uniques; 
		
        int max_num_nodes{ 0 }; // This value is currently not used
		int max_depth{ 0 };     // This value is currently not used
	};

}