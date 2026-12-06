#pragma once

namespace STreeD {

	struct Statistics {
		Statistics() {
			num_terminal_nodes_with_node_budget_one = 0;
			num_terminal_nodes_with_node_budget_two = 0;
			num_terminal_nodes_with_node_budget_three = 0;

			total_time = 0;
			time_in_terminal_node = 0;
			time_merging = 0;
			time_lb_merging = 0;
			time_ub_subtracting = 0;
			time_reconstructing = 0;

			num_cache_hit_nonzero_bound = 0;
			num_cache_hit_optimality = 0;
			time_lb_computation = 0;
			merge_calls = 0;
			substructing_calls = 0;
			merge_prod = 0;

			time_leaf_wrapper = 0;
			leaf_wrapper_calls = 0;
			leaf_front_points = 0;
			sub_trivial_calls = 0;
			sub_ub_size = sub_ub_size_max = 0;
			sub_sols_size = sub_sols_size_max = 0;
			sub_corner_size = sub_corner_size_max = 0;
			sub_out_size = sub_out_size_max = 0;
			sub_merge_pairs = 0;
			merge_index_merges = merge_index_candidates = merge_index_rejected = merge_index_check_bad = 0;
			merge_skip_merges = merge_skip_queries = 0;
			merge_live_merges = merge_live_dense = merge_live_accepted = merge_live_ub_inserted = merge_live_sols_inserted = 0;
			merge_live_above_cap = merge_live_check_merges = merge_live_check_bad = 0;
		}

		void Print() {
			std::cout << "Total time elapsed: " << total_time << std::endl;
			std::cout << "\tTerminal time: " << time_in_terminal_node << std::endl;
			std::cout << "\tMerging time: " << time_merging << std::endl;
			std::cout << "\tLB Merging time: " << time_lb_merging << std::endl;
			std::cout << "\tUB Substracting time: " << time_ub_subtracting << std::endl;
			std::cout << "\tReconstructing time: " << time_reconstructing << std::endl;
			
			std::cout << "Terminal calls: " << num_terminal_nodes_with_node_budget_one + num_terminal_nodes_with_node_budget_two + num_terminal_nodes_with_node_budget_three << std::endl;
			std::cout << "\tTerminal 1 node: " << num_terminal_nodes_with_node_budget_one << std::endl;
			std::cout << "\tTerminal 2 node: " << num_terminal_nodes_with_node_budget_two << std::endl;
			std::cout << "\tTerminal 3 node: " << num_terminal_nodes_with_node_budget_three << std::endl;

			const size_t full = substructing_calls - sub_trivial_calls;
			const auto avg = [](size_t sum, size_t n) { return n ? double(sum) / double(n) : 0.0; };
			std::cout << "Leaf wrapper (Solver::SolveLeafNode): " << time_leaf_wrapper << "s over " << leaf_wrapper_calls
				<< " calls, avg front " << avg(leaf_front_points, leaf_wrapper_calls) << " points" << std::endl;
			std::cout << "UB subtracting: " << substructing_calls << " calls, " << sub_trivial_calls << " trivial (copy UB), "
				<< full << " full" << std::endl;
			std::cout << "\tUB size     avg " << avg(sub_ub_size, full) << " max " << sub_ub_size_max << std::endl;
			std::cout << "\tsols size   avg " << avg(sub_sols_size, full) << " max " << sub_sols_size_max << std::endl;
			std::cout << "\tcorners     avg " << avg(sub_corner_size, full) << " max " << sub_corner_size_max << std::endl;
			std::cout << "\tupdated UB  avg " << avg(sub_out_size, full) << " max " << sub_out_size_max << std::endl;
			std::cout << "\tcorner merge pairs avg " << avg(sub_merge_pairs, full) << std::endl;
			if (merge_index_merges > 0) {
				std::cout << "Merge index: " << merge_index_merges << " of " << merge_calls << " merges, "
					<< merge_index_rejected << " of " << merge_index_candidates << " candidates rejected by it";
				if (merge_skip_merges > 0) std::cout << " (" << merge_skip_merges << " merges skipping runs: " << merge_skip_queries << " index queries)";
				if (merge_index_check_bad != size_t(-1)) std::cout << ", check: " << merge_index_check_bad << " wrong";
				std::cout << std::endl;
			}
			if (merge_live_merges > 0) {
				std::cout << "Merge live: " << merge_live_merges << " merges (" << merge_live_dense << " dense index), "
					<< merge_live_accepted << " candidates accepted, " << merge_live_ub_inserted << " into the UB, "
					<< merge_live_sols_inserted << " into the solutions";
				if (merge_live_above_cap > 0) std::cout << ", " << merge_live_above_cap << " ABOVE THE FLIP CAP";
				if (merge_live_check_merges > 0) std::cout << "; check: " << merge_live_check_merges << " merges compared, "
					<< merge_live_check_bad << " differ";
				std::cout << std::endl;
			}
		}

		size_t num_terminal_nodes_with_node_budget_one;
		size_t num_terminal_nodes_with_node_budget_two;
		size_t num_terminal_nodes_with_node_budget_three;

		size_t num_cache_hit_optimality;
		size_t num_cache_hit_nonzero_bound;


		double total_time;
		double time_in_terminal_node;
		double time_lb_merging;
		double time_ub_subtracting;
		double time_merging;
		double time_reconstructing;
		double time_lb_computation;
		size_t merge_calls;
		size_t substructing_calls;
		size_t merge_prod;

		// Leaf wrapper: Solver::SolveLeafNode including the UB filtering of the task's leaf front
		double time_leaf_wrapper;
		size_t leaf_wrapper_calls;
		size_t leaf_front_points;
		// SubtractUBs (non-total-order path): container sizes per full call, sum and max
		size_t sub_trivial_calls;
		size_t sub_ub_size, sub_ub_size_max;
		size_t sub_sols_size, sub_sols_size_max;
		size_t sub_corner_size, sub_corner_size_max;
		size_t sub_out_size, sub_out_size_max;
		size_t sub_merge_pairs;
		// Merge index (Solver::Merge, STREED_MERGE_INDEX): merges using it, their candidates, those it rejected; with
		// STREED_MERGE_INDEX_CHECK=1 the rejections the full UB scan does not confirm (-1: no check)
		size_t merge_index_merges, merge_index_candidates, merge_index_rejected, merge_index_check_bad;
		// Run skipping (STREED_MERGE_SKIP): merges that tested runs of candidates, and their index queries
		size_t merge_skip_merges, merge_skip_queries;
		// Live merge (STREED_MERGE_LIVE): merges, those with the dense index, candidates accepted (not strictly dominated by
		// the UB), inserted into the UB / the solutions; candidates above the flip cap (must be 0); with
		// STREED_MERGE_LIVE_CHECK=1 the merges compared with the indexed merge and those whose UB or solutions differ
		size_t merge_live_merges, merge_live_dense, merge_live_accepted, merge_live_ub_inserted, merge_live_sols_inserted;
		size_t merge_live_above_cap, merge_live_check_merges, merge_live_check_bad;
	};
}