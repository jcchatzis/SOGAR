#include "solver/solver.h"
#include "utils/debug.h"
#include "utils/utils.h"

namespace STreeD {

	/************************
	*    SolverParameters   *
	************************/

	SolverParameters::SolverParameters(const ParameterHandler& parameters) :
		verbose(parameters.GetBooleanParameter("verbose")),
		use_terminal_solver(parameters.GetBooleanParameter("use-terminal-solver")),
		use_upper_bounding(parameters.GetBooleanParameter("use-upper-bound")),
		use_lower_bounding(parameters.GetBooleanParameter("use-lower-bound")),
		use_task_lower_bounding(parameters.GetBooleanParameter("use-task-lower-bound")),
		similarity_lb(parameters.GetBooleanParameter("use-similarity-lower-bound")),
		minimum_leaf_node_size(int(parameters.GetIntegerParameter("min-leaf-node-size"))) { }

	/************************
	*    AbstractSolver     *
	************************/

	AbstractSolver::AbstractSolver(ParameterHandler& parameters, std::default_random_engine* rng) :
		parameters(parameters), solver_parameters(parameters), rng(rng),
		data_splitter(MAX_DEPTH), progress_tracker(-1), reconstructing(false) { }

	void AbstractSolver::UpdateParameters(const ParameterHandler& parameters) {
		this->parameters = parameters;
		solver_parameters = SolverParameters(parameters);
	}

	/************************
	*    ProgressTracker    *
	************************/

	ProgressTracker::ProgressTracker(int num_features) : num_features(num_features), count(0) {
		double max_dots = 40;
		print_progress_every = int(std::ceil(double(num_features) / max_dots));
		progress_length = std::max(1, int(std::floor(max_dots / double(num_features))));
		Reset();
	}

	void ProgressTracker::Start() {
		start_time = std::chrono::high_resolution_clock::now();
	}

	void ProgressTracker::UpdateProgressCount(int new_count, Statistics& stats) {
		static int leaf_calls_ = 0;
		static int hits_ = 0;
		static double leaf_time_ = 0.0;
		static double leaf_merge_time_ = 0.0;
		for (; count <= new_count; count++) {
			if (count % print_progress_every == 0) {
				double percentage = (double(count) / double(num_features)) * 100.0;
				int leaf_calls = Recourse::GetStaticSolveLeafCallCount();
				int actual_leaves = Recourse::GetStaticActualLeafNodesCount();
				int leaf_cache_hits = Recourse::GetStaticSolveLeafCacheHits();
				double leaf_time = Recourse::GetStaticSolveLeafTotalTime();
				double leaf_merge_time = Recourse::GetStaticSolveLeafMergeTotalTime();
				size_t leaf_cache_size = Recourse::GetStaticLeafCacheSize();
#ifdef USE_CUDA
				// Only one recourse task runs per process: the other one's statistics stay 0
				leaf_calls += RecourseGPU::GetStaticSolveLeafCallCount();
				leaf_cache_hits += RecourseGPU::GetStaticSolveLeafCacheHits();
				leaf_time += RecourseGPU::GetStaticSolveLeafTotalTime();
				leaf_merge_time += RecourseGPU::GetStaticSolveLeafMergeTotalTime();
				leaf_cache_size += RecourseGPU::GetStaticLeafCacheSize();
#endif
#ifdef USE_METAL
				leaf_calls += RecourseMetal::GetStaticSolveLeafCallCount();
				leaf_cache_hits += RecourseMetal::GetStaticSolveLeafCacheHits();
				leaf_time += RecourseMetal::GetStaticSolveLeafTotalTime();
				leaf_merge_time += RecourseMetal::GetStaticSolveLeafMergeTotalTime();
				leaf_cache_size += RecourseMetal::GetStaticLeafCacheSize();
#endif
				auto now = std::chrono::system_clock::now();
				auto now_time_t = std::chrono::system_clock::to_time_t(now);
				auto now_tm = std::localtime(&now_time_t);
				int width = std::to_string(num_features).length();
				std::cout << "Progress: " << std::fixed << std::setprecision(1)
				          << std::setw(5) << percentage << "% (" << std::setw(width) << count << "/" << num_features << ")"
				          << " | Time: " << std::put_time(now_tm, "%H:%M:%S")
				          << " | SolveLeafNode: " << leaf_calls << " [" << leaf_calls - leaf_calls_ << ", " << leaf_calls - leaf_calls_ - (leaf_cache_hits - hits_) << "]"
				          << " | ActualLeaves: " << actual_leaves
				          << " (" << std::setprecision(1) << leaf_time << "s, " << leaf_time - leaf_time_ << "s) gpu: (" << leaf_merge_time << "s, " << leaf_merge_time - leaf_merge_time_ << ") " << "sub: " << stats.time_ub_subtracting << "[" << stats.substructing_calls << "]" << " merge: " << stats.time_merging << " [" << stats.merge_calls  << "] [hits = " << leaf_cache_hits << ", size = " << leaf_cache_size << "]" << std::endl;
				          	//" term: " << stats.time_in_terminal_node << " recon: " << stats.time_reconstructing << " lbmerge: " << stats.time_lb_merging << " total: " << stats.total_time << "s" << " lbcomp: " << stats.time_lb_computation << std::endl;
				leaf_calls_ = leaf_calls;
				hits_ = leaf_cache_hits;
				leaf_time_ = leaf_time;
				leaf_merge_time_ = leaf_merge_time;
			}
		}
	}

	void ProgressTracker::Done() {
		std::cout << std::endl;  // Final newline after 100%
	}

	// The SolveLeafNode calls so far, the count of the progress line (only one recourse task runs per process: the
	// other ones' counts stay 0); printed when a depth is done
	static int SolveLeafCalls() {
		int calls = Recourse::GetStaticSolveLeafCallCount();
#ifdef USE_CUDA
		calls += RecourseGPU::GetStaticSolveLeafCallCount();
#endif
#ifdef USE_METAL
		calls += RecourseMetal::GetStaticSolveLeafCallCount();
#endif
		return calls;
	}


	/************************
	*        Solver         *
	************************/

	template<class OT>
	Solver<OT>::Solver(ParameterHandler& parameters, std::default_random_engine* rng) : AbstractSolver(parameters, rng) {
		task = new OT(parameters);
	}

	template<class OT>
	Solver<OT>::~Solver() {
		if (cache != nullptr) delete cache;
		if constexpr (OT::use_terminal) {
			if (terminal_solver1 != nullptr) delete terminal_solver1;
			if (terminal_solver2 != nullptr) delete terminal_solver2;
		}
		if constexpr (OT::element_additive) {
			if (similarity_lower_bound_computer != nullptr) delete similarity_lower_bound_computer;
		}
		if (task != nullptr) delete task;
	}

	template<class OT>
	std::shared_ptr<SolverResult> Solver<OT>::Solve(const ADataView& _train_data) {
		stopwatch.Initialise(parameters.GetFloatParameter("time"));
		InitializeSolver(_train_data);

		Solver<OT>::Context root_context;

		auto result = InitializeSol<OT>();
		if (CheckEmptySol<OT>(global_UB)) {
			global_UB = InitializeSol<OT>();
			if constexpr (std::is_same<Solver<OT>::SolType, double>::value || std::is_same<Solver<OT>::SolType, int>::value) {
				double ub = parameters.GetFloatParameter("upper-bound");
				if (std::abs(ub - INT32_MAX) < 1 && std::is_same<Solver<OT>::SolType, double>::value) {
					ub = DBL_MAX;
				}
				AddSol<OT>(global_UB, Node<OT>(ub));
			}
			result = SolveLeafNode(train_data, root_context, global_UB);
		}

		// If all number of nodes options should be considered, set min_num_nodes to 1, else to max
		int min_num_nodes = int(parameters.GetIntegerParameter("max-num-nodes"));
		if (parameters.GetBooleanParameter("all-trees")) { min_num_nodes = 1; }

		int max_num_nodes = int(parameters.GetIntegerParameter("max-num-nodes"));
		int max_depth = std::min(int(parameters.GetIntegerParameter("max-depth")), max_num_nodes);
		int max_depth_searched = int(parameters.GetIntegerParameter("max-depth"));
		max_depth_finished = 0;
		if (min_num_nodes != max_num_nodes) {
			// For each number of nodes that should be considered, find the optimal solution
			for (int num_nodes = min_num_nodes; num_nodes <= max_num_nodes; num_nodes++) {
				if (!stopwatch.IsWithinTimeLimit()) { break; }
				if (solver_parameters.verbose) {
					progress_tracker.Reset();
					std::cout << "Search n = " << std::setw(3) << num_nodes << " | ";
				}
				max_depth = std::min(int(parameters.GetIntegerParameter("max-depth")), num_nodes);
				IncrementalResetCache();
				auto sol = SolveSubTree(train_data, root_context, global_UB, max_depth, num_nodes);
				max_depth_searched = max_depth;
				max_depth_finished = int_log2(num_nodes + 1);
				AddSols<OT>(task, 0, result, sol);
				AddSols<OT>(global_UB, sol);
				if constexpr (OT::total_order) {
					if (result.IsFeasible()) {
						global_UB.solution = global_UB.solution = result.solution - OT::minimum_difference;
					}
				}
				if (solver_parameters.verbose) {
					progress_tracker.Done();
					std::cout << " | " << std::setw(5) << stopwatch.TimeElapsedInSeconds() << " seconds | SolveLeafNode: " << SolveLeafCalls() << " ";
					if constexpr (OT::total_order) {
						std::cout << " Solution = " << std::setw(5) << OT::SolToString(result.solution) << std::endl;
					} else {
						std::cout << std::endl;
					}
				}
				if (!stopwatch.IsWithinTimeLimit()) break;
			}
		} else {
			// Search for trees of increasing depth
			int min_max_depth = std::min(2, max_depth);
			for (int _max_depth = min_max_depth; _max_depth <= max_depth; _max_depth++) {
				int _num_nodes = std::min(max_num_nodes, (1 << _max_depth) - 1);
				if (solver_parameters.verbose ) {
					progress_tracker.Reset();
					std::cout << "Search d (_max_depth) = " << std::setw(2) << _max_depth << " | " << std::endl;
				}
				solver_parameters.use_lower_bound_early_stop = !sparse_objective || _max_depth == max_depth;
				IncrementalResetCache();
				auto sol = SolveSubTree(train_data, root_context, global_UB, _max_depth, _num_nodes);
				AddSols<OT>(task, 0, result, sol);
				AddSols<OT>(global_UB, sol);
				if constexpr (OT::total_order) {
					if (result.IsFeasible()) {
						global_UB.solution = std::min(global_UB.solution, result.solution - OT::minimum_difference);
					}
				}
				max_depth_searched = _max_depth;
				max_depth_finished = _max_depth;
				if (solver_parameters.verbose) {
					progress_tracker.Done();
					std::cout << " | " << std::setw(5) << stopwatch.TimeElapsedInSeconds() << " seconds | SolveLeafNode: " << SolveLeafCalls() << " ";
					if constexpr (OT::total_order) {
						std::cout << " Solution = " << std::setw(5) << OT::SolToString(result.solution) << std::endl;
					} else {
						std::cout << std::endl;
					}
				}
				if (!stopwatch.IsWithinTimeLimit()) break;
			}
		}

		// Evaluate the results
		auto solver_result = std::make_shared<SolverTaskResult<OT>>();
		solver_result->is_proven_optimal = stopwatch.IsWithinTimeLimit();
		reconstructing = true;
		if constexpr (OT::total_order) {
			if (result.IsFeasible()) {
				clock_t clock_start = clock();
				int depth = int_log2(result.NumNodes() + 1);
				for (; depth <= max_depth_searched && depth <= result.NumNodes(); depth++) {
					if (cache->IsOptimalAssignmentCached(train_data, root_context.GetBranch(), depth, result.NumNodes())
						&& cache->RetrieveOptimalAssignment(train_data, root_context.GetBranch(), depth, result.NumNodes()) == result) {
						break;
					}
				}
				depth = std::min(depth, max_depth_searched);
				auto tree = ConstructOptimalTree(result, train_data, root_context, depth, result.NumNodes());
				stats.time_reconstructing += double(clock() - clock_start) / CLOCKS_PER_SEC;
				auto score = InternalTrainScore<OT>::ComputeTrainPerformance(&data_splitter, task, tree.get(), train_data);
				PostProcessTree(tree);
				solver_result->AddSolution(tree, score);
			}
		} else {
			for (auto& s : result->GetSolutions()) {
				clock_t clock_start = clock();
				auto tree = ConstructOptimalTree(s, train_data, root_context, max_depth_searched, int(parameters.GetIntegerParameter("max-num-nodes")));
				stats.time_reconstructing += double(clock() - clock_start) / CLOCKS_PER_SEC;
				auto score = InternalTrainScore<OT>::ComputeTrainPerformance(&data_splitter, task, tree.get(), train_data);
				PostProcessTree(tree);
				solver_result->AddSolution(tree, score);
			}
		}
		stats.total_time += stopwatch.TimeElapsedInSeconds();
		if (solver_parameters.verbose) {
			stats.Print();
		}

		return solver_result;
	}

	template<class OT>
	void Solver<OT>::InitializeSolver(const ADataView& _train_data, bool reset) {
		// Initialize reconstructing state to false
		reconstructing = false;

		// Initialize the progress tracker
		progress_tracker = ProgressTracker(_train_data.NumFeatures());
		progress_tracker.Start();  // Start timing

		// Inform the task about the solver parameters
		task->UpdateParameters(parameters);

		// If the training data is the same, the cache does not need to be repopulated
		// Except if the hyper tune configuration sets reset to true
		if (!reset && org_train_data == _train_data) return;

		// Update the data objects, and inform the task about the new data
		org_train_data = _train_data;
		PreprocessTrainData(org_train_data, train_data);
		train_summary = DataSummary(train_data);
		task->InformTrainData(train_data, train_summary);

		// Reset the cache, data split cache, terminal solvers, sim-bound computer
		ResetCache();
		if constexpr (OT::use_terminal) {
			if (terminal_solver1 != nullptr) delete terminal_solver1;
			if (terminal_solver2 != nullptr) delete terminal_solver2;
			terminal_solver1 = new TerminalSolver<OT>(this);
			terminal_solver2 = new TerminalSolver<OT>(this);
		}

		// Disable data split cache, if so configured
		if (!solver_parameters.cache_data_splits) data_splitter.Disable();
		data_splitter.Clear();

		// Initialize the global UB with an empty solution
		global_UB = InitializeSol<OT>();
	}

	template <class OT>
	void Solver<OT>::InitializeTest(const ADataView& _test_data, bool reset) {
		// If the training data is the same, the cache does not need to be repopulated
		// Except if the hyper tune configuration sets reset to true
		if (!reset && org_test_data == _test_data) return;

		// Update the data objects, and inform the task about the new data
		org_test_data = _test_data;
		PreprocessTestData(org_test_data, test_data);
		test_summary = DataSummary(test_data);
		task->InformTestData(test_data, test_summary);

		data_splitter.Clear(true);
	}

	template <class OT>
	void Solver<OT>::ResetCache() {
		if (cache != nullptr) delete cache;
		cache = new Cache<OT>(parameters, MAX_DEPTH, train_data.Size());
		if (!solver_parameters.use_lower_bounding) cache->DisableLowerBoundCaching();
		// Only use the similarity lower bound computer if the optimization task is element-wise additive
		if constexpr (OT::element_additive) {
			if (similarity_lower_bound_computer != nullptr) delete similarity_lower_bound_computer;
			similarity_lower_bound_computer = new SimilarityLowerBoundComputer<OT>(task,
				NumLabels(), MAX_DEPTH, int(parameters.GetIntegerParameter("max-num-nodes")), train_data.Size());
			if (!solver_parameters.similarity_lb) similarity_lower_bound_computer->Disable();
		} else {
			solver_parameters.similarity_lb = false;
		}
	}

	template <class OT>
	void Solver<OT>::IncrementalResetCache() {
		if constexpr (OT::element_additive) {
			if (similarity_lower_bound_computer) similarity_lower_bound_computer->Reset();
		}
	}

	template <class OT>
	typename Solver<OT>::SolContainer Solver<OT>::SolveSubTree(ADataView & data, const Solver<OT>::Context& context, typename Solver<OT>::SolContainer UB_, int org_max_depth, int org_num_nodes) {
		int max_depth = org_max_depth, num_nodes = org_num_nodes;
		runtime_assert(0 <= max_depth && max_depth <= num_nodes);
		if (!stopwatch.IsWithinTimeLimit()) { return InitializeSol<OT>(); }

		const Branch& branch = context.GetBranch();
		auto UB = CopySol<OT>(UB_); // Make a copy  of the UB, because we are going to update it, but these updates should not be passed to higher nodes

		ReduceNodeBudget(data, context, UB, max_depth, num_nodes);

		if (max_depth == 0 || num_nodes == 0) {
			Recourse::IncrementActualLeafNodesCount();
			return SolveLeafNode(data, context, UB);
		}

		// Check Cache
		{
			auto results = cache->RetrieveOptimalAssignment(data, branch, max_depth, num_nodes);
			if (!CheckEmptySol<OT>(results)) {
				return results;
			}
		}

		auto solutions = InitializeSol<OT>();
		auto leaf_solutions = InitializeSol<OT>();
		if (solver_parameters.use_lower_bounding) {
			if constexpr (OT::element_additive) {
				// Update the cache using the similarity-based lower bound
				// If an optimal solution was found in the process, return it
				bool updated_optimal_solution = UpdateCacheUsingSimilarity(data, branch, max_depth, num_nodes);
				if (updated_optimal_solution) {
					auto results = cache->RetrieveOptimalAssignment(data, branch, max_depth, num_nodes);
					if (!CheckEmptySol<OT>(results)) {
						//stats.num_cache_hit_optimality++;
						return results;
					}
				}
			}

			//Check LB > UB and return infeasible if true
			auto lower_bound = InitializeLB<OT>();
			ComputeLowerBound(data, context, lower_bound, max_depth, num_nodes, false);

			if (solver_parameters.use_upper_bounding && LeftStrictDominatesRight<OT>(UB, lower_bound)) {
				cache->UpdateMaxDepthSearched(data, branch, org_max_depth);
				return InitializeSol<OT>();
			}

			//Check lower-bound vs leaf node solution and return if same
			auto empty_UB = InitializeSol<OT>();
			leaf_solutions = SolveLeafNode(data, context, empty_UB);
			if (LeftStrictDominatesRight<OT>(leaf_solutions, lower_bound)) {
				cache->UpdateMaxDepthSearched(data, branch, org_max_depth);
				return InitializeSol<OT>();
			}
			if (SolutionsEqual<OT>(lower_bound, leaf_solutions)) {
				cache->StoreOptimalBranchAssignment(data, branch, leaf_solutions, org_max_depth, org_num_nodes);
				return leaf_solutions;
			}

			solutions = SolveLeafNode(data, context, UB);
			if (!SatisfiesMinimumLeafNodeSize(data, 2))
				return solutions;

			// search for solutions in the cache for lower depth limits
			int current_depth = branch.Depth();
			for (int lower_max_depth = max_depth - 1; lower_max_depth > 0; lower_max_depth--) {
				int lower_num_nodes = std::min(num_nodes, 1 << (lower_max_depth)-1);
				if (cache->IsOptimalAssignmentCached(data, branch, lower_max_depth, lower_num_nodes)) {
					const auto cached_sols = cache->RetrieveOptimalAssignment(data, branch, lower_max_depth, lower_num_nodes);
					if constexpr (OT::total_order) {
						if (solver_parameters.use_upper_bounding && LeftStrictDominatesRight<OT>(UB, cached_sols)) break;
						AddSols<OT>(task, current_depth, solutions, cached_sols);
						AddSols<OT>(UB, cached_sols);
					} else {
						for (auto& sol : cached_sols->GetSolutions()) {
							if (solver_parameters.use_upper_bounding && UB->StrictDominates(sol)) continue;
							AddSol<OT>(task, current_depth, solutions, sol);
							UpdateUB(context, UB, sol);
						}
					}
					break;
				}
			}
			auto branch_lb = InitializeLB<OT>();
			ComputeLowerBound(data, context, branch_lb, max_depth, num_nodes, true);
			if (!CheckEmptySol<OT>(solutions) && LeftDominatesRight<OT>(solutions, branch_lb)) {
				cache->StoreOptimalBranchAssignment(data, branch, solutions, org_max_depth, org_num_nodes);
				return solutions;
			}
		} else {
			solutions = SolveLeafNode(data, context, UB);
		}

		// Use the specialised algorithm for small trees
		if constexpr (OT::use_terminal) {
			if (IsTerminalNode(max_depth, num_nodes)) {
				if (solver_parameters.use_upper_bounding) AddRootRelaxSols<OT>(task, branch, UB, leaf_solutions);
				return SolveTerminalNode(data, context, UB, max_depth, num_nodes);
			}
		}

		// In all other cases, run the recursive general case
		return SolveSubTreeGeneralCase(data, context, UB, solutions, max_depth, num_nodes);
	}

	template <class OT>
	typename Solver<OT>::SolContainer Solver<OT>::SolveSubTreeGeneralCase(ADataView& data, const Solver<OT>::Context& context, typename Solver<OT>::SolContainer& UB, typename Solver<OT>::SolContainer& solutions, int max_depth, int num_nodes) {
		runtime_assert(max_depth <= num_nodes);

		const Branch& branch = context.GetBranch();
		auto orgUB = CopySol<OT>(UB); // Copy the original UB and keep it, in case this branch is infeasible. The original UB can then be stored as LB
		auto infeasible_lb = InitializeSol<OT>();
		int current_depth = branch.Depth();
		const int max_size_subtree = std::min((1 << (max_depth - 1)) - 1, num_nodes - 1); //take the minimum between a full tree of max_depth or the number of nodes - 1
		const int min_size_subtree = num_nodes - 1 - max_size_subtree;
		typename Solver<OT>::SolContainer lb, left_lower_bound, right_lower_bound;

		auto branch_lb = InitializeLB<OT>();
		ComputeLowerBound(data, context, branch_lb, max_depth, num_nodes, true);

		// Initialize the feature selector
		std::unique_ptr<FeatureSelectorAbstract> feature_selector;
		if (parameters.GetStringParameter("feature-ordering") == "in-order") {
			feature_selector = std::make_unique<FeatureSelectorInOrder>(data.NumFeatures());
		} else if (parameters.GetStringParameter("feature-ordering") == "gini") {
			runtime_assert(!(std::is_same<typename OT::LabelType, double>::value)); // Regression does not work with Gini
			feature_selector = std::make_unique<FeatureSelectorGini>(data.NumFeatures());
		} else if (parameters.GetStringParameter("feature-ordering") == "mse") {
			runtime_assert((std::is_same<typename OT::LabelType, double>::value)); // MSE only works with Regression
			feature_selector = std::make_unique<FeatureSelectorMSE>(data.NumFeatures());
		}  else { std::cout << "Unknown feature ordering strategy!" << std::endl; exit(1); }
		feature_selector->Initialize(data);

		// Depth-1 node: let the task compute all children's leaves in one batch (RecourseGPU with exact sums);
		// the SolveLeafNode calls in the loop below then hit its leaf cache
		// (RecourseGPU also takes the node's branch: it registers the children's leaves by branch)
		constexpr bool prefetch_branch = requires(const OT& t, const ADataView& d, const Branch& b, const std::vector<int>& fs) { t.PrefetchDepthOneLeaves(d, b, fs, 0); };
		constexpr bool prefetch_plain = requires(const OT& t, const ADataView& d, const std::vector<int>& fs) { t.PrefetchDepthOneLeaves(d, fs, 0); };
		if constexpr (prefetch_branch || prefetch_plain) {
			if (max_depth == 1 && !reconstructing) {
				std::vector<int> features;
				for (int f = 0; f < data.NumFeatures(); f++) {
					if (!branch.HasBranchedOnFeature(f) && task->MayBranchOnFeature(f) && !redundant_features[f]) features.push_back(f);
				}
				if constexpr (prefetch_branch) task->PrefetchDepthOneLeaves(data, branch, features, solver_parameters.minimum_leaf_node_size);
				else task->PrefetchDepthOneLeaves(data, features, solver_parameters.minimum_leaf_node_size);
			}
		}
		// Depth-2 node: let the task compute its children's depth-1 batches ahead on a worker thread (RecourseGPU with
		// look-ahead, off with STREED_GPU_LOOKAHEAD=0) while this loop works; the results do not change (a leaf depends only on its instances)
		if constexpr (requires(const OT& t, const ADataView& d, const Branch& b, const std::vector<int>& fs) { t.ScheduleDepthOneChildren(d, b, fs, 0); }) {
			if (max_depth == 2 && !reconstructing) {
				std::vector<int> features;
				for (int f = 0; f < data.NumFeatures(); f++) {
					if (!branch.HasBranchedOnFeature(f) && task->MayBranchOnFeature(f) && !redundant_features[f]) features.push_back(f);
				}
				task->ScheduleDepthOneChildren(data, branch, features, solver_parameters.minimum_leaf_node_size);
			}
		}

		// Loop over each feature
		int f_count = 0;
		while (feature_selector->AreThereAnyFeaturesLeft()) {
			auto start = std::chrono::steady_clock::now();
			if (solver_parameters.verbose && current_depth == 0) {
				progress_tracker.UpdateProgressCount(f_count++, stats);
			}

			if (!stopwatch.IsWithinTimeLimit()) break;
			// if the current set of solutions equals the LB for this branch: break
			if (solver_parameters.use_lower_bound_early_stop && solver_parameters.use_lower_bounding) {
				if (SolutionsEqual<OT>(branch_lb, solutions)) break;
				if (solver_parameters.use_upper_bounding
					&& LeftStrictDominatesRight<OT>(UB, branch_lb)) break;
			}
			int feature = feature_selector->PopNextFeature();
			if (branch.HasBranchedOnFeature(feature)
				|| !task->MayBranchOnFeature(feature)
				|| redundant_features[feature]) continue;
			auto branching_costs = GetBranchingCosts(data, context, feature);
			// Break if the current UB is lower than the constant branching costs (if applicable)
			if constexpr (Solver<OT>::sparse_objective) {
				if (solver_parameters.use_upper_bounding
					&& UB.solution + DBL_DIFF < branching_costs) break;
			}

			// Split the data and skip if the split does not meet the minimum leaf node size requirements
			ADataView left_data;
			ADataView right_data;
			data_splitter.Split(data, branch, feature, left_data, right_data);
			if (!SatisfiesMinimumLeafNodeSize(left_data) || !SatisfiesMinimumLeafNodeSize(right_data)) continue;

			// Generate the context descriptors for the left and richt sub-branch
			Solver<OT>::Context left_context, right_context;
			task->GetLeftContext(data, context, feature, left_context);
			task->GetRightContext(data, context, feature, right_context);
			auto end = std::chrono::steady_clock::now();
			stats.time_lb_computation += std::chrono::duration<double>(end - start).count();
			// switch the left and right branch if the left has more data
			ADataView* left_data_ptr = &left_data;
			ADataView* right_data_ptr = &right_data;
			Solver<OT>::Context* left_context_ptr = &left_context;
			Solver<OT>::Context* right_context_ptr = &right_context;
			bool swap_left_right = false;
			if (left_data.Size() < right_data.Size()) {
				swap_left_right = true;
				std::swap(left_data_ptr, right_data_ptr);
				std::swap(left_context_ptr, right_context_ptr);
			}
			const Branch& left_branch = left_context_ptr->GetBranch();
			const Branch& right_branch = right_context_ptr->GetBranch();

			// Loop over every possible way of distributing the node budget over the left and right subtrees
			for (int left_subtree_size = min_size_subtree; left_subtree_size <= max_size_subtree; left_subtree_size++) {
				int right_subtree_size = num_nodes - left_subtree_size - 1; //the '-1' is necessary since using the parent node counts as a node
				int left_depth = std::min(max_depth - 1, left_subtree_size);
				int right_depth = std::min(max_depth - 1, right_subtree_size);

				// Compute the left and right and combined LBs
				ComputeLeftRightLowerBound(feature, context, branching_costs, lb, left_lower_bound, right_lower_bound,
					*left_data_ptr, *left_context_ptr, left_depth, left_subtree_size, *right_data_ptr, *right_context_ptr, right_depth, right_subtree_size);
				if (solver_parameters.use_upper_bounding && LeftStrictDominatesRight<OT>(UB, lb)) {
					AddSols<OT>(infeasible_lb, lb);
					continue;
				}
				if (solver_parameters.use_lower_bound_early_stop && SolutionsEqual<OT>(lb, solutions)) continue;

				// substract the right LB from the UB to get a UB for the left branch
				auto leftUB = InitializeSol<OT>();
				SubtractUBs(context, UB, right_lower_bound, solutions, branching_costs, leftUB);

				// Solve the left branch
				auto left_solutions = SolveSubTree(*left_data_ptr, *left_context_ptr, leftUB, left_depth, left_subtree_size);

				if (!stopwatch.IsWithinTimeLimit()) break;
				if (CheckEmptySol<OT>(left_solutions)) {
					ComputeLeftRightLowerBound(feature, context, branching_costs, lb, left_lower_bound, right_lower_bound,
						*left_data_ptr, *left_context_ptr, left_depth, left_subtree_size, *right_data_ptr, *right_context_ptr, right_depth, right_subtree_size);
					AddSols<OT>(infeasible_lb, lb);
					continue;
				}

				// substract the left solutions from the UB to get a UB for the right branch
				auto rightUB = InitializeSol<OT>();
				SubtractUBs(context, UB, left_solutions, solutions, branching_costs, rightUB);

				// Solve the right branch
				auto right_solutions = SolveSubTree(*right_data_ptr, *right_context_ptr, rightUB, right_depth, right_subtree_size);

				if (!stopwatch.IsWithinTimeLimit()) break;
				if (CheckEmptySol<OT>(right_solutions)) {
					ComputeLeftRightLowerBound(feature, context, branching_costs, lb, left_lower_bound, right_lower_bound,
						*left_data_ptr, *left_context_ptr, left_depth, left_subtree_size, *right_data_ptr, *right_context_ptr, right_depth, right_subtree_size);
					AddSols<OT>(infeasible_lb, lb);
					continue;
				}

				// Combine left and right solutions and store the solution
				if constexpr (!OT::total_order) {
					if (swap_left_right) {
						Merge(feature, context, UB, right_solutions, left_solutions, branching_costs, solutions);
					} else {
						Merge(feature, context, UB, left_solutions, right_solutions, branching_costs, solutions);
					}
				} else {
					Node<OT> new_node;
					if (swap_left_right) {
						CombineSols(feature, right_solutions, left_solutions, branching_costs, new_node);
					} else {
						CombineSols(feature, left_solutions, right_solutions, branching_costs, new_node);
					}
					if (solver_parameters.use_upper_bounding && LeftStrictDominatesRightSol<OT>(UB, new_node)) {
						AddSols<OT>(infeasible_lb, new_node);
						continue;
					}
					if (LeftStrictDominatesRightSol<OT>(new_node, solutions)) solutions = new_node;
					UpdateUB(context, UB, new_node);
				}

			}

		}

		// If a feasible solution is found (better than the UB), store it in the cache
		// Or update the LB for this branch
		SetSolSizeBudget<OT>(solutions, max_depth, num_nodes);
		if (!CheckEmptySol<OT>(solutions)) {
			cache->StoreOptimalBranchAssignment(data, branch, solutions, max_depth, num_nodes);
		} else {
			if (SolutionsEqual<OT>(infeasible_lb, InitializeSol<OT>())) {
				infeasible_lb = orgUB;
			} else {
				AddSolsInv<OT>(infeasible_lb, orgUB);
			}
			cache->UpdateLowerBound(data, branch, infeasible_lb, max_depth, num_nodes);
			cache->UpdateMaxDepthSearched(data, branch, max_depth);
		}
		if constexpr (OT::element_additive) {
			similarity_lower_bound_computer->UpdateArchive(data, branch, max_depth);
		}
		return solutions;
	}

	template <class OT>
	template <typename U, typename std::enable_if<U::use_terminal, int>::type>
	typename Solver<OT>::SolContainer Solver<OT>::SolveTerminalNode(ADataView& data, const Solver<OT>::Context& context, typename Solver<OT>::SolContainer& UB, int max_depth, int num_nodes) {
		const Branch& branch = context.GetBranch();
		runtime_assert(max_depth <= 2 && 1 <= num_nodes && num_nodes <= 3 && max_depth <= num_nodes);
		runtime_assert(num_nodes != 3 || !cache->IsOptimalAssignmentCached(data, branch, 2, 3));
		runtime_assert(num_nodes != 2 || !cache->IsOptimalAssignmentCached(data, branch, 2, 2));
		runtime_assert(num_nodes != 1 || !cache->IsOptimalAssignmentCached(data, branch, 1, 1));

		stats.num_terminal_nodes_with_node_budget_one += (num_nodes == 1);
		stats.num_terminal_nodes_with_node_budget_two += (num_nodes == 2);
		stats.num_terminal_nodes_with_node_budget_three += (num_nodes == 3);

		DebugBranch(branch);

		// To maximize efficiency, use the terminal solver that already has computed frequency counts
		// for a dataset that is most similar to the new dataset
		clock_t clock_start = clock();
		int diff1 = terminal_solver1->ProbeDifference(data);
		int diff2 = terminal_solver2->ProbeDifference(data);
		TerminalSolver<OT>* tsolver = diff1 < diff2 ? terminal_solver1 : terminal_solver2;
		TerminalResults<OT>& results = tsolver->Solve(data, context, UB, num_nodes);
		stats.time_in_terminal_node += double(clock() - clock_start) / CLOCKS_PER_SEC;

		// Store solutions in the cache for different node budgets
		if (!cache->IsOptimalAssignmentCached(data, branch, 1, 1)) {
			auto& one_node_solutions = results.one_node_solutions;
			if (!CheckEmptySol<OT>(one_node_solutions)) {
				cache->StoreOptimalBranchAssignment(data, branch, one_node_solutions, 1, 1);
			} else {
				cache->UpdateLowerBound(data, branch, UB, 1, 1);
			}
		}
		if (!cache->IsOptimalAssignmentCached(data, branch, 2, 2)) {
			auto& two_nodes_solutions = results.two_nodes_solutions;
			if (!CheckEmptySol<OT>(two_nodes_solutions)) {
				cache->StoreOptimalBranchAssignment(data, branch, two_nodes_solutions, 2, 2);
			} else {
				cache->UpdateLowerBound(data, branch, UB, 2, 2);
			}
		}
		if (!cache->IsOptimalAssignmentCached(data, branch, 2, 3)) {
			auto& three_nodes_solutions = results.three_nodes_solutions;
			if (!CheckEmptySol<OT>(three_nodes_solutions)) {
				cache->StoreOptimalBranchAssignment(data, branch, three_nodes_solutions, 2, 3);
			} else {
				cache->UpdateLowerBound(data, branch, UB, 2, 3);
			}
		}
		if constexpr (OT::element_additive) {
			similarity_lower_bound_computer->UpdateArchive(data, branch, max_depth);
		}

		// Return solutions based on node budget
		if (num_nodes == 1) {
			if (LeftStrictDominatesRight<OT>(UB, results.one_node_solutions)) return InitializeSol<OT>();
			return CopySol<OT>(results.one_node_solutions);
		} else if (num_nodes == 2) {
			if (LeftStrictDominatesRight<OT>(UB, results.two_nodes_solutions)) return InitializeSol<OT>();
			return CopySol<OT>(results.two_nodes_solutions);
		}
		if (LeftStrictDominatesRight<OT>(UB, results.three_nodes_solutions)) return InitializeSol<OT>();
		return CopySol<OT>(results.three_nodes_solutions);
	}

	template<class OT>
	typename Solver<OT>::SolContainer Solver<OT>::SolveLeafNode(const ADataView& data, const Solver<OT>::Context& context, typename Solver<OT>::SolContainer& UB) const {
		if (!SatisfiesMinimumLeafNodeSize(data)) return InitializeSol<OT>();
		const Branch& branch = context.GetBranch();

		// If the optimization task has a custom leaf node function defined, use it
		if constexpr (OT::custom_leaf) {
			// Return the optimal feasible solution, requires custom implementation
			// std::cout << "Solving leaf node with custom leaf node function" << std::endl;
			const auto start = std::chrono::steady_clock::now();
			struct LeafTimer {
				Statistics& stats;
				std::chrono::steady_clock::time_point start;
				~LeafTimer() { stats.time_leaf_wrapper += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(); }
			} leaf_timer{ stats, start };
			stats.leaf_wrapper_calls++;
			auto sol = task->SolveLeafNode(data, context);
			if constexpr (OT::total_order) {
				if (solver_parameters.use_upper_bounding && LeftStrictDominatesRightSol<OT>(UB, sol)) return InitializeSol<OT>();
				UpdateUB(context, UB, sol);
				return sol;
			} else {
				// For non-total-order tasks, process each solution in the container
				// std::cout << "Solving leaf node with custom leaf node function" << std::endl;
				auto result = InitializeSol<OT>();
				if (sol && sol->Size() > 0) {
					stats.leaf_front_points += sol->Size();
					for (const auto& node : sol->GetSolutions()) {
						if (!SatisfiesConstraint(node, context)) continue;
						// UB check and UpdateUB in one pass over UB (result is another container, so the order does not matter)
						if (solver_parameters.use_upper_bounding && !UB->AddUnlessStrictlyDominated(node)) continue;
						AddSol<OT>(task, branch.Depth(), result, node);
					}
				}
				return result;
			}
		} else { // Otherwise, for each possible label, calculate the costs and store if better
			// std::cout << "Solving leaf node without custom leaf node function" << std::endl;
			auto result = InitializeSol<OT>();
			for (int label = 0; label < data.NumLabels(); label++) {
				auto sol = Node<OT>(label, task->GetLeafCosts(data, context, label));
				if (!SatisfiesConstraint(sol, context)) continue;
				if (solver_parameters.use_upper_bounding && LeftStrictDominatesRightSol<OT>(UB, sol)) continue;
				AddSol<OT>(task, branch.Depth(), result, sol);
				UpdateUB(context, UB, sol);
			}
			return result;
		}
	}

	template <class OT>
	void Solver<OT>::ComputeLowerBound(ADataView& data, const typename Solver<OT>::Context& context, typename Solver<OT>::SolContainer& lb, int depth, int num_nodes, bool root_is_branching_node) {
		lb = InitializeLB<OT>();
		auto& branch = context.GetBranch();
		int _max_depth_searched = cache->GetMaxDepthSearched(data, branch);
		if (solver_parameters.use_lower_bounding) {
			auto cached_lb = cache->RetrieveLowerBound(data, branch, depth, num_nodes);
			AddSolsInv<OT>(lb, cached_lb);

			auto custom_lb = InitializeLB<OT>();
			if constexpr (OT::custom_lower_bound) {
				if (solver_parameters.use_task_lower_bounding) {
					custom_lb = task->ComputeLowerBound(data, branch, depth, num_nodes);
					AddSolsInv<OT>(lb, custom_lb);
			    }
			}

			if constexpr (Solver<OT>::sparse_objective) {
				// If the search space up to depth d is fully exhausted, then any improving tree must have at least d+1 nodes
				// Therefore, apply a lower bound of (d+1) * branching_costs
				// This is similar to the hierarchical lower bound prestend by Lin et al., "Generalized and Scalable
				// Optimal Sparse Decision Trees," ICML-20.
				auto branching_costs = GetBranchingCosts(data, context, 0); // Constant branching costs, so the feature does not matter
				auto solutions = InitializeSol<OT>(false);
				if (!OT::expensive_leaf) {
					auto ub = InitializeSol<OT>(false);
					solutions = SolveLeafNode(data, context, ub);
				}
				int current_depth = branch.Depth();
				int max_depth_searched = 0;
				for (int lower_max_depth = depth - 1; lower_max_depth > 0; lower_max_depth--) {
					int lower_num_nodes = std::min(num_nodes, 1 << (lower_max_depth)-1);
					if (cache->IsOptimalAssignmentCached(data, branch, lower_max_depth, lower_num_nodes)) {
						AddSols<OT>(task, current_depth, solutions, cache->RetrieveOptimalAssignment(data, branch, lower_max_depth, lower_num_nodes));
						max_depth_searched = lower_max_depth;
						break;
					}
				}

				if (root_is_branching_node && !reconstructing) {
					max_depth_searched = std::max(_max_depth_searched, std::max(max_depth_searched, max_depth_finished - current_depth));
				}
				int delta = reconstructing || !root_is_branching_node ? 0 : 1;
				int min_nodes_to_use = max_depth_searched + delta;

				if (solutions.solution <= min_nodes_to_use * branching_costs + custom_lb.solution) {
					// The previous solution is cheaper than splitting on at least min_nodes_to_use, so its a LB
					AddSolsInv<OT>(lb, solutions);
				} else {
					// The previous solution is worse than splitting on at least min_nodes_to_use, so use the minimum
					// number of nodes as the lower bound.
					Node<OT> split_lb(0, min_nodes_to_use * branching_costs + custom_lb.solution, solutions.num_nodes_left, solutions.num_nodes_right);
					AddSolsInv<OT>(lb, split_lb);
				}

			} else {
				AddSolsInv<OT>(lb, custom_lb);
			}

			if constexpr (OT::custom_lower_bound || Solver<OT>::sparse_objective) {
				if (!SolutionsEqual<OT>(cached_lb, lb)) {
					cache->UpdateLowerBound(data, branch, lb, depth, num_nodes);
				}
			}
		}
	}

	template <class OT>
	void Solver<OT>::ComputeLeftRightLowerBound(int feature, const typename Solver<OT>::Context& context, const typename Solver<OT>::SolType& branching_costs,
		typename Solver<OT>::SolContainer& lb, typename Solver<OT>::SolContainer& left_lower_bound, typename Solver<OT>::SolContainer& right_lower_bound,
		ADataView& left_data, const Solver<OT>::Context& left_context, int left_depth, int left_nodes,
		ADataView& right_data, const Solver<OT>::Context& right_context, int right_depth, int right_nodes) {
		//auto start = std::chrono::steady_clock::now();
		lb = InitializeLB<OT>();
		left_lower_bound = InitializeLB<OT>();
		right_lower_bound = InitializeLB<OT>();

		if (solver_parameters.use_lower_bounding) {
			auto& left_branch = left_context.GetBranch();
			auto& right_branch = right_context.GetBranch();
			ComputeLowerBound(left_data, left_context, left_lower_bound, left_depth, left_nodes, false);
			ComputeLowerBound(right_data, right_context, right_lower_bound, right_depth, right_nodes, false);

			if constexpr (OT::total_order) {
				CombineSols(feature, left_lower_bound, right_lower_bound, branching_costs, lb);
			} else {
				LBMerge(feature, context, left_lower_bound, right_lower_bound, branching_costs, lb);
			}
		}
		//auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
		//stats.time_lb_computation += elapsed;
	}

	// Merge index (on unless STREED_MERGE_INDEX=0; STREED_MERGE_INDEX_MIN_UB = smallest UB it is built for, default 16
	// since the flip array (128 before; attrition f1 45.9 -> 39.1 s, german f1 7.4 -> 6.4 s, bank f1 20.8 -> 19.7 s);
	// STREED_MERGE_INDEX_CHECK=1 confirms every rejection with the full UB scan). Adult D3 fold 2: merging 27.4 -> 6.3 s,
	// solve 68.2 -> 48.4 s, same solutions; UB >= 32 gave the same, >= 512 7.0 s (2026-11-01). For the recourse tasks: the UB at the
	// start of a merge, sorted by flips with running cost minimums, answers "does the starting UB strictly dominate
	// this solution" in two binary searches instead of a scan over the UB (adult: 165-4,400 points, 27-964 checked per
	// candidate). Recourse::Dominates compares exactly (cost <= cost && flips <= flips), so dominance is transitive and
	// a solution the starting UB strictly dominates is strictly dominated by the UB at any later point of the merge (a
	// point only leaves the UB for one that dominates it): the merge would reject it anyway. All other candidates take
	// the original path in the original order, so the solutions and the UB (and its order) are unchanged.
	static bool MergeIndexDense();
	struct MergeIndex {
		std::vector<std::pair<uint32_t, double>> points;
		std::vector<uint32_t> flips;   // ascending
		std::vector<double> min_cost;  // min cost of points [0, i]
		// When the UB's flips are few (at most 32 per point + 1024), instead: by flips f, the min cost of the points with
		// at most f flips (two array reads per query instead of two binary searches; STREED_MERGE_INDEX_DENSE=0: off)
		std::vector<double> dense;
		uint32_t max_flip = 0;
		bool use_dense = false;
		template <class Sols>
		void Build(const Sols& sols) {
			uint32_t mx = 0;
			for (const auto& n : sols) mx = std::max(mx, n.solution.flip_failure_rate);
			use_dense = MergeIndexDense() && mx < 32 * sols.size() + 1024;
			if (use_dense) {
				max_flip = mx;
				dense.assign(static_cast<size_t>(mx) + 1, std::numeric_limits<double>::max());
				for (const auto& n : sols) {
					double& d = dense[n.solution.flip_failure_rate];
					d = std::min(d, n.solution.cost);
				}
				for (uint32_t f = 1; f <= mx; ++f) dense[f] = std::min(dense[f], dense[f - 1]);
				return;
			}
			points.clear();
			for (const auto& n : sols) points.emplace_back(n.solution.flip_failure_rate, n.solution.cost);
			std::sort(points.begin(), points.end());
			flips.resize(points.size());
			min_cost.resize(points.size());
			double m = std::numeric_limits<double>::max();
			for (size_t i = 0; i < points.size(); ++i) {
				flips[i] = points[i].first;
				m = std::min(m, points[i].second);
				min_cost[i] = m;
			}
		}
		// some point with flips <= flip and cost < cost, or flips < flip and cost <= cost
		bool StrictlyDominated(const double cost, const uint32_t flip) const {
			if (use_dense) {
				if (dense[std::min(flip, max_flip)] < cost) return true;
				return flip > 0 && dense[std::min(flip - 1, max_flip)] <= cost;
			}
			const auto end = std::upper_bound(flips.begin(), flips.end(), flip);
			if (end == flips.begin()) return false;
			if (min_cost[end - flips.begin() - 1] < cost) return true;
			const auto below = std::lower_bound(flips.begin(), end, flip);
			return below != flips.begin() && min_cost[below - flips.begin() - 1] <= cost;
		}
	};
	static const char* MergeIndexEnv(const char* name) { return std::getenv(name); }
	static bool MergeIndexOn() {
		static const bool on = [] { const char* e = MergeIndexEnv("STREED_MERGE_INDEX"); return e == nullptr || std::strcmp(e, "0") != 0; }();
		return on;
	}
	static bool MergeIndexCheck() {
		static const bool on = [] { const char* e = MergeIndexEnv("STREED_MERGE_INDEX_CHECK"); return e != nullptr && std::strcmp(e, "0") != 0; }();
		return on;
	}
	// Run skipping (on unless STREED_MERGE_SKIP=0, for a UB of at least STREED_MERGE_SKIP_MIN_UB points, default 16, and
	// at least STREED_MERGE_SKIP_MIN_R right solutions, default 32; adult f1 56.0 -> 52.5 s, the others +-0.1 s): the
	// right solutions sorted by cost; for each left solution, a run of them (consecutive in that order) is tested by its
	// corner, the lowest cost (the run's first solution, minus a relative 1e-12: the additions may round differently
	// under -ffast-math) and the fewest flips (a range-min table) of its candidates. Every candidate of the run is at
	// least that costly and has at least those flips, so if the starting UB strictly dominates the corner it strictly
	// dominates them all (transitive, as above) and the merge rejects them anyway; otherwise the run is split. Single
	// candidates use their exact value, as the index. The remaining candidates take the original path in the original
	// order. Only for tasks without constraints (skipped candidates never reach SatisfiesConstraint).
	static bool MergeSkipOn() {
		static const bool on = [] { const char* e = MergeIndexEnv("STREED_MERGE_SKIP"); return e == nullptr || std::strcmp(e, "0") != 0; }();
		return on;
	}
	static size_t MergeSkipMinUB() {
		static const size_t n = [] { const char* e = MergeIndexEnv("STREED_MERGE_SKIP_MIN_UB"); return e != nullptr && std::atoi(e) > 0 ? size_t(std::atoi(e)) : size_t(16); }();
		return n;
	}
	static bool MergeIndexDense() {
		static const bool on = [] { const char* e = MergeIndexEnv("STREED_MERGE_INDEX_DENSE"); return e == nullptr || std::strcmp(e, "0") != 0; }();
		return on;
	}
	static size_t MergeSkipMinRight() {  // run skipping only for at least this many right solutions (small merges lost)
		static const size_t n = [] { const char* e = MergeIndexEnv("STREED_MERGE_SKIP_MIN_R"); return e != nullptr && std::atoi(e) > 0 ? size_t(std::atoi(e)) : size_t(32); }();
		return n;
	}
	static size_t MergeIndexMinUB() {
		static const size_t n = [] { const char* e = MergeIndexEnv("STREED_MERGE_INDEX_MIN_UB"); return e != nullptr && std::atoi(e) > 0 ? size_t(std::atoi(e)) : size_t(16); }();
		return n;
	}

	// Live merge (on unless STREED_MERGE_LIVE=0; STREED_MERGE_LIVE_CHECK=1 also runs the indexed merge on copies of the UB and
	// the solutions and compares both vectors, element by element, after every merge: "Merge live: ... check"). The
	// indexed merge tests each candidate against the starting UB's index, and every candidate that passes is compared with
	// the whole UB (AddUnlessStrictlyDominated: a scan, then remove_if + push_back) and with the whole solution vector
	// (AddSol: the same), about 10M times per adult fold: 10 of its 16 s of merging (2026-11-09 profile). Here the index
	// is live (LiveFront: the starting UB plus every candidate accepted so far) and the two vectors are rebuilt once at the
	// end of the merge (RebuildFront). Exact, with the same vectors in the same order, because Recourse::Dominates is exact
	// (<=, no epsilon) and so transitive:
	//  - a candidate is accepted (not strictly dominated by the UB at its turn) iff no point of the starting UB and no
	//    earlier accepted candidate strictly dominates it (a point leaves the UB only for one at least as good, which then
	//    strictly dominates whatever the removed point did); it equals a UB point iff the index's minimum cost at its flips
	//    is its cost, attained at its flips;
	//  - the UB is then: the starting points no later inserted candidate is at least as good as, in their order, then the
	//    inserted candidates no later inserted one is at least as good as, in insertion order (exactly what the per-candidate
	//    remove_if + push_back leave; an inserted candidate never equals a point present or removed before);
	//  - the solutions (Container::Add: rejected when a solution is at least as good, otherwise the ones it is at least as
	//    good as removed) the same, with their own index; the root's solutions keep AddD0 per candidate (its unique map).
	// Index points with more flips than any candidate of the merge (max left + max right) can never answer a query, so
	// they are left out; this drops the recourse UB's sentinel (0 cost, UINT32_MAX flips), which made the merge index
	// use its sorted mode for 220k of 270k merges, and the dense array (two reads per query) applies far more often.
	struct LiveFront {
		// m(f): the lowest cost of the points with at most f flips (points with more than `cap` flips are left out)
		bool dense_mode = false;
		uint32_t cap = 0;
		std::vector<double> dense;  // dense mode: m(f) for f = 0..cap
		std::vector<uint32_t> sf;   // staircase mode: the points where m drops, flips ascending ...
		std::vector<double> sc;     // ... and their costs, strictly descending
		template <class Sols>
		void Build(const Sols& sols, const uint32_t cap_, const bool allow_dense) {
			cap = cap_;
			size_t n = 0;
			for (const auto& p : sols) n += p.solution.flip_failure_rate <= cap;
			dense_mode = allow_dense && uint64_t(cap) + 1 <= 32 * uint64_t(n) + 1024;
			if (dense_mode) {
				dense.assign(static_cast<size_t>(cap) + 1, std::numeric_limits<double>::max());
				for (const auto& p : sols) {
					const uint32_t f = p.solution.flip_failure_rate;
					if (f <= cap && p.solution.cost < dense[f]) dense[f] = p.solution.cost;
				}
				for (uint32_t f = 1; f <= cap; ++f) dense[f] = std::min(dense[f], dense[f - 1]);
				return;
			}
			thread_local std::vector<std::pair<uint32_t, double>> points;
			points.clear();
			for (const auto& p : sols) {
				if (p.solution.flip_failure_rate <= cap) points.emplace_back(p.solution.flip_failure_rate, p.solution.cost);
			}
			std::sort(points.begin(), points.end());
			sf.clear();
			sc.clear();
			double m = std::numeric_limits<double>::max();
			for (const auto& [f, c] : points) {
				if (c < m) {
					m = c;
					sf.push_back(f);
					sc.push_back(c);
				}
			}
		}
		// 0: a point with flips <= f and cost < c, or flips < f and cost <= c (strictly dominates (c, f)); 1: not that, but
		// the point (c, f) itself is there; 2: neither. f <= cap
		int Test(const double c, const uint32_t f) const {
			if (dense_mode) {
				const double m = dense[f];
				if (m < c || (f > 0 && dense[f - 1] <= c)) return 0;
				return m == c ? 1 : 2;
			}
			const size_t i = std::upper_bound(sf.begin(), sf.end(), f) - sf.begin();
			if (i == 0) return 2;
			const double m = sc[i - 1];
			if (m < c) return 0;
			if (m == c) return sf[i - 1] < f ? 0 : 1;
			return 2;
		}
		bool StrictlyDominated(const double c, const uint32_t f) const { return Test(c, f) == 0; }
		// a point with flips <= f and cost <= c. f <= cap
		bool DominatedOrEqual(const double c, const uint32_t f) const {
			if (dense_mode) return dense[f] <= c;
			const size_t i = std::upper_bound(sf.begin(), sf.end(), f) - sf.begin();
			return i > 0 && sc[i - 1] <= c;
		}
		// adds (c, f) when m(f) > c (no point at least as good), f <= cap
		void Insert(const double c, const uint32_t f) {
			if (dense_mode) {
				for (uint32_t g = f; g <= cap && dense[g] > c; ++g) dense[g] = c;
				return;
			}
			StaircaseInsert(sf, sc, c, f);
		}
		static void StaircaseInsert(std::vector<uint32_t>& sf, std::vector<double>& sc, const double c, const uint32_t f) {
			const size_t i = std::lower_bound(sf.begin(), sf.end(), f) - sf.begin();
			size_t j = i;
			while (j < sf.size() && sc[j] >= c) ++j;  // the steps (c, f) is at least as good as
			if (j == i) {
				sf.insert(sf.begin() + i, f);
				sc.insert(sc.begin() + i, c);
			} else {
				sf[i] = f;
				sc[i] = c;
				sf.erase(sf.begin() + i + 1, sf.begin() + j);
				sc.erase(sc.begin() + i + 1, sc.begin() + j);
			}
		}
	};

	// The front as the per-candidate updates leave it (see LiveFront): a starting point stays unless an inserted candidate is
	// at least as good (OT::Dominates), an inserted candidate stays unless a later inserted one is; starting points first, in
	// their order, then the inserted ones in insertion order
	template <class OT>
	static void RebuildFront(Container<OT>& front, const std::vector<Node<OT>>& inserted) {
		if (inserted.empty()) return;
		thread_local std::vector<uint32_t> sf;
		thread_local std::vector<double> sc;
		thread_local std::vector<char> keep;
		sf.clear();
		sc.clear();
		keep.assign(inserted.size(), 0);
		// is some point of the staircase (the inserted candidates after the current one) at least as good as (c, f)
		const auto covered = [&](const double c, const uint32_t f) {
			const size_t i = std::upper_bound(sf.begin(), sf.end(), f) - sf.begin();
			return i > 0 && sc[i - 1] <= c;
		};
		for (size_t t = inserted.size(); t-- > 0;) {
			const double c = inserted[t].solution.cost;
			const uint32_t f = inserted[t].solution.flip_failure_rate;
			if (covered(c, f)) continue;
			keep[t] = 1;
			LiveFront::StaircaseInsert(sf, sc, c, f);
		}
		auto& sols = front.GetMutableSolutions();
		size_t w = 0;
		for (size_t r = 0; r < sols.size(); ++r) {
			if (covered(sols[r].solution.cost, sols[r].solution.flip_failure_rate)) continue;
			if (w != r) sols[w] = sols[r];
			++w;
		}
		sols.erase(sols.begin() + w, sols.end());
		for (size_t t = 0; t < inserted.size(); ++t) {
			if (keep[t]) sols.push_back(inserted[t]);
		}
	}

	// the same solutions in the same order, field by field (costs bit for bit)
	template <class OT>
	static bool SameFront(const Container<OT>& a, const Container<OT>& b) {
		const auto& x = a.GetSolutions();
		const auto& y = b.GetSolutions();
		if (x.size() != y.size()) return false;
		for (size_t i = 0; i < x.size(); ++i) {
			const auto& p = x[i];
			const auto& q = y[i];
			if (std::memcmp(&p.solution.cost, &q.solution.cost, sizeof(double)) != 0
				|| p.solution.flip_failure_rate != q.solution.flip_failure_rate || p.solution.action_id != q.solution.action_id
				|| p.solution.num_instances != q.solution.num_instances || p.feature != q.feature || !(p.label == q.label)
				|| p.num_nodes_left != q.num_nodes_left || p.num_nodes_right != q.num_nodes_right) return false;
		}
		return true;
	}

	static bool MergeLiveOn() {
		static const bool on = [] { const char* e = MergeIndexEnv("STREED_MERGE_LIVE"); return e == nullptr || std::strcmp(e, "0") != 0; }();
		return on;
	}
	static bool MergeLiveCheck() {
		static const bool on = [] { const char* e = MergeIndexEnv("STREED_MERGE_LIVE_CHECK"); return e != nullptr && std::strcmp(e, "0") != 0; }();
		return on;
	}

	template<class OT>
	template <bool reconstruct, typename U, typename std::enable_if<!U::total_order, int>::type>
	void Solver<OT>::Merge(int feature, const Solver<OT>::Context& context, typename Solver<OT>::SolContainer& UB,
		typename Solver<OT>::SolContainer& left_sols, typename Solver<OT>::SolContainer& right_sols, const typename Solver<OT>::SolType& branching_costs, typename Solver<OT>::SolContainer& final_sols, TreeNode<U>* tree) {
		runtime_assert(reconstruct != (tree == nullptr));
		stats.merge_calls++;
		if (left_sols->Size() == 0 || right_sols->Size() == 0) return;
		auto start = std::chrono::steady_clock::now();
		const int current_depth = context.GetBranch().Depth();

		// Compute new solutions by computing the product of left and right solutions
		Node<OT> node;
		if constexpr (!reconstruct && std::is_same_v<typename OT::SolType, RecourseSolution> && !OT::check_unique) {
			const bool skip = !OT::has_constraint && MergeSkipOn() && UB->Size() >= MergeSkipMinUB()
				&& right_sols->Size() >= MergeSkipMinRight();
			if (solver_parameters.use_upper_bounding && (skip || (MergeIndexOn() && UB->Size() >= MergeIndexMinUB()))) {
				// The indexed merge with the starting UB's index (STREED_MERGE_LIVE=0, and the reference of
				// STREED_MERGE_LIVE_CHECK, run on copies of the UB and the solutions with count = false)
				const auto indexed = [&](SolContainer& ub, SolContainer& sols, const bool count) {
				thread_local MergeIndex index;
				index.Build(ub->GetSolutions());
				const bool check = MergeIndexCheck();
				size_t candidates = 0, rejected = 0, bad = 0;
				if (skip) {
					const auto& rights = right_sols->GetSolutions();
					const auto m = static_cast<uint32_t>(rights.size());
					// the right solutions by cost (then flips), and a range-min table of their flips over that order
					thread_local std::vector<uint32_t> order, table;
					thread_local std::vector<char> keep;
					thread_local std::vector<std::pair<uint32_t, uint32_t>> runs;
					order.resize(m);
					for (uint32_t i = 0; i < m; ++i) order[i] = i;
					std::sort(order.begin(), order.end(), [&rights](uint32_t x, uint32_t y) {
						const auto& a = rights[x].solution;
						const auto& b = rights[y].solution;
						return a.cost < b.cost || (a.cost == b.cost && a.flip_failure_rate < b.flip_failure_rate);
					});
					uint32_t levels = 1;
					while ((uint32_t(1) << levels) <= m) ++levels;
					table.resize(static_cast<size_t>(levels) * m);
					for (uint32_t i = 0; i < m; ++i) table[i] = i;  // positions in `order`
					const auto flip_at = [&](uint32_t pos) { return rights[order[pos]].solution.flip_failure_rate; };
					for (uint32_t k = 1; k < levels; ++k) {
						const uint32_t half = uint32_t(1) << (k - 1);
						for (uint32_t i = 0; i + (uint32_t(1) << k) <= m; ++i) {
							const uint32_t x = table[(k - 1) * m + i], y = table[(k - 1) * m + i + half];
							table[k * m + i] = flip_at(y) < flip_at(x) ? y : x;
						}
					}
					const auto fewest_flips = [&](uint32_t a, uint32_t b) {  // position in [a, b] with the fewest flips
						uint32_t k = 0;
						while ((uint32_t(2) << k) <= b - a + 1) ++k;
						const uint32_t x = table[k * m + a], y = table[k * m + b + 1 - (uint32_t(1) << k)];
						return flip_at(y) < flip_at(x) ? y : x;
					};
					keep.resize(m);
					size_t queries = 0;
					for (auto& sol_left : left_sols->GetSolutions()) {
						std::fill(keep.begin(), keep.end(), 0);
						runs.clear();
						runs.emplace_back(0, m - 1);
						while (!runs.empty()) {
							const auto [a, b] = runs.back();
							runs.pop_back();
							++queries;
							CombineSols(feature, sol_left, rights[order[a]], branching_costs, node);
							if (a == b) {
								if (index.StrictlyDominated(node.solution.cost, node.solution.flip_failure_rate)) {
									++rejected;
									if (check && !ub->StrictDominates(node)) ++bad;
								} else {
									keep[order[a]] = 1;
								}
								continue;
							}
							const double lowest_cost = node.solution.cost - std::abs(node.solution.cost) * 1e-12;
							CombineSols(feature, sol_left, rights[order[fewest_flips(a, b)]], branching_costs, node);
							if (index.StrictlyDominated(lowest_cost, node.solution.flip_failure_rate)) {
								rejected += b - a + 1;
								if (check) {
									for (uint32_t p = a; p <= b; ++p) {
										CombineSols(feature, sol_left, rights[order[p]], branching_costs, node);
										if (!ub->StrictDominates(node)) ++bad;
									}
								}
								continue;
							}
							const uint32_t mid = a + (b - a) / 2;
							runs.emplace_back(mid + 1, b);
							runs.emplace_back(a, mid);
						}
						// the rest in the original order, the original path
						for (uint32_t r = 0; r < m; ++r) {
							if (!keep[r]) continue;
							CombineSols(feature, sol_left, rights[r], branching_costs, node);
							if (!ub->AddUnlessStrictlyDominated(node)) continue;
							AddSol<OT>(task, current_depth, sols, node);
						}
					}
					candidates = left_sols->Size() * right_sols->Size();
					if (count) {
						++stats.merge_skip_merges;
						stats.merge_skip_queries += queries;
					}
				} else
				for (auto& sol_left : left_sols->GetSolutions()) {
					for (auto& sol_right : right_sols->GetSolutions()) {
						CombineSols(feature, sol_left, sol_right, branching_costs, node);
						if (!SatisfiesConstraint(node, context)) continue;
						++candidates;
						if (index.StrictlyDominated(node.solution.cost, node.solution.flip_failure_rate)) {
							++rejected;
							if (check && !ub->StrictDominates(node)) ++bad;
							continue;
						}
						// as below
						if (!ub->AddUnlessStrictlyDominated(node)) continue;
						AddSol<OT>(task, current_depth, sols, node);
					}
				}
				if (count) {
					++stats.merge_index_merges;
					stats.merge_index_candidates += candidates;
					stats.merge_index_rejected += rejected;
					if (check) stats.merge_index_check_bad += bad;
					else stats.merge_index_check_bad = size_t(-1);
				}
				};
				if (!MergeLiveOn()) {
					indexed(UB, final_sols, true);
					stats.time_merging += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
					return;
				}

				// Live merge (see LiveFront): the index holds the starting UB and every candidate accepted so far, and the
				// UB and the solutions are rebuilt once at the end (RebuildFront) instead of being updated per candidate
				const bool live_check = MergeLiveCheck();
				SolContainer check_ub, check_sols;
				if (live_check) {
					check_ub = std::make_shared<Container<OT>>(*UB);
					check_sols = std::make_shared<Container<OT>>(*final_sols);
					indexed(check_ub, check_sols, false);
				}
				const auto& lefts = left_sols->GetSolutions();
				const auto& rights = right_sols->GetSolutions();
				// no candidate has more flips than the most-flips left and right solutions together
				uint64_t max_left = 0, max_right = 0;
				for (const auto& s : lefts) max_left = std::max<uint64_t>(max_left, s.solution.flip_failure_rate);
				for (const auto& s : rights) max_right = std::max<uint64_t>(max_right, s.solution.flip_failure_rate);
				uint64_t cap64 = max_left + max_right;
				if constexpr (OT::has_branching_costs) cap64 += branching_costs.flip_failure_rate;
				const uint32_t cap = static_cast<uint32_t>(std::min<uint64_t>(cap64, std::numeric_limits<uint32_t>::max() - 1));
				thread_local LiveFront ub_live, sols_live;
				thread_local std::vector<Node<OT>> ub_inserted, sols_inserted;
				ub_live.Build(UB->GetSolutions(), cap, MergeIndexDense());
				ub_inserted.clear();
				sols_inserted.clear();
				// the root's solutions keep AddD0 (its unique map) per accepted candidate, in the same order as before
				const bool lazy_sols = current_depth != 0;
				bool sols_built = false;
				const bool check = MergeIndexCheck();
				size_t candidates = 0, rejected = 0, accepted = 0, bad = 0, above_cap = 0;
				// a rejection checked by a scan: strictly dominated by a starting UB point or a point inserted before
				const auto confirm = [&](const Node<OT>& nd) {
					for (const auto& p : UB->GetSolutions()) if (Container<OT>::StrictDominates(p, nd)) return true;
					for (const auto& p : ub_inserted) if (Container<OT>::StrictDominates(p, nd)) return true;
					return false;
				};
				// a candidate the UB does not strictly dominate (test 1: equal to a UB point, 2: new): what
				// UB->AddUnlessStrictlyDominated + AddSol did, with the vectors' changes deferred to RebuildFront
				const auto accept = [&](const Node<OT>& nd, const int test) {
					const double c = nd.solution.cost;
					const uint32_t f = nd.solution.flip_failure_rate;
					++accepted;
					if (test == 2) {
						ub_live.Insert(c, f);
						ub_inserted.push_back(nd);
					}
					if (!lazy_sols) {
						AddSol<OT>(task, current_depth, final_sols, nd);
						return;
					}
					if (!sols_built) {
						sols_live.Build(final_sols->GetSolutions(), cap, MergeIndexDense());
						sols_built = true;
					}
					if (sols_live.DominatedOrEqual(c, f)) return;  // Container::Add: an at least as good solution is there
					sols_live.Insert(c, f);
					sols_inserted.push_back(nd);
				};
				if (skip) {
					const auto m = static_cast<uint32_t>(rights.size());
					// the right solutions by cost (then flips), and a range-min table of their flips over that order
					thread_local std::vector<uint32_t> order, table;
					thread_local std::vector<char> keep;
					thread_local std::vector<std::pair<uint32_t, uint32_t>> runs;
					order.resize(m);
					for (uint32_t i = 0; i < m; ++i) order[i] = i;
					std::sort(order.begin(), order.end(), [&rights](uint32_t x, uint32_t y) {
						const auto& a = rights[x].solution;
						const auto& b = rights[y].solution;
						return a.cost < b.cost || (a.cost == b.cost && a.flip_failure_rate < b.flip_failure_rate);
					});
					uint32_t levels = 1;
					while ((uint32_t(1) << levels) <= m) ++levels;
					table.resize(static_cast<size_t>(levels) * m);
					for (uint32_t i = 0; i < m; ++i) table[i] = i;  // positions in `order`
					const auto flip_at = [&](uint32_t pos) { return rights[order[pos]].solution.flip_failure_rate; };
					for (uint32_t k = 1; k < levels; ++k) {
						const uint32_t half = uint32_t(1) << (k - 1);
						for (uint32_t i = 0; i + (uint32_t(1) << k) <= m; ++i) {
							const uint32_t x = table[(k - 1) * m + i], y = table[(k - 1) * m + i + half];
							table[k * m + i] = flip_at(y) < flip_at(x) ? y : x;
						}
					}
					const auto fewest_flips = [&](uint32_t a, uint32_t b) {  // position in [a, b] with the fewest flips
						uint32_t k = 0;
						while ((uint32_t(2) << k) <= b - a + 1) ++k;
						const uint32_t x = table[k * m + a], y = table[k * m + b + 1 - (uint32_t(1) << k)];
						return flip_at(y) < flip_at(x) ? y : x;
					};
					keep.resize(m);
					size_t queries = 0;
					for (auto& sol_left : lefts) {
						// the runs are tested against the live index: the starting UB and the candidates of the left
						// solutions before this one, all earlier in the original order than this left solution's candidates
						std::fill(keep.begin(), keep.end(), 0);
						runs.clear();
						runs.emplace_back(0, m - 1);
						while (!runs.empty()) {
							const auto [a, b] = runs.back();
							runs.pop_back();
							++queries;
							CombineSols(feature, sol_left, rights[order[a]], branching_costs, node);
							if (a == b) {
								if (node.solution.flip_failure_rate > cap) ++above_cap;
								if (ub_live.StrictlyDominated(node.solution.cost, node.solution.flip_failure_rate)) {
									++rejected;
									if (check && !confirm(node)) ++bad;
								} else {
									keep[order[a]] = 1;
								}
								continue;
							}
							const double lowest_cost = node.solution.cost - std::abs(node.solution.cost) * 1e-12;
							CombineSols(feature, sol_left, rights[order[fewest_flips(a, b)]], branching_costs, node);
							if (ub_live.StrictlyDominated(lowest_cost, node.solution.flip_failure_rate)) {
								rejected += b - a + 1;
								if (check) {
									for (uint32_t p = a; p <= b; ++p) {
										CombineSols(feature, sol_left, rights[order[p]], branching_costs, node);
										if (!confirm(node)) ++bad;
									}
								}
								continue;
							}
							const uint32_t mid = a + (b - a) / 2;
							runs.emplace_back(mid + 1, b);
							runs.emplace_back(a, mid);
						}
						// the rest in the original order (the index now also holds this left solution's accepted ones)
						for (uint32_t r = 0; r < m; ++r) {
							if (!keep[r]) continue;
							CombineSols(feature, sol_left, rights[r], branching_costs, node);
							const int test = ub_live.Test(node.solution.cost, node.solution.flip_failure_rate);
							if (test == 0) continue;
							accept(node, test);
						}
					}
					candidates = lefts.size() * rights.size();
					++stats.merge_skip_merges;
					stats.merge_skip_queries += queries;
				} else {
					for (auto& sol_left : lefts) {
						for (auto& sol_right : rights) {
							CombineSols(feature, sol_left, sol_right, branching_costs, node);
							if (!SatisfiesConstraint(node, context)) continue;
							++candidates;
							if (node.solution.flip_failure_rate > cap) ++above_cap;
							const int test = ub_live.Test(node.solution.cost, node.solution.flip_failure_rate);
							if (test == 0) {
								++rejected;
								if (check && !confirm(node)) ++bad;
								continue;
							}
							accept(node, test);
						}
					}
				}
				RebuildFront(*UB, ub_inserted);
				if (lazy_sols) RebuildFront(*final_sols, sols_inserted);
				++stats.merge_index_merges;
				stats.merge_index_candidates += candidates;
				stats.merge_index_rejected += rejected;
				if (check) stats.merge_index_check_bad += bad;
				else stats.merge_index_check_bad = size_t(-1);
				++stats.merge_live_merges;
				if (ub_live.dense_mode) ++stats.merge_live_dense;
				stats.merge_live_accepted += accepted;
				stats.merge_live_ub_inserted += ub_inserted.size();
				stats.merge_live_sols_inserted += sols_inserted.size();
				stats.merge_live_above_cap += above_cap;
				if (live_check) {
					++stats.merge_live_check_merges;
					if (!SameFront(*UB, *check_ub) || (lazy_sols && !SameFront(*final_sols, *check_sols))) ++stats.merge_live_check_bad;
				}
				stats.time_merging += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
				return;
			}
		}
		for (auto& sol_left : left_sols->GetSolutions()) {
			for (auto& sol_right : right_sols->GetSolutions()) {
				if constexpr (reconstruct) {
					if (CheckReconstructSolution<OT>(sol_left, sol_right, branching_costs, tree)) return;
				} else {
					CombineSols(feature, sol_left, sol_right, branching_costs, node);
					if (!SatisfiesConstraint(node, context)) continue;
					// UB check and UpdateUB in one pass over UB (final_sols is another container, so the order does not matter)
					if (solver_parameters.use_upper_bounding && !UB->AddUnlessStrictlyDominated(node)) continue;
					AddSol<OT>(task, current_depth, final_sols, node);
				}
			}
		}

		stats.time_merging += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();;
		//stats.time_merging += double(clock() - clock_start) / CLOCKS_PER_SEC;
	}

	template<class OT>
	template <typename U, typename std::enable_if<!U::total_order, int>::type>
	void Solver<OT>::LBMerge(int feature, const Solver<OT>::Context& context, typename Solver<OT>::SolContainer& left_sols, typename Solver<OT>::SolContainer& right_sols, const typename Solver<OT>::SolType& branching_costs, typename Solver<OT>::SolContainer& final_lb) {
		if (left_sols->Size() == 0 || right_sols->Size() == 0) return;
		auto start = std::chrono::steady_clock::now();
		const Branch& branch = context.GetBranch();
		const int current_depth = branch.Depth();
		const size_t MAX_SIZE = solver_parameters.UB_LB_max_size;
		Container<U> small_left_sols;
		Container<U> small_right_sols;
		Container<U>* left_sols_ptr = left_sols.get();
		Container<U>* right_sols_ptr = right_sols.get();

		// To prevent high computation time, reduce the left and right LB to at most MAX_SIZE items
		if (left_sols->Size() > MAX_SIZE) {
			small_left_sols.AddInvOrMerge(*(left_sols.get()), MAX_SIZE);
			left_sols_ptr = &small_left_sols;
		}
		if (right_sols->Size() > MAX_SIZE) {
			small_right_sols.AddInvOrMerge(*(right_sols.get()), MAX_SIZE);
			right_sols_ptr = &small_right_sols;
		}

		// Combine left and right solutions and compute a new LB
		auto& left_vec = left_sols_ptr->GetSolutions();
		auto& right_vec = right_sols_ptr->GetSolutions();
		const size_t nL = left_vec.size();
		const size_t nR = right_vec.size();
		if (nL * nR > 5000) {
			std::cout << "LB merge" << nL * nR << std::endl;
		}

		//if (nL * nR < 5000) {
			Node<OT> node;
			for (auto& sol_left : left_sols_ptr->GetSolutions()) {
				for (auto& sol_right : right_sols_ptr->GetSolutions()) {
					CombineSols(feature, sol_left, sol_right, branching_costs, node);
					AddSol<OT>(final_lb, node);
				}
			}
			// Combine left and right solutions and compute a new LB
		//} else {
		// 	#pragma omp parallel
		// 	{
		// 		// Each thread accumulates into its own container to avoid data races
		// 		auto local_lb = InitializeSol<OT>();
		// 		Node<OT> node_local;
		//
		// 		#pragma omp for nowait schedule(guided, 256) collapse(2)
		// 		for (size_t i = 0; i < nL; ++i) {
		// 			for (size_t j = 0; j < nR; ++j) {
		// 				CombineSols(feature, left_vec[i], right_vec[j], branching_costs, node_local);
		// 				AddSol<OT>(local_lb, node_local);
		// 			}
		// 		}
		//
		// 		// Merge thread-local results into the final lower bound container
		// 		#pragma omp critical
		// 		{
		// 			AddSols<OT>(final_lb, local_lb);
		// 		}
		// 	}
		// }

		auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
		stats.time_lb_merging += elapsed;
		//stats.time_lb_merging += double(clock() - clock_start) / CLOCKS_PER_SEC;
	}

	template <class OT>
	void Solver<OT>::SubtractUBs(const Solver<OT>::Context& context, const typename Solver<OT>::SolContainer& UB, const typename Solver<OT>::SolContainer& sols,
			const typename Solver<OT>::SolContainer& current_solutions, const typename Solver<OT>::SolType& branching_costs, typename Solver<OT>::SolContainer& updatedUB) {
		stats.substructing_calls++;
		auto start = std::chrono::steady_clock::now();
		const Branch& branch = context.GetBranch();
		if constexpr (OT::total_order) {
			if (solver_parameters.use_upper_bounding && solver_parameters.subtract_ub) {
				// Subtract the solution and the branching costs
				if (LeftDominatesRight<OT>(current_solutions.solution, UB.solution)) {
					OT::Subtract(current_solutions.solution - OT::minimum_difference, sols.solution, updatedUB.solution);
				} else {
					OT::Subtract(UB.solution, sols.solution, updatedUB.solution);
				}
				OT::Subtract(updatedUB.solution, branching_costs, updatedUB.solution);
			} else {
				updatedUB.solution = UB.solution;
			}
		} else {
			if (!solver_parameters.use_upper_bounding || !solver_parameters.subtract_ub || sols->Size() == 0) {
				stats.sub_trivial_calls++;
				updatedUB = CopySol<OT>(UB);
				if (solver_parameters.use_upper_bounding) {
					// In the root nod of the search, feasible solutions can be relaxed by removing information that is related
					// to constraint satisfaction from the solution
					AddRootRelaxSols<OT>(task, branch, updatedUB, current_solutions);
				}
				return;
			}
			SubtractUBsFull(UB, sols, branching_costs, updatedUB);
			static const bool sub_check = [] {
				const char* env = std::getenv("STREED_SUB_CHECK");
				return env != nullptr && std::strcmp(env, "0") != 0;
			}();
			if (sub_check) {
				auto reference = InitializeSol<OT>();
				SubtractUBsReference(UB, sols, branching_costs, reference);
				const auto& a = updatedUB->GetSolutions();
				const auto& b = reference->GetSolutions();
				bool same = a.size() == b.size();
				for (size_t i = 0; same && i < a.size(); i++) same = a[i].solution == b[i].solution;
				if (!same) {
					std::cout << "SubtractUBs MISMATCH: fast " << a.size() << " points, reference " << b.size() << " points" << std::endl;
					std::exit(1);
				}
			}
		}
		// In the root nod of the search, feasible solutions can be relaxed by removing information that is related
		// to constraint satisfaction from the solution
		AddRootRelaxSols<OT>(task, branch, updatedUB, current_solutions);
		//stats.time_ub_subtracting += double(clock() - clock_start) / CLOCKS_PER_SEC;
		auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
		stats.time_ub_subtracting += elapsed;
	}

	template <class OT>
	void Solver<OT>::SubtractUBsFull(const typename Solver<OT>::SolContainer& UB, const typename Solver<OT>::SolContainer& sols,
			const typename Solver<OT>::SolType& branching_costs, typename Solver<OT>::SolContainer& updatedUB) {
		if constexpr (!OT::total_order) {
			// Same steps and insertion order as SubtractUBsReference, on scratch containers reused across calls (per thread),
			// so no container is allocated and the vectors keep their capacity
			thread_local Container<OT> small_UB, branch_subtract_UB, small_sols, corner_union, sub_union, sub_ub, corners;
			static const auto extreme_points = OT::ExtremePoints();
			const size_t MAX_SIZE = solver_parameters.UB_LB_max_size;
			Node<OT> diffsol;

			// Reduce size of UB
			const Container<OT>* ub = UB.get();
			// The reduction only reads the solutions and node counts, in order: when they and MAX_SIZE equal the previous
			// call's input (the same UB is passed for every feature until it improves), the previous small_UB is the result
			if (ub->Size() >= MAX_SIZE) {
				thread_local std::vector<Node<OT>> reduced_input;
				thread_local size_t reduced_max_size = 0;
				const auto& in = ub->GetSolutions();
				bool same = reduced_max_size == MAX_SIZE && reduced_input.size() == in.size();
				for (size_t i = 0; same && i < in.size(); i++) {
					same = std::memcmp(&in[i].solution, &reduced_input[i].solution, sizeof(typename OT::SolType)) == 0
						&& in[i].NumNodes() == reduced_input[i].NumNodes();
				}
				if (!same) {
					small_UB.Clear();
					small_UB.AddOrInvMergeIntoEmpty(*ub, MAX_SIZE);
					reduced_input = in;
					reduced_max_size = MAX_SIZE;
				}
				ub = &small_UB;
			}

			// Subtract branching costs
			if (OT::has_branching_costs) {
				branch_subtract_UB.Clear();
				for (size_t i = 0; i < ub->Size(); i++) {
					OT::Subtract(ub->Get(i).solution, branching_costs, diffsol.solution);
					branch_subtract_UB.Add(diffsol);
				}
				ub = &branch_subtract_UB;
			}

			// Reduce size of sols
			const Container<OT>* sl = sols.get();
			if (sl->Size() >= MAX_SIZE) {
				small_sols.Clear();
				small_sols.AddOrMerge(*sl, MAX_SIZE);
				sl = &small_sols;
			}

			corner_union.Clear();
			sub_union.Clear();
			for (size_t j = 0; j < sl->Size(); j++) {
				sub_ub.Clear();
				for (size_t i = 0; i < ub->Size(); i++) {
					OT::Subtract(ub->Get(i).solution, sl->Get(j).solution, diffsol.solution);
					sub_ub.Add(diffsol);
				}
				for (auto& ep : extreme_points) {
					sub_ub.Add(Node<OT>(ep));
				}

				// Compute 'staircase corners'
				corners.Clear();
				for (size_t i = 0; i < sub_ub.Size(); i++) {
					for (size_t k = i + 1; k < sub_ub.Size(); k++) {
						OT::MergeInv(sub_ub.Get(i).solution, sub_ub.Get(k).solution, diffsol.solution);
						corners.Add(diffsol);
					}
				}
				corner_union.AddInv(corners);
				sub_union.AddInv(sub_ub);
			}
			// Compute 'staircase corners'
			// Known STreeD bug, kept as in the original: should be AddInv (Add deletes real corners), see docs/STREED_UB_BUG.md
			for (auto& ep : extreme_points) {
				corner_union.Add(Node<OT>(ep));
			}
			const auto record = [](size_t v, size_t& sum, size_t& mx) { sum += v; mx = std::max(mx, v); };
			record(ub->Size(), stats.sub_ub_size, stats.sub_ub_size_max);
			record(sl->Size(), stats.sub_sols_size, stats.sub_sols_size_max);
			record(corner_union.Size(), stats.sub_corner_size, stats.sub_corner_size_max);
			stats.sub_merge_pairs += corner_union.Size() * (corner_union.Size() - 1) / 2;
			for (size_t i = 0; i < corner_union.Size(); i++) {
				for (size_t k = i + 1; k < corner_union.Size(); k++) {
					OT::Merge(corner_union.Get(i).solution, corner_union.Get(k).solution, diffsol.solution);
					updatedUB->AddInvOrInvMerge(diffsol, MAX_SIZE);
				}
			}
			// Known STreeD bug, kept as in the original: these points are not valid when sols has several points, see docs/STREED_UB_BUG.md
			updatedUB->AddInvOrInvMerge(sub_union, MAX_SIZE);
			record(updatedUB->Size(), stats.sub_out_size, stats.sub_out_size_max);
		}
	}

	template <class OT>
	void Solver<OT>::SubtractUBsReference(const typename Solver<OT>::SolContainer& UB, const typename Solver<OT>::SolContainer& sols,
			const typename Solver<OT>::SolType& branching_costs, typename Solver<OT>::SolContainer& updatedUB) const {
		if constexpr (!OT::total_order) {
			const size_t MAX_SIZE = solver_parameters.UB_LB_max_size;
			Node<OT> diffsol;

			// Reduce size of UB
			const Solver<OT>::SolContainer* UB_ptr = &UB;
			Solver<OT>::SolContainer small_UB = InitializeSol<OT>();
			if (UB->Size() >= MAX_SIZE) {
				small_UB = InitializeSol<OT>();
				small_UB->AddOrInvMerge(*(UB.get()), MAX_SIZE);
				UB_ptr = &small_UB;
			}

			// Subtract branching costs
			Solver<OT>::SolContainer branch_substract_UB = InitializeSol<OT>();
			if (OT::has_branching_costs) {
				for (size_t i = 0; i < (*UB_ptr)->Size(); i++) {
					OT::Subtract((*UB_ptr)->GetSolutions()[i].solution, branching_costs, diffsol.solution);
					branch_substract_UB->Add(diffsol);
				}
				UB_ptr = &branch_substract_UB;
			}

			// Reduce size of sols
			const Solver<OT>::SolContainer* sols_ptr = &sols;
			Solver<OT>::SolContainer small_sols = InitializeSol<OT>();
			if (sols->Size() >= MAX_SIZE) {
				small_sols->AddOrMerge(*(sols.get()), MAX_SIZE);
				sols_ptr = &small_sols;
			}

			Solver<OT>::SolContainer corner_union = InitializeSol<OT>();
			Solver<OT>::SolContainer sub_union = InitializeSol<OT>();
			auto extreme_points = OT::ExtremePoints();
			for (size_t j = 0; j < (*sols_ptr)->Size(); j++) {
				Solver<OT>::SolContainer sub_ub = InitializeSol<OT>();
				for (size_t i = 0; i < (*UB_ptr)->Size(); i++) {
					OT::Subtract((*UB_ptr)->Get(i).solution, (*sols_ptr)->Get(j).solution, diffsol.solution);
					//sub_ub->AddOrInvMerge(diffsol, MAX_SIZE);
					sub_ub->Add(diffsol);
				}
				for (auto& ep : extreme_points) {
					sub_ub->Add(Node<OT>(ep));
				}

				// Compute 'staircase corners'
				Solver<OT>::SolContainer corners = InitializeSol<OT>();
				for (size_t i = 0; i < sub_ub->Size(); i++) {
					for (size_t k = i + 1; k < sub_ub->Size(); k++) {
						OT::MergeInv(sub_ub->Get(i).solution, sub_ub->Get(k).solution, diffsol.solution);
						//corners->AddOrInvMerge(diffsol, MAX_SIZE);
						corners->Add(diffsol);
					}
				}
				//corner_union->AddInvOrInvMerge(*(corners.get()), MAX_SIZE);
				//sub_union->AddInvOrInvMerge(*(sub_ub.get()), MAX_SIZE);

				corner_union->AddInv(*(corners.get()));
				sub_union->AddInv(*(sub_ub.get()));
			}
			// Compute 'staircase corners'
			// Known STreeD bug, kept as in the original: should be AddInv (Add deletes real corners), see docs/STREED_UB_BUG.md
			for (auto& ep : extreme_points) {
				corner_union->Add(Node<OT>(ep));
			}
			for (size_t i = 0; i < corner_union->Size(); i++) {
				for (size_t k = i + 1; k < corner_union->Size(); k++) {
					OT::Merge(corner_union->Get(i).solution, corner_union->Get(k).solution, diffsol.solution);
					updatedUB->AddInvOrInvMerge(diffsol, MAX_SIZE);
				}
			}
			// Known STreeD bug, kept as in the original: these points are not valid when sols has several points, see docs/STREED_UB_BUG.md
			updatedUB->AddInvOrInvMerge(*(sub_union.get()), MAX_SIZE);
			//updatedUB->AddOrInvMerge(*(UB_ptr->get()), MAX_SIZE);
		}
	}

	template<class OT>
	bool Solver<OT>::SatisfiesConstraint(const Node<OT>& sol, const Solver<OT>::Context& context) const {
		if constexpr (!OT::has_constraint) {
			return true;
		} else {
			return task->SatisfiesConstraint(sol, context);
		}
	}

	template <class OT>
	void Solver<OT>::UpdateUB(const Solver<OT>::Context& context, typename Solver<OT>::SolContainer& UB, Node<OT> sol) const {
		if (solver_parameters.use_upper_bounding) {
			AddSol<OT>(UB, sol);
		}
	}

	template <class OT>
	void Solver<OT>::ReduceNodeBudget(const ADataView& data, const Solver<OT>::Context& context, const typename Solver<OT>::SolContainer& UB, int& max_depth, int& num_nodes) const {
		int nodes = num_nodes;
		if constexpr (Solver<OT>::sparse_objective) {
			if (UB.solution >= 0.9 * DBL_MAX) return;
			auto branching_costs = GetBranchingCosts(data, context, 0);
			if (branching_costs <= 0) return;
			nodes = int(std::max(0.0, std::min(double(nodes), (double(UB.solution) + 1e-6) / double(branching_costs))));
		}
		if (data.Size() < solver_parameters.minimum_leaf_node_size * nodes) {
			nodes = std::min(nodes, std::max((GetDataWeight(data) / solver_parameters.minimum_leaf_node_size) - 1, 0));
		}
		if (nodes < num_nodes) {
			int new_max_depth = std::min(max_depth, nodes);
			if (new_max_depth < max_depth) {
				max_depth = new_max_depth;
				num_nodes = std::min(num_nodes, (1 << max_depth) - 1);
				runtime_assert(max_depth <= num_nodes)
			}
		}
	}

	template <class OT>
	std::shared_ptr<SolverResult> Solver<OT>::HyperSolve(const ADataView& _train_data) {
		using ScoreType = std::shared_ptr<Score>;
		runtime_assert(parameters.GetBooleanParameter("hyper-tune"));
		stopwatch.Initialise(parameters.GetFloatParameter("time"));
		InitializeSolver(_train_data);

		bool verbose = parameters.GetBooleanParameter("verbose");
		const int max_num_nodes = int(parameters.GetIntegerParameter("max-num-nodes"));

		for (int tune_phase = 0; tune_phase < OT::num_tune_phases; tune_phase++) {
			int best_config = -1;
			double best_score;
			auto tuning_config = OT::GetTuneRunConfiguration(parameters, train_data, tune_phase);

			const int n_runs = tuning_config.GetNumberOfRuns();
			const int n_configs = tuning_config.GetNumberOfConfigs();
			const double validation_percentage = tuning_config.validation_percentage;

			std::vector<std::vector<ScoreType>> performances(n_configs, std::vector<ScoreType>(n_runs));

			std::vector<ADataView> sub_train_datas, sub_test_datas;
			ADataView::KFoldSplit<typename OT::LabelType>(train_data, sub_train_datas, sub_test_datas, rng, n_runs, false);

			for (int r = 0; r < n_runs; r++) {
				int ix = 0;
				Solver<OT> solver(parameters, rng);
				solver.solver_parameters.verbose = false;
				solver.redundant_features = redundant_features;
				solver.task->CopyTaskInfoFrom(this->task);
				//ADataView::TrainTestSplitData<typename OT::LabelType>(train_data, sub_train_data, sub_test_data, rng, validation_percentage, true);
				ADataView& sub_train_data = sub_train_datas[r], &sub_test_data = sub_test_datas[r];
				solver.InitializeSolver(sub_train_data); // Initialize with max-depth
				solver.InitializeTest(sub_test_data);
				auto worst = InternalTestScore<OT>::GetWorst(solver.task);
				for (int c = 0; c < n_configs;c++) {
					if (!stopwatch.IsWithinTimeLimit()) {
						performances[c][r] = worst;
						continue;
					}
					if (verbose) {
						std::cout << "Tune phase " << (tune_phase + 1) << "/" << OT::num_tune_phases
							<< " Split " << (r + 1) << "/" << n_runs
							<< " Config " << (c + 1) << "/" << n_configs
							<< " \t" << tuning_config.descriptors[c];
					}

					bool reset = solver.parameters.GetIntegerParameter("max-depth") < tuning_config.parameters[c].GetIntegerParameter("max-depth");
					solver.parameters = tuning_config.parameters[c];
					solver.parameters.SetFloatParameter("time", stopwatch.TimeLeftInSeconds());
					solver.InitializeSolver(sub_train_data, tuning_config.reset_solver || reset);
					const auto result = solver.Solve(sub_train_data);
					const auto test_result = solver.TestPerformance(result, sub_test_data);
					if (result->NumSolutions() == 0 || !result->IsProvenOptimal()) {
						if (c > 0) performances[c][r] = performances[c - 1][r];
						else performances[c][r] = worst;
					} else {
						performances[c][r] = test_result->scores[test_result->best_index];
					}
					if(verbose) std::cout << " \tScore: " << OT::ScoreToString(performances[c][r]->score) << std::endl;
					if (tuning_config.skip_when_max_tree && result->GetBestNodeCount() == max_num_nodes && c + 1 < n_configs) {
						if (verbose) std::cout << "Reached maximum tree. Skipping configuration " << (c + 2) << " to " << n_configs << std::endl;
						for (c++; c < n_configs;c++) {
							performances[c][r] = performances[c - 1][r];
						}
					}
				}
			}

			for (int c = 0; c < n_configs; c++) {
				auto avg_perf = InternalTestScore<OT>::GetAverage(performances[c]);
				auto& score = avg_perf->score;
				if (best_config == -1 || OT::CompareScore(score, best_score)) {
					best_config = c;
					best_score = score;
				}
			}

			if (verbose) {
				std::cout << std::endl << "Finished hyper parameter search (phase " << (tune_phase+1) << "/" << OT::num_tune_phases << "). Best config : " <<  tuning_config.descriptors[best_config] << std::endl << std::endl;
			}
			parameters = tuning_config.parameters[best_config];
		}
		stats.total_time += stopwatch.TimeElapsedInSeconds();
		parameters.SetFloatParameter("time", stopwatch.TimeLeftInSeconds());
		return Solve(train_data);
	}


	template<class OT>
	std::shared_ptr<Tree<OT>> Solver<OT>::ConstructOptimalTree(const Node<OT>& sol, ADataView& data, const Solver<OT>::Context& context, int max_depth, int num_nodes) {
		runtime_assert(num_nodes >= 0);
		stopwatch.Disable();
		max_depth = std::min(max_depth, num_nodes);
		num_nodes = std::min(num_nodes, (1 << max_depth) - 1);

		if (max_depth == 0 || num_nodes == 0 || sol.NumNodes() == 0) {
			return Tree<OT>::CreateLabelNode(sol.label);
		}

		// Special D1 reconstruct
		bool d1 = max_depth == 1 || num_nodes == 1 || sol.NumNodes() == 1;

		// Special D2 reconstruct
		if constexpr (OT::use_terminal) {
			if (!d1 && IsTerminalNode(max_depth, num_nodes)) {
				try {
					return terminal_solver1->ConstructOptimalTree(sol, data, context, max_depth, num_nodes);
				} catch (...){} // Continue to the default way of reconstructing
			}
		}

		// Initialize empty UBs
		auto UB = InitializeSol<OT>();
		AddSol<OT>(UB, OT::worst);
		auto UBleft = InitializeSol<OT>();
		AddSol<OT>(UBleft, OT::worst);
		auto UBright = InitializeSol<OT>();
		AddSol<OT>(UBright, OT::worst);

		auto tree = Tree<OT>::CreateFeatureNodeWithNullChildren(sol.feature);

		const Branch& branch = context.GetBranch();
		ADataView left_data, right_data;
		data_splitter.Split(data, branch, sol.feature, left_data, right_data);
		runtime_assert(SatisfiesMinimumLeafNodeSize(left_data) && SatisfiesMinimumLeafNodeSize(right_data));
		Solver<OT>::Context left_context, right_context;
		task->GetLeftContext(data, context, sol.feature, left_context);
		task->GetRightContext(data, context, sol.feature, right_context);

		const int left_subtree_size = sol.num_nodes_left;
		const int right_subtree_size = sol.num_nodes_right;
		int left_depth = std::min(max_depth - 1, left_subtree_size);
		int right_depth = std::min(max_depth - 1, right_subtree_size);

		int left_size = left_subtree_size;
		int right_size = right_subtree_size;
		Solver<OT>::SolContainer left_sols, right_sols;

		bool use_cache = cache->UseCache();
		if (use_cache) {
			const int max_size_subtree = std::min((1 << (max_depth - 1)) - 1, num_nodes - 1); //take the minimum between a full tree of max_depth or the number of nodes - 1
			const int min_size_subtree = num_nodes - 1 - max_size_subtree;
			int min_left_subtree_size = std::max(sol.num_nodes_left, min_size_subtree);
			int min_right_subtree_size = std::max(sol.num_nodes_right, min_size_subtree);

			left_size = min_left_subtree_size;
			for (; left_size <= max_size_subtree; left_size++) {
				left_depth = std::min(max_depth - 1, left_size);
				if (left_size == 0)
					left_sols = SolveLeafNode(left_data, left_context, UBleft);
				else
					left_sols = cache->RetrieveOptimalAssignment(left_data, left_context.GetBranch(), left_depth, left_size);
				if (!CheckEmptySol<OT>(left_sols)) break;
			}
			if constexpr (!OT::total_order) left_sols->FilterOnNumberOfNodes(min_left_subtree_size);

			right_size = min_right_subtree_size;
			for (; right_size <= max_size_subtree; right_size++) {
				right_depth = std::min(max_depth - 1, right_size);
				if (right_size == 0)
					right_sols = SolveLeafNode(right_data, right_context, UBright);
				else
					right_sols = cache->RetrieveOptimalAssignment(right_data, right_context.GetBranch(), right_depth, right_size);
				if (!CheckEmptySol<OT>(right_sols)) break;
			}
			if constexpr (!OT::total_order) right_sols->FilterOnNumberOfNodes(min_right_subtree_size);

		}

		if (!use_cache || CheckEmptySol<OT>(left_sols)) {
			left_depth = std::min(max_depth - 1, left_subtree_size);
			left_sols = SolveSubTree(left_data, left_context, UBleft, left_depth, left_subtree_size);
			if (CheckEmptySol<OT>(left_sols)) {
				left_sols = SolveSubTree(left_data, left_context, UBleft, left_depth, left_subtree_size);
			}
			runtime_assert(!CheckEmptySol<OT>(left_sols));
			if constexpr (!OT::total_order) left_sols->FilterOnNumberOfNodes(left_subtree_size);
		}
		if (!use_cache || CheckEmptySol<OT>(right_sols)) {
			right_depth = std::min(max_depth - 1, right_subtree_size);
			right_sols = SolveSubTree(right_data, right_context, UBright, right_depth, right_subtree_size);
			if (CheckEmptySol<OT>(right_sols)) {
				right_sols = SolveSubTree(right_data, right_context, UBright, right_depth, right_subtree_size);
			}
			runtime_assert(!CheckEmptySol<OT>(right_sols));
			if constexpr (!OT::total_order) right_sols->FilterOnNumberOfNodes(right_subtree_size);
		}

		// Reconstruct Merge
		if constexpr (!OT::total_order) {
			TreeNode<OT> tree_node;
			tree_node.parent = sol;
			auto branching_costs = GetBranchingCosts(data, context, sol.feature);
			auto empty_final_sols = std::shared_ptr<Container<OT>>(nullptr);

			// DEBUG: Print parent solution before merge
			// std::cout << "🔍 Before Merge - Parent feature: " << sol.feature << std::endl;
			// std::cout << "   Left sols: " << (left_sols ? left_sols->Size() : 0)
			//           << " | Right sols: " << (right_sols ? right_sols->Size() : 0) << std::endl;

			Merge<true>(sol.feature, context, UB, left_sols, right_sols, branching_costs, empty_final_sols, &tree_node);

			// NOTE (2026-10-21) reconstruction fallback: the cache lookup above asks for child subtrees of at least
			// min_size_subtree nodes, so a parent whose children are smaller (e.g. two leaves, nodes (0,0), under a
			// 3-node budget) is matched against the 1-node fronts only. A leaf that a 1-node subtree dominates (same
			// cost, fewer flips) is not in that front, and the merge finds no match (seen on adult/dnn f1, depth 3:
			// "Left/Right child is INFEASIBLE" and a segfault). The depth-2 front still holding such a dominated
			// parent is the underlying inconsistency, not fixed here. Retry with each child solved at exactly the
			// parent's recorded size (a leaf front for 0 nodes), which always contains the children the parent was
			// built from.
			if (!tree_node.left_child.IsFeasible() || !tree_node.right_child.IsFeasible()) {
				std::cout << "NOTE reconstruction fallback: feature " << sol.feature << ", children sized ("
					<< sol.num_nodes_left << "," << sol.num_nodes_right << ") re-solved at exactly that size" << std::endl;
				left_size = left_subtree_size;
				left_depth = std::min(max_depth - 1, left_size);
				left_sols = left_size == 0 ? SolveLeafNode(left_data, left_context, UBleft)
					: SolveSubTree(left_data, left_context, UBleft, left_depth, left_size);
				left_sols->FilterOnNumberOfNodes(left_size);
				right_size = right_subtree_size;
				right_depth = std::min(max_depth - 1, right_size);
				right_sols = right_size == 0 ? SolveLeafNode(right_data, right_context, UBright)
					: SolveSubTree(right_data, right_context, UBright, right_depth, right_size);
				right_sols->FilterOnNumberOfNodes(right_size);
				tree_node = TreeNode<OT>();
				tree_node.parent = sol;
				Merge<true>(sol.feature, context, UB, left_sols, right_sols, branching_costs, empty_final_sols, &tree_node);
			}

			// DEBUG: Check feasibility after merge
			// std::cout << "🔍 After Merge - Parent feature: " << sol.feature
			// 	<< " | Left feasible: " << tree_node.left_child.IsFeasible()
			// 	<< " | Right feasible: " << tree_node.right_child.IsFeasible() << std::endl;

			if (!tree_node.left_child.IsFeasible()) {
				std::cout << "❌ Left child is INFEASIBLE!" << std::endl;
				std::cout << "   Left data size: " << left_size << std::endl;
				std::cout << "   Left sols size: " << (left_sols ? left_sols->Size() : 0) << std::endl;
			}
			if (!tree_node.right_child.IsFeasible()) {
				std::cout << "❌ Right child is INFEASIBLE!" << std::endl;
				std::cout << "   Right data size: " << right_size << std::endl;
				std::cout << "   Right sols size: " << (right_sols ? right_sols->Size() : 0) << std::endl;
			}

			runtime_assert(tree_node.left_child.IsFeasible());
			runtime_assert(tree_node.right_child.IsFeasible());
			// NOTE (2026-10-21): runtime_assert is compiled out in release builds, and going on with an infeasible
			// child segfaulted in the ConstructOptimalTree calls below; fail with a clear error instead
			if (!tree_node.left_child.IsFeasible() || !tree_node.right_child.IsFeasible()) {
				throw std::runtime_error("ConstructOptimalTree: could not reconstruct the children of feature "
					+ std::to_string(sol.feature));
			}

			tree->left_child = ConstructOptimalTree(tree_node.left_child, left_data, left_context, left_depth, left_size);
			tree->right_child = ConstructOptimalTree(tree_node.right_child, right_data, right_context, right_depth, right_size);


		} else {
			tree->left_child = ConstructOptimalTree(left_sols, left_data, left_context, left_depth, left_size);
			tree->right_child = ConstructOptimalTree(right_sols, right_data, right_context, right_depth, right_size);
		}

		return tree;
	}

	template <class OT>
	template <typename U, typename std::enable_if<U::element_additive, int>::type>
	bool Solver<OT>::UpdateCacheUsingSimilarity(ADataView& data, const Branch& branch, int max_depth, int num_nodes) {
		PairLowerBoundOptimal<OT> result = similarity_lower_bound_computer->ComputeLowerBound(data, branch, max_depth, num_nodes, cache);
		if (CheckEmptySol<OT>(result.lower_bound)) return false;
		if (result.optimal) { return true; }
		static SolContainer empty_sol = InitializeLB<OT>();
		if (!SolutionsEqual<OT>(empty_sol, result.lower_bound)) {
			cache->UpdateLowerBound(data, branch, result.lower_bound, max_depth, num_nodes);
		}
		return false;

	}

	template <class OT>
	typename Solver<OT>::SolType Solver<OT>::GetBranchingCosts(const ADataView& data, const Solver<OT>::Context& context, int feature) const {
		if constexpr (!OT::has_branching_costs) {
			return OT::best;
		} else {
			return task->GetBranchingCosts(data, context, feature);
		}
	}

	template <class OT>
	int Solver<OT>::GetDataWeight(const ADataView& data) const {
		if constexpr (!OT::use_weights) return data.Size();
		int weight = 0;
		for (int k = 0; k < data.NumLabels(); k++) {
			for (auto& i : data.GetInstancesForLabel(k)) {
				weight += int(i->GetWeight());
			}
		}
		return weight;
	}

	template <class OT>
	bool Solver<OT>::SatisfiesMinimumLeafNodeSize(const ADataView& data, int multiplier) const {
		int mlsz = solver_parameters.minimum_leaf_node_size * multiplier;
		if constexpr (OT::use_weights) {
			int weight = 0;
			for (int k = 0; k < data.NumLabels(); k++) {
				for (auto& i : data.GetInstancesForLabel(k)) {
					weight += int(i->GetWeight());
					if (weight >= mlsz) return true;
				}
			}
			return false;
		} else {
			return data.Size() >= mlsz;
		}
	}

	template <class OT>
	void Solver<OT>::PreprocessData(AData& data, bool train) {
		if (train) {
			redundant_features.clear();
			redundant_features.resize(data.NumFeatures(), 0);
			// Flip features that are satisified more than 50% of the time
			flipped_features.clear();
			flipped_features.resize(data.NumFeatures(), 0);
			for (int f = 0; f < data.NumFeatures(); f++) {
				if (!task->MayBranchOnFeature(f)) continue;
				int positive_count = 0;
				for (int i = 0; i < data.Size(); i++) {
					auto instance = data.GetInstance(i);
					if (instance->IsFeaturePresent(f))
						positive_count++;
				}
				if (positive_count > data.Size() / 2) {
					// Flip this feature, to improve the performance of the D2-solver
					flipped_features[f] = 1;
					for (int i = 0; i < data.Size(); i++) {
						auto instance = data.GetMutableInstance(i);
						instance->FlipFeature(f);
					}
				}
				if (positive_count < solver_parameters.minimum_leaf_node_size
					|| positive_count > data.Size() - solver_parameters.minimum_leaf_node_size) {
					redundant_features[f] = true;
				}
			}
			// Find duplicate features and turn them off
			for (int f1 = 0; f1 < data.NumFeatures() - 1; f1++) {
				if (redundant_features[f1]) continue;
				for (int f2 = f1 + 1; f2 < data.NumFeatures(); f2++) {
					if (redundant_features[f2]) continue;
					bool same = true;
					for (int i = 0; i < data.Size(); i++) {
						auto instance = data.GetInstance(i);
						if (instance->IsFeaturePresent(f1) != instance->IsFeaturePresent(f2)) {
							same = false;
							break;
						}
					}
					if (same) {
						redundant_features[f2] = true;
					}
				}
			}
			for (int f = 0; f < data.NumFeatures(); f++) {
				if (redundant_features[f]) {
					for (int i = 0; i < data.Size(); i++) {
						auto instance = data.GetMutableInstance(i);
						instance->DisableFeature(f);
						runtime_assert(!instance->IsFeaturePresent(f));
					}
				}
			}

			for (int i = 0; i < data.Size(); i++) {
				data.GetMutableInstance(i)->ComputeFeaturePairIndices();
			}
		} else {
			for (int f = 0; f < data.NumFeatures(); f++) {
				if (flipped_features[f] == 1) {
					for (int i = 0; i < data.Size(); i++) {
						auto instance = data.GetMutableInstance(i);
						instance->FlipFeature(f);
					}
				}
			}
		}
		if constexpr (OT::preprocess_data) {
			task->PreprocessData(data, train);
		}
	}

	template <class OT>
	void Solver<OT>::PreprocessTrainData(const ADataView& org_train_data, ADataView& train_data) {
		train_data = org_train_data;
		if constexpr (OT::preprocess_train_test_data) {
			task->PreprocessTrainData(train_data);
		}
	}

	template <class OT>
	void Solver<OT>::PreprocessTestData(const ADataView& org_test_data, ADataView& test_data) {
		test_data = org_test_data;
		if constexpr (OT::preprocess_train_test_data) {
			task->PreprocessTestData(test_data);
		}
	}

	template <class OT>
	void Solver<OT>::PostProcessTree(std::shared_ptr<Tree<OT>> tree) {
		tree->FlipFlippedFeatures(flipped_features);
		if constexpr (OT::postprocess_tree) {
			task->PostProcessTree(tree);
		}
	}

	template <class OT>
	std::shared_ptr<SolverResult> Solver<OT>::TestPerformance(const std::shared_ptr<SolverResult>& _result, const ADataView& _test_data) {
		InitializeTest(_test_data, false);
		const SolverTaskResult<OT>* result = static_cast<const SolverTaskResult<OT>*>(_result.get());
		auto solver_result = std::make_shared<SolverTaskResult<OT>>(*result);
		for (size_t i = 0; i < result->NumSolutions(); i++) {
			auto score = InternalTestScore<OT>::ComputeTestPerformance(&data_splitter, task, result->trees[i].get(), flipped_features, test_data);
			solver_result->SetScore(i, score);
		}
		return solver_result;
	}

	template <class OT>
	std::vector<typename OT::LabelType> Solver<OT>::Predict(const std::shared_ptr<Tree<OT>>& tree, const ADataView& _test_data) {
		InitializeTest(_test_data, false);
		std::vector<typename OT::LabelType> labels(test_data.Size());
		typename OT::ContextType context;
		tree->Classify(&data_splitter, task, context, flipped_features, test_data, labels);
		return labels;
	}

	template class Solver<Accuracy>;
	template class Solver<CostComplexAccuracy>;
	template class Solver<BalancedAccuracy>;

	template class Solver<Regression>;
	template class Solver<CostComplexRegression>;
	template class Solver<PieceWiseLinearRegression>;
	template class Solver<SimpleLinearRegression>;

	template class Solver<CostSensitive>;
	template class Solver<InstanceCostSensitive>;
	template class Solver<F1Score>;
	template class Solver<GroupFairness>;
	template class Solver<EqOpp>;
	template class Solver<PrescriptivePolicy>;
	template class Solver<SurvivalAnalysis>;
	template class Solver<Recourse>;
#ifdef USE_CUDA
	template class Solver<RecourseGPU>;
#endif
#ifdef USE_METAL
	template class Solver<RecourseMetal>;
#endif
}

