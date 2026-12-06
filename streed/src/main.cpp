/**
Partly from Emir Demirovic "MurTree"
https://bitbucket.org/EmirD/murtree
*/
#include "utils/parameter_handler.h"
#include "utils/stopwatch.h"
#include "solver/solver.h"
#include "tasks/tasks.h"
#include <csignal>
#include <fstream>
#include <algorithm>
#include <utils/debug.h>

using namespace std;

volatile sig_atomic_t interrupted = 0;

void CollectLeafLabels(const std::shared_ptr<STreeD::Tree<STreeD::Recourse>>& node, std::vector<int>& labels) {
	if (!node) return;
	
	if (node->IsLabelNode()) {
		labels.push_back(node->label);
	} else {
		CollectLeafLabels(node->left_child, labels);
		CollectLeafLabels(node->right_child, labels);
	}
}

// Helper structure for leaf cost information
struct LeafCostInfo {
	int action_id;
	double cost;
	double flip_failure_rate;
	int num_instances;
};

void ClearCachedLeafCosts(const std::shared_ptr<STreeD::Tree<STreeD::Recourse>>& node) {
	if (!node) return;
	node->cached_leaf_costs.clear();
	if (node->left_child) ClearCachedLeafCosts(node->left_child);
	if (node->right_child) ClearCachedLeafCosts(node->right_child);
}

template <class OT>
std::vector<LeafCostInfo> GetLeafCostsFromTree(
		const std::shared_ptr<STreeD::Tree<OT>>& tree,
		bool use_test_cache = false
) {
	std::vector<LeafCostInfo> leaf_costs;
	std::unordered_set<int> seen_actions;

	std::function<void(const std::shared_ptr<STreeD::Tree<OT>>&)> collect_leaf_costs;
	collect_leaf_costs = [&](const std::shared_ptr<STreeD::Tree<OT>>& node) {
		if (!node) return;
		
		if (node->IsLabelNode()) {
			const auto& cache = use_test_cache ? node->cached_test_leaf_costs : node->cached_leaf_costs;
			
			bool found = false;
			for (const auto& [label, sol] : cache) {
				if (label == node->label) {
					LeafCostInfo info;
					info.action_id = label;
					info.cost = sol.cost;
					info.flip_failure_rate = sol.flip_failure_rate;
					info.num_instances = sol.num_instances;
					leaf_costs.push_back(info);
					found = true;
					break;
				}
			}
			if (!found && !cache.empty()) {
				const auto& [label, sol] = cache.back();
				LeafCostInfo info;
				info.action_id = label;
				info.cost = sol.cost;
				info.flip_failure_rate = sol.flip_failure_rate;
				info.num_instances = sol.num_instances;
				leaf_costs.push_back(info);
			}
		} else {
			if (node->left_child) collect_leaf_costs(node->left_child);
			if (node->right_child) collect_leaf_costs(node->right_child);
		}
	};
	
	collect_leaf_costs(tree);
	return leaf_costs;
}

std::vector<LeafCostInfo> ComputeLeafCostsFromTree(
	const std::shared_ptr<STreeD::Tree<STreeD::Recourse>>& node,
	STreeD::Recourse* task,
	const STreeD::ADataView& data,
	STreeD::DataSplitter* data_splitter
) {
	std::vector<LeafCostInfo> leaf_costs;
	
	std::vector<int> labels;
	CollectLeafLabels(node, labels);

	std::map<int, LeafCostInfo> leaf_cost_map;

	std::function<void(const std::shared_ptr<STreeD::Tree<STreeD::Recourse>>&, STreeD::ADataView, STreeD::Branch)>
	traverse = [&](const std::shared_ptr<STreeD::Tree<STreeD::Recourse>>& current_node, STreeD::ADataView current_data, STreeD::Branch branch) {
		if (!current_node) return;

		if (current_node->IsLabelNode()) {
			int action_id = current_node->label;
			int num_instances = current_data.Size();

			if (num_instances > 0) {
				STreeD::BranchContext context;
				context.GetMutableBranch() = branch;
				auto sol_type = task->GetLeafCosts(current_data, context, action_id);

				LeafCostInfo info;
				info.action_id = action_id;
				info.num_instances = num_instances;
				info.cost = sol_type.cost;
				info.flip_failure_rate = sol_type.flip_failure_rate;

				leaf_cost_map[action_id] = info;
			}
		} else {
			int feature = current_node->feature;
			
			STreeD::ADataView left_data, right_data;
			data_splitter->Split(current_data, branch, feature, left_data, right_data);
			
			STreeD::Branch left_branch = STreeD::Branch::LeftChildBranch(branch, feature);
			STreeD::Branch right_branch = STreeD::Branch::RightChildBranch(branch, feature);

			traverse(current_node->left_child, left_data, left_branch);
			traverse(current_node->right_child, right_data, right_branch);
		}
	};

	STreeD::Branch root_branch;
	traverse(node, data, root_branch);

	for (int label : labels) {
		if (leaf_cost_map.count(label)) {
			leaf_costs.push_back(leaf_cost_map[label]);
		}
	}
	return leaf_costs;
}

void signal_handler(int signal) {
    if (signal == SIGINT) {
        interrupted = 1;
        cout << " Goodbye!" << endl;
        exit(0);
    }
}

int main(int argc, char* argv[]) {
	signal(SIGINT, signal_handler);
	
	try {
		STreeD::ParameterHandler parameters = STreeD::ParameterHandler::DefineParameters();
		if (argc > 1) {
			parameters.ParseCommandLineArguments(argc, argv);
		} else {
			ERROR_MSG("No parameters specified.");;
			parameters.PrintHelpSummary();
			exit(1);
		}

		if (parameters.GetBooleanParameter("verbose")) {
			parameters.PrintParametersDifferentFromDefault();
		}
		default_random_engine rng;
		if (parameters.GetIntegerParameter("random-seed") == -1) {
			rng = default_random_engine(int(time(0)));
		} else {
			rng = default_random_engine(int(parameters.GetIntegerParameter("random-seed")));
		}

		parameters.CheckParameters();
		bool verbose = parameters.GetBooleanParameter("verbose");

		STreeD::AData data(int(parameters.GetIntegerParameter("max-num-features")));
		STreeD::ADataView train_data, test_data;

		STreeD::Stopwatch stopwatch;
		stopwatch.Initialise(0);

		STreeD::AbstractSolver* solver;
		string task = parameters.GetStringParameter("task");
		if (task == "accuracy") {
			solver = new STreeD::Solver<STreeD::Accuracy>(parameters, &rng);
			STreeD::FileReader::ReadData<STreeD::Accuracy>(parameters, data, train_data, test_data, &rng);
		} else if (task == "cost-complex-accuracy") {
			solver =  new STreeD::Solver<STreeD::CostComplexAccuracy>(parameters, &rng);
			STreeD::FileReader::ReadData<STreeD::CostComplexAccuracy>(parameters, data, train_data, test_data, &rng);
		} else if (task == "balanced-accuracy") {
			solver = new STreeD::Solver<STreeD::BalancedAccuracy>(parameters, &rng);
			STreeD::FileReader::ReadData<STreeD::BalancedAccuracy>(parameters, data, train_data, test_data, &rng);
		} else if (task == "regression") {
			solver =  new STreeD::Solver<STreeD::Regression>(parameters, &rng);
			STreeD::FileReader::ReadData<STreeD::Regression>(parameters, data, train_data, test_data, &rng);
		} else if (task == "cost-complex-regression") {
			solver =  new STreeD::Solver<STreeD::CostComplexRegression>(parameters, &rng);
			STreeD::FileReader::ReadData<STreeD::CostComplexRegression>(parameters, data, train_data, test_data, &rng);
		} else if (task == "piecewise-linear-regression") {
			solver = new STreeD::Solver<STreeD::PieceWiseLinearRegression>(parameters, &rng);
			STreeD::FileReader::ReadData<STreeD::PieceWiseLinearRegression>(parameters, data, train_data, test_data, &rng);
		} else if (task == "simple-linear-regression") {
			solver = new STreeD::Solver<STreeD::SimpleLinearRegression>(parameters, &rng);
			STreeD::FileReader::ReadData<STreeD::SimpleLinearRegression>(parameters, data, train_data, test_data, &rng);
		} else if (task == "cost-sensitive") {
			solver =  new STreeD::Solver<STreeD::CostSensitive>(parameters, &rng);
			STreeD::FileReader::ReadData<STreeD::CostSensitive>(parameters, data, train_data, test_data, &rng);
		} else if (task == "instance-cost-sensitive") {
			solver = new STreeD::Solver<STreeD::InstanceCostSensitive>(parameters, &rng);
			STreeD::FileReader::ReadData<STreeD::InstanceCostSensitive>(parameters, data, train_data, test_data, &rng);
		} else if (task == "f1-score") {
			solver =  new STreeD::Solver<STreeD::F1Score>(parameters, &rng);
			STreeD::FileReader::ReadData<STreeD::F1Score>(parameters, data, train_data, test_data, &rng);
		} else if (task == "group-fairness") {
			solver =  new STreeD::Solver<STreeD::GroupFairness>(parameters, &rng);
			STreeD::FileReader::ReadData<STreeD::GroupFairness>(parameters, data, train_data, test_data, &rng);
		} else if (task == "equality-of-opportunity") {
			solver =  new STreeD::Solver<STreeD::EqOpp>(parameters, &rng);
			STreeD::FileReader::ReadData<STreeD::EqOpp>(parameters, data, train_data, test_data, &rng);
		} else if (task == "prescriptive-policy") {
			solver =  new STreeD::Solver<STreeD::PrescriptivePolicy>(parameters, &rng);
			STreeD::FileReader::ReadData<STreeD::PrescriptivePolicy>(parameters, data, train_data, test_data, &rng);
		} else if (task == "survival-analysis") {
			solver = new STreeD::Solver<STreeD::SurvivalAnalysis>(parameters, &rng);
			STreeD::FileReader::ReadData<STreeD::SurvivalAnalysis>(parameters, data, train_data, test_data, &rng);
		} else if (task == "recourse") {
			solver = new STreeD::Solver<STreeD::Recourse>(parameters, &rng);
			STreeD::FileReader::ReadData<STreeD::Recourse>(parameters, data, train_data, test_data, &rng);
#ifdef USE_CUDA
		} else if (task == "recourse-gpu") {
			solver = new STreeD::Solver<STreeD::RecourseGPU>(parameters, &rng);
			STreeD::FileReader::ReadData<STreeD::RecourseGPU>(parameters, data, train_data, test_data, &rng);
#endif
		} else {
			ERROR_MSG("Encountered unknown optimization task: %s", task);
			exit(1);
		}
		clock_t clock_before_solve = clock();
		shared_ptr<STreeD::SolverResult> result;
		solver->PreprocessData(data, true);
		if (verbose) {
			DEBUG_MSG("Optimal tree computation started!");
		}
		if (parameters.GetBooleanParameter("hyper-tune")) {
			result = solver->HyperSolve(train_data);
		} else {
			result = solver->Solve(train_data);
		}
		cout << " Solver completed. Initializing test data..." << endl;
		solver->InitializeTest(test_data);
		cout << " Test data initialized. Computing test performance..." << endl;
		auto test_result = solver->TestPerformance(result, test_data);
		cout << " Test performance computed." << endl;
		cout << "TIME: " << stopwatch.TimeElapsedInSeconds() << " seconds\n";
		cout << "CLOCKS FOR SOLVE: " << ((double)clock() - (double)clock_before_solve) / CLOCKS_PER_SEC << "\n";

		if (verbose) {
			if (result->NumSolutions() > 0) {
				if (!result->IsProvenOptimal()) {
					std::cout << std::endl << "Warning: No proof of optimality. Results are best solution found before the time-out." << std::endl << std::endl;
				}
				std::cout << "Solutions: " << result->NumSolutions() << " \tD\tN\tTrain(Total)\tTest(Total)\tAvg.Path" << std::endl;
				
				STreeD::Recourse* recourse = nullptr;
				auto task_result = std::dynamic_pointer_cast<STreeD::SolverTaskResult<STreeD::Recourse>>(result);
				if (task == "recourse") {
					recourse = dynamic_cast<STreeD::Recourse*>(dynamic_cast<STreeD::Solver<STreeD::Recourse>*>(solver)->GetTask());
				}

				for (int i = 0; i < result->NumSolutions(); i++) {
					auto train_score = result->scores[i];
					auto test_score = test_result->scores[i];

					std::cout << "Solution " << i << ": \t" << std::setw(2) << result->depths[i] << " \t" << result->num_nodes[i] << " \t\t";
					
					auto train_internal = std::dynamic_pointer_cast<STreeD::InternalTrainScore<STreeD::Recourse>>(train_score);
					auto test_internal = std::dynamic_pointer_cast<STreeD::InternalTestScore<STreeD::Recourse>>(test_score);
					
					if ((train_internal && test_internal) || task == "recourse-gpu") {
						std::cout << std::setprecision(std::numeric_limits<double>::digits10 + 1) << train_score->score << "\t";
						std::cout << std::setprecision(std::numeric_limits<double>::digits10 + 1) << test_score->score << "\t";
					} else {
						std::cout << "N/A\tN/A\t";
						std::cout << std::setprecision(std::numeric_limits<double>::digits10 + 1) << train_score->score << "\t";
						std::cout << "N/A\tN/A\t";
						std::cout << std::setprecision(std::numeric_limits<double>::digits10 + 1) << test_score->score << "\t";
					}
					std::cout << test_score->average_path_length << std::endl;
          std::cout << "Tree " << i << ": " << result->tree_strings[i] << std::endl;

						if (task == "recourse") {
							STreeD::Solver<STreeD::Recourse>* recourse_solver = dynamic_cast<STreeD::Solver<STreeD::Recourse>*>(solver);
							STreeD::Recourse* recourse = recourse_solver->GetTask();
							STreeD::DataSplitter* data_splitter = &recourse_solver->GetDataSplitter();

						auto leaf_costs = GetLeafCostsFromTree<STreeD::Recourse>(task_result->trees[i], false);
						std::cout << "LeafCosts " << i << ":";
						for (const auto& leaf : leaf_costs) {
							std::cout << " [" << leaf.action_id
												<< ",c=" << std::fixed << std::setprecision(4)
												<< leaf.cost / leaf.num_instances
												<< ",f=" << std::fixed << std::setprecision(4)
												<< leaf.flip_failure_rate / leaf.num_instances
												<< ",n=" << std::fixed << leaf.num_instances
												<< "]";
						}
						std::cout << std::endl;

						auto test_leaf_costs = GetLeafCostsFromTree<STreeD::Recourse>(task_result->trees[i], true);
						std::cout << "TestLeafCosts " << i << ":";
						for (const auto& leaf : test_leaf_costs) {
							std::cout << " [" << leaf.action_id
									  << ",c=" << std::fixed << std::setprecision(4)
									  << leaf.cost / leaf.num_instances
										  << ",f=" << std::fixed << std::setprecision(4)
										  << leaf.flip_failure_rate / leaf.num_instances
										  << ",n=" << std::fixed << leaf.num_instances
										  << "]";
							}
							std::cout << std::endl;
						}
#ifdef USE_CUDA
						if (task == "recourse-gpu") {
							auto gpu_result = std::dynamic_pointer_cast<STreeD::SolverTaskResult<STreeD::RecourseGPU>>(result);
							for (int test = 0; test < 2; test++) {
								auto costs = GetLeafCostsFromTree<STreeD::RecourseGPU>(gpu_result->trees[i], test == 1);
								std::cout << (test ? "TestLeafCosts " : "LeafCosts ") << i << ":";
								for (const auto& leaf : costs) {
									std::cout << " [" << leaf.action_id
											  << ",c=" << std::fixed << std::setprecision(4) << leaf.cost / leaf.num_instances
											  << ",f=" << std::fixed << std::setprecision(4) << leaf.flip_failure_rate / leaf.num_instances
											  << ",n=" << std::fixed << leaf.num_instances << "]";
								}
								std::cout << std::endl;
							}
						}
#endif
				}
			} else {
				std::cout << std::endl << "No tree found" << std::endl;
			}
		}
		delete solver; // runs the task destructor (RecourseGPU prints its prefetch profile there)
	} catch (const std::exception& e) {
		std::cerr << "Error: " << e.what() << std::endl;
		return 1;
	} catch (...) {
		std::cerr << "Unknown error occurred" << std::endl;
		return 1;
	}
}