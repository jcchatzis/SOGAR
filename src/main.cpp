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

// Global flag for signal handling
volatile sig_atomic_t interrupted = 0;

// Helper function to collect leaf labels from tree
void CollectLeafLabels(const std::shared_ptr<STreeD::Tree<STreeD::NewOptTask>>& node, std::vector<int>& labels) {
	if (!node) return;
	
	// Tree is a leaf if it's a label node (not a feature node)
	if (node->IsLabelNode()) {
		labels.push_back(node->label);
	} else {
		// Not a leaf, recurse on children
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

// Helper function to compute leaf costs from tree structure
std::vector<LeafCostInfo> ComputeLeafCostsFromTree(
	const std::shared_ptr<STreeD::Tree<STreeD::NewOptTask>>& node,
	STreeD::NewOptTask* task,
	const STreeD::ADataView& data,
	STreeD::DataSplitter* data_splitter
) {
	std::vector<LeafCostInfo> leaf_costs;
	
	// Lambda to traverse tree and compute costs for each leaf
	std::function<void(const std::shared_ptr<STreeD::Tree<STreeD::NewOptTask>>&, STreeD::ADataView, STreeD::Branch)> 
	traverse = [&](const std::shared_ptr<STreeD::Tree<STreeD::NewOptTask>>& current_node, STreeD::ADataView current_data, STreeD::Branch branch) {
		if (!current_node) return;
		
		if (current_node->IsLabelNode()) {
			// Leaf node - compute costs for instances reaching here
			int action_id = current_node->label;
			int num_instances = current_data.Size();
			
			if (num_instances > 0) {
				// Get leaf costs using the task's GetLeafCosts method
				STreeD::BranchContext context;
				context.GetMutableBranch() = branch;
				auto sol_type = task->GetLeafCosts(current_data, context, action_id);
				
				LeafCostInfo info;
				info.action_id = action_id;
				info.num_instances = num_instances;
				info.cost = sol_type.cost;
				info.flip_failure_rate = sol_type.flip_failure_rate;
				
				leaf_costs.push_back(info);
			}
		} else {
			// Internal node - split data and recurse
			int feature = current_node->feature;
			STreeD::ADataView left_data, right_data;
			
			// Split the data based on the feature
			data_splitter->Split(current_data, branch, feature, left_data, right_data);
			
			// Create branches for children using static methods
			STreeD::Branch left_branch = STreeD::Branch::LeftChildBranch(branch, feature);
			STreeD::Branch right_branch = STreeD::Branch::RightChildBranch(branch, feature);
			
			// Traverse left and right subtrees
			traverse(current_node->left_child, left_data, left_branch);
			traverse(current_node->right_child, right_data, right_branch);
		}
	};
	
	// Start traversal from root with full dataset and empty branch
	STreeD::Branch root_branch;
	traverse(node, data, root_branch);
	return leaf_costs;
}

// Signal handler for SIGINT (Ctrl+C)
void signal_handler(int signal) {
    if (signal == SIGINT) {
        interrupted = 1;
        cout << "👋 Goodbye!" << endl;
        exit(0);
    }
}

int main(int argc, char* argv[]) {
	// Register signal handler for Ctrl+C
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

		// Initialize the solver and the data based on the optimization task at hand
		STreeD::Stopwatch stopwatch;
		stopwatch.Initialise(0);

		STreeD::AbstractSolver* solver;
		string task = parameters.GetStringParameter("task");
		// if (verbose) { cout << "Reading data...\n"; }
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
		} else if (task == "new-opt-task") {
			solver = new STreeD::Solver<STreeD::NewOptTask>(parameters, &rng);
			STreeD::FileReader::ReadData<STreeD::NewOptTask>(parameters, data, train_data, test_data, &rng);
		} else {
			ERROR_MSG("Encountered unknown optimization task: %s", task);
			exit(1);
		}
		clock_t clock_before_solve = clock();
		shared_ptr<STreeD::SolverResult> result;
		// Full preprocessing for other tasks
		solver->PreprocessData(data, true);
		if (verbose) {
			DEBUG_MSG("Optimal tree computation started!");
		}
		if (parameters.GetBooleanParameter("hyper-tune")) {
			result = solver->HyperSolve(train_data);
		} else {
			result = solver->Solve(train_data);
		}
		cout << "✅ Solver completed. Initializing test data..." << endl;
		solver->InitializeTest(test_data);
		cout << "✅ Test data initialized. Computing test performance..." << endl;
		auto test_result = solver->TestPerformance(result, test_data);
	// Display typed tree information for new-opt-task
	// if (task == "new-opt-task") {
	// 	auto train_typed = std::dynamic_pointer_cast<STreeD::SolverTaskResult<STreeD::NewOptTask>>(result);
	// 	if (train_typed) {
	// 		auto* new_opt_task = dynamic_cast<STreeD::NewOptTask*>(dynamic_cast<STreeD::Solver<STreeD::NewOptTask>*>(solver)->GetTask());
	// 		auto* typed_solver = dynamic_cast<STreeD::Solver<STreeD::NewOptTask>*>(solver);
	//
	// 		std::cout << "\n=== Train Trees (from typed result) ===\n";
	// 		for (size_t i = 0; i < train_typed->trees.size(); ++i) {
	// 			const auto& tree = train_typed->trees[i];
	// 			std::cout << "Tree " << i << ": " << tree->ToString() << "\n";
	//
	// 			// Collect leaf labels (action indices)
	// 			std::vector<int> leaf_labels;
	// 			CollectLeafLabels(tree, leaf_labels);
	//
	// 			// Compute leaf costs directly from tree structure
	// 			auto leaf_costs = ComputeLeafCostsFromTree(
	// 				tree,
	// 				new_opt_task,
	// 				train_data,
	// 				&typed_solver->GetDataSplitter()
	// 			);
	//
	// 			std::cout << "LeafCosts:";
	// 			for (const auto& leaf : leaf_costs) {
	// 				std::cout << " [" << leaf.action_id
	// 						  << ",c=" << std::fixed << std::setprecision(4) << leaf.cost
	// 						  << ",f=" << std::fixed << std::setprecision(4) << leaf.flip_failure_rate
	// 						  << ",n=" << leaf.num_instances
	// 						  << "]";
	// 			}
	// 			std::cout << "\n";
	// 		}
	// 		std::cout << "\n";
	// 	}
	// }

		cout << "✅ Test performance computed." << endl;
		cout << "TIME: " << stopwatch.TimeElapsedInSeconds() << " seconds\n";
		cout << "CLOCKS FOR SOLVE: " << ((double)clock() - (double)clock_before_solve) / CLOCKS_PER_SEC << "\n";
		
		// 🔍 DEBUG: Print SolveLeafNode statistics (if NewOptTask)
		if (task == "new-opt-task") {
			STreeD::NewOptTask::PrintSolveLeafNodeStats();
		}


		if (verbose) {
			if (result->NumSolutions() > 0) {
				if (!result->IsProvenOptimal()) {
					std::cout << std::endl << "Warning: No proof of optimality. Results are best solution found before the time-out." << std::endl << std::endl;
				}
				std::cout << "Solutions: " << result->NumSolutions() << " \tD\tN\tTrain(Total)\tTest(Total)\tAvg.Path" << std::endl;
				
				// Get NewOptTask pointer for action mapping (if applicable)
				STreeD::NewOptTask* new_opt_task = nullptr;
				if (task == "new-opt-task") {
					new_opt_task = dynamic_cast<STreeD::NewOptTask*>(dynamic_cast<STreeD::Solver<STreeD::NewOptTask>*>(solver)->GetTask());
				}

				for (int i = 0; i < result->NumSolutions() && i <= 100; i++) {
					auto train_score = result->scores[i];
					auto test_score = test_result->scores[i];

					std::cout << "Solution " << i << ": \t" << std::setw(2) << result->depths[i] << " \t" << result->num_nodes[i] << " \t\t";
					
					// Cast to InternalTrainScore and InternalTestScore to access components
					auto train_internal = std::dynamic_pointer_cast<STreeD::InternalTrainScore<STreeD::NewOptTask>>(train_score);
					auto test_internal = std::dynamic_pointer_cast<STreeD::InternalTestScore<STreeD::NewOptTask>>(test_score);
					
					if (train_internal && test_internal) {
						// Output train components: cost, fail, total
						//std::cout << std::setprecision(std::numeric_limits<double>::digits10 + 1) << train_internal->train_value.weighted_cost << "\t";
						//std::cout << std::setprecision(std::numeric_limits<double>::digits10 + 1) << train_internal->train_value.weighted_flip_failure_rate << "\t";
						std::cout << std::setprecision(std::numeric_limits<double>::digits10 + 1) << train_score->score << "\t";
						// Output test components: cost, fail, total
						//std::cout << std::setprecision(std::numeric_limits<double>::digits10 + 1) << test_internal->test_test_value.weighted_cost << "\t";
						//std::cout << std::setprecision(std::numeric_limits<double>::digits10 + 1) << test_internal->test_test_value.weighted_flip_failure_rate << "\t";
						std::cout << std::setprecision(std::numeric_limits<double>::digits10 + 1) << test_score->score << "\t";
					} else {
						// Fallback for other task types - just show the score
						std::cout << "N/A\tN/A\t";
						std::cout << std::setprecision(std::numeric_limits<double>::digits10 + 1) << train_score->score << "\t";
						std::cout << "N/A\tN/A\t";
						std::cout << std::setprecision(std::numeric_limits<double>::digits10 + 1) << test_score->score << "\t";
					}
					std::cout << test_score->average_path_length << std::endl;
          std::cout << "Tree " << i << ": " << result->tree_strings[i] << std::endl;

          if (new_opt_task && train_internal && train_internal->train_value.leaf_costs &&
              !train_internal->train_value.leaf_costs->empty()) {
              std::cout << "LeafCosts " << i << ":";
              for (const auto& leaf : *train_internal->train_value.leaf_costs) {
                  std::cout << " [" << leaf.action_id
                            << ",c=" << std::fixed << std::setprecision(4)
                            << static_cast<double>(leaf.cost) / leaf.num_instances
                            << ",f=" << std::fixed << std::setprecision(4)
                            << static_cast<double>(leaf.flip_failure_rate) / leaf.num_instances
                            << ",n=" << std::fixed << leaf.num_instances
                            << "]";
              }
              std::cout << std::endl;
          }

          if (new_opt_task && test_internal && test_internal->test_test_value.leaf_costs &&
              !test_internal->test_test_value.leaf_costs->empty()) {
              std::cout << "TestLeafCosts " << i << ":";
              for (const auto& leaf : *test_internal->test_test_value.leaf_costs) {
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
				}
				cout << "Instances of Train Data = " << train_data.Size() << endl;
				cout << "Instances of Test Data  = " << test_data.Size() << endl;
			} else {
				std::cout << std::endl << "No tree found" << std::endl;
			}
		}
	} catch (const std::exception& e) {
		std::cerr << "Error: " << e.what() << std::endl;
		return 1;
	} catch (...) {
		std::cerr << "Unknown error occurred" << std::endl;
		return 1;
	}
}