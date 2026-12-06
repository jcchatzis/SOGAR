#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <pybind11/iostream.h>
#include <variant>
#include <optional>
#include "utils/parameter_handler.h"
#include "utils/stopwatch.h"
#include "solver/result.h"
#include "solver/solver.h"
#include "model/data.h"
#include "tasks/tasks.h"

namespace py = pybind11;
using namespace STreeD;

enum task_type {
    accuracy,
    cost_complex_accuracy,
    balanced_accuracy,
    regression,
    cost_complex_regression,
    spwl_regression,
    pwl_regression,
    cost_sensitive,
    instance_cost_sensitive,
    f1score,
    group_fairness,
    equality_of_opportunity,
    prescriptive_policy,
    survival_analysis,
    recourse
};

task_type get_task_type_code(std::string& task) {
    if (task == "accuracy") return accuracy;
    else if (task == "cost-complex-accuracy") return cost_complex_accuracy;
    else if (task == "balanced-accuracy") return balanced_accuracy;
    else if (task == "regression") return regression;
    else if (task == "cost-complex-regression") return cost_complex_regression;
    else if (task == "simple-linear-regression") return spwl_regression;
    else if (task == "piecewise-linear-regression") return pwl_regression;
    else if (task == "cost-sensitive") return cost_sensitive;
    else if (task == "instance-cost-sensitive") return instance_cost_sensitive;
    else if (task == "f1-score") return f1score;
    else if (task == "group-fairness") return group_fairness;
    else if (task == "equality-of-opportunity") return equality_of_opportunity;
    else if (task == "prescriptive-policy") return prescriptive_policy;
    else if (task == "survival-analysis") return survival_analysis;
    else if (task == "recourse") return recourse;
    else {
        std::cout << "Encountered unknown optimization task: " << task << std::endl;
        exit(1);
    }
}

template<class LT, class ET>
void NumpyToSTreeDData(const py::array_t<int, py::array::c_style>& _X,
                        const py::array_t<LT, py::array::c_style>& _y,
                        const std::vector<ET>& extra_data,
                        AData& data, ADataView& data_view) {
    const bool regression = std::is_same<LT, double>::value;
    std::vector<const AInstance*> instances;
    auto X = _X.template unchecked<2>();
    auto y = _y.template unchecked<1>();
    const int num_instances = int(X.shape(0));
    const int num_features = int(X.shape(1));
    
    std::vector<std::vector<const AInstance*>> instances_per_label;
    if (regression) instances_per_label.resize(1);
    ET ed;
    std::vector<bool> v(num_features);
    for (py::size_t i = 0; i < num_instances; i++) {
        LT label = y.size() == 0 ? 0 : y(i);
        if(extra_data.size() > 0) {
            ed = extra_data[i];
        }
        for (py::size_t j = 0; j < num_features; j++) {
            v[j] = X(i,j);
        }
        auto instance = new Instance<LT, ET>(int(i), v, label, ed);
        data.AddInstance(instance);
        if (regression) {
            instances_per_label[0].push_back(instance);
        } else {
            int i_label = static_cast<int>(label);
            if (instances_per_label.size() <= i_label) { instances_per_label.resize(i_label + 1); }
            instances_per_label[i_label].push_back(instance);
        } 
    }
    data.SetNumFeatures(num_features);
	data_view = ADataView(&data, instances_per_label, {});
}

using IntArray = py::array_t<int, py::array::c_style | py::array::forcecast>;

// Append the rows of X/y to data with consecutive IDs (the ID is also the row of the recourse cost cache)
void AddRecourseInstances(const IntArray& _X, const IntArray& _y, int num_features, AData& data) {
    auto X = _X.unchecked<2>();
    auto y = _y.unchecked<1>();
    std::vector<bool> v(num_features);
    for (py::ssize_t i = 0; i < X.shape(0); i++) {
        for (int j = 0; j < num_features; j++) {
            const int value = X(i, j);
            if (value != 0 && value != 1) {
                throw py::value_error("Encountered non-binary feature value " + std::to_string(value) + " at row " + std::to_string(i));
            }
            v[j] = value;
        }
        data.AddInstance(new Instance<int, Recourse::ET>(data.Size(), v, y(i)));
    }
}

// Same as FileReader::FillDataView: a view on the instances with IDs in [start_id, end_id)
ADataView RecourseDataView(AData& data, int start_id, int end_id) {
    std::vector<std::vector<const AInstance*>> instances_per_label;
    for (int i = start_id; i < end_id; i++) {
        AInstance* instance = data.GetMutableInstance(i);
        int label = GetInstanceLabel<int>(instance);
        if (int(instances_per_label.size()) <= label) instances_per_label.resize(label + 1);
        instances_per_label[label].push_back(instance);
    }
    return ADataView(&data, instances_per_label, {});
}

// Same lookup as GetLeafCostsFromTree in main.cpp: per leaf (left to right) the cached cost of the leaf's action
template<class OT>
py::list RecourseLeafCosts(const std::shared_ptr<Tree<OT>>& tree, bool test) {
    py::list leaf_costs;
    std::function<void(const std::shared_ptr<Tree<OT>>&)> collect = [&](const std::shared_ptr<Tree<OT>>& node) {
        if (!node) return;
        if (!node->IsLabelNode()) {
            collect(node->left_child);
            collect(node->right_child);
            return;
        }
        const auto& cache = test ? node->cached_test_leaf_costs : node->cached_leaf_costs;
        if (cache.empty()) return;
        auto it = std::find_if(cache.begin(), cache.end(), [&](const auto& entry) { return entry.first == node->label; });
        const auto& [label, sol] = it != cache.end() ? *it : cache.back();
        py::dict leaf;
        leaf["action_id"] = label;
        leaf["cost"] = sol.cost;
        leaf["flip"] = sol.flip_failure_rate;
        leaf["num_instances"] = sol.num_instances;
        leaf_costs.append(leaf);
    };
    collect(tree);
    return leaf_costs;
}

std::vector<bool> NumpyRowToBoolVector(const py::array_t<int, py::array::c_style>& _X) {
    auto X = _X.template unchecked<1>();
    std::vector<bool> v(X.shape(0));
    for (py::size_t j = 0; j < X.shape(0); j++) {
        v[j] = X(j);
    }
    return v;
}

template<class OT>
py::class_<Solver<OT>> DefineSolver(py::module& m, const std::string& name) {
    py::class_<Solver<OT>> solver(m, (name + "Solver").c_str());
    
    solver.def("_update_parameters", [](Solver<OT>& _solver, const ParameterHandler& parameters) {
        py::scoped_ostream_redirect stream(std::cout, py::module_::import("sys").attr("stdout"));
        parameters.CheckParameters();
        _solver.UpdateParameters(parameters);
    });

    solver.def("_get_parameters", &Solver<OT>::GetParameters);

    solver.def("_solve", [](Solver<OT>& _solver,
            const py::array_t<int, py::array::c_style>& X,
            const py::array_t<typename OT::LabelType, py::array::c_style>& y,
            const std::vector<typename OT::ET> extra_data) {
        py::scoped_ostream_redirect stream(std::cout, py::module_::import("sys").attr("stdout"));
        AData train_data;
        ADataView train_data_view;
        NumpyToSTreeDData<typename OT::LabelType, typename OT::ET>(X, y, extra_data, train_data, train_data_view);
        _solver.PreprocessData(train_data);
        if(_solver.GetParameters().GetBooleanParameter("hyper-tune")) {
            return _solver.HyperSolve(train_data_view);
        } else {
            return _solver.Solve(train_data_view);
        }
    });

    solver.def("_predict", [](Solver<OT>& _solver,
            std::shared_ptr<SolverResult>& solver_result,
            const py::array_t<int, py::array::c_style>& X,
            const std::vector<typename OT::ET> extra_data) -> py::object {
        py::scoped_ostream_redirect stream(std::cout, py::module_::import("sys").attr("stdout"));
        SolverTaskResult<OT>* result = static_cast<SolverTaskResult<OT>*>(solver_result.get());
        AData test_data;
        ADataView test_data_view;
        py::array_t<typename OT::LabelType, py::array::c_style> y;
        NumpyToSTreeDData<typename OT::LabelType, typename OT::ET>(X, y, extra_data, test_data, test_data_view);
        _solver.PreprocessData(test_data, false);
        auto tree = result->trees[result->best_index];
        std::vector<typename OT::LabelType> predictions = _solver.Predict(tree, test_data_view);
        return py::array_t<typename OT::LabelType, py::array::c_style>(predictions.size(), predictions.data()); 
    });
    
    solver.def("_test_performance", [](Solver<OT>& _solver,
            std::shared_ptr<SolverResult>& solver_result,
            const py::array_t<int, py::array::c_style>& X,
            const py::array_t<typename OT::LabelType, py::array::c_style>& y_true,
            const std::vector<typename OT::ET> extra_data) {
        py::scoped_ostream_redirect stream(std::cout, py::module_::import("sys").attr("stdout"));
        AData test_data;
        ADataView test_data_view;
        NumpyToSTreeDData<typename OT::LabelType, typename OT::ET>(X, y_true, extra_data, test_data, test_data_view);
        _solver.PreprocessData(test_data, false);
        return _solver.TestPerformance(solver_result, test_data_view);
    });

    solver.def("_get_tree", [](Solver<OT>& _solver,
            std::shared_ptr<SolverResult>& solver_result) {
        auto result = static_cast<SolverTaskResult<OT>*>(solver_result.get());
        return result->trees[result->best_index];
    });

    py::class_<Tree<OT>, std::shared_ptr<Tree<OT>>> tree(m, (name + "Tree").c_str());

    tree.def("is_leaf_node", &Tree<OT>::IsLabelNode, "Return true if this node is a leaf node.");
    tree.def("is_branching_node", &Tree<OT>::IsFeatureNode, "Return true if this node is a branching node.");
    tree.def("get_depth", &Tree<OT>::Depth, "Return the depth of the tree.");
    tree.def("get_num_branching_nodes", &Tree<OT>::NumNodes, "Return the number of branching nodes in the tree.");
    tree.def("__str__", &Tree<OT>::ToString);
    tree.def_readonly("left_child", &Tree<OT>::left_child, "Return a reference to the left child node.");
    tree.def_readonly("right_child", &Tree<OT>::right_child, "Return a reference to the right child node.");
    tree.def_readonly("feature", &Tree<OT>::feature, "Get the index of the feature on this branching node.");
    tree.def_readonly("label", &Tree<OT>::label, "Get the label of this leaf node.");

    return solver;
}

void ExposeStringProperty(py::class_<ParameterHandler>& parameter_handler, const std::string& cpp_property_name, const std::string& py_property_name) {
    parameter_handler.def_property(py_property_name.c_str(), 
        [=](const ParameterHandler& p) { return p.GetStringParameter(cpp_property_name); },
        [=](ParameterHandler& p, const std::string& new_value) { return p.SetStringParameter(cpp_property_name, new_value); }); 
}

void ExposeIntegerProperty(py::class_<ParameterHandler>& parameter_handler, const std::string& cpp_property_name, const std::string& py_property_name) {
    parameter_handler.def_property(py_property_name.c_str(), 
        [=](const ParameterHandler& p) { return p.GetIntegerParameter(cpp_property_name); },
        [=](ParameterHandler& p, const int64_t new_value) { return p.SetIntegerParameter(cpp_property_name, new_value); });
}

void ExposeBooleanProperty(py::class_<ParameterHandler>& parameter_handler, const std::string& cpp_property_name, const std::string& py_property_name) {
    parameter_handler.def_property(py_property_name.c_str(), 
        [=](const ParameterHandler& p) { return p.GetBooleanParameter(cpp_property_name); },
        [=](ParameterHandler& p, const bool new_value) { return p.SetBooleanParameter(cpp_property_name, new_value); }); 
}

void ExposeFloatProperty(py::class_<ParameterHandler>& parameter_handler, const std::string& cpp_property_name, const std::string& py_property_name) {
    parameter_handler.def_property(py_property_name.c_str(), 
        [=](const ParameterHandler& p) { return p.GetFloatParameter(cpp_property_name); },
        [=](ParameterHandler& p, const double new_value) { return p.SetFloatParameter(cpp_property_name, new_value); }); 
}

using FloatArray = py::array_t<float, py::array::c_style | py::array::forcecast>;
using ByteArray = py::array_t<uint8_t, py::array::c_style | py::array::forcecast>;
using UShortArray = py::array_t<uint16_t, py::array::c_style | py::array::forcecast>;

// Body of solve_recourse for OT = Recourse, RecourseGPU or RecourseMetal (same instances, solutions and output)
template<class OT>
py::dict SolveRecourse(ParameterHandler parameters, const char* task_name,
        const IntArray& X_train, const IntArray& y_train, const IntArray& X_test, const IntArray& y_test,
        const std::optional<FloatArray>& costs, const std::optional<ByteArray>& flips,
        const std::optional<py::dict>& gpu_cache,
        const std::optional<UShortArray>& packed, const std::optional<FloatArray>& table) {
    if (X_train.ndim() != 2 || X_test.ndim() != 2 || y_train.ndim() != 1 || y_test.ndim() != 1)
        throw py::value_error("X_train/X_test must be 2-d and y_train/y_test 1-d");
    if (X_train.shape(0) != y_train.shape(0) || X_test.shape(0) != y_test.shape(0))
        throw py::value_error("X and y have a different number of rows");
    if (X_train.shape(1) != X_test.shape(1))
        throw py::value_error("X_train and X_test have a different number of features");
    if (costs.has_value() != flips.has_value())
        throw py::value_error("costs and flips must be given together");
    if (packed.has_value() != table.has_value())
        throw py::value_error("packed and table must be given together");
    if (int(costs.has_value()) + int(gpu_cache.has_value()) + int(packed.has_value()) > 1)
        throw py::value_error("give one cache: costs/flips, packed/table or gpu_cache");
    const int n_train = int(X_train.shape(0));
    const int n_test = int(X_test.shape(0));
    if (costs) {
        if (costs->ndim() != 2 || flips->ndim() != 2 || costs->shape(0) != flips->shape(0) || costs->shape(1) != flips->shape(1))
            throw py::value_error("costs and flips must be 2-d arrays of the same shape");
        if (costs->shape(0) != n_train + n_test)
            throw py::value_error("cost cache has " + std::to_string(costs->shape(0)) + " rows, expected n_train + n_test = " + std::to_string(n_train + n_test));
    }
    if (packed) {
        if (packed->ndim() != 2 || table->ndim() != 1)
            throw py::value_error("packed must be a 2-d array and table a 1-d array");
        if (packed->shape(0) != n_train + n_test)
            throw py::value_error("packed cache has " + std::to_string(packed->shape(0)) + " rows, expected n_train + n_test = " + std::to_string(n_train + n_test));
    }

    parameters.SetStringParameter("task", task_name);
    parameters.CheckParameters();
    const int64_t seed = parameters.GetIntegerParameter("random-seed");
    std::default_random_engine rng(seed == -1 ? int(time(0)) : int(seed));

    const int max_num_features = int(parameters.GetIntegerParameter("max-num-features"));
    const int num_features = std::min(int(X_train.shape(1)), max_num_features);
    AData data(max_num_features);
    AddRecourseInstances(X_train, y_train, num_features, data);
    AddRecourseInstances(X_test, y_test, num_features, data);
    if (data.NumFeatures() > num_features) data.SetNumFeatures(num_features);
    ADataView train_data = RecourseDataView(data, 0, n_train);
    ADataView test_data = RecourseDataView(data, n_train, n_train + n_test);

    Solver<OT> solver(parameters, &rng);
    if constexpr (std::is_same_v<OT, Recourse>) {
        if (gpu_cache) throw py::value_error("gpu_cache needs task recourse-gpu");
        if (costs) {
            solver.GetTask()->SetCostCache(costs->data(), flips->data(), uint32_t(costs->shape(0)), uint32_t(costs->shape(1)));
        }
        // packed: used in place, kept alive by this call
        if (packed) {
            solver.GetTask()->SetPackedCostCache(packed->data(), table->data(), uint32_t(table->size()),
                                                 uint32_t(packed->shape(0)), uint32_t(packed->shape(1)));
        }
        // The leaf cache is static and keyed on instance IDs only: entries from a previous call are invalid
        Recourse::ClearLeafCache();
    }
#ifdef USE_METAL
    else if constexpr (std::is_same_v<OT, RecourseMetal>) {
        if (gpu_cache) throw py::value_error("gpu_cache needs task recourse-gpu");
        if (!packed) {
            throw py::value_error("recourse-metal takes the packed cache (packed/table, from cache_metal.py or cache_cpu.py); costs/flips and prediction_cache.bin are not supported");
        }
        // packed: read in place (mapped for the GPU when page aligned), kept alive by this call
        solver.GetTask()->SetPackedCostCache(packed->data(), table->data(), uint32_t(table->size()),
                                             uint32_t(packed->shape(0)), uint32_t(packed->shape(1)));
    }
#endif
    else {
        if (costs || packed) {
            throw py::value_error(std::string(task_name) + " takes gpu_cache (from cache.py) or reads prediction_cache.bin next to the \"file\" parameter; host costs/flips or packed/table are not supported");
        }
        // gpu_cache: n_instances, n_actions, packed_ptr (uint16, 0 if not packed) + table (sorted float32 costs),
        // or cost_ptr (float32) + flip_ptr (uint8); device pointers kept alive by the caller during the call
        if (gpu_cache) {
            const py::dict& c = *gpu_cache;
            const auto n_instances = c["n_instances"].cast<uint32_t>();
            const auto n_actions = c["n_actions"].cast<uint32_t>();
            if (int64_t(n_instances) != int64_t(n_train) + n_test)
                throw py::value_error("gpu_cache has " + std::to_string(n_instances) + " rows, expected n_train + n_test = " + std::to_string(n_train + n_test));
            const auto packed = reinterpret_cast<const uint16_t*>(c["packed_ptr"].cast<uintptr_t>());
            const auto cost = reinterpret_cast<const float*>(c["cost_ptr"].cast<uintptr_t>());
            const auto flip = reinterpret_cast<const uint8_t*>(c["flip_ptr"].cast<uintptr_t>());
            const auto table = c["table"].cast<FloatArray>();
            if (packed == nullptr && (cost == nullptr || flip == nullptr))
                throw py::value_error("gpu_cache needs packed_ptr, or cost_ptr and flip_ptr");
            solver.GetTask()->SetGpuCache(packed, table.data(), uint32_t(table.size()), cost, flip, n_instances, n_actions);
        }
    }

    Stopwatch stopwatch;
    stopwatch.Initialise(0);
    clock_t clock_before_solve = clock();
    std::shared_ptr<SolverResult> result, test_result;
    {
        py::gil_scoped_release release;
        solver.PreprocessData(data, true);
        result = parameters.GetBooleanParameter("hyper-tune") ? solver.HyperSolve(train_data) : solver.Solve(train_data);
        solver.InitializeTest(test_data);
        test_result = solver.TestPerformance(result, test_data);
        if constexpr (std::is_same_v<OT, Recourse>) Recourse::ClearLeafCache();
    }
    std::cout << std::flush;

    auto task_result = std::static_pointer_cast<SolverTaskResult<OT>>(result);
    py::list solutions;
    for (size_t i = 0; i < result->NumSolutions(); i++) {
        py::dict sol;
        sol["depth"] = result->depths[i];
        sol["num_nodes"] = result->num_nodes[i];
        sol["train_score"] = result->scores[i]->score;
        sol["test_score"] = test_result->scores[i]->score;
        sol["average_path_length"] = test_result->scores[i]->average_path_length;
        sol["tree_string"] = result->tree_strings[i];
        sol["tree"] = task_result->trees[i];
        sol["leaf_costs"] = RecourseLeafCosts<OT>(task_result->trees[i], false);
        sol["test_leaf_costs"] = RecourseLeafCosts<OT>(task_result->trees[i], true);
        solutions.append(sol);
    }
    py::dict out;
    out["solutions"] = solutions;
    out["is_optimal"] = result->IsProvenOptimal();
    out["best_index"] = result->best_index;
    out["time"] = stopwatch.TimeElapsedInSeconds();
    out["clocks_for_solve"] = (double(clock()) - double(clock_before_solve)) / CLOCKS_PER_SEC;
    out["n_train"] = n_train;
    out["n_test"] = n_test;
    return out;
}

PYBIND11_MODULE(cstreed, m) {
    m.doc() = "This is documentation";
    
    /*************************************
          SolverResult
    ************************************/
    py::class_<SolverResult, std::shared_ptr<SolverResult>> solver_result(m, "SolverResult");

    solver_result.def("is_feasible", &SolverResult::IsFeasible);

    solver_result.def("is_optimal", [](const SolverResult &solver_result) {
        return solver_result.IsProvenOptimal();
    });

    solver_result.def("score", [](const SolverResult &solver_result) {
        return solver_result.scores[solver_result.best_index]->score;
    });

    solver_result.def("question_length", [](const SolverResult& solver_result) {
        return solver_result.scores[solver_result.best_index]->average_path_length;
    });

    solver_result.def("tree_depth", [](const SolverResult &solver_result) {
        return solver_result.GetBestDepth();
    });

    solver_result.def("tree_nodes", [](const SolverResult &solver_result) {
        return solver_result.GetBestNodeCount();
    });


    /*************************************
           ParameterHandler
     ************************************/
    py::class_<ParameterHandler> parameter_handler(m, "ParameterHandler");

    parameter_handler.def(py::init(&ParameterHandler::DefineParameters));
    parameter_handler.def("check_parameters", &ParameterHandler::CheckParameters);
    ExposeStringProperty(parameter_handler, "task", "optimization_task");
    ExposeBooleanProperty(parameter_handler, "hyper-tune", "hyper_tune");
    ExposeIntegerProperty(parameter_handler, "max-depth", "max_depth");
    ExposeIntegerProperty(parameter_handler, "max-num-nodes", "max_num_nodes");
    ExposeBooleanProperty(parameter_handler, "all-trees", "all_trees");
    ExposeIntegerProperty(parameter_handler, "random-seed", "random_seed");
    ExposeFloatProperty(parameter_handler, "time", "time_limit");
    ExposeFloatProperty(parameter_handler, "cost-complexity", "cost_complexity");
    ExposeStringProperty(parameter_handler, "feature-ordering", "feature_ordering");
    ExposeBooleanProperty(parameter_handler, "verbose", "verbose");
    ExposeFloatProperty(parameter_handler, "train-test-split", "validation_set_fraction");
    ExposeIntegerProperty(parameter_handler, "min-leaf-node-size", "min_leaf_node_size");
    ExposeBooleanProperty(parameter_handler, "use-branch-caching", "use_branch_caching");
    ExposeBooleanProperty(parameter_handler, "use-dataset-caching", "use_dataset_caching");
    ExposeBooleanProperty(parameter_handler, "use-terminal-solver", "use_terminal_solver");
    ExposeBooleanProperty(parameter_handler, "use-similarity-lower-bound", "use_similarity_lower_bound");
    ExposeBooleanProperty(parameter_handler, "use-upper-bound", "use_upper_bound");
    ExposeBooleanProperty(parameter_handler, "use-lower-bound", "use_lower_bound");
    ExposeBooleanProperty(parameter_handler, "use-task-lower-bound", "use_task_lower_bound");
    ExposeFloatProperty(parameter_handler, "upper-bound", "upper_bound");
    ExposeStringProperty(parameter_handler, "ppg-teacher-method", "ppg_teacher_method");
    ExposeFloatProperty(parameter_handler, "lasso-penalty", "lasso_penalty");
    ExposeFloatProperty(parameter_handler, "ridge-penalty", "ridge_penalty");
    ExposeStringProperty(parameter_handler, "regression-bound", "regression_lower_bound");
    ExposeFloatProperty(parameter_handler, "discrimination-limit", "discrimination_limit");
    ExposeFloatProperty(parameter_handler, "gamma", "gamma");
    ExposeStringProperty(parameter_handler, "deny-branch-on-features", "deny_branch_on_features");
    // Set any parameter by its command-line name (without the leading '-'), e.g. p.set_integer("max-depth", 3)
    parameter_handler.def("set_string", &ParameterHandler::SetStringParameter);
    parameter_handler.def("set_integer", &ParameterHandler::SetIntegerParameter);
    parameter_handler.def("set_boolean", &ParameterHandler::SetBooleanParameter);
    parameter_handler.def("set_float", &ParameterHandler::SetFloatParameter);

    /*************************************
           RandomEngine
     ************************************/
    py::class_<std::default_random_engine> random_engine(m, "RandomEngine");
    random_engine.def(py::init<uint_fast32_t>());
    /*************************************
           Solver
     ************************************/

    DefineSolver<Accuracy>(m, "Accuracy");
    DefineSolver<CostComplexAccuracy>(m, "CostComplexAccuracy");
    DefineSolver<BalancedAccuracy>(m, "BalancedAccuracy");
    DefineSolver<F1Score>(m, "F1Score");
    DefineSolver<Regression>(m, "Regression");
    DefineSolver<CostComplexRegression>(m, "CostComplexRegression");
    DefineSolver<SimpleLinearRegression>(m, "SimpleLinearRegression");
    DefineSolver<PieceWiseLinearRegression>(m, "PieceWiseLinearRegression");
    DefineSolver<SurvivalAnalysis>(m, "Survival");
    DefineSolver<PrescriptivePolicy>(m, "PrescriptivePolicy");
    DefineSolver<GroupFairness>(m, "GroupFairness");
    DefineSolver<EqOpp>(m, "EqOpp");
    DefineSolver<InstanceCostSensitive>(m, "InstanceCostSensitive");
    DefineSolver<Recourse>(m, "Recourse");
#ifdef USE_CUDA
    // Only the tree type: solve_recourse(task="recourse-gpu") returns these
    py::class_<Tree<RecourseGPU>, std::shared_ptr<Tree<RecourseGPU>>> recourse_gpu_tree(m, "RecourseGPUTree");
    recourse_gpu_tree.def("is_leaf_node", &Tree<RecourseGPU>::IsLabelNode);
    recourse_gpu_tree.def("__str__", &Tree<RecourseGPU>::ToString);
    recourse_gpu_tree.def_readonly("left_child", &Tree<RecourseGPU>::left_child);
    recourse_gpu_tree.def_readonly("right_child", &Tree<RecourseGPU>::right_child);
    recourse_gpu_tree.def_readonly("feature", &Tree<RecourseGPU>::feature);
    recourse_gpu_tree.def_readonly("label", &Tree<RecourseGPU>::label);
#endif
#ifdef USE_METAL
    // Only the tree type: solve_recourse(task="recourse-metal") returns these
    py::class_<Tree<RecourseMetal>, std::shared_ptr<Tree<RecourseMetal>>> recourse_metal_tree(m, "RecourseMetalTree");
    recourse_metal_tree.def("is_leaf_node", &Tree<RecourseMetal>::IsLabelNode);
    recourse_metal_tree.def("__str__", &Tree<RecourseMetal>::ToString);
    recourse_metal_tree.def_readonly("left_child", &Tree<RecourseMetal>::left_child);
    recourse_metal_tree.def_readonly("right_child", &Tree<RecourseMetal>::right_child);
    recourse_metal_tree.def_readonly("feature", &Tree<RecourseMetal>::feature);
    recourse_metal_tree.def_readonly("label", &Tree<RecourseMetal>::label);
#endif
    py::class_<Solver<CostSensitive>> cost_sensitive_solver = DefineSolver<CostSensitive>(m, "CostSensitive");
    cost_sensitive_solver.def("specify_costs", [](Solver<CostSensitive>& solver, const CostSpecifier& cost_specifier) {
        solver.GetTask()->UpdateCostSpecifier(cost_specifier);
    });

    m.def("initialize_streed_solver", [](ParameterHandler& parameters, std::default_random_engine& rng) {
        py::scoped_ostream_redirect stream(std::cout, py::module_::import("sys").attr("stdout"));

        parameters.CheckParameters();
        bool verbose = parameters.GetBooleanParameter("verbose");

        STreeD::AbstractSolver* solver;
        std::string task = parameters.GetStringParameter("task");
        switch(get_task_type_code(task)) {
            case accuracy: solver = new Solver<Accuracy>(parameters, &rng); break;
            case cost_complex_accuracy: solver = new Solver<CostComplexAccuracy>(parameters, &rng); break;
            case balanced_accuracy: solver = new Solver<BalancedAccuracy>(parameters, &rng); break;
            case regression: solver = new Solver<Regression>(parameters, &rng); break;
            case cost_complex_regression: solver = new Solver<CostComplexRegression>(parameters, &rng); break;
            case spwl_regression: solver = new Solver<SimpleLinearRegression>(parameters, &rng); break;
            case pwl_regression: solver = new Solver<PieceWiseLinearRegression>(parameters, &rng); break;
            case cost_sensitive: solver = new Solver<CostSensitive>(parameters, &rng); break;
            case instance_cost_sensitive: solver = new Solver<InstanceCostSensitive>(parameters, &rng); break;
            case f1score: solver = new Solver<F1Score>(parameters, &rng); break;
            case group_fairness: solver = new Solver<GroupFairness>(parameters, &rng); break;
            case equality_of_opportunity: solver = new Solver<EqOpp>(parameters, &rng); break;
            case prescriptive_policy: solver = new Solver<PrescriptivePolicy>(parameters, &rng); break;
            case survival_analysis: solver = new Solver<SurvivalAnalysis>(parameters, &rng); break;
            case recourse: solver = new Solver<Recourse>(parameters, &rng); break;
        }
        return solver;
    }, py::keep_alive<0, 1>());

    // Recourse in one call, equivalent to `STREED -task <task> -file train -test-file test`:
    // train and test share one AData (test IDs start at n_train, matching the rows of the cost cache).
    // task: "recourse", (CUDA builds) "recourse-gpu" or (Metal builds) "recourse-metal".
    // costs/flips (recourse): [n_train + n_test, n_actions] host arrays; packed/table (recourse): the packed cache of
    // cache.py / cache_cpu.py, [n_train + n_test, n_actions] uint16 + its float32 costs, used in place; gpu_cache
    // (recourse-gpu): the cache cache.py keeps on the GPU; when none is given, prediction_cache.bin next to the "file"
    // parameter is read.
    m.def("solve_recourse", [](ParameterHandler parameters,
            const IntArray& X_train, const IntArray& y_train,
            const IntArray& X_test, const IntArray& y_test,
            std::optional<FloatArray> costs, std::optional<ByteArray> flips, const std::string& task,
            std::optional<py::dict> gpu_cache, std::optional<UShortArray> packed, std::optional<FloatArray> table) {
        if (task == "recourse") return SolveRecourse<Recourse>(parameters, "recourse", X_train, y_train, X_test, y_test, costs, flips, gpu_cache, packed, table);
#ifdef USE_CUDA
        if (task == "recourse-gpu") return SolveRecourse<RecourseGPU>(parameters, "recourse-gpu", X_train, y_train, X_test, y_test, costs, flips, gpu_cache, packed, table);
#endif
#ifdef USE_METAL
        if (task == "recourse-metal") return SolveRecourse<RecourseMetal>(parameters, "recourse-metal", X_train, y_train, X_test, y_test, costs, flips, gpu_cache, packed, table);
#endif
        throw py::value_error("unsupported task for solve_recourse: " + task);
    }, py::arg("parameters"), py::arg("X_train"), py::arg("y_train"), py::arg("X_test"), py::arg("y_test"),
       py::arg("costs") = py::none(), py::arg("flips") = py::none(), py::arg("task") = "recourse",
       py::arg("gpu_cache") = py::none(), py::arg("packed") = py::none(), py::arg("table") = py::none());


    
    /*************************************
           Extra Data
     ************************************/

    py::class_<SAData>(m, "SAData")
        .def(py::init<int, double>())
        .def_property_readonly("event", &SAData::GetEvent)
        .def_property_readonly("hazard", &SAData::GetHazard);

    py::class_<PPGData>(m, "PPGData")
        .def(py::init<int, double, double, std::vector<double>&, int, std::vector<double>&>())
        .def(py::init<int, double, double, std::vector<double>&>())
        .def(py::init<>())
        .def_readonly("historic_treatment", &PPGData::k)
        .def_readonly("historic_outcome", &PPGData::y)
        .def_readonly("propensity_score", &PPGData::mu)
        .def_readonly("predicted_outcome", &PPGData::yhat)
        .def_readonly("optimal_treatment", &PPGData::k_opt)
        .def_readonly("counterfactual_outcome", &PPGData::cf_y);

    py::class_<InstanceCostSensitiveData>(m, "CostVector")
        .def(py::init<std::vector<double>&>())
        .def(py::init<>())
        .def_readonly("costs", &InstanceCostSensitiveData::costs);

    py::class_<PieceWiseLinearRegExtraData>(m, "ContinuousFeatureData")
        .def(py::init<const std::vector<double>&>())
        .def_readonly("feature_data", &PieceWiseLinearRegExtraData::x);

    py::class_<SimpleLinRegExtraData>(m, "SimpleContinuousFeatureData")
        .def(py::init<const std::vector<double>&>())
        .def_readonly("feature_data", &PieceWiseLinearRegExtraData::x);

        
    /*************************************
           Label
     ************************************/
    py::class_<FeatureCostSpecifier>(m, "FeatureCostSpecifier")
        .def(py::init<double, double, const std::string&, int, int>())
        .def_readonly("feature_cost", &FeatureCostSpecifier::feature_cost)
        .def_readonly("discount_cost", &FeatureCostSpecifier::discount_cost)
        .def_readonly("group_name", &FeatureCostSpecifier::group_name)
        .def_readonly("binary_begin", &FeatureCostSpecifier::binary_begin)
        .def_readonly("binary_end", &FeatureCostSpecifier::binary_end)
        .def("__str__", &FeatureCostSpecifier::ToString);
    
    py::class_<CostSpecifier>(m, "CostSpecifier")
        .def(py::init<const std::string&, int>())
        .def(py::init<const std::vector<std::vector<double>>&, const std::vector<FeatureCostSpecifier>&>());
    
    /*************************************
           Label
     ************************************/

    py::class_<LinearModel>(m, "LinearModel")
        .def_readonly("coefficients", &LinearModel::b)
        .def_readonly("intercept", &LinearModel::b0)
        .def("__str__", &LinearModel::ToString)
        .def("__call__", [](const LinearModel& model, const py::array_t<int, py::array::c_style>& _X, const PieceWiseLinearRegExtraData& extra_data) -> double {
            const auto fv = NumpyRowToBoolVector(_X);
            Instance<double, PieceWiseLinearRegExtraData> instance(0, fv, 0, extra_data);
            return model.Predict(&instance);
        });
}