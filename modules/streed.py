import json
import os
import sys
import struct
import argparse
import signal
import threading
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import numpy as np
import pandas as pd

# the cstreed module is built by ../streed/build.sh into ../streed/build/
sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'streed', 'build')))
# noinspection PyUnresolvedReferences
import cstreed
from reporting.generate_results_report import main as generate_report
from reporting.visualize_results import generate_plots
from reporting.solutions import (SOLUTIONS_FILE, rank_by_train_invalidity, record_metrics, solutions_record,
                                 write_solutions)

VERBOSE = 0

base_dir = os.path.join(os.path.dirname(str(__file__)), '..', 'results', 'sogar')
# the model files cache.py can load: native files (cache.NATIVE_MODEL_FILES) and the legacy pickle
MODEL_FILES = ('trained_model.txt', 'trained_model.json', 'trained_model.zip', 'trained_model.pt', 'trained_model.pkl')

def has_trained_model(fold_dir):
    return any(os.path.exists(os.path.join(fold_dir, name)) for name in MODEL_FILES)

def detect_features_never_branch(streed_file, min_leaf_size):
    data = pd.read_csv(streed_file, sep=' ', header=None)
    features = data.iloc[:, 1:]
    counts = pd.concat([(features == 0).sum(), (features == 1).sum()], axis=1)
    # per feature (in column order, so position k is feature k): its smaller side below the minimum leaf size
    is_never_branch = counts.min(axis=1).to_numpy() < min_leaf_size
    return [int(k) for k in np.flatnonzero(is_never_branch)]


# In-process STreeD (cstreed)

def read_streed_csv(path):
    # label followed by the 0/1 features, space separated
    data = np.loadtxt(path, dtype=np.int32, ndmin=2)
    return np.ascontiguousarray(data[:, 1:]), np.ascontiguousarray(data[:, 0])


def solve_recourse(x_train, y_train, x_test, y_test, costs=None, flips=None, max_depth=2, max_num_nodes=None,
                   min_leaf_node_size=1, time_limit=3600, deny_features=None, verbose=True, task="recourse",
                   gpu_cache=None, cpu_cache=None, **extra_parameters):
    """Run the recourse task in-process. costs/flips are [n_train + n_test, n_actions] (train rows first).

    task: "recourse", "recourse-gpu" (cstreed built with CUDA; no costs/flips) or "recourse-metal" (built with Metal;
    the packed cache only).
    gpu_cache: a cache.GpuCache, the cache.py kept on the GPU: used in place by recourse-gpu, copied to the host
    for recourse (packed when it is). cpu_cache: a cache_cpu.CpuCache (from cache_cpu.py or cache_metal.py), for
    recourse or recourse-metal: used in place when packed.
    Without a cache (and without costs/flips) prediction_cache.bin next to "file" is read.

    extra_parameters are passed by their command-line name with '_' for '-', e.g. use_upper_bound=True.
    """
    packed = table = None
    if gpu_cache is not None and task == "recourse":
        if gpu_cache.packed is not None:
            # noinspection PyPackageRequirements
            import cupy as cp
            packed = cp.asnumpy(gpu_cache.packed).reshape(gpu_cache.n_instances, gpu_cache.n_actions)
            table = gpu_cache.table
        else:
            costs, flips = gpu_cache.to_host()
        gpu_cache = None
    if cpu_cache is not None:
        if task not in ("recourse", "recourse-metal"):
            raise ValueError(f"cpu_cache needs task recourse or recourse-metal, got {task}")
        if cpu_cache.packed is not None:
            packed = cpu_cache.packed.reshape(cpu_cache.n_instances, cpu_cache.n_actions)
            table = cpu_cache.table
        else:
            costs, flips = cpu_cache.to_host()
    p = cstreed.ParameterHandler()
    p.max_depth = int(max_depth)
    p.max_num_nodes = int(max_num_nodes if max_num_nodes is not None else 2 ** max_depth - 1)
    p.min_leaf_node_size = int(min_leaf_node_size)
    p.time_limit = float(time_limit)
    p.all_trees = False
    p.use_dataset_caching = True
    p.use_upper_bound = True
    p.use_lower_bound = True
    p.use_task_lower_bound = False
    p.feature_ordering = "in-order"
    p.verbose = bool(verbose)
    if deny_features:
        p.deny_branch_on_features = ','.join(map(str, sorted(set(deny_features))))
    setters = {bool: p.set_boolean, int: p.set_integer, float: p.set_float, str: p.set_string}
    for name, value in extra_parameters.items():
        setters[type(value)](name.replace('_', '-'), value)
    # C++ writes straight to the process stdout; flush Python's buffer first to keep the order
    sys.stdout.flush()
    # Python only handles Ctrl+C between bytecodes, never during the C++ solve: let SIGINT terminate the
    # process instead (the driver then releases the GPU memory). Only possible from the main thread.
    in_main_thread = threading.current_thread() is threading.main_thread()
    previous_handler = signal.signal(signal.SIGINT, signal.SIG_DFL) if in_main_thread else None
    try:
        return cstreed.solve_recourse(p, x_train, y_train, x_test, y_test, costs, flips, task,
                                      gpu_cache.to_cstreed() if gpu_cache is not None else None, packed, table)
    finally:
        if in_main_thread:
            signal.signal(signal.SIGINT, previous_handler)


# PyCharm has no stub for cstreed (a compiled module in streed/build, an excluded folder), so it misjudges the arguments
# noinspection PyTypeChecker
def run_recourse_files(train_file, test_file, **kwargs):
    """Same inputs as `STREED -task <task> -file train_file -test-file test_file`.

    The C++ side reads prediction_cache.bin next to train_file itself, as the executable does,
    so the (multi-GB) cache is not held in numpy as well; or pass gpu_cache= (a cache.GpuCache) or
    cpu_cache= (a cache_cpu.CpuCache) to skip the file.
    """
    x_train, y_train = read_streed_csv(train_file)
    x_test, y_test = read_streed_csv(test_file)
    return solve_recourse(x_train, y_train, x_test, y_test, file=train_file, **kwargs)


def discover_available_datasets():
    datasets = []
    for item in os.listdir(base_dir):
        item_path = os.path.join(base_dir, item)
        if os.path.isdir(item_path):
            required_files = [
                "binarized.csv", "context.json", "actions.json"
            ]
            has_all_files = True
            for req_file in required_files:
                if not os.path.exists(os.path.join(item_path, req_file)):
                    has_all_files = False
                    break
            has_model = False
            if has_all_files:
                model_types = ["lightgbm", "xgboost", "mlp", "logistic", "tabnet", 'dnn']
                for model_type in model_types:
                    model_dir = os.path.join(item_path, model_type)
                    if os.path.exists(model_dir):
                        for fold_folder in os.listdir(model_dir):
                            if fold_folder.startswith('f') and fold_folder[1:].isdigit():
                                if has_trained_model(os.path.join(model_dir, fold_folder)):
                                    has_model = True
                                    break
                    if has_model:
                        break
            if has_all_files and has_model:
                datasets.append(item)
    return sorted(datasets)

def select_dataset_interactively():
    print("="*80)
    print(" DATASET SELECTION")
    print("="*80)
    datasets = discover_available_datasets()
    if not datasets:
        print(f" No prepared datasets found in {base_dir}/ folder!")
        print("Please run prepare_dataset.py first to prepare a dataset.")
        return None
    print(f" Found {len(datasets)} prepared dataset(s):")
    print()
    
    for i, dataset in enumerate(datasets, 1):
        print(f"  {i}. {dataset}")
        dataset_path = os.path.join(base_dir, dataset)
        context_file = os.path.join(dataset_path, f"context.json")
        data_file = os.path.join(dataset_path, "binarized.csv")

        with open(data_file, 'r') as f:
            first_line = f.readline()
            num_features = len(first_line.strip().split(',')) - 1
            dataset_size = sum(1 for _ in f)
            with open(context_file, 'r') as cf:
                context = json.load(cf)
            feature_groups = len(context.get('feature_groups', {}))
            atomic_features = len(context.get('atomic_features', {}))
            immutable_count = 0
            for group_name, group_data in context.get('feature_groups', {}).items():
                if not group_data.get('mutable'):
                    immutable_count += 1
            for atomic_name, atomic_data in context.get('atomic_features', {}).items():
                if not atomic_data.get('mutable'):
                    immutable_count += 1
            print(f"     └─ {dataset_size} rows × {num_features} features, {feature_groups} groups, {atomic_features} atomic, {immutable_count} immutable")
    print()
    while True:
        try:
            choice = input(f"Please select a dataset (1-{len(datasets)}) or 'q' to quit: ").strip()
            if choice.lower() == 'q':
                return None
            choice_num = int(choice)
            if 1 <= choice_num <= len(datasets):
                selected_dataset = datasets[choice_num - 1]
                print(f" Selected dataset: {selected_dataset}")
                return selected_dataset
            else:
                print(f" Please enter a number between 1 and {len(datasets)}")
        except ValueError:
            print(" Please enter a valid number or 'q' to quit")
        except KeyboardInterrupt:
            return None

def select_fold_interactively(dataset_dir, model_type):
    model_dir = os.path.join(dataset_dir, model_type)
    fold_folders = []
    for item in os.listdir(model_dir):
        if item.startswith('f') and item[1:].isdigit():
            try:
                fold_num = int(item[1:])
                fold_path = os.path.join(model_dir, item)
                if has_trained_model(fold_path):
                    fold_folders.append(fold_num)
            except (ValueError, IndexError):
                continue
    if not fold_folders:
        return None
    fold_folders.sort()
    print("="*80)
    print(f" FOLD SELECTION FOR {model_type.upper()}")
    print("="*80)
    print()
    print(f"Available folds for {model_type}:")
    print()
    for i, fold in enumerate(fold_folders, 1):
        print(f"  {i}. Fold {fold}")
    print()
    while True:
        try:
            choice = input(f"Select fold (1-{len(fold_folders)}) [default: 1]: ").strip()
            if not choice:
                choice = '1'
            idx = int(choice) - 1
            if 0 <= idx < len(fold_folders):
                selected_fold = fold_folders[idx]
                print(f"\u2705 Using fold: {selected_fold}\n")
                return selected_fold
            else:
                print(f"\u274c Please enter a number between 1 and {len(fold_folders)}")
        except ValueError:
            print("\u274c Please enter a valid number")
        except KeyboardInterrupt:
            print(f"\n\u2705 Using default fold: {fold_folders[0]}\n")
            return fold_folders[0]

def select_model_interactively(dataset_dir):
    print("="*80)
    print(" MODEL SELECTION")
    print("="*80)
    available_models = ["lightgbm", "xgboost", "mlp", "logistic", "tabnet", "dnn"]
    existing_models = []
    for model_type in available_models:
        model_dir = os.path.join(dataset_dir, model_type)
        if os.path.exists(model_dir):
            for fold_folder in os.listdir(model_dir):
                if fold_folder.startswith('f') and fold_folder[1:].isdigit():
                    if has_trained_model(os.path.join(model_dir, fold_folder)):
                        existing_models.append(model_type)
                        break
    if not existing_models:
        print(" No trained models found!")
        print(f"Please run prepare.py first to train models.")
        return None
    print(f" Found {len(existing_models)} trained model(s):")
    print()
    for i, model in enumerate(existing_models, 1):
        print(f"  {i}. {model}")
    print()
    print("💡 You can select by number or by name (default: lightgbm)")
    print()
    while True:
        try:
            choice = input(f"Please select a model (1-{len(existing_models)}, name, or Enter for default): ").strip()
            if not choice:
                if "lightgbm" in existing_models:
                    selected_model = "lightgbm"
                    print(f" Using default model: {selected_model}")
                else:
                    selected_model = existing_models[0]
                    print(f" Using first available model: {selected_model}")
                selected_fold = select_fold_interactively(dataset_dir, selected_model)
                if selected_fold is None:
                    print(f" No trained models found for {selected_model}")
                    return None
                return selected_model, selected_fold
            try:
                choice_num = int(choice)
                if 1 <= choice_num <= len(existing_models):
                    selected_model = existing_models[choice_num - 1]
                    print(f" Selected model: {selected_model}")
                    
                    selected_fold = select_fold_interactively(dataset_dir, selected_model)
                    if selected_fold is None:
                        print(f" No trained models found for {selected_model}")
                        return None
                    
                    return selected_model, selected_fold
                else:
                    print(f" Please enter a number between 1 and {len(existing_models)}")
                    continue
            except ValueError:
                pass
            if choice.lower() in existing_models:
                selected_model = choice.lower()
                print(f" Selected model: {selected_model}")
                selected_fold = select_fold_interactively(dataset_dir, selected_model)
                if selected_fold is None:
                    print(f" No trained models found for {selected_model}")
                    return None
                return selected_model, selected_fold
            else:
                print(f" Model '{choice}' not found. Available models: {', '.join(existing_models)}")
        except KeyboardInterrupt:
            selected_model = "lightgbm" if "lightgbm" in existing_models else existing_models[0]
            print(f"\n Using default model: {selected_model}")
            selected_fold = select_fold_interactively(dataset_dir, selected_model)
            if selected_fold is None:
                print(f" No trained models found for {selected_model}")
                return None
            return selected_model, selected_fold

def make_outputs(dataset_dir, record, metrics, model_name, result_dir, streed_params, fold, dataset_name, max_depth,
                 min_leaf_node_size):
    """A run's top_10_solutions.md with its tree plots (generate_report, in a worker thread) and its three plots
    (generate_plots, matplotlib, in the calling thread) at the same time. metrics: record_metrics(record)"""
    with ThreadPoolExecutor(max_workers=1) as pool:
        report = pool.submit(generate_report, dataset_dir, record, model_name=model_name, result_dir=result_dir,
                             streed_params=streed_params, fold=fold)
        try:
            generate_plots(metrics, result_dir, dataset_name, model_name, fold, depth=max_depth, min_leaf=min_leaf_node_size)
        except Exception as viz_error:
            print(f"  Visualization generation had issues: {viz_error}")
        try:
            report.result()
            if VERBOSE == 1:
                print(f" - Report generated: {os.path.relpath(os.path.join(result_dir, 'top_10_solutions.md'), dataset_dir)}")
        except Exception as e:
            print(f"  Could not generate report: {e}")


def run_recourse(
    dataset_name,
    sogar_dir=base_dir,
    model_type=None,
    fold=None,
    max_depth=None,
    min_leaf_node_size=None,
    time_limit=None,
    deny_features=None,
    task="recourse",
    gpu_cache=None,
    cpu_cache=None,
    on_start=None,
    outputs=None,
):
    # on_start: called just before to solve with a dict of n_train, n_test, n_features, n_deny and max_depth
    # outputs: None: the report (top_10_solutions.md, tree plots) and the plots are made now (make_outputs); a list:
    # they are not, and a callable making them (the same) is appended to it. sogar.py without --debug makes them at the
    # end and only for the folds whose result folder is kept (fold 1 after a complete run): ~3.6 s per attrition fold
    dataset_dir = f"{sogar_dir}/{dataset_name}"
    memory_cache = gpu_cache if gpu_cache is not None else cpu_cache
    selected_task = task
    selected_model = None
    selected_fold = None
    if model_type is not None:
        selected_model = str(model_type).lower()
    if fold is not None:
        selected_fold = int(fold)

    if selected_model is None or selected_fold is None:
        selection = select_model_interactively(dataset_dir)
        if selection is None:
            return None
        selected_model, selected_fold = selection
    
    fold_dir = os.path.join(dataset_dir, selected_model, f'f{selected_fold}')
    train_file_streed = os.path.join(fold_dir, 'train_instances_predicted_1_streed.csv')
    test_file_streed = os.path.join(fold_dir, 'test_instances_predicted_1_streed.csv')
    
    required_files = [
        (train_file_streed, "Training data (STREED format)"),
        (test_file_streed, "Test data (STREED format)")
    ]
    
    missing_files = []
    for file_path, file_desc in required_files:
        if not os.path.exists(file_path):
            missing_files.append((file_path, file_desc))
    
    if missing_files:
        print(f" Missing required files for dataset '{dataset_name}':")
        for file_path, file_desc in missing_files:
            print(f"   - {file_desc}: {file_path}")
        print(f"Please run prepare.py with dataset '{dataset_name}' first.")
        return None

    train_data = pd.read_csv(train_file_streed, header=None, sep=' ')
    n_train_samples = train_data.shape[0]

    if max_depth is None:
        print("\n" + "="*80)
        print("TREE STRUCTURE CONFIGURATION")
        print("="*80)
        print(f"Training data size: {n_train_samples} samples")
    
        print(f"\n max-depth: Maximum depth of the decision tree")
        print(f"   - Depth 2: up to 4 leaves, up to 3 nodes")
        print(f"   - Depth 3: up to 8 leaves, up to 7 nodes")
        print(f"   - Depth 4: up to 16 leaves, up to 15 nodes")
        print(f"   - Depth 5: up to 32 leaves, up to 31 nodes")
     
    suggested_max_depth = 2
    if max_depth is None:
        while True:
            user_input = input(f"\nEnter max-depth [default: {suggested_max_depth}]: ").strip()
            if user_input == '':
                max_depth = suggested_max_depth
                break
            try:
                max_depth = int(user_input)
                if max_depth < 2 or max_depth > 5:
                    print(" max-depth must be 2, 3, 4, or 5")
                    continue
                break
            except ValueError:
                print(" Please enter a valid integer")
    else:
        max_depth = int(max_depth)
        if max_depth < 2 or max_depth > 5:
            raise ValueError("max-depth must be 2, 3, 4, or 5")

    depth_to_nodes = {2: 3, 3: 7, 4: 15, 5: 31}
    max_nodes = depth_to_nodes[max_depth]

    max_possible_leaves = max_nodes + 1
    suggested_min_leaf = max(50, min(300, int(n_train_samples / (max_possible_leaves * 2.5))))
    if min_leaf_node_size is None:
        print("\n" + "="*80)
        print("LEAF NODE SIZE CONFIGURATION")
        print("="*80)
        print(f"\nTree structure: max_depth={max_depth}, max_nodes={max_nodes} (up to {max_possible_leaves} leaves)")
        print(f"\n min_leaf_node_size: Minimum number of samples required in a leaf node")
        print(f"   - Smaller values: More specific rules, may overfit")
        print(f"   - Larger values: More general rules, better generalization")
        print(f"   - Formula: samples / (max_leaves × 2.5) = {n_train_samples} / ({max_possible_leaves} × 2.5)")
        print(f"   - Suggested: {suggested_min_leaf} (~{(suggested_min_leaf/n_train_samples)*100:.1f}% of training data)")
    
    if min_leaf_node_size is None:
        while True:
            user_input = input(f"\nEnter min_leaf_node_size [default: {suggested_min_leaf}]: ").strip()
            if user_input == '':
                min_leaf_node_size = suggested_min_leaf
                break
            try:
                min_leaf_node_size = int(user_input)
                if min_leaf_node_size < 1:
                    print(" min_leaf_node_size must be at least 1")
                    continue
                if min_leaf_node_size > n_train_samples:
                    print(f" min_leaf_node_size cannot exceed training data size ({n_train_samples})")
                    continue
                break
            except ValueError:
                print(" Please enter a valid integer")
    else:
        min_leaf_node_size = int(min_leaf_node_size)
        if min_leaf_node_size < 1:
            raise ValueError("min-leaf-size must be at least 1")
        if min_leaf_node_size > n_train_samples:
            raise ValueError(f"min-leaf-size cannot exceed training data size ({n_train_samples})")
    problematic_features = detect_features_never_branch(train_file_streed, min_leaf_node_size)

    if time_limit is None:
        print("\n" + "="*80)
        print("TIME LIMIT CONFIGURATION")
        print("="*80)
        print(f"\n time: Maximum runtime in seconds for the optimization")

    default_time_limit = 3600
    if time_limit is None:
        while True:
            user_input = input(f"\nEnter time limit in seconds [default: {default_time_limit}]: ").strip()
            if user_input == '':
                time_limit = default_time_limit
                break
            try:
                time_limit = int(user_input)
                if time_limit < 1:
                    print(" time limit must be at least 1 second")
                    continue
                if time_limit > 86400:
                    print("  Warning: time limit > 24 hours (86400 seconds)")
                    confirm = input("   Continue anyway? (y/n): ").strip().lower()
                    if confirm != 'y':
                        continue
                break
            except ValueError:
                print(" Please enter a valid integer")
    else:
        time_limit = int(time_limit)
        if time_limit < 1:
            raise ValueError("time must be at least 1 second")
    task = selected_task
    if VERBOSE == 1:
        print("="*80)
        print(f"  Task:              {task}")
        print(f"  Data File:         {os.path.basename(train_file_streed)}")
        if task.startswith("recourse"):
            print(f"  Model:             {selected_model}")
            print(f"  Model Fold:        {selected_fold}")
            cache_where = ('on the GPU (cache.py)' if gpu_cache is not None else
                           'in memory (cache_cpu.py)' if cpu_cache is not None else 'prediction_cache.bin')
            print(f"  Cache:             {cache_where}")
            data = pd.read_csv(train_file_streed, header=None, sep=' ')
            x = data.iloc[:, 1:].values
            print(f"  Training data:     {train_file_streed} {data.shape[0]} rows × {data.shape[1]} columns")
            data = pd.read_csv(test_file_streed, header=None, sep=' ')
            print(f"  Test data:         {test_file_streed} {data.shape[0]} rows × {data.shape[1]} columns")
            print(f"  Features:          {x.shape[1]}")
        print(f"  Max Depth:         {max_depth}")
        print(f"  Max Nodes:         {max_nodes}")
        print(f"  Min Leaf Size:     {min_leaf_node_size}")
        print(f"  Time Limit:        {time_limit} seconds ({time_limit/60:.1f} minutes)")
    
    if problematic_features:
        print(f"\n    Deny Branch On Features:")
        print(f"     Count:          {len(problematic_features)} features")

    # Merge problematic features with user-specified deny features (remove duplicates)
    all_deny_features = set(problematic_features) if problematic_features else set()
    if deny_features:
        all_deny_features.update(deny_features)
    
    if all_deny_features:
        deny_features_str = ','.join(map(str, sorted(all_deny_features)))
        print(f"  * Denying branching on {len(all_deny_features)} features: {deny_features_str}")
    if on_start is not None:
        with open(test_file_streed) as f:
            n_test_samples = sum(1 for line in f if line.strip())
        on_start(dict(n_train=n_train_samples, n_test=n_test_samples, n_features=train_data.shape[1] - 1,
                      n_deny=len(all_deny_features), max_depth=max_depth))
    print("  * Calling STreeD in-process (cstreed)")
    try:
        if VERBOSE == 1:
            print("="*120)
            print(" OUTPUT FROM STreeD")
            print("="*120)

        streed_result = run_recourse_files(
            train_file_streed, test_file_streed,
            max_depth=max_depth, max_num_nodes=max_nodes, min_leaf_node_size=min_leaf_node_size,
            time_limit=time_limit, deny_features=all_deny_features, task=task, gpu_cache=gpu_cache,
            cpu_cache=cpu_cache,
        )
        model_name = selected_model
        # same folder for the cpu and gpu tasks: a new run overwrites the previous one
        params_suffix = f"D{max_depth}-N{max_nodes}-L{min_leaf_node_size}"
        result_dir = os.path.join(dataset_dir, model_name, f'f{selected_fold}', "result", params_suffix)
        os.makedirs(result_dir, exist_ok=True)
        # the solutions go to solutions.json only (reporting/solutions.py), the input of the report and the plots
        record = solutions_record(streed_result, dataset=dataset_name, model=model_name, fold=selected_fold, task=task,
                                  max_depth=max_depth, max_num_nodes=max_nodes,
                                  min_leaf_node_size=min_leaf_node_size, time_limit=time_limit,
                                  deny_features=sorted(all_deny_features))
        write_solutions(os.path.join(result_dir, SOLUTIONS_FILE), record)
        # the text output of runs from before solutions.json: stale now that this run replaced the folder's results
        old_output = os.path.join(result_dir, "streed_output.txt")
        if os.path.exists(old_output):
            os.remove(old_output)
        rel_path = os.path.relpath(result_dir, dataset_dir)
        n_solutions = len(record['solutions'])
        if n_solutions == 0:
            print(f"  * No tree found ({rel_path}/{SOLUTIONS_FILE})")
        else:
            optimal = "" if record['is_optimal'] else " (no proof of optimality: the best found before the time limit)"
            print(f"  * {n_solutions} solutions{optimal} in {record['time']:.2f} s: {rel_path}/{SOLUTIONS_FILE}")

        if VERBOSE == 1:
            print(f"\n - Generating results report...")
        try:
            train_data = pd.read_csv(train_file_streed, header=None, sep=' ')
            test_data = pd.read_csv(test_file_streed, header=None, sep=' ')
            n_train_instances = train_data.shape[0]
            n_test_instances = test_data.shape[0]
            n_features = train_data.shape[1] - 1

            cache_file_path = os.path.join(fold_dir, "prediction_cache.bin")
            if memory_cache is not None:
                n_actions = memory_cache.n_actions
                cache_entries = memory_cache.n_instances * n_actions
                cache_memory_mb = memory_cache.nbytes / (1024 * 1024)
            else:
                try:
                    with open(cache_file_path, 'rb') as f:
                        header = f.read(8)
                        if len(header) != 8:
                            raise ValueError("binary cache header too short")
                        n_instances_cache, n_actions = struct.unpack('<II', header)
                    cache_entries = n_instances_cache * n_actions
                    cache_memory_mb = (cache_entries * 5) / (1024 * 1024)
                except Exception as e:
                    print(f"  Warning: Could not read cache file for statistics: {e}")
                    n_actions = 0
                    cache_entries = 0
                    cache_memory_mb = 0

            streed_params = {
                'task': task,
                'max_depth': max_depth,
                'max_nodes': max_nodes,
                'min_leaf_node_size': min_leaf_node_size,
                'train_file': os.path.relpath(train_file_streed, dataset_dir),
                'test_file': os.path.relpath(test_file_streed, dataset_dir),
                'train_instances': n_train_instances,
                'test_instances': n_test_instances,
                'n_features': n_features,
                'n_actions': n_actions,
                'cache_entries': cache_entries,
                'cache_memory_mb': cache_memory_mb
            }
            # the metrics per solution (in solution order, as generate_report returns them) for the table and plots;
            # top_10_solutions.md (results.md only with WRITE_RESULTS_MD) and the plots: make_outputs, now or later
            metrics = record_metrics(record)
            job = partial(make_outputs, dataset_dir, record, metrics, selected_model, result_dir, streed_params,
                          selected_fold, dataset_name, max_depth, min_leaf_node_size)
            if outputs is None:
                job()
            else:
                outputs.append(job)
            try:
                print(f"\n{'='*80}")
                print(f" TOP 10 (BEST) SOLUTIONS")
                print(f"{'Rank':<6} {'Sol#':<6} {'Depth':<7} {'Nodes':<7} {'Train Cost':<12} {'Train Flip':<12} {'Train Total':<12} {'Test Cost':<12} {'Test Flip':<12} {'Test Total':<12}")
                print("-" * 120)
                for i, m in enumerate(rank_by_train_invalidity(metrics)[:10], 1):
                    test_cost_str = f"{m['test_cost']:<12.4f}" if m.get('test_cost') is not None else f"{'N/A':<12}"
                    test_flip_str = f"{m['test_flip']:<12.4f}" if m.get('test_flip') is not None else f"{'N/A':<12}"
                    test_inv_str = f"{m['test_invalidity']:<12.4f}" if m.get('test_invalidity') is not None else f"{'N/A':<12}"
                    print(f"{i:<6} #{m['id']:<5} {m['depth']:<7} {m['nodes']:<7} "
                          f"{m['train_cost']:<12.4f} {m['train_flip']:<12.4f} {m['train_invalidity']:<12.4f} "
                          f"{test_cost_str} {test_flip_str} {test_inv_str}")
            except Exception as e:
                print(f"  Could not print top solutions: {e}")
        except Exception as e:
            print(f"  Could not generate report: {e}")
    except Exception as e:
        print(f" Error running {task}: {e}")
        import traceback
        traceback.print_exc()
        return None

    return record

def main():
    # the command line: streed.py [--dataset ...] (sogar.py imports this module and calls run_recourse instead)
    global VERBOSE
    try:
        parser = argparse.ArgumentParser(add_help=True)
        parser.add_argument("--dataset", type=str, default=None)
        parser.add_argument("--model", type=str, default=None)
        parser.add_argument("--fold", type=int, default=None)
        parser.add_argument("--max-depth", type=int, default=None)
        parser.add_argument("--min-leaf-size", type=int, default=None)
        parser.add_argument("--time", type=int, default=None)
        parser.add_argument("--deny-features", type=str, default=None, help="Comma-separated list of feature indices to deny branching on")
        parser.add_argument("--task", type=str, default="recourse", choices=["recourse", "recourse-gpu", "recourse-metal"],
                            help="recourse runs on the CPU; recourse-gpu computes the leaf Pareto front on the GPU (needs the gpu build of cstreed); recourse-metal sums the leaves on an Apple GPU (metal build, packed cache only)")
        parser.add_argument("--verbose", type=int, default=0)
        args = parser.parse_args()
        VERBOSE = args.verbose
        if not os.path.exists(base_dir):
            print(" No No sogar folder.")
            sys.exit(0)

        if args.dataset:
            selected_dataset = args.dataset
        else:
            selected_dataset = select_dataset_interactively()
        if selected_dataset is None:
            print(" No dataset selected. Exiting.")
            sys.exit(0)
        # Parse deny_features from command line
        deny_features_list = None
        if args.deny_features:
            try:
                deny_features_list = [int(x.strip()) for x in args.deny_features.split(',') if x.strip()]
            except ValueError:
                print(f" Error: Invalid format for --deny-features. Expected comma-separated integers.")
                sys.exit(1)
        
        result = run_recourse(
            selected_dataset,
            base_dir,
            model_type=args.model,
            fold=args.fold,
            max_depth=args.max_depth,
            min_leaf_node_size=args.min_leaf_size,
            time_limit=args.time,
            deny_features=deny_features_list,
            task=args.task,
        )
        if result is None:
            print(f"\n Optimization failed for dataset: {selected_dataset}")
            sys.exit(1)
    except KeyboardInterrupt:
        print("\n\n  Execution stopped by user")
        sys.exit(0)
    except Exception as e:
        print(f"\n Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
