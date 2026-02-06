import json
import os
import subprocess
import sys
import struct
import argparse
import pandas as pd
from reporting.generate_results_report import main as generate_report
from reporting.generate_results_report import parse_results_md
from reporting.visualize_results import generate_plots
from reporting.generate_results_report import create_top_n_report

VERBOSE = 0

def _is_macos_arm64():
    return (sys.platform == 'darwin') and (os.uname().machine == 'arm64')

def _resolve_streed_executable(one_tbb, use_gpu):
    override = os.environ.get('STREED_EXE')
    if override:
        return override, f"override ({override})"
    if one_tbb and _is_macos_arm64():
        metal_path = "../build_metal/STREED"
        if os.path.exists(metal_path):
            return metal_path, "metal (TBB + Apple GPU via Metal)"
    if not one_tbb:
        return "../build_basic/STREED", "basic (sequential, CPU-only)"
    if use_gpu:
        return "../build_cuda/STREED", "cuda (TBB + GPU)"
    return "../build_tbb/STREED", "tbb (TBB parallel, CPU-only)"

def check_nvidia_gpu():
    try:
        result = subprocess.run(
            ['nvidia-smi'],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=5
        )
        return result.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False

base_dir = "sogar"

def detect_features_never_branch(streed_file, min_leaf_size):
    data = pd.read_csv(streed_file, sep=' ', header=None)
    features = data.iloc[:, 1:]
    counts = pd.concat([(features == 0).sum(), (features == 1).sum()], axis=1)
    is_never_branch = counts.min(axis=1) < min_leaf_size
    never_branch_indices = is_never_branch[is_never_branch].index.to_list()
    return [idx - 1 for idx in never_branch_indices]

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
                                model_file = os.path.join(model_dir, fold_folder, "trained_model.pkl")
                                if os.path.exists(model_file):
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
        
        dataset_size = "?"
        num_features = "?"
        with open(data_file, 'r') as f:
            first_line = f.readline()
            num_features = len(first_line.strip().split(',')) - 1
            dataset_size = sum(1 for _ in f)
            with open(context_file, 'r') as f:
                context = json.load(f)
            feature_groups = len(context.get('feature_groups', {}))
            atomic_features = len(context.get('atomic_features', {}))
            immutable_count = 0
            for group_name, group_data in context.get('feature_groups', {}).items():
                if group_data.get('mutable') == False:
                    immutable_count += 1
            for atomic_name, atomic_data in context.get('atomic_features', {}).items():
                if atomic_data.get('mutable') == False:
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
                model_file = os.path.join(fold_path, 'trained_model.pkl')
                if os.path.exists(model_file):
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
                    model_path = os.path.join(model_dir, fold_folder, "trained_model.pkl")
                    if os.path.exists(model_path):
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
                return (selected_model, selected_fold)
            try:
                choice_num = int(choice)
                if 1 <= choice_num <= len(existing_models):
                    selected_model = existing_models[choice_num - 1]
                    print(f" Selected model: {selected_model}")
                    
                    selected_fold = select_fold_interactively(dataset_dir, selected_model)
                    if selected_fold is None:
                        print(f" No trained models found for {selected_model}")
                        return None
                    
                    return (selected_model, selected_fold)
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
                return (selected_model, selected_fold)
            else:
                print(f" Model '{choice}' not found. Available models: {', '.join(existing_models)}")
        except KeyboardInterrupt:
            selected_model = "lightgbm" if "lightgbm" in existing_models else existing_models[0]
            print(f"\n Using default model: {selected_model}")
            selected_fold = select_fold_interactively(dataset_dir, selected_model)
            if selected_fold is None:
                print(f" No trained models found for {selected_model}")
                return None
            return (selected_model, selected_fold)

def run_recourse(
    dataset_name,
    base_dir="sogar",
    model_type=None,
    fold=None,
    max_depth=None,
    min_leaf_node_size=None,
    time_limit=None,
    one_tbb=None,
    use_gpu=None,
):
    dataset_dir = f"{base_dir}/{dataset_name}"
    selected_task = "recourse"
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
        return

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
     
    suggested_max_depth = 2
    if max_depth is None:
        while True:
            user_input = input(f"\nEnter max-depth [default: {suggested_max_depth}]: ").strip()
            if user_input == '':
                max_depth = suggested_max_depth
                break
            try:
                max_depth = int(user_input)
                if max_depth < 2 or max_depth > 4:
                    print(" max-depth must be 2, 3 or 4")
                    continue
                break
            except ValueError:
                print(" Please enter a valid integer")
    else:
        max_depth = int(max_depth)
        if max_depth < 2 or max_depth > 4:
            raise ValueError("max-depth must be 2, 3 or 4")

    depth_to_nodes = {2: 3, 3: 7, 4: 15}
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
    gamma = 1.00
    if VERBOSE == 1:
        print("="*80)
        print(f"  Task:              {task}")
        print(f"  Data File:         {os.path.basename(train_file_streed)}")
        if task == "recourse":
            print(f"  Model:             {selected_model}")
            print(f"  Model Fold:        {selected_fold}")
            print(f"  Cache File:        prediction_cache.bin")
            data = pd.read_csv(train_file_streed, header=None, sep=' ')
            X = data.iloc[:, 1:].values
            print(f"  Training data:     {train_file_streed} {data.shape[0]} rows × {data.shape[1]} columns")
            data = pd.read_csv(test_file_streed, header=None, sep=' ')
            print(f"  Test data:         {test_file_streed} {data.shape[0]} rows × {data.shape[1]} columns")
            print(f"  Features:          {X.shape[1]}")
        print(f"  Max Depth:         {max_depth}")
        print(f"  Max Nodes:         {max_nodes}")
        print(f"  Min Leaf Size:     {min_leaf_node_size}")
        print(f"  Time Limit:        {time_limit} seconds ({time_limit/60:.1f} minutes)")
    
    if problematic_features:
        print(f"\n    Deny Branch On Features:")
        print(f"     Count:          {len(problematic_features)} features")

    if one_tbb is None:
        one_tbb = 1
    else:
        one_tbb = int(one_tbb)
        if one_tbb not in [0, 1]:
            raise ValueError("oneTBB must be 0 or 1")
    if use_gpu is None:
        if one_tbb:
            use_gpu = 1 if check_nvidia_gpu() else 0
        else:
            use_gpu = 0
    else:
        use_gpu = int(use_gpu)
        if use_gpu not in [0, 1]:
            raise ValueError("use-gpu must be 0 or 1")

    executable_path, executable_variant = _resolve_streed_executable(one_tbb, use_gpu)
    if not os.path.exists(executable_path):
        print(f"\n STreeD executable not found: {executable_path}")
        print(f"   Variant: {executable_variant}")
        print(f"\nPlease build the executable first:")
        if not one_tbb:
            print(f"   ./build_basic.sh")
        elif use_gpu:
            print(f"   ./build_cuda.sh")
        else:
            if _is_macos_arm64():
                print(f"   ./build_metal.sh")
            else:
                print(f"   ./build_tbb.sh")
        print(f"\nOr build all variants: ./build_all.sh")
        raise FileNotFoundError(f"STreeD executable not found: {executable_path} ({executable_variant})")

    cmd = [
        executable_path,
        "-task", task,
        "-file", train_file_streed,
        "-test-file", test_file_streed,
        "-max-depth", str(max_depth),
        "-max-num-nodes", str(max_nodes),
        "-min-leaf-node-size", str(min_leaf_node_size),
        "-time", str(time_limit),
        "-all-trees", "0",
        "-use-dataset-caching", "1",
        "-verbose", "1",
        "-use-upper-bound",  "1",
        "-use-lower-bound", "1",
        "-use-task-lower-bound", "0",
        "-feature-ordering", "in-order"
    ]

    if problematic_features:
        deny_features_str = ','.join(map(str, problematic_features))
        cmd.extend(["-deny-branch-on-features", deny_features_str])
    print("  * Command : ", " ".join(cmd))
    try:
        if VERBOSE == 1:
            print("="*120)
            print(" OUTPUT FROM STreeD")
            print("="*120)

        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            universal_newlines=True,
        )

        output_lines = []
        for line in process.stdout:
            print(line, end='')
            output_lines.append(line)

        process.wait()
        full_output = ''.join(output_lines)

        model_name = selected_model
        params_suffix = f"D{max_depth}-N{max_nodes}-L{min_leaf_node_size}"
        result_dir = os.path.join(dataset_dir, model_name, f'f{selected_fold}', "result", params_suffix)
        os.makedirs(result_dir, exist_ok=True)
        output_file = os.path.join(result_dir, "streed_output.txt")
        with open(output_file, 'w') as f:
            f.write(full_output)
        rel_path = os.path.relpath(result_dir, dataset_dir)
        if VERBOSE == 1:
            print(f"\n - Results saved to: {rel_path}/")
        
        class Result:
            def __init__(self, returncode, stdout):
                self.returncode = returncode
                self.stdout = stdout
                self.stderr = ""
        
        result = Result(process.returncode, full_output)
        
        if result.returncode == 0:
            if result.stderr:
                print("\n" + "="*60)
                print("ADDITIONAL INFO:")
                print("="*60)
                print(result.stderr)
            
            if VERBOSE == 1:
                print(f"\n - Generating results report...")
            try:
                train_data = pd.read_csv(train_file_streed, header=None, sep=' ')
                test_data = pd.read_csv(test_file_streed, header=None, sep=' ')
                n_train_instances = train_data.shape[0]
                n_test_instances = test_data.shape[0]
                n_features = train_data.shape[1] - 1
                
                cache_file_path = os.path.join(fold_dir, "prediction_cache.bin")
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
                success = generate_report(
                    dataset_dir, 
                    result.stdout, 
                    model_name=selected_model, 
                    result_dir=result_dir,
                    streed_params=streed_params,
                    fold=selected_fold
                )
                if success:
                    report_file = os.path.join(result_dir, "results.md")
                    if VERBOSE == 1:
                        print(f" - Report generated: {os.path.relpath(report_file, dataset_dir)}")
                    try:
                        print(f"\n{'='*80}")
                        print(f" TOP 10 (BEST) SOLUTIONS")
                        _, solutions = parse_results_md(report_file)
                        sorted_solutions = sorted(solutions, key=lambda x: x['metrics']['train_invalidity'])
                        top_10 = sorted_solutions[:10]
                        print(f"{'Rank':<6} {'Sol#':<6} {'Depth':<7} {'Nodes':<7} {'Train Cost':<12} {'Train Flip':<12} {'Train Total':<12} {'Test Cost':<12} {'Test Flip':<12} {'Test Total':<12}")
                        print("-" * 120)
                        for i, sol in enumerate(top_10, 1):
                            m = sol['metrics']
                            test_cost_str = f"{m['test_cost']:<12.4f}" if m.get('test_cost') is not None else f"{'N/A':<12}"
                            test_flip_str = f"{m['test_flip']:<12.4f}" if m.get('test_flip') is not None else f"{'N/A':<12}"
                            test_inv_str = f"{m['test_invalidity']:<12.4f}" if m.get('test_invalidity') is not None else f"{'N/A':<12}"
                            print(f"{i:<6} #{sol['id']:<5} {m['depth']:<7} {m['nodes']:<7} "
                                  f"{m['train_cost']:<12.4f} {m['train_flip']:<12.4f} {m['train_invalidity']:<12.4f} "
                                  f"{test_cost_str} {test_flip_str} {test_inv_str}")
                    except Exception as e:
                        print(f"  Could not print top solutions: {e}")
                    
                    try:
                        generate_plots(report_file, dataset_name, selected_model, selected_fold)
                        create_top_n_report(report_file, top_n=10)
                    except Exception as viz_error:
                        print(f"  Visualization generation had issues: {viz_error}")
                else:
                    print("  Report generation failed")
            except Exception as e:
                print(f"  Could not generate report: {e}")
        else:
            print(f"\n {task} failed with return code: {result.returncode}")
            print(f"   Check output file for details: {os.path.relpath(output_file, dataset_dir)}")
            print("\n" + "="*80)
            print("LAST 50 LINES OF OUTPUT:")
            print("="*80)
            output_lines = result.stdout.split('\n')
            for line in output_lines[-50:]:
                print(line)
            print("="*80)
            return None
    except subprocess.TimeoutExpired:
        print(f" {task} timed out")
        return None
    except Exception as e:
        print(f" Error running {task}: {e}")
        import traceback
        traceback.print_exc()
        return None

    return result

if __name__ == "__main__":
    try:
        parser = argparse.ArgumentParser(add_help=True)
        parser.add_argument("--dataset", type=str, default=None)
        parser.add_argument("--model", type=str, default=None)
        parser.add_argument("--fold", type=int, default=None)
        parser.add_argument("--max-depth", type=int, default=None)
        parser.add_argument("--min-leaf-size", type=int, default=None)
        parser.add_argument("--time", type=int, default=None)
        parser.add_argument("--one-tbb", type=int, default=None)
        parser.add_argument("--use-gpu", type=int, default=None)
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
        result = run_recourse(
            selected_dataset,
            base_dir,
            model_type=args.model,
            fold=args.fold,
            max_depth=args.max_depth,
            min_leaf_node_size=args.min_leaf_size,
            time_limit=args.time,
            one_tbb=args.one_tbb,
            use_gpu=args.use_gpu,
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


