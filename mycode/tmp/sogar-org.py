#!/usr/bin/env python3
"""
Run STreeD NewOptTask for Actionable Recourse Optimization
Simplified version: Fixed to new-opt-task only with single fold selection
"""

import json
import os
import shutil
import subprocess
import sys
import struct

import pandas as pd

def check_nvidia_gpu():
    """
    Check if NVIDIA GPU is available by running nvidia-smi command.
    Returns True if GPU is detected, False otherwise.
    """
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

base_dir = "../sogar"

def detect_features_never_branch(streed_file, min_leaf_size):
    """
    Detect constant and near-constant features in STREED format file.
    Args:
        streed_file: Path to STREED format CSV file (space-delimited, no headers, firts volumn target)
        min_leaf_size: Minimum leaf size (used as threshold for never branch features detection)
    Returns:
        List of feature IDs (0-indexed) that never branch
    """
    # Column 0 is target, features are columns 1-N
    data = pd.read_csv(streed_file, sep=' ', header=None)
    features = data.iloc[:, 1:]
    counts = pd.concat([(features == 0).sum(), (features == 1).sum()], axis=1)
    is_never_branch = counts.min(axis=1) < min_leaf_size
    never_branch_indices = is_never_branch[is_never_branch].index.to_list()
    return [idx - 1 for idx in never_branch_indices]

def discover_available_datasets():
    """
    Discover available datasets in the specified base folder
    
    Args:
        base_dir: Base directory to search (default: "sogar")
    """
    
    datasets = []
    for item in os.listdir(base_dir):
        item_path = os.path.join(base_dir, item)
        if os.path.isdir(item_path):
            # Check if this folder contains required files for a dataset
            required_files = [
                "binarized.csv", "context.json", "actions.json"
            ]
            
            has_all_files = True
            for req_file in required_files:
                if not os.path.exists(os.path.join(item_path, req_file)):
                    has_all_files = False
                    break
            
            # Check if at least one trained model file exists in new structure
            # Structure: sogar/<dataset>/<model>/f<num>/trained_model.pkl
            has_model = False
            if has_all_files:
                model_types = ["lightgbm", "xgboost", "randomforest", "gradientboosting", "neural", "logistic", "tabnet"]
                for model_type in model_types:
                    model_dir = os.path.join(item_path, model_type)
                    if os.path.exists(model_dir):
                        # Check for fold folders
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
    """
    Interactive dataset selection from available datasets
    
    Args:
        base_dir: Base directory to search (default: "sogar")
    """
    print("="*80)
    print(" DATASET SELECTION")
    print("="*80)
    
    datasets = discover_available_datasets()
    
    if not datasets:
        print(f"❌ No prepared datasets found in {base_dir}/ folder!")
        print("Please run prepare_dataset.py first to prepare a dataset.")
        return None
    
    print(f"📊 Found {len(datasets)} prepared dataset(s):")
    print()
    
    for i, dataset in enumerate(datasets, 1):
        print(f"  {i}. {dataset}")
        # Show dataset info if available
        dataset_path = os.path.join(base_dir, dataset)
        context_file = os.path.join(dataset_path, f"context.json")
        data_file = os.path.join(dataset_path, "binarized_streed.csv")
        
        # Get dataset size and number of features
        dataset_size = "?"
        num_features = "?"
        if os.path.exists(data_file):
            try:
                with open(data_file, 'r') as f:
                    first_line = f.readline()
                    if first_line:
                        # Count columns (space-delimited) and subtract 1 for target column
                        num_features = len(first_line.strip().split()) - 1
                    # Count total rows
                    dataset_size = 1 + sum(1 for _ in f)
            except:
                pass

        if os.path.exists(context_file):
            try:
                with open(context_file, 'r') as f:
                    context = json.load(f)
                feature_groups = len(context.get('feature_groups', {}))
                atomic_features = len(context.get('atomic_features', {}))
                
                # Count immutable features/groups (where mutable=false)
                immutable_count = 0
                for group_name, group_data in context.get('feature_groups', {}).items():
                    if group_data.get('mutable') == False:
                        immutable_count += 1
                for atomic_name, atomic_data in context.get('atomic_features', {}).items():
                    if atomic_data.get('mutable') == False:
                        immutable_count += 1
                
                print(f"     └─ {dataset_size} rows × {num_features} features, {feature_groups} groups, {atomic_features} atomic, {immutable_count} immutable")
            except:
                print(f"     └─ Context file available")
    
    print()
    
    while True:
        try:
            choice = input(f"Please select a dataset (1-{len(datasets)}) or 'q' to quit: ").strip()
            
            if choice.lower() == 'q':
                print("👋 Goodbye!")
                return None
            
            choice_num = int(choice)
            if 1 <= choice_num <= len(datasets):
                selected_dataset = datasets[choice_num - 1]
                print(f"✅ Selected dataset: {selected_dataset}")
                return selected_dataset
            else:
                print(f"❌ Please enter a number between 1 and {len(datasets)}")
                
        except ValueError:
            print("❌ Please enter a valid number or 'q' to quit")
        except KeyboardInterrupt:
            return None

def select_fold_interactively(dataset_dir, model_type):
    """
    Interactive fold selection from available fold folders
    """
    model_dir = os.path.join(dataset_dir, model_type)
    
    if not os.path.exists(model_dir):
        return None
    
    # Find all fold folders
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
    """
    Interactive model selection from available trained models
    New structure: sogar/<dataset>/<model>/f<num>/trained_model.pkl
    
    Args:
        dataset_dir: Dataset directory path
    """
    print("="*80)
    print(" MODEL SELECTION")
    print("="*80)
    
    available_models = ["lightgbm", "xgboost", "randomforest", "gradientboosting", "neural", "logistic", "tabnet"]
    
    # Check which models are actually available in new structure
    existing_models = []
    for model_type in available_models:
        model_dir = os.path.join(dataset_dir, model_type)
        if os.path.exists(model_dir):
            # Check for fold folders
            for fold_folder in os.listdir(model_dir):
                if fold_folder.startswith('f') and fold_folder[1:].isdigit():
                    model_path = os.path.join(model_dir, fold_folder, "trained_model.pkl")
                    if os.path.exists(model_path):
                        existing_models.append(model_type)
                        break
    
    if not existing_models:
        print("❌ No trained models found!")
        print(f"Please run prepare.py first to train models.")
        return None
    
    print(f"🤖 Found {len(existing_models)} trained model(s):")
    print()
    
    for i, model in enumerate(existing_models, 1):
        print(f"  {i}. {model}")
    
    print()
    print("💡 You can select by number or by name (default: lightgbm)")
    print()
    
    while True:
        try:
            choice = input(f"Please select a model (1-{len(existing_models)}, name, or Enter for default): ").strip()
            
            # Default to lightgbm if empty
            if not choice:
                if "lightgbm" in existing_models:
                    selected_model = "lightgbm"
                    print(f"✅ Using default model: {selected_model}")
                else:
                    selected_model = existing_models[0]
                    print(f"✅ Using first available model: {selected_model}")
                
                # Interactive fold selection
                selected_fold = select_fold_interactively(dataset_dir, selected_model)
                if selected_fold is None:
                    print(f"❌ No trained models found for {selected_model}")
                    return None
                
                return (selected_model, selected_fold)
            
            # Check if it's a number
            try:
                choice_num = int(choice)
                if 1 <= choice_num <= len(existing_models):
                    selected_model = existing_models[choice_num - 1]
                    print(f"✅ Selected model: {selected_model}")
                    
                    # Interactive fold selection
                    selected_fold = select_fold_interactively(dataset_dir, selected_model)
                    if selected_fold is None:
                        print(f"❌ No trained models found for {selected_model}")
                        return None
                    
                    return (selected_model, selected_fold)
                else:
                    print(f"❌ Please enter a number between 1 and {len(existing_models)}")
                    continue
            except ValueError:
                pass
            
            # Check if it's a model name
            if choice.lower() in existing_models:
                selected_model = choice.lower()
                print(f"✅ Selected model: {selected_model}")
                
                # Interactive fold selection
                selected_fold = select_fold_interactively(dataset_dir, selected_model)
                if selected_fold is None:
                    print(f"❌ No trained models found for {selected_model}")
                    return None
                
                return (selected_model, selected_fold)
            else:
                print(f"❌ Model '{choice}' not found. Available models: {', '.join(existing_models)}")
                
        except KeyboardInterrupt:
            selected_model = "lightgbm" if "lightgbm" in existing_models else existing_models[0]
            print(f"\n👋 Using default model: {selected_model}")
            
            # Interactive fold selection
            selected_fold = select_fold_interactively(dataset_dir, selected_model)
            if selected_fold is None:
                print(f"❌ No trained models found for {selected_model}")
                return None
            
            return (selected_model, selected_fold)

def run_new_opt_task(dataset_name, base_dir="sogar"):
    """
    Run actionable recourse optimization using custom NewOptTask C++ implementation
    Fixed to new-opt-task only with single fold selection
    
    Args:
        dataset_name: Name of the dataset
        base_dir: Base directory (fixed to sogar)
    """
    
    # File paths for selected dataset
    dataset_dir = f"{base_dir}/{dataset_name}"
    
    # Task is fixed to new-opt-task
    selected_task = "new-opt-task"

    # Interactive model and cache selection (includes fold selection)
    selection = select_model_interactively(dataset_dir)
    if selection is None:
        return None
    selected_model, selected_fold = selection
    
    # Set file paths based on selected model and fold
    fold_dir = os.path.join(dataset_dir, selected_model, f'f{selected_fold}')
    train_file_streed = os.path.join(fold_dir, 'train_instances_predicted_1_streed.csv')
    test_file_streed = os.path.join(fold_dir, 'test_instances_predicted_1_streed.csv')
    
    # Check if all required files exist
    required_files = [
        (train_file_streed, "Training data (STREED format)"),
        (test_file_streed, "Test data (STREED format)")
    ]
    
    missing_files = []
    for file_path, file_desc in required_files:
        if not os.path.exists(file_path):
            missing_files.append((file_path, file_desc))
    
    if missing_files:
        print(f"❌ Missing required files for dataset '{dataset_name}':")
        for file_path, file_desc in missing_files:
            print(f"   - {file_desc}: {file_path}")
        print(f"Please run prepare.py with dataset '{dataset_name}' first.")
        return

    # Load training data to determine dataset size for smart defaults
    train_data = pd.read_csv(train_file_streed, header=None, sep=' ')
    n_train_samples = train_data.shape[0]
    
    print("\n" + "="*80)
    print("TREE STRUCTURE CONFIGURATION")
    print("="*80)
    print(f"Training data size: {n_train_samples} samples")
    
    # Interactive prompt for max-depth
    print(f"\n📊 max-depth: Maximum depth of the decision tree")
    print(f"   - Depth 2: up to 4 leaves, up to 3 nodes")
    print(f"   - Depth 3: up to 8 leaves, up to 7 nodes")
    print(f"   - Depth 4: up to 16 leaves, up to 15 nodes")
    
    suggested_max_depth = 2
    while True:
        user_input = input(f"\nEnter max-depth [default: {suggested_max_depth}]: ").strip()
        if user_input == '':
            max_depth = suggested_max_depth
            break
        try:
            max_depth = int(user_input)
            if max_depth < 2 or max_depth > 4 :
                print("❌ max-depth must be 2, 3 or 4")
                continue
            break
        except ValueError:
            print("❌ Please enter a valid integer")
    
    # Automatically set max-nodes based on max-depth
    # Depth 2 -> 3 nodes, Depth 3 -> 7 nodes, Depth 4 -> 15 nodes
    depth_to_nodes = {2: 3, 3: 7, 4: 15}
    max_nodes = depth_to_nodes[max_depth]
    
    print(f"✅ Using max-depth = {max_depth}")
    print(f"✅ max-nodes = {max_nodes} (based on depth {max_depth})")
    
    # Set all-trees to default value (0 - only search maximum tree size)
    all_trees = 0
    print(f"✅ Using all-trees = {all_trees} (fixed - only search maximum tree size)")
    
    # Calculate smart default for min_leaf_node_size based on tree structure
    max_possible_leaves = max_nodes + 1  # k decision nodes → k+1 leaf nodes
    suggested_min_leaf = max(50, min(300, int(n_train_samples / (max_possible_leaves * 2.5))))
    
    print("\n" + "="*80)
    print("LEAF NODE SIZE CONFIGURATION")
    print("="*80)
    print(f"\nTree structure: max_depth={max_depth}, max_nodes={max_nodes} (up to {max_possible_leaves} leaves)")
    print(f"\n📊 min_leaf_node_size: Minimum number of samples required in a leaf node")
    print(f"   - Smaller values: More specific rules, may overfit")
    print(f"   - Larger values: More general rules, better generalization")
    print(f"   - Formula: samples / (max_leaves × 2.5) = {n_train_samples} / ({max_possible_leaves} × 2.5)")
    print(f"   - Suggested: {suggested_min_leaf} (~{(suggested_min_leaf/n_train_samples)*100:.1f}% of training data)")
    
    while True:
        user_input = input(f"\nEnter min_leaf_node_size [default: {suggested_min_leaf}]: ").strip()
        if user_input == '':
            min_leaf_node_size = suggested_min_leaf
            break
        try:
            min_leaf_node_size = int(user_input)
            if min_leaf_node_size < 1:
                print("❌ min_leaf_node_size must be at least 1")
                continue
            if min_leaf_node_size > n_train_samples:
                print(f"❌ min_leaf_node_size cannot exceed training data size ({n_train_samples})")
                continue
            break
        except ValueError:
            print("❌ Please enter a valid integer")
    
    print(f"✅ Using min_leaf_node_size = {min_leaf_node_size}")

    # Interactive prompt for zero-prediction filtering
    print("\n" + "="*80)
    print("ACTION FILTERING CONFIGURATION")
    print("="*80)
    print("\n📊 Zero-prediction filter: Remove actions that never predict label 0 on enough training instances")
    print("   - Enabled (recommended): Keeps only actions with at least 20% of min-leaf-node-size zero predictions")
    print("   - Disabled: Keeps all actions from the cache")
    apply_zero_prediction_filter = False
    print("\n✅ Zero-prediction filter disabled (all cache entries will be used)")

    # Detect constant and near-constant features based on min_leaf_node_size
    print("\n" + "="*80)
    print("DETECTING CONSTANT/NEAR-CONSTANT FEATURES")
    print("="*80)
    print(f"\n🔍 Analyzing training data for features with insufficient variation...")
    print(f"   Threshold: Features with <{min_leaf_node_size} zeros OR <{min_leaf_node_size} ones")
    print(f"   These features cannot create meaningful splits with min_leaf_node_size={min_leaf_node_size}")
    
    try:
        problematic_features = detect_features_never_branch(train_file_streed, min_leaf_node_size)
        
        if problematic_features:
            print(f"\n⚠️  Found {len(problematic_features)} problematic features:")
            print(f"   Feature IDs: {','.join(map(str, problematic_features[:20]))}")
            if len(problematic_features) > 20:
                print(f"   ... and {len(problematic_features) - 20} more")
            print(f"\n✅ These features will be automatically added to --deny-branch-on-features")
            print(f"   This prevents STREED from trying to branch on features that cannot")
            print(f"   create valid splits given the min_leaf_node_size constraint.")
        else:
            print(f"\n✅ No problematic features found - all features have sufficient variation")
            problematic_features = []
    except Exception as e:
        print(f"\n⚠️  Warning: Could not analyze features: {e}")
        print(f"   Continuing without automatic feature filtering...")
        problematic_features = []

    # Interactive prompt for max-pareto-size
    print("\n" + "="*80)
    print("PARETO FRONTIER SIZE CONFIGURATION")
    print("="*80)
    print(f"\n📊 max-pareto-size: Maximum number of non-dominated solutions in Pareto frontier")
    print(f"   - 0 (default): Unlimited frontier - keeps ALL non-dominated solutions")
    print(f"   - 20-50: Recommended - good balance between quality and performance")
    print(f"   - 100+: Large frontier - more solutions but slower merging")
    print(f"\n   Performance impact:")
    print(f"   - Unlimited (0): Slower, more memory, complete Pareto frontier")
    print(f"   - Limited (20-50): Faster, less memory, top solutions only")
    print(f"   - Merging cost: O(size²) per split, so smaller = faster")
    
    suggested_pareto_size = 0  # Default: unlimited
    while True:
        user_input = input(f"\nEnter max-pareto-size [default: {suggested_pareto_size} (unlimited)]: ").strip()
        if user_input == '':
            max_pareto_size = suggested_pareto_size
            break
        try:
            max_pareto_size = int(user_input)
            if max_pareto_size < 0:
                print("❌ max-pareto-size must be 0 (unlimited) or positive")
                continue
            if max_pareto_size > 0 and max_pareto_size < 20:
                print("⚠️  Warning: max-pareto-size < 20 may be too restrictive")
                print("   Minimum recommended: 20 (will be enforced by STREED)")
            if max_pareto_size > 1000:
                print("⚠️  Warning: max-pareto-size > 1000 may cause performance issues")
            break
        except ValueError:
            print("❌ Please enter a valid integer")
    
    if max_pareto_size == 0:
        print(f"✅ Using max-pareto-size = {max_pareto_size} (unlimited Pareto frontier)")
    else:
        print(f"✅ Using max-pareto-size = {max_pareto_size}")

    feature_ordering = "in-order"
    print("\n" + "="*80)
    print("FEATURE ORDERING STRATEGY")
    print("="*80)
    print("\n✅ feature-ordering fixed to in-order (deterministic feature scan)")

    # Interactive prompt for time limit
    print("\n" + "="*80)
    print("TIME LIMIT CONFIGURATION")
    print("="*80)
    print(f"\n📊 time: Maximum runtime in seconds for the optimization")
    print(f"   - 600 (10 min): Quick test runs")
    print(f"   - 1800 (30 min): Small to medium datasets")
    print(f"   - 3600 (1 hour): Default - good for most datasets")
    print(f"   - 7200 (2 hours): Large datasets or complex trees")
    print(f"   - 10800 (3 hours): Very large datasets")
    print(f"\n   Note: Optimization will stop when time limit is reached")
    
    default_time_limit = 3600
    while True:
        user_input = input(f"\nEnter time limit in seconds [default: {default_time_limit}]: ").strip()
        if user_input == '':
            time_limit = default_time_limit
            break
        try:
            time_limit = int(user_input)
            if time_limit < 1:
                print("❌ time limit must be at least 1 second")
                continue
            if time_limit > 86400:
                print("⚠️  Warning: time limit > 24 hours (86400 seconds)")
                confirm = input("   Continue anyway? (y/n): ").strip().lower()
                if confirm != 'y':
                    continue
            break
        except ValueError:
            print("❌ Please enter a valid integer")
    
    print(f"✅ Using time limit = {time_limit} seconds ({time_limit/60:.1f} minutes)")

    task = selected_task  # Use the interactively selected task
    gamma = 0.99
    # max_depth, max_nodes, all_trees, and time_limit are now set interactively above
    
    # Print configuration summary
    print("="*80)
    print(f"  Task:              {task}")
    print(f"  Data File:         {os.path.basename(train_file_streed)}")
    if task == "new-opt-task":
        print(f"  Model:             {selected_model}")
        print(f"  Model Fold:        {selected_fold}")
        print(f"  Cache File:        prediction_cache.bin")
        # Load the space-delimited, headerless data for analysis (STREED format)
        data = pd.read_csv(train_file_streed, header=None, sep=' ')
        X = data.iloc[:, 1:].values
        print(f"  Training data:     {train_file_streed} {data.shape[0]} rows × {data.shape[1]} columns")
        data = pd.read_csv(test_file_streed, header=None, sep=' ')
        print(f"  Test data:         {test_file_streed} {data.shape[0]} rows × {data.shape[1]} columns")
        print(f"  Features:          {X.shape[1]}")
        print(f"  Gamma:             {gamma}")
    print(f"  Max Depth:         {max_depth}")
    print(f"  Max Nodes:         {max_nodes}")
    print(f"  Min Leaf Size:     {min_leaf_node_size}")
    # Zero filter permanently disabled
    print(f"  Max Pareto Size:   {max_pareto_size if max_pareto_size > 0 else 'Unlimited'}")
    print(f"  Feature Ordering:  {feature_ordering}")
    print(f"  All Trees:         {'Yes' if all_trees else 'No'}")
    print(f"  Time Limit:        {time_limit} seconds ({time_limit/60:.1f} minutes)")
    
    # Show deny-branch-on-features information
    if problematic_features:
        print(f"\n  🚫 Deny Branch On Features:")
        print(f"     Count:          {len(problematic_features)} features")
        print(f"     Feature IDs:    {','.join(map(str, problematic_features[:10]))}")
        if len(problematic_features) > 10:
            print(f"                     ... and {len(problematic_features) - 10} more")
        print(f"     Reason:         Constant or <{min_leaf_node_size} occurrences")
    else:
        print(f"\n  ✅ Deny Branch On Features: None (all features available)")
    
    print("="*80)
    print()
    
    # Interactive prompt for oneTBB (parallel processing)
    print("\n" + "="*80)
    print("PARALLEL PROCESSING CONFIGURATION (oneTBB)")
    print("="*80)
    print(f"\n📊 oneTBB: Enable/disable Intel TBB parallel processing")
    print(f"   - 0 (default): Sequential processing (STREED_basic)")
    print(f"   - 1: TBB parallel processing (STREED_tbb or STREED_cuda)")
    print(f"\n   Performance impact:")
    print(f"   - Sequential (0): Single-threaded, simpler debugging")
    print(f"   - Parallel (1): Multi-threaded, 4-8x faster on multi-core CPUs")
    
    default_one_tbb = 0
    while True:
        user_input = input(f"\nEnable oneTBB parallel processing? (0 or 1) [default: {default_one_tbb}]: ").strip()
        if user_input == '':
            one_tbb = default_one_tbb
            break
        try:
            one_tbb = int(user_input)
            if one_tbb not in [0, 1]:
                print("❌ oneTBB must be 0 or 1")
                continue
            break
        except ValueError:
            print("❌ Please enter 0 or 1")
    
    print(f"✅ Using oneTBB = {one_tbb} ({'parallel' if one_tbb else 'sequential'})")
    print()
    
    # Interactive prompt for GPU acceleration (only if oneTBB is enabled)
    use_gpu = 0
    if one_tbb:
        print("\n" + "="*80)
        print("GPU ACCELERATION CONFIGURATION")
        print("="*80)
        
        # Check if NVIDIA GPU is available
        gpu_available = check_nvidia_gpu()
        
        if gpu_available:
            print("\n✅ NVIDIA GPU detected")
            print(f"\n📊 use-gpu: Enable/disable GPU acceleration for cache operations")
            print(f"   - 0 (default): CPU-only mode (STREED_tbb)")
            print(f"   - 1: GPU-accelerated mode (STREED_cuda)")
            print(f"\n   Performance impact:")
            print(f"   - CPU mode: TBB parallel on CPU, works on all systems")
            print(f"   - GPU mode: TBB + CUDA, 10-20x faster with GPU")
            
            default_use_gpu = 0
            while True:
                user_input = input(f"\nEnable GPU acceleration? (0 or 1) [default: {default_use_gpu}]: ").strip()
                if user_input == '':
                    use_gpu = default_use_gpu
                    break
                try:
                    use_gpu = int(user_input)
                    if use_gpu not in [0, 1]:
                        print("❌ use-gpu must be 0 or 1")
                        continue
                    break
                except ValueError:
                    print("❌ Please enter 0 or 1")
        else:
            print("\n⚠️  No NVIDIA GPU detected")
            print("   GPU acceleration will be disabled (use-gpu = 0)")
            use_gpu = 0
        
        print(f"✅ Using use-gpu = {use_gpu} ({'GPU-accelerated' if use_gpu else 'CPU-only'})")
        print()
    else:
        print("\n⚠️  GPU acceleration skipped (requires oneTBB=1)")
        print()
    
    # Select executable based on oneTBB and GPU configuration
    if not one_tbb:
        # Sequential processing - no TBB, no GPU
        executable_path = "../../build_basic/STREED"
        executable_variant = "basic (sequential, CPU-only)"
    elif use_gpu:
        # TBB + CUDA
        executable_path = "../build_cuda/STREED"
        executable_variant = "cuda (TBB + GPU)"
    else:
        # TBB only, no CUDA
        executable_path = "../../build_tbb/STREED"
        executable_variant = "tbb (TBB parallel, CPU-only)"
    
    # Check if selected executable exists
    if not os.path.exists(executable_path):
        print(f"\n❌ STreeD executable not found: {executable_path}")
        print(f"   Variant: {executable_variant}")
        print(f"\nPlease build the executable first:")
        if not one_tbb:
            print(f"   ./build_basic.sh")
        elif use_gpu:
            print(f"   ./build_cuda.sh")
        else:
            print(f"   ./build_tbb.sh")
        print(f"\nOr build all variants: ./build_all.sh")
        return
    
    print(f"\n✅ Using executable: {executable_path} ({executable_variant})")
    print()
    
    use_task_lower_bound = 0
    print("\n" + "="*80)
    print("TASK-SPECIFIC LOWER BOUND CONFIGURATION")
    print("="*80)
    print("\n✅ use-task-lower-bound fixed to 0 (solver generic lower bounds only)")
    print()
    
    # Ask user if they want to run in background
    print("🔄 Execution Mode:")
    print("  1. Foreground (default) - See real-time output, wait for completion")
    print("  2. Background - Process runs in background, you can continue working")
    print()
    
    while True:
        mode_choice = input("Select mode (1/2) [default: 1]: ").strip()
        if mode_choice == '' or mode_choice == '1':
            run_in_background = False
            print("✅ Running in foreground mode")
            break
        elif mode_choice == '2':
            run_in_background = True
            print("✅ Running in background mode")
            break
        else:
            print("❌ Please enter 1 or 2")
    
    print()
    
    # Configure base parameters
    import platform
    # linux_affinity_prefix = ["taskset", "-c", "0,2,4,6,8,10,12,14,16-31"] if (platform.system() == "Linux" and use_gpu) else []
    cmd = [
        executable_path,
        "-task", task,
        # Training data: instances with label=0 (need recourse)
        "-file", train_file_streed,
        # Test data: instances predicted as 0 by the model
        "-test-file", test_file_streed,
        # Maximum allowed depth of the tree, where the depth is defined as the largest number of *decision/feature nodes*
        # from the root to any leaf. Depth greater than four is usually time consuming. Default value: 3, Range = [0, 20]
        "-max-depth", str(max_depth),          # Reasonable depth for interpretability
        # Maximum number of *decision/feature nodes* allowed. Note that a tree with k feature nodes has k+1 leaf nodes.
        # Default value: 2147483647, Range = [1, 2147483647]
        "-max-num-nodes", str(max_nodes),     # Limit tree size
        "-min-leaf-node-size", str(min_leaf_node_size),
        # Maximum runtime given in seconds. Default value: 3600, Range = [0, 2.14748e+09]
        "-time", str(time_limit),             # 5 minutes timeout
        "-all-trees", str(all_trees),
        # Use fold number for random seed
        "-random-seed", str(selected_fold),
        "-use-dataset-caching", "1",
        "-verbose", "1"            # Show progress
    ]
    
    # Add new-opt-task specific parameters
    cmd.extend([
        ## specific for new-opt-task ###########################################
        # Gamma parameter for actionable recourse (trade-off between cost and failure rate).Range = [0.00, 0.99]
        "-gamma", str(gamma),            # Trade-off between cost and failure rate
        "-model", selected_model,        # Model name (e.g., lightgbm, xgboost)
        # Maximum Pareto frontier size (0 = unlimited, 20+ = limited)
        "-max-pareto-size", str(max_pareto_size),
        # Note: oneTBB and use-gpu are now compile-time configured in the executable
        # No runtime parameters needed - the correct executable variant is selected above
        # Enable bounding to find optimal tree structure for actionable recourse
        # This finds the best way to partition instances for personalized actions
        "-use-upper-bound",  "1",
        "-use-lower-bound", "1",
        "-use-task-lower-bound", str(use_task_lower_bound),  # User-selected value
        # "-upper-bound", "120.0", not for multi-objective
        # Feature ordering strategy (in-order or gini)
        "-feature-ordering", feature_ordering,
        #########################################################################
    ])
    
    # Add deny-branch-on-features if problematic features were detected
    # These are constant or near-constant features that cannot create meaningful splits
    if problematic_features:
        deny_features_str = ','.join(map(str, problematic_features))
        cmd.extend(["-deny-branch-on-features", deny_features_str])
        print(f"\n🚫 Denying branching on {len(problematic_features)} problematic features")
    else:
        print(f"\n✅ No features denied - all features available for branching")

    
    try:
        print(f"🐛 Executing STreeD with {task}...")
        print("🐛 Command:", " ".join(cmd))
        
        if run_in_background:
            # Background mode: Run entire process in background
            print("="*120)
            print(" BACKGROUND MODE - Process will run independently")
            print("="*120)
            
            # Create result directory first
            model_name = selected_model
            params_suffix = f"D{max_depth}-N{max_nodes}-L{min_leaf_node_size}-P{max_pareto_size}"
            result_dir = os.path.join(dataset_dir, model_name, f'f{selected_fold}', "result", params_suffix)
            os.makedirs(result_dir, exist_ok=True)
            
            # Create a wrapper script that will run in background
            wrapper_script = os.path.join(result_dir, "run_background.sh")
            log_file = os.path.join(result_dir, "background_execution.log")
            
            # Get absolute paths for reliability
            abs_cwd = os.path.abspath(os.getcwd())
            abs_log_file = os.path.abspath(log_file)
            abs_result_dir = os.path.abspath(result_dir)
            abs_train_file = os.path.abspath(train_file_streed)
            abs_test_file = os.path.abspath(test_file_streed)
            
            with open(wrapper_script, 'w') as f:
                f.write("#!/bin/bash\n")
                f.write(f"# Background execution script\n")
                f.write(f"# Generated: {pd.Timestamp.now()}\n\n")
                f.write(f"cd \"{abs_cwd}\"\n\n")
                f.write(f'echo "Starting STREED execution at $(date)" >> "{abs_log_file}"\n')
                f.write(f"{' '.join(cmd)} >> \"{abs_log_file}\" 2>&1\n")
                f.write(f"STREED_EXIT_CODE=$?\n")
                f.write(f'echo "STREED finished with exit code: $STREED_EXIT_CODE" >> "{abs_log_file}"\n\n')
                f.write(f"if [ $STREED_EXIT_CODE -eq 0 ]; then\n")
                f.write(f'  echo "Generating results report..." >> "{abs_log_file}"\n')
                f.write(f'  cd "{abs_cwd}"\n')
                f.write(f'  python3 -c "\n')
                f.write(f"import sys\n")
                f.write(f"import os\n")
                f.write(f"sys.path.insert(0, '{abs_cwd}')\n")
                f.write(f"os.chdir('{abs_cwd}')\n")
                f.write(f"from utils.generate_results_report import main as generate_report\n")
                f.write(f"from utils.visualize_results import main as generate_plots\n")
                f.write(f"from utils.generate_tree_plots import generate_all_tree_plots\n")
                f.write(f"from utils.extract_top_solutions import create_top_n_report\n")
                f.write(f"import pandas as pd\n")
                f.write(f"# Read STREED output from log\n")
                f.write(f"with open('{abs_log_file}', 'r') as f:\n")
                f.write(f"    streed_output = f.read()\n")
                f.write(f"# Save streed_output.txt\n")
                f.write(f"with open('{abs_result_dir}/streed_output.txt', 'w') as f:\n")
                f.write(f"    f.write(streed_output)\n")
                f.write(f"# Generate report\n")
                f.write(f"dataset_dir = '{os.path.abspath(dataset_dir)}'\n")
                f.write(f"result_dir = '{abs_result_dir}'\n")
                f.write(f"# Load train and test data\n")
                f.write(f"train_data = pd.read_csv('{abs_train_file}', header=None, sep=' ')\n")
                f.write(f"test_data = pd.read_csv('{abs_test_file}', header=None, sep=' ')\n")
                f.write(f"n_train = train_data.shape[0]\n")
                f.write(f"n_test = test_data.shape[0]\n")
                f.write(f"n_features = train_data.shape[1] - 1\n")
                f.write(f"# Load cache stats\n")
                f.write(f"try:\n")
                f.write(f"    with open('{abs_train_file}', 'r') as cf:\n")
                f.write(f"        header = cf.readline().strip().split()\n")
                f.write(f"        n_instances_cache = int(header[0])\n")
                f.write(f"        n_actions = int(header[1])\n")
                f.write(f"        cache_entries = sum(1 for _ in cf)\n")
                f.write(f"        cache_memory_mb = (cache_entries * 20) / (1024 * 1024)\n")
                f.write(f"except:\n")
                f.write(f"    n_actions = 0\n")
                f.write(f"    cache_entries = 0\n")
                f.write(f"    cache_memory_mb = 0\n")
                f.write(f"# Build STREED params\n")
                f.write(f"streed_params = {{\n")
                f.write(f"    'task': '{task}',\n")
                f.write(f"    'max_depth': {max_depth},\n")
                f.write(f"    'max_nodes': {max_nodes},\n")
                f.write(f"    'min_leaf_node_size': {min_leaf_node_size},\n")
                f.write(f"    'max_pareto_size': {max_pareto_size},\n")
                f.write(f"    'feature_ordering': '{feature_ordering}',\n")
                f.write(f"    'gamma': {gamma},\n")
                f.write(f"    'train_file': os.path.relpath('{abs_train_file}', dataset_dir),\n")
                f.write(f"    'test_file': os.path.relpath('{abs_test_file}', dataset_dir),\n")
                f.write(f"    'train_instances': n_train,\n")
                f.write(f"    'test_instances': n_test,\n")
                f.write(f"    'n_features': n_features,\n")
                f.write(f"    'n_actions': n_actions,\n")
                f.write(f"    'cache_entries': cache_entries,\n")
                f.write(f"    'cache_memory_mb': cache_memory_mb\n")
                f.write(f"}}\n")
                f.write(f"# Generate main report\n")
                f.write(f"success = generate_report(dataset_dir, streed_output, model_name='{selected_model}', result_dir=result_dir, streed_params=streed_params)\n")
                f.write(f"if success:\n")
                f.write(f"    print('Results report generated successfully')\n")
                f.write(f"    report_file = os.path.join(result_dir, 'results.md')\n")
                f.write(f"    # Generate visualizations\n")
                f.write(f"    try:\n")
                f.write(f"        generate_plots(report_file)\n")
                f.write(f"        print('Statistical plots generated')\n")
                f.write(f"    except Exception as e:\n")
                f.write(f"        print(f'Plot generation failed: {{e}}')\n")
                f.write(f"    # Generate tree plots\n")
                f.write(f"    try:\n")
                f.write(f"        generate_all_tree_plots(report_file)\n")
                f.write(f"        print('Tree plots generated')\n")
                f.write(f"    except Exception as e:\n")
                f.write(f"        print(f'Tree plot generation failed: {{e}}')\n")
                f.write(f"    # Generate top solutions report\n")
                f.write(f"    try:\n")
                f.write(f"        create_top_n_report(report_file, top_n=10)\n")
                f.write(f"        print('Top 10 solutions report generated')\n")
                f.write(f"    except Exception as e:\n")
                f.write(f"        print(f'Top solutions report failed: {{e}}')\n")
                f.write(f"else:\n")
                f.write(f"    print('Failed to generate results report')\n")
                f.write(f'" >> "{abs_log_file}" 2>&1\n')
                f.write(f"else\n")
                f.write(f'  echo "STREED failed with exit code $STREED_EXIT_CODE" >> "{abs_log_file}"\n')
                f.write(f"fi\n\n")
                f.write(f'echo "Process completed at $(date)" >> "{abs_log_file}"\n')
            
            os.chmod(wrapper_script, 0o755)
            
            # Start background process
            bg_process = subprocess.Popen(
                ["/bin/bash", wrapper_script],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True  # Detach from parent
            )
            
            print(f"\n✅ Background process started (PID: {bg_process.pid})")
            print(f"📁 Results will be saved to: {os.path.relpath(result_dir, dataset_dir)}")
            print(f"📋 Monitor progress: tail -f {log_file}")
            print(f"\n💡 You can now close this terminal. The process will continue running.")
            
            # Return a special marker for background mode
            class BackgroundResult:
                def __init__(self):
                    self.returncode = 0
                    self.background = True
            
            return BackgroundResult()
        
        else:
            # Foreground mode: Run with real-time output
            print("="*120)
            print(" OUTPUT FROM STreeD (Real-time)")
            print("="*120)
            
            # Run with real-time output to console AND capture for file
            import sys
            process = subprocess.Popen(cmd, 
                                      stdout=subprocess.PIPE, 
                                      stderr=subprocess.STDOUT,  # Merge stderr into stdout
                                      text=True,
                                      bufsize=1,  # Line buffered
                                      universal_newlines=True)
            
            # Capture output while printing in real-time
            output_lines = []
            for line in process.stdout:
                print(line, end='')  # Print to console in real-time
                output_lines.append(line)  # Save for file
            
            # Wait for process to complete
            process.wait()
            
            # Combine all output
            full_output = ''.join(output_lines)
        
        # Create result directory with nested structure
        # Structure: sogar/<dataset>/<model>/f<num>/result/<cache>-D<maxdepth>-N<maxnodes>-L<minleafsize>-P<maxparetosize>/
        # Example: sogar/attrition/lightgbm/f1/result/D3-N7-L50-P20/
        model_name = selected_model
        
        # Create folder name with parameters: <cache>-D<maxdepth>-N<maxnodes>-L<minleafsize>-P<maxparetosize>
        params_suffix = f"D{max_depth}-N{max_nodes}-L{min_leaf_node_size}-P{max_pareto_size}"
        
        # Create nested folder: <model>/f<num>/result/<params>/
        result_dir = os.path.join(dataset_dir, model_name, f'f{selected_fold}', "result", params_suffix)
        
        os.makedirs(result_dir, exist_ok=True)
        
        # Save output to result directory
        output_file = os.path.join(result_dir, "streed_output.txt")
        with open(output_file, 'w') as f:
            f.write(full_output)
        
        # Show relative path from dataset root
        rel_path = os.path.relpath(result_dir, dataset_dir)
        print(f"\n✅ Results saved to: {rel_path}/")
        
        # Create result object for compatibility
        class Result:
            def __init__(self, returncode, stdout):
                self.returncode = returncode
                self.stdout = stdout
                self.stderr = ""
        
        result = Result(process.returncode, full_output)
        
        # Always print return code for debugging
        print(f"\n🐛 Process return code: {result.returncode}")
        
        if result.returncode == 0:
            if result.stderr:
                print("\n" + "="*60)
                print("ADDITIONAL INFO:")
                print("="*60)
                print(result.stderr)
            
            # Generate markdown report in new nested structure
            # Report will be saved to: sogar/<dataset>/<model>/f<num>/result/<params>/results.md
            print(f"\n📊 Generating results report...")
            try:
                from utils.generate_results_report import main as generate_report
                
                # Load train and test data to get dimensions
                train_data = pd.read_csv(train_file_streed, header=None, sep=' ')
                test_data = pd.read_csv(test_file_streed, header=None, sep=' ')
                n_train_instances = train_data.shape[0]
                n_test_instances = test_data.shape[0]
                n_features = train_data.shape[1] - 1  # Exclude label column
                
                # Load cache file to get number of actions
                cache_file_path = os.path.join(fold_dir, "prediction_cache.bin")
                try:
                    with open(cache_file_path, 'rb') as f:
                        header = f.read(8)
                        if len(header) != 8:
                            raise ValueError("binary cache header too short")
                        n_instances_cache, n_actions = struct.unpack('<II', header)
                    cache_entries = n_instances_cache * n_actions
                    # Each entry stores 4-byte float + 1-byte prediction in binary cache
                    cache_memory_mb = (cache_entries * 5) / (1024 * 1024)
                except Exception as e:
                    print(f"⚠️  Warning: Could not read cache file for statistics: {e}")
                    n_actions = 0
                    cache_entries = 0
                    cache_memory_mb = 0
                
                # Pass result_dir and STREED parameters to the report generator
                streed_params = {
                    'task': task,
                    'max_depth': max_depth,
                    'max_nodes': max_nodes,
                    'min_leaf_node_size': min_leaf_node_size,
                    'max_pareto_size': max_pareto_size,
                    'feature_ordering': feature_ordering,
                    'gamma': gamma,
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
                    streed_params=streed_params
                )
                if success:
                    report_file = os.path.join(result_dir, "results.md")
                    print(f"✅ Report generated: {os.path.relpath(report_file, dataset_dir)}")
                    
                    # Generate visualizations automatically
                    # print(f"\n🎨 Generating visualizations...")
                    try:
                        # Generate statistical plots
                        from utils.visualize_results import main as generate_plots
                        generate_plots(report_file)
                        print("✅ Statistical plots generated")
                        
                        # Generate tree visualizations
                        from utils.generate_tree_plots import generate_all_tree_plots
                        plots_dir = generate_all_tree_plots(report_file)
                        print(f"✅ Tree plots generated in: {os.path.relpath(plots_dir, dataset_dir)}")
                        
                        # Generate top 10 solutions report
                        from utils.extract_top_solutions import create_top_n_report
                        top_n_file = create_top_n_report(report_file, top_n=10)
                        print(f"✅ Top 10 solutions report: {os.path.relpath(top_n_file, dataset_dir)}")
                        
                    except Exception as viz_error:
                        print(f"⚠️  Visualization generation had issues: {viz_error}")
                else:
                    print("⚠️  Report generation failed")
            except Exception as e:
                print(f"⚠️  Could not generate report: {e}")
        else:
            print(f"\n❌ {task} failed with return code: {result.returncode}")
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
        print(f"⏰ {task} timed out after 400 seconds")
        return None
    except Exception as e:
        print(f"❌ Error running {task}: {e}")
        import traceback
        traceback.print_exc()
        return None

    return result

if __name__ == "__main__":
    try:
        print("🚀 Starting Actionable Recourse Optimization (new-opt-task)")
        print(" Base folder: sogar/")
        if not os.path.exists(base_dir):
            print("❌ No No sogar folder.")
            sys.exit(0)

        # Interactive dataset selection
        selected_dataset = select_dataset_interactively()
        
        if selected_dataset is None:
            print("❌ No dataset selected. Exiting.")
            sys.exit(0)
        
        # Run STREED with the selected dataset
        result = run_new_opt_task(selected_dataset, base_dir)
        
        if result is None:
            print(f"\n❌ Optimization failed for dataset: {selected_dataset}")
            sys.exit(1)
        
        # Check if running in background mode
        if hasattr(result, 'background') and result.background:
            print(f"\n✅ Background process initiated successfully for dataset: {selected_dataset}")
            print("👋 Exiting. Background process will continue independently.")
            sys.exit(0)
        
    except KeyboardInterrupt:
        print("\n\n⏹️  Execution stopped by user")
        print("👋 Goodbye!")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("Make sure you have run the data preparation and training script first:")
        print("1. prepare.py")
        print("2. binarizer.py")
        print("3. train_models.py")
        print("4. actions-ui.py")
        print("5. cost_prediction_cache.py")