#!/usr/bin/env python3
"""
Cost Prediction Cache Generation for SOGAR Datasets

This script generates cost prediction cache files for SOGAR datasets using the same
logic as cost_prediction_cache.py but adapted for non-binarized data.

Key features:
- Uses concatenated_instances.csv (non-binarized format with original feature values)
- Uses actions.json from sogar/<dataset>/ folder (binarized actions)
- Converts binarized actions to work with original feature space
- Handles ordered features (distinct/interval)
- Uses batch prediction for efficiency
- Saves cache in sogar/<dataset>/<model>/f<fold>/

Usage:
    python cache.py attrition
    python cache.py attrition --model lightgbm --fold 1
"""

import pandas as pd
import numpy as np
from scipy.interpolate import interp1d
import os
import sys
import json
import pickle
import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from scipy.stats import gaussian_kde as kde
import struct
import multiprocessing
import signal
import atexit
import shutil
import warnings

SOGAR_COST_OUTPUT_DTYPE = np.float32
SOGAR_COST_BYTES = np.dtype(SOGAR_COST_OUTPUT_DTYPE).itemsize
SOGAR_RECORD_SIZE = SOGAR_COST_BYTES + 1  # cost + prediction byte
SOGAR_NUM_OF_WORKERS = 0  # None for auto-detect (use all CPU cores)
SOGAR_BATCH_SIZE = 10 # (predict SOGAR_BATCH_SIZE (instances x features) x NUM_ACTIONS at once)
SOGAR_MODEL_THREADS = 4
# Global cleanup registry for temporary files/directories
_cleanup_registry = {
    'temp_dirs': [],
    'temp_files': [],
    'shared_files': []
}

def cleanup_temp_resources():
    """Clean up all registered temporary resources"""
    if not _cleanup_registry['temp_dirs'] and not _cleanup_registry['temp_files'] and not _cleanup_registry['shared_files']:
        return

    print("\n🧹 Cleaning up temporary resources...")

    # Remove individual temp files
    for temp_file in _cleanup_registry['temp_files']:
        try:
            if os.path.exists(temp_file):
                os.remove(temp_file)
                print(f"  ✓ Removed temp file: {temp_file}")
        except Exception as e:
            print(f"  ⚠️  Failed to remove {temp_file}: {e}")

    # Remove shared data files
    for shared_file in _cleanup_registry['shared_files']:
        try:
            if os.path.exists(shared_file):
                os.remove(shared_file)
                print(f"  ✓ Removed shared file: {shared_file}")
        except Exception as e:
            print(f"  ⚠️  Failed to remove {shared_file}: {e}")

    # Remove temp directories
    for temp_dir in _cleanup_registry['temp_dirs']:
        try:
            if os.path.exists(temp_dir):
                shutil.rmtree(temp_dir, ignore_errors=True)
                print(f"  ✓ Removed temp directory: {temp_dir}")
        except Exception as e:
            print(f"  ⚠️  Failed to remove {temp_dir}: {e}")

    # Clear registry
    _cleanup_registry['temp_dirs'].clear()
    _cleanup_registry['temp_files'].clear()
    _cleanup_registry['shared_files'].clear()
    print("  ✓ Cleanup complete")

def signal_handler(signum, frame):
    """Handle interrupt signals (Ctrl+C, etc.)"""
    print(f"\n\n⚠️  Received interrupt signal ({signal.Signals(signum).name})")
    cleanup_temp_resources()
    print("❌ Process interrupted by user")
    sys.exit(1)

# Register cleanup handlers
atexit.register(cleanup_temp_resources)
signal.signal(signal.SIGINT, signal_handler)   # Ctrl+C
signal.signal(signal.SIGTERM, signal_handler)  # Termination signal

def load_actions(actions_file):
    """Load actions from actions.json"""
    with open(actions_file, 'r') as f:
        actions_dict = json.load(f)
    # Convert to list sorted by action index
    actions = []
    for idx in sorted(actions_dict.keys(), key=int):
        action = actions_dict[idx]
        if action['type'] == 'combination':
            action['actions_ids'] = [int(x) for x in action['actions']]
        actions.append(action)
    return actions, actions_dict

def load_concatenated_instances(csv_file):
    """
    Load concatenated_instances.csv (non-binarized format)
    Returns:
        tuple: (X_df, y)
    """
    df = pd.read_csv(csv_file)
    # Target is last column
    target_col = df.columns[-1]
    X_df = df.drop(target_col, axis=1)
    y = df[target_col]
    return X_df, y

def calculate_cdf_cost_value_level(current_value, target_value, cache_entry, interp_func):
    """
    Calculate cost based on value-level CDF difference for ORDERED features only.
    Uses precomputed CDF lookup for exact values, or interpolates for interval features.
    NOTE: This function should NEVER be called for atomic or categorical features.
    Those types read cdf_cost directly from the cache in their action handlers.
    Args:
        current_value: Current value in the instance
        target_value: Target value after applying action
        cache_entry: Cache entry for the feature group
        interp_func: Interpolation function for interval features
    Returns:
        float: Cost based on CDF difference, or None if not found
    """

    cdf_lookup = cache_entry.get('cdf_lookup', {})
    values_type = cache_entry['values_type']

    # First, try direct lookup (works for small grids where all values are precomputed)
    if values_type == 'integer':
        current_key = str(int(current_value))
        target_key = str(int(target_value))
    else:
        current_key = str(float(current_value))
        target_key = str(float(target_value))

    current_cdf = cdf_lookup.get(current_key)
    target_cdf = cdf_lookup.get(target_key)

    # If current value not in lookup, use interpolation
    if current_cdf is None:
        current_cdf = float(interp_func(current_value))
    
    # If target value not in lookup, use interpolation
    if target_cdf is None:
        target_cdf = float(interp_func(target_value))

    return abs(current_cdf - target_cdf)

def apply_action_to_instance_nonbinarized(instance_features, action, value_cdf_cache=None, interpolation_cache=None):
    """
    Apply an action to a non-binarized instance.
    
    This converts actions from binarized space to original feature space:
    - Atomic: same as binarized (binary toggle)
    - Categorical: same as binarized (one-hot to category value)
    - Relative (ordered): shange by step (+-)
    
    Args:
        instance_features: numpy array of feature values (non-binarized format)
        action: action dictionary from actions.json
        value_cdf_cache: Precomputed value-level CDF cache (REQUIRED)
        interpolation_cache: Precomputed interpolation functions for large interval features
    
    Returns:
        tuple: (modified_features numpy array, cost)
    """

    modified = instance_features.copy()
    action_type = action['type']

    if action_type == 'atomic':
        target_value = action['value']
        original_feature_idx = action['original_feature']
        if modified[original_feature_idx] == target_value:
            return modified, 0.0 # not modified
        modified[original_feature_idx] = target_value
        return modified, value_cdf_cache[action['original_feature_name']]['cdf_cost']

    elif action_type == 'categorical':
        values = action['values']
        original_features = action['original_features']
        all_match = True
        for original_idx, target_val in zip(original_features, values):
            if modified[original_idx] != target_val:
                all_match = False
                break
        if all_match:
            return modified, 0.0 # Already at target
        
        # Find the target category (0→1 transition) and get its cost
        # For categorical: exactly one column changes 0→1 (target), others may change 1→0 (free)
        target_cost = 0.0
        for original_idx, target_val in zip(original_features, values):
            current_val = modified[original_idx]
            # For categorical: only 0→1 (turning ON target) has cost, 1→0 (turning OFF old) is free
            if current_val == 0 and target_val == 1:
                target_cost = value_cdf_cache[action['original_feature_name']]['cdf_cost']
            modified[original_idx] = target_val
        return modified, target_cost
    
    elif action_type == 'relative':
        # Use original_feature index directly
        original_feature_idx = action['original_feature']
        
        current_value = modified[original_feature_idx]

        target_value = current_value + action['step']

        cache_entry = value_cdf_cache[action['original_feature_name']]
        cdf_lookup = cache_entry['cdf_lookup']
        values_type = cache_entry['values_type']
        max_value = cache_entry['max_value']
        min_value = cache_entry['min_value']

        if target_value == current_value:
            return modified, 0.0
        target_cdf = None
        # Convert current_value to string key based on values_type
        if values_type == 'integer':
            current_key = str(int(current_value))
            target_key = str(int(target_value))
            if int(target_value) > max_value:
                target_value = max_value
                target_cdf = 1 - 1e-6
            elif int(target_value) < min_value:
                target_value = min_value
                target_cdf = 1e-6
        else:
            current_key = str(float(current_value))
            target_key = str(float(target_value))
            if float(target_value) > max_value:
                target_value = max_value
                target_cdf = 1 - 1e-6
            elif float(target_value) < min_value:
                target_value = min_value
                target_cdf = 1e-6

        # Get current CDF (may not exist if value is from test data not in training)
        current_cdf = cdf_lookup.get(current_key)
        
        # If current value not in lookup, use interpolation
        if current_cdf is None:
            interp_func = interpolation_cache.get(action['original_feature_name'])
            if interp_func is not None:
                current_cdf = float(interp_func(current_value))
            else:
                # Fallback: estimate based on position in range
                if current_value <= min_value:
                    current_cdf = 1e-6
                elif current_value >= max_value:
                    current_cdf = 1 - 1e-6
                else:
                    # Linear interpolation between min and max
                    current_cdf = (current_value - min_value) / (max_value - min_value)

        if target_cdf is not None:
            modified[original_feature_idx] = target_value
            cost = abs(current_cdf - target_cdf)
            return modified, cost
        else:
            # Get target CDF (may not exist if target is outside observed range)
            target_cdf = cdf_lookup.get(target_key)

            if target_cdf is not None:
                # Both values in lookup - use precomputed CDF difference
                cost = abs(current_cdf - target_cdf)
            else:
                cost = calculate_cdf_cost_value_level(current_value, target_value, cache_entry, interpolation_cache[action['original_feature_name']])
            # if cost is None:
            #     print(action, current_value, target_value)
            #     cost = 0.0
            if cost > 0:
                modified[original_feature_idx] = target_value

            return modified, cost

def process_instance_chunk(args):
    """
    Worker function to process a chunk of instances and write to a temporary file.
    Used for multiprocessing parallelization with reduced I/O contention.
    Args:
        args: Tuple of (worker_id, instance_chunk, shared_data_file,
              model_file, temp_dir)
    Returns:
        tuple: (worker_id, temp_file_path, num_entries, stats_dict)
    """
    (worker_id, instance_chunk, shared_data_file, model_file, temp_dir, use_in_memory) = args
    
    # Suppress sklearn version warnings
    warnings.filterwarnings('ignore', category=UserWarning, module='sklearn')
    
    # Load shared data in worker process (avoids pickling large objects)
    with open(shared_data_file, 'rb') as f:
        shared_data = pickle.load(f)
    
    actions = shared_data['actions']
    value_cdf_cache = shared_data['value_cdf_cache']
    interpolation_cache = shared_data['interpolation_cache']
    n_features = shared_data['num_features']
    
    # Load model in worker process
    with open(model_file, 'rb') as f:
        model = pickle.load(f)

    try:
        # sklearn API
        model.set_params(n_jobs=SOGAR_MODEL_THREADS)
        model.set_params(num_threads=SOGAR_MODEL_THREADS)  # LightGBM param name
    except Exception:
        try:
            # Booster API
            model.set_params(num_threads=SOGAR_MODEL_THREADS)
        except Exception:
            if hasattr(model, 'params'):
                model.params['num_threads'] = SOGAR_MODEL_THREADS
    temp_file = None
    result_buffer = None
    buffer_view = None
    write_offset = 0
    if use_in_memory:
        total_entries_expected = len(instance_chunk) * len(actions)
        result_buffer = bytearray(total_entries_expected * SOGAR_RECORD_SIZE)
        buffer_view = memoryview(result_buffer)
    else:
        temp_file = os.path.join(temp_dir, f'worker_{worker_id}.tmp')

    num_entries = 0
    stats_total_positive = 0
    stats_total_negative = 0
    stats_zero_cost = 0
    stats_nonzero_cost = 0
    stats_apply_time = 0.0
    stats_predict_time = 0.0
    
    # Process instances in sub-batches to avoid memory issues
    # Each sub-batch: 50 instances × num_actions
    sub_batch_size = SOGAR_BATCH_SIZE
    
    output_handle = None
    try:
        if not use_in_memory:
            output_handle = open(temp_file, 'wb')
        n_actions = len(actions)
        for sub_start in range(0, len(instance_chunk), sub_batch_size):
            sub_end = min(sub_start + sub_batch_size, len(instance_chunk))

            batch_size = sub_end - sub_start
            n_entries = batch_size * n_actions

            # Preallocate (float64 as originally used)
            modified_array = np.empty((n_entries, n_features), dtype=np.float64)
            costs_array = np.empty(n_entries, dtype=SOGAR_COST_OUTPUT_DTYPE)  # float32
            dest_dtype = modified_array.dtype
            k = 0  # write cursor for this sub-batch

            t_apply_start = time.time()
            for i in range(sub_start, sub_end):
                instance_id, instance_features = instance_chunk[i]
                if instance_features.dtype != dest_dtype:
                    instance_features = instance_features.astype(dest_dtype, copy=False)
                # caches per instance
                single_cache = {}
                combo_start_idx = 0
                for action_id, action in enumerate(actions):
                    if action['type'] == 'combination':
                        combo_start_idx = action_id
                        break
                    modified, cost = apply_action_to_instance_nonbinarized(
                        instance_features,
                        action,
                        value_cdf_cache,
                        interpolation_cache
                    )
                    # Restore original diff-based patch capture
                    idxs = np.flatnonzero(modified != instance_features)
                    single_cache[action_id] = (idxs, modified[idxs], cost)
                    modified_array[k] = modified
                    costs_array[k] = cost
                    k += 1

                # 2) Combinations using cached singles (assumes no overlap)
                scratch = np.empty(instance_features.shape, dtype=dest_dtype)
                for action_id, action in enumerate(actions[combo_start_idx:], start=combo_start_idx):
                    comp_ids = action['actions_ids']
                    scratch[:] = instance_features
                    max_cost = 0.0
                    for cid in comp_ids:
                        idxs, scratch[idxs], c = single_cache[cid]
                        if c > max_cost: max_cost = c

                    modified_array[k] = scratch
                    costs_array[k] = max_cost
                    k += 1
            stats_apply_time += (time.time() - t_apply_start)

            n = k
            t_pred_start = time.time()
            preds_array = np.asarray(model.predict(modified_array[:n, :]), dtype=np.uint8)
            stats_predict_time += (time.time() - t_pred_start)
            costs_view = costs_array[:n]

            if use_in_memory:
                interleaved = np.empty(n * SOGAR_RECORD_SIZE, dtype=np.uint8)
                iv = interleaved.reshape(-1, SOGAR_RECORD_SIZE)
                iv[:, :SOGAR_COST_BYTES] = costs_view.view(np.uint8).reshape(-1, SOGAR_COST_BYTES)
                iv[:, SOGAR_COST_BYTES] = preds_array
                buffer_view[write_offset:write_offset + n * SOGAR_RECORD_SIZE] = interleaved
                write_offset += n * SOGAR_RECORD_SIZE
            else:
                for i_out in range(n):
                    output_handle.write(costs_view[i_out].tobytes())
                    output_handle.write(preds_array[i_out].tobytes())

            num_entries += n
            stats_total_positive += int(np.sum(preds_array == 0))
            stats_total_negative += int(np.sum(preds_array != 0))
            stats_zero_cost += int(np.sum(costs_view == 0.0))
            stats_nonzero_cost += int(np.sum(costs_view != 0.0))
    finally:
        if output_handle is not None:
            output_handle.close()
        if buffer_view is not None:
            buffer_view.release()
    
    stats = {
        'total_positive': stats_total_positive,
        'total_negative': stats_total_negative,
        'zero_cost': stats_zero_cost,
        'nonzero_cost': stats_nonzero_cost,
        'apply_time_sec': stats_apply_time,
        'predict_time_sec': stats_predict_time,
    }
    
    if use_in_memory:
        result_bytes = bytes(result_buffer[:write_offset])
        return (worker_id, result_bytes, num_entries, stats, True)
    
    return (worker_id, temp_file, num_entries, stats, False)


def generate_cost_prediction_cache(dataset_name, model_type, fold):
    """
    Generate cost prediction cache for a SOGAR dataset using batch processing.
    
    Args:
        dataset_name: Name of the dataset (e.g., 'attrition')
        model_type: Type of model (e.g., 'lightgbm')
        fold: Fold number (1-10)
    Returns:
        str: Path to generated cache file
    """
    print(f"\n{'=' * 80}")
    print(f"COST PREDICTION CACHE GENERATION - SOGAR")
    print(f"{'=' * 80}")
    print(f"\nDataset: {dataset_name}")
    print(f"Model: {model_type}")
    print(f"Fold: {fold}")
    sogar_dir = '../sogar'
    # Determine number of workers
    n_workers = SOGAR_NUM_OF_WORKERS
    if n_workers == 0:
        n_workers = multiprocessing.cpu_count()
    print(f"Mode: Multiprocessing ({n_workers} workers)")
    print()
    
    # Setup paths
    dataset_dir = os.path.join(sogar_dir, dataset_name)
    fold_dir = os.path.join(dataset_dir, model_type, f'f{fold}')

    actions_file = os.path.join(dataset_dir, 'actions.json')
    concatenated_file = os.path.join(fold_dir, 'concatenated_instances.csv')
    model_file = os.path.join(fold_dir, 'trained_model.pkl')
    output_file = os.path.join(fold_dir, 'prediction_cache.bin')
    train_data_file = os.path.join(fold_dir, 'train_data.csv')
    
    # Verify files exist
    for file_path, file_desc in [
        (actions_file, 'actions.json'),
        (concatenated_file, 'concatenated_instances.csv'),
        (model_file, 'trained_model.pkl')
    ]:
        if not os.path.exists(file_path):
            print(f"❌ Error: {file_desc} not found at {file_path}")
            return None
    
    print("📂 Loading files...")
    print(f"  ✓ Actions: {os.path.relpath(actions_file)}")
    print(f"  ✓ Instances: {os.path.relpath(concatenated_file)}")
    print(f"  ✓ Model: {os.path.relpath(model_file)}")
    
    # Load data
    actions, actions_dict = load_actions(actions_file)
    X_df, y = load_concatenated_instances(concatenated_file)
    num_features = X_df.shape[1]
    with open(model_file, 'rb') as f: model = pickle.load(f)
    # Auto-detect GPU availability (after model is loaded)
    gpu_available = False
    try:
        import lightgbm as lgb
        # Check if model has device attribute or if GPU is available
        if hasattr(model, 'params') and model.params.get('device') == 'gpu':
            gpu_available = True
    except:
        pass
    
    if gpu_available:
        print(f"  ✓ GPU: Auto-detected and enabled")
    else:
        print(f"  ✓ GPU: Not available or not configured")
    
    # Load value-level CDF cache (REQUIRED for cost calculation)
    value_cdf_cache_file = os.path.join(fold_dir, 'value_cdf_cache.json')
    with open(value_cdf_cache_file, 'r') as f: value_cdf_cache = json.load(f)
    
    if value_cdf_cache:
        print(f"  ✓ Value CDF Cache: {os.path.relpath(value_cdf_cache_file)} ({len(value_cdf_cache)} features)")
    else:
        print(f"\n❌ Error: value_cdf_cache.json not found at {value_cdf_cache_file}")
        print(f"   This file is REQUIRED for cost calculation.")
        print(f"   Run: python precompute_value_cdf-new.py {dataset_name}")
        return None
    
    print(f"\n📊 Dataset Statistics:")
    print(f"  Total instances: {len(X_df)}")
    print(f"  Features       : {num_features}")
    print(f"  Actions        : {len(actions)}")
    
    # Process ALL instances in concatenated_instances.csv
    # These are already filtered to predicted=1 instances (need recourse)
    # Note: y contains actual labels, not predictions - don't filter by y
    X_df_negative = X_df.reset_index(drop=True)
    
    # Convert instances to numpy array for faster access
    X_array = X_df_negative.values
    
    # OPTIMIZATION 2: Precompute interpolation functions
    # This is used to interpolate values not found in cdf_lookup
    # for taget values if not found in cdf_lookup and for current values in test data that not found in cdf_lookup
    # the cdf grid and cdf_lookup created only from train data
    interpolation_cache = {}
    for group_name, cache_entry in value_cdf_cache.items():
        values_type = cache_entry.get('values_type')
        grid = cache_entry.get('grid')
        l_buff = 1e-6
        r_buff = 1e-6

        if values_type in ['integer', 'continuous']:
            original_feature_idx = cache_entry.get('original_feature')
            if original_feature_idx is None:
                continue

            # Re-calculate CDF on the fly using KDE from train_data.csv
            train_df = pd.read_csv(train_data_file)
            X_feature = train_df.iloc[:, original_feature_idx].values
            x_vals = np.array(grid)

            # Perform KDE to get PDF
            kde_estimator = kde(X_feature)
            pdf = kde_estimator(x_vals)

            # Compute raw CDF from PDF and normalize
            cdf_raw = np.cumsum(pdf)
            total = cdf_raw[-1] + l_buff + r_buff
            y_vals = (l_buff + cdf_raw) / total

            # Create and store the interpolation function
            if len(x_vals) >= 2:
                interpolation_cache[group_name] = interp1d(
                    x_vals, y_vals, kind='linear',
                    bounds_error=False, fill_value=(l_buff, 1.0 - r_buff)
                )
    
    start_time = time.time()

    # MULTIPROCESSING MODE: Split instances across workers, each writes to temp file
    print(f"\n💾 Starting parallel processing with {n_workers} workers...")
    sys.stdout.flush()

    # Calculate cache size: instances × actions × (float32 + uint8) = instances × actions × 5 bytes
    cache_size_bytes = len(X_df_negative) * len(actions) * 5
    cache_size_gb = cache_size_bytes / (1024 ** 3)

    use_in_memory = False
    temp_dir = None
    in_memory_results = []
    if os.path.exists('/proc/meminfo'):
        try:
            with open('/proc/meminfo', 'r') as f:
                meminfo = f.read()
            mem_total_kb = 0
            mem_available_kb = 0
            for line in meminfo.split('\n'):
                if line.startswith('MemTotal:'):
                    mem_total_kb = int(line.split()[1])
                elif line.startswith('MemAvailable:'):
                    mem_available_kb = int(line.split()[1])
            mem_total_gb = mem_total_kb / (1024 * 1024)
            mem_available_gb = mem_available_kb / (1024 * 1024)
            if mem_total_gb > 16 and mem_available_gb > (cache_size_gb + 4):
                use_in_memory = True
                print(f"  ✓ System memory: {mem_total_gb:.1f} GB total, {mem_available_gb:.1f} GB available")
                print(f"  ✓ Cache size: {cache_size_gb:.2f} GB - keeping chunks in RAM")
        except Exception:
            use_in_memory = False

    if temp_dir:
        _cleanup_registry['temp_dirs'].append(temp_dir)
        shared_data_file = os.path.join(temp_dir, 'shared_data.pkl')
    else:
        temp_dir = os.path.join(fold_dir, '.tmp_cost_cache')
        os.makedirs(temp_dir, exist_ok=True)
        _cleanup_registry['temp_dirs'].append(temp_dir)
        shared_data_file = os.path.join(temp_dir, 'shared_data.pkl')
    shared_data = {
        'actions': actions,
        'value_cdf_cache': value_cdf_cache,
        'interpolation_cache': interpolation_cache,
        'num_features': num_features
    }

    # print(f"  ⏳ Saving shared data to disk...")
    with open(shared_data_file, 'wb') as f:
        pickle.dump(shared_data, f)
    # print(f"  ✓ Shared data saved ({os.path.getsize(shared_data_file) / 1024 / 1024:.1f} MB)")

    # Register shared data file for cleanup on interruption
    _cleanup_registry['shared_files'].append(shared_data_file)

    sys.stdout.flush()

    # Split instances into chunks for workers
    instances_per_worker = (len(X_df_negative) + n_workers - 1) // n_workers
    worker_tasks = []

    for worker_id in range(n_workers):
        start_idx = worker_id * instances_per_worker
        end_idx = min(start_idx + instances_per_worker, len(X_df_negative))

        if start_idx >= len(X_df_negative):
            break

        # Build chunk: list of (instance_id, instance_features)
        instance_chunk = [
            (idx, X_array[idx]) for idx in range(start_idx, end_idx)
        ]

        worker_tasks.append((
            worker_id,
            instance_chunk,
            shared_data_file,
            model_file,
            temp_dir,
            use_in_memory,
        ))

    # print(f"  ✓ Split {len(X_df_negative)} instances into {len(worker_tasks)} chunks")
    # print(f"  ✓ Each worker processes ~{instances_per_worker} instances")
    # print(f"  ✓ Temporary directory: {temp_dir}")
    sys.stdout.flush()

    # Process in parallel
    temp_files = []
    total_written = 0
    stats_total_positive = 0
    stats_total_negative = 0
    stats_zero_cost = 0  # Count of entries with cost = 0.0 (not modified)
    stats_nonzero_cost = 0  # Count of entries with cost > 0.0 (modified)
    total_apply_time = 0.0  # sum of per-worker apply times (CPU-seconds)
    total_predict_time = 0.0  # sum of per-worker predict times (CPU-seconds)

    # Use spawn method for compatibility (especially on macOS)
    ctx = multiprocessing.get_context('spawn')

    print(f"  ⏳ Submitting {len(worker_tasks)} tasks to workers...")
    sys.stdout.flush()

    try:
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as executor:
            futures = {executor.submit(process_instance_chunk, task): idx for idx, task in enumerate(worker_tasks)}

            print(f"  ✓ All tasks submitted, waiting for workers to complete...")
            sys.stdout.flush()

            # Collect results as they complete
            completed = 0
            for future in as_completed(futures):
                try:
                    worker_id, data_or_path, num_entries, stats, from_memory = future.result()
                    if from_memory:
                        in_memory_results.append((worker_id, data_or_path))
                    else:
                        temp_files.append((worker_id, data_or_path, num_entries))
                        # Register temp file for cleanup on interruption
                        _cleanup_registry['temp_files'].append(data_or_path)

                    total_written += num_entries
                    stats_total_positive += stats['total_positive']
                    stats_total_negative += stats['total_negative']
                    stats_zero_cost += stats['zero_cost']
                    stats_nonzero_cost += stats['nonzero_cost']
                    total_apply_time += stats.get('apply_time_sec', 0.0)
                    total_predict_time += stats.get('predict_time_sec', 0.0)
                    # stats_modified += stats['modified']
                    # stats_non_modified += stats['non_modified']

                    completed += 1
                    elapsed = time.time() - start_time
                    rate = total_written / elapsed if elapsed > 0 else 0
                    percent = (completed / len(worker_tasks)) * 100
                    print(f"  ✓ Worker {worker_id:2d} done: {num_entries:,} entries | Progress: {completed:2d}/{len(worker_tasks)} ({percent:.0f}%) | Rate: {rate:,.0f} entries/sec")
                    sys.stdout.flush()
                except Exception as e:
                    print(f"  ❌ Worker {futures[future]} failed: {e}")
                    sys.stdout.flush()
                    raise
    except (KeyboardInterrupt, Exception) as e:
        print(f"\n❌ Error during multiprocessing: {e}")
        cleanup_temp_resources()
        raise

    # Merge temporary files into final output
    print(f"\n  📝 Merging results...")
    sys.stdout.flush()

    with open(output_file, 'wb') as f_out:
        header = struct.pack('ii', len(X_df), len(actions))
        f_out.write(header)

        if use_in_memory:
            total_entries_written = 0
            for worker_id, buffer_bytes in sorted(in_memory_results, key=lambda x: x[0]):
                f_out.write(buffer_bytes)
                total_entries_written += len(buffer_bytes) // 5
            print(f"  ✓ Merged in-memory chunks from {len(in_memory_results)} workers")
        else:
            temp_files.sort(key=lambda x: x[0])
            for worker_id, temp_file, num_entries in temp_files:
                with open(temp_file, 'rb') as f_in:
                    f_out.write(f_in.read())
                os.remove(temp_file)
                if temp_file in _cleanup_registry['temp_files']:
                    _cleanup_registry['temp_files'].remove(temp_file)
            print(f"  ✓ Merged {len(temp_files)} temporary files")

    if shared_data_file and os.path.exists(shared_data_file):
        os.remove(shared_data_file)
        if shared_data_file in _cleanup_registry['shared_files']:
            _cleanup_registry['shared_files'].remove(shared_data_file)

    if temp_dir and os.path.isdir(temp_dir):
        try:
            os.rmdir(temp_dir)
        except OSError:
            shutil.rmtree(temp_dir, ignore_errors=True)
        if temp_dir in _cleanup_registry['temp_dirs']:
            _cleanup_registry['temp_dirs'].remove(temp_dir)

    print(f"  ✓ Cleanup complete")
    
    elapsed_time = time.time() - start_time
    print(f"\n  ✓ Generated {total_written:,} entries in {elapsed_time:.1f}s")
    print(f"     Zero-cost entries:    {stats_zero_cost:,}")
    print(f"     Non-zero entries:    {stats_nonzero_cost:,}")
    # Timing breakdown (sum over workers; can exceed wall time due to parallelism)
    total_apply_predict = total_apply_time + total_predict_time
    if total_apply_predict > 0:
        apply_pct = (total_apply_time / total_apply_predict) * 100.0
        predict_pct = (total_predict_time / total_apply_predict) * 100.0
    else:
        apply_pct = predict_pct = 0.0
    print(f"\n⏱️  Timing (sum of worker CPU-seconds):")
    print(f"     Apply actions: {total_apply_time:.3f}s ({apply_pct:.1f}%)")
    print(f"     Predict:       {total_predict_time:.3f}s ({predict_pct:.1f}%)")
    print(f"     Sum:           {total_apply_predict:.3f}s (may exceed wall time due to parallelism)")
    # print(f"     Modified entries:     {stats_modified:,}")
    # print(f"     Non-modified entries: {stats_non_modified:,}")
    
    return output_file


def main():
    parser = argparse.ArgumentParser(description='Generate cost prediction cache for SOGAR datasets')
    parser.add_argument('dataset', help='Dataset name (e.g., attrition)')
    parser.add_argument('--model', default='lightgbm', help='Model type (default: lightgbm)')
    parser.add_argument('--fold', type=int, default=1, help='Fold number (default: 1)')
    
    args = parser.parse_args()
    
    # Generate cache (hardcoded: sogar_dir='sogar', multiprocessing=True, workers=all CPUs, GPU=auto-detect)
    cache_file = generate_cost_prediction_cache(
        dataset_name=args.dataset,
        model_type=args.model,
        fold=args.fold
    )
    
    if cache_file:
        print(f"\n{'=' * 80}")
        print(f"SUCCESS")
        print(f"{'=' * 80}")
        print(f"Cache file: {cache_file}")
        sys.exit(0)
    else:
        print(f"\n{'=' * 80}")
        print(f"FAILED")
        print(f"{'=' * 80}")
        sys.exit(1)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  Process interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
