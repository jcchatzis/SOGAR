import pandas as pd
import numpy as np
import os
import sys
import json
import pickle
import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import struct
import multiprocessing
import signal
import atexit
import shutil
import warnings

SOGAR_COST_OUTPUT_DTYPE = np.float32
SOGAR_LOSS_OUTPUT_DTYPE = np.uint8
SOGAR_COST_BYTES = np.dtype(SOGAR_COST_OUTPUT_DTYPE).itemsize
SOGAR_LOSS_BYTES = np.dtype(SOGAR_LOSS_OUTPUT_DTYPE).itemsize
SOGAR_RECORD_SIZE = SOGAR_COST_BYTES + SOGAR_LOSS_BYTES  # cost + prediction byte
SOGAR_NUM_OF_WORKERS = 8  # 1 = single process, 0 = auto-detect (use all CPU cores)
SOGAR_BATCH_SIZE = 10 # (predict SOGAR_BATCH_SIZE (instances x features) x NUM_ACTIONS at once)
SOGAR_MODEL_THREADS = 4

from util import CDF, loss_hinge, loss_proba

try:
    from util import DNNClassifier as _DNNClassifier
    if not hasattr(sys.modules.get('__main__'), 'DNNClassifier'):
        setattr(sys.modules['__main__'], 'DNNClassifier', _DNNClassifier)
except Exception:
    pass
from util import apply_action

_cleanup_registry = {
    'temp_dirs': [],
    'temp_files': [],
    'shared_files': []
}

def cleanup_temp_resources():
    if not _cleanup_registry['temp_dirs'] and not _cleanup_registry['temp_files'] and not _cleanup_registry['shared_files']:
        return
    print("\n  Cleaning up temporary resources...")
    for temp_file in _cleanup_registry['temp_files']:
        try:
            if os.path.exists(temp_file):
                os.remove(temp_file)
        except Exception as e:
            print(f"    Failed to remove {temp_file}: {e}")
    for shared_file in _cleanup_registry['shared_files']:
        try:
            if os.path.exists(shared_file):
                os.remove(shared_file)
        except Exception as e:
            print(f"    Failed to remove {shared_file}: {e}")
    for temp_dir in _cleanup_registry['temp_dirs']:
        try:
            if os.path.exists(temp_dir):
                shutil.rmtree(temp_dir, ignore_errors=True)
        except Exception as e:
            print(f"    Failed to remove {temp_dir}: {e}")
    _cleanup_registry['temp_dirs'].clear()
    _cleanup_registry['temp_files'].clear()
    _cleanup_registry['shared_files'].clear()
    print("  ✓ Cleanup complete")

def signal_handler(signum, frame):
    print(f"\n\n   Received interrupt signal ({signal.Signals(signum).name})")
    cleanup_temp_resources()
    print("  Process interrupted by user")
    sys.exit(1)

atexit.register(cleanup_temp_resources)
signal.signal(signal.SIGINT, signal_handler)   # Ctrl+C
signal.signal(signal.SIGTERM, signal_handler)  # Termination signal

def load_actions(actions_file):
    with open(actions_file, 'r') as f:
        actions_dict = json.load(f)
    actions = []
    for idx in sorted(actions_dict.keys(), key=int):
        action = actions_dict[idx]
        if action['type'] == 'combination':
            action['actions_ids'] = [int(x) for x in action['actions']]
        actions.append(action)
    return actions, actions_dict

def load_concatenated_instances(csv_file):
    df = pd.read_csv(csv_file)
    target_col = df.columns[-1]
    X_df = df.drop(target_col, axis=1)
    y = df[target_col]
    return X_df, y

def process_instance_chunk(args):
    (worker_id, instance_chunk, shared_data_file, model_file, temp_dir, use_in_memory) = args
    warnings.filterwarnings('ignore', category=UserWarning, module='sklearn')
    
    with open(shared_data_file, 'rb') as f:
        shared_data = pickle.load(f)
    
    actions = shared_data['actions']
    cost_method = shared_data['cost']
    loss_funct = shared_data['loss']
    model_type = shared_data['model_type']
    n_features = shared_data['num_features']
    cdf = shared_data['cdf']
    with open(model_file, 'rb') as f:
        model = pickle.load(f)
    try:
        model.set_params(n_jobs=SOGAR_MODEL_THREADS)
        model.set_params(num_threads=SOGAR_MODEL_THREADS)  # LightGBM param name
    except Exception:
        try:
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
                    modified, cost = apply_action(
                        instance_features,
                        action,
                        cdf,
                        method=cost_method
                    )
                    idxs = np.flatnonzero(modified != instance_features)
                    single_cache[action_id] = (idxs, modified[idxs], cost)
                    modified_array[k] = modified
                    costs_array[k] = cost
                    k += 1

                scratch = np.empty(instance_features.shape, dtype=dest_dtype)
                if cost_method == 'MPS':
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
                else:
                    for action_id, action in enumerate(actions[combo_start_idx:], start=combo_start_idx):
                        comp_ids = action['actions_ids']
                        scratch[:] = instance_features
                        max_cost = 0.0
                        for cid in comp_ids:
                            idxs, scratch[idxs], c = single_cache[cid]
                            max_cost += c
                        modified_array[k] = scratch
                        costs_array[k] = max_cost
                        k += 1
            stats_apply_time += (time.time() - t_apply_start)

            n = k
            t_pred_start = time.time()
            loss_array = None
            if loss_funct == '01':
                loss_array = model.predict(modified_array[:n, :]).astype(SOGAR_LOSS_OUTPUT_DTYPE)
            elif 'hinge' in loss_funct:
                logits = None
                if model_type == 'lightgbm':
                    logits = model.predict(modified_array[:n, :], raw_score=True, num_iteration=None, pred_leaf=False, pred_contrib=False)
                elif model_type == 'tabnet':
                    import torch  # Import here to avoid segfault with LightGBM
                    model.network.eval()
                    with torch.no_grad():
                        logits, _ = model.network(torch.tensor(modified_array[:n, :]).float())
                        logits = logits[:, 1].detach().cpu().numpy()
                elif model_type == 'logistic':
                    logits = model.decision_function(modified_array[:n, :])
                elif model_type == 'xgboost':
                    import xgboost as xgb
                    logits = model.predict(modified_array[:n, :], output_margin=True)
                elif model_type == 'dnn':
                    logits = model.decision_function(modified_array[:n, :])
                loss_array = loss_hinge(logits, loss_type=loss_funct, target=0, dtype=SOGAR_LOSS_OUTPUT_DTYPE)
            else:
                proba_array = model.predict_proba(modified_array[:n, :])
                loss_array = loss_proba(proba_array, loss_type=loss_funct, target=0, dtype=SOGAR_LOSS_OUTPUT_DTYPE)

            stats_predict_time += (time.time() - t_pred_start)
            costs_view = costs_array[:n]

            if use_in_memory:
                interleaved = np.empty(n * SOGAR_RECORD_SIZE, dtype=np.uint8)
                iv = interleaved.reshape(n, SOGAR_RECORD_SIZE)
                iv[:, :SOGAR_COST_BYTES] = costs_view.view(np.uint8).reshape(-1, SOGAR_COST_BYTES)
                iv[:, SOGAR_COST_BYTES:] = loss_array.view(np.uint8).reshape(-1, SOGAR_LOSS_BYTES)
                buffer_view[write_offset:write_offset + n * SOGAR_RECORD_SIZE] = interleaved
                write_offset += n * SOGAR_RECORD_SIZE
            else:
                for i_out in range(n):
                    output_handle.write(costs_view[i_out].tobytes())
                    output_handle.write(loss_array[i_out].tobytes())

            num_entries += n
            stats_total_positive += int(np.sum(loss_array == 0.0))
            stats_total_negative += int(np.sum(loss_array > 0.0))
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

def generate_cost_prediction_cache(dataset_name, model_type, fold, loss, cost):
    sogar_dir = 'sogar'
    n_workers = SOGAR_NUM_OF_WORKERS
    if n_workers == 0:
        n_workers = multiprocessing.cpu_count()
    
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
            print(f"  Error: {file_desc} not found at {file_path}")
            return None

    actions, actions_dict = load_actions(actions_file)
    X_df, y = load_concatenated_instances(concatenated_file)
    num_features = X_df.shape[1]
    with open(model_file, 'rb') as f: model = pickle.load(f)

    X_df_negative = X_df.reset_index(drop=True)
    X_array = X_df_negative.values
    start_time = time.time()

    sys.stdout.flush()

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
                print(f"   System memory: {mem_total_gb:.1f} GB total, {mem_available_gb:.1f} GB available")
                print(f"   Cache size: {cache_size_gb:.2f} GB - keeping chunks in RAM")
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
    cdf = CDF(dataset_name, model_type, fold)
    shared_data = {
        'actions': actions,
        'cdf': cdf,
        'num_features': num_features,
        'cost': cost,
        'loss': loss,
        'model_type': model_type
    }

    with open(shared_data_file, 'wb') as f:
        pickle.dump(shared_data, f)
    _cleanup_registry['shared_files'].append(shared_data_file)
    sys.stdout.flush()

    instances_per_worker = (len(X_df_negative) + n_workers - 1) // n_workers
    worker_tasks = []

    for worker_id in range(n_workers):
        start_idx = worker_id * instances_per_worker
        end_idx = min(start_idx + instances_per_worker, len(X_df_negative))

        if start_idx >= len(X_df_negative):
            break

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

    print(f"   Split {len(X_df_negative)} instances into {len(worker_tasks)} chunks")
    print(f"   Each worker processes ~{instances_per_worker} instances")
    print(f"   Temporary directory: {temp_dir}")
    sys.stdout.flush()

    temp_files = []
    total_written = 0
    stats_total_positive = 0
    stats_total_negative = 0
    stats_zero_cost = 0  # Count of entries with cost = 0.0 (not modified)
    stats_nonzero_cost = 0  # Count of entries with cost > 0.0 (modified)
    total_apply_time = 0.0  # sum of per-worker apply times (CPU-seconds)
    total_predict_time = 0.0  # sum of per-worker predict times (CPU-seconds)
    ctx = multiprocessing.get_context('spawn')
    sys.stdout.flush()

    try:
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as executor:
            futures = {executor.submit(process_instance_chunk, task): idx for idx, task in enumerate(worker_tasks)}
            sys.stdout.flush()
            completed = 0
            for future in as_completed(futures):
                try:
                    worker_id, data_or_path, num_entries, stats, from_memory = future.result()
                    if from_memory:
                        in_memory_results.append((worker_id, data_or_path))
                    else:
                        temp_files.append((worker_id, data_or_path, num_entries))
                        _cleanup_registry['temp_files'].append(data_or_path)

                    total_written += num_entries
                    stats_total_positive += stats['total_positive']
                    stats_total_negative += stats['total_negative']
                    stats_zero_cost += stats['zero_cost']
                    stats_nonzero_cost += stats['nonzero_cost']
                    total_apply_time += stats.get('apply_time_sec', 0.0)
                    total_predict_time += stats.get('predict_time_sec', 0.0)

                    completed += 1
                    elapsed = time.time() - start_time
                    rate = total_written / elapsed if elapsed > 0 else 0
                    percent = (completed / len(worker_tasks)) * 100
                    print(f"   Worker {worker_id:2d} done: {num_entries:,} entries | Progress: {completed:2d}/{len(worker_tasks)} ({percent:.0f}%) | Rate: {rate:,.0f} entries/sec")
                    sys.stdout.flush()
                except Exception as e:
                    print(f"   Worker {futures[future]} failed: {e}")
                    sys.stdout.flush()
                    raise
    except (KeyboardInterrupt, Exception) as e:
        print(f"\n Error during multiprocessing: {e}")
        cleanup_temp_resources()
        raise

    print(f"\n  - Merging results...")
    sys.stdout.flush()

    with open(output_file, 'wb') as f_out:
        header = struct.pack('ii', len(X_df), len(actions))
        f_out.write(header)

        if use_in_memory:
            total_entries_written = 0
            for worker_id, buffer_bytes in sorted(in_memory_results, key=lambda x: x[0]):
                f_out.write(buffer_bytes)
                total_entries_written += len(buffer_bytes) // 5
            print(f"   Merged in-memory chunks from {len(in_memory_results)} workers")
        else:
            temp_files.sort(key=lambda x: x[0])
            for worker_id, temp_file, num_entries in temp_files:
                with open(temp_file, 'rb') as f_in:
                    f_out.write(f_in.read())
                os.remove(temp_file)
                if temp_file in _cleanup_registry['temp_files']:
                    _cleanup_registry['temp_files'].remove(temp_file)
            print(f"   Merged {len(temp_files)} temporary files")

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
    
    elapsed_time = time.time() - start_time
    print(f"  * {total_written:,} entries in {elapsed_time:.1f}s")
    return output_file

def main():
    parser = argparse.ArgumentParser(description='Generate cost prediction cache for SOGAR datasets')
    parser.add_argument('dataset', help='Dataset name (e.g., attrition)')
    parser.add_argument('--model', default='lightgbm', choices=['lightgbm', 'logistic', 'tabnet', 'xgboost', 'mlp', 'dnn'], help='Model type (default: lightgbm)')
    parser.add_argument('--fold', type=int, choices=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10], default=1, help='Fold number (default: 1)')
    parser.add_argument('--loss', default='01', choices=['01', 'proba', 'hinge', 'logloss'], help='loss function (default: 01)', )
    parser.add_argument('--cost', default='MPS', help='cost method (default: MPS)')
    
    args = parser.parse_args()

    cache_file = generate_cost_prediction_cache(
        dataset_name=args.dataset,
        model_type=args.model,
        fold=args.fold,
        loss=args.loss,
        cost=args.cost
    )
    
    if cache_file:
        sys.exit(0)
    else:
        print(f"\n{'=' * 80}")
        print(f"FAILED")
        print(f"{'=' * 80}")
        sys.exit(1)

if __name__ == '__main__':
    main()

