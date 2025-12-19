#!/usr/bin/env python3
"""
Filter actions by minimum flip count.

Keeps only actions that flip at least N instances, then:
1. Rewrites actions.json with reindexed action IDs
2. Rewrites prediction_cache.bin with only the kept actions

Usage:
    python filter_actions_by_flip.py /path/to/prediction_cache.bin --min-flips 100
    python filter_actions_by_flip.py /path/to/prediction_cache.bin --min-flips 50 --output-suffix _filtered
"""

import numpy as np
import json
import argparse
import os
import struct
from pathlib import Path


def read_prediction_cache(path):
    """Read binary prediction cache:
    Header: uint32 num_instances, uint32 num_actions
    Data: interleaved (float32 cost, uint8 pred) pairs in row-major order [I*A entries]
    Returns: (I, A, cost_cache[I,A], pred_cache_uint8[I,A])
    """
    with open(path, 'rb') as f:
        header = f.read(8)
        if len(header) < 8:
            raise ValueError(f"Prediction cache too short: {path}")
        I, A = struct.unpack('<ii', header)
        
        total_entries = I * A
        # Each entry is 5 bytes: 4 (float32) + 1 (uint8)
        data = f.read(total_entries * 5)
        if len(data) < total_entries * 5:
            raise ValueError(f"Prediction cache missing data: expected {total_entries * 5} bytes")
    
    # Parse interleaved data: each entry is 5 bytes (4 float + 1 uint8)
    # Use vectorized approach for speed
    data_arr = np.frombuffer(data, dtype=np.uint8)
    
    # Extract cost bytes (bytes 0-3 of each 5-byte entry)
    cost_bytes = np.zeros(total_entries * 4, dtype=np.uint8)
    for b in range(4):
        cost_bytes[b::4] = data_arr[b::5]
    costs = np.frombuffer(cost_bytes.tobytes(), dtype='<f4')
    
    # Extract prediction bytes (byte 4 of each 5-byte entry)
    preds = data_arr[4::5].copy()
    
    return I, A, costs.reshape((I, A)), preds.reshape((I, A))


def write_prediction_cache(path, cost_cache, pred_cache_uint8):
    """Write prediction cache in interleaved binary format."""
    I, A = cost_cache.shape
    assert pred_cache_uint8.shape == (I, A)
    
    costs_flat = np.asarray(cost_cache, dtype='<f4').ravel()
    preds_flat = np.asarray(pred_cache_uint8, dtype=np.uint8).ravel()
    
    # Build interleaved data: 5 bytes per entry (4 cost + 1 pred)
    total_entries = len(costs_flat)
    cost_bytes = np.frombuffer(costs_flat.tobytes(), dtype=np.uint8).reshape(-1, 4)
    
    # Create output array: 5 bytes per entry
    output = np.zeros(total_entries * 5, dtype=np.uint8)
    for b in range(4):
        output[b::5] = cost_bytes[:, b]
    output[4::5] = preds_flat
    
    with open(path, 'wb') as f:
        f.write(struct.pack('<ii', I, A))
        f.write(output.tobytes())


def compute_flip_counts(pred_cache):
    """
    Compute flip count for each action.
    prediction=0 means flipped (success), prediction=1 means not flipped.
    
    Returns: array of shape (n_actions,) with flip counts
    """
    # Count instances where prediction == 0 (flipped)
    flip_counts = np.sum(pred_cache == 0, axis=0)
    return flip_counts


def filter_actions_by_flip_count(actions_dict, flip_counts, min_flips):
    """
    Filter actions that flip at least min_flips instances.
    Only removes combination actions; single (base) actions are always kept.
    
    Returns:
        kept_indices: list of original action indices to keep
        new_actions: dict with reindexed actions
        old_to_new: mapping from old index to new index
    """
    kept_indices = []
    
    for action_idx in range(len(flip_counts)):
        action_key = str(action_idx)
        if action_key in actions_dict:
            action = actions_dict[action_key]
            # Always keep single (non-combination) actions
            if action.get('type') != 'combination':
                kept_indices.append(action_idx)
            # For combination actions, only keep if flip count >= min_flips
            elif flip_counts[action_idx] >= min_flips:
                kept_indices.append(action_idx)
        elif flip_counts[action_idx] >= min_flips:
            # Action not in JSON but meets threshold
            kept_indices.append(action_idx)
    
    # Build old_to_new mapping first
    old_to_new = {}
    for new_idx, old_idx in enumerate(kept_indices):
        old_to_new[old_idx] = new_idx
    
    # Now reindex actions and update combination references
    new_actions = {}
    skipped_combos = 0
    
    for new_idx, old_idx in enumerate(kept_indices):
        old_key = str(old_idx)
        if old_key in actions_dict:
            action = actions_dict[old_key].copy()
            
            # If this is a combination action, update the referenced action IDs
            if action.get('type') == 'combination' and 'actions' in action:
                old_refs = action['actions']
                new_refs = []
                all_refs_kept = True
                
                for ref in old_refs:
                    ref_idx = int(ref)
                    if ref_idx in old_to_new:
                        # Map to new index
                        new_refs.append(str(old_to_new[ref_idx]))
                    else:
                        all_refs_kept = False
                        break
                
                if all_refs_kept:
                    action['actions'] = new_refs
                else:
                    # Skip this combination action if not all refs are kept
                    skipped_combos += 1
                    continue
            
            new_actions[str(len(new_actions))] = action
    
    if skipped_combos > 0:
        print(f"   ⚠️  Skipped {skipped_combos} combinations with missing references")
    
    return kept_indices, new_actions, old_to_new


def main():
    parser = argparse.ArgumentParser(description='Filter actions by minimum flip count')
    parser.add_argument('cache_path', help='Path to prediction_cache.bin')
    parser.add_argument('--min-flips', type=int, required=True,
                        help='Minimum number of instances an action must flip to be kept')
    parser.add_argument('--output-suffix', default='_filtered',
                        help='Suffix for output files (default: _filtered)')
    parser.add_argument('--actions-path', default=None,
                        help='Path to actions.json (default: auto-detect from cache path)')
    parser.add_argument('--dry-run', action='store_true',
                        help='Only show statistics, do not write files')
    
    args = parser.parse_args()
    
    cache_path = Path(args.cache_path)
    if not cache_path.exists():
        print(f"❌ Cache file not found: {cache_path}")
        return
    
    # Auto-detect actions.json path
    if args.actions_path:
        actions_path = Path(args.actions_path)
    else:
        # Go up from seed dir to dataset dir
        # e.g., sogar/attrition/lightgbm/f1/prediction_cache.bin -> sogar/attrition/actions.json
        dataset_dir = cache_path.parent.parent.parent
        actions_path = dataset_dir / 'actions.json'
    
    if not actions_path.exists():
        print(f"❌ Actions file not found: {actions_path}")
        print(f"   Use --actions-path to specify the correct path")
        return
    
    print(f"📂 Cache: {cache_path}")
    print(f"📂 Actions: {actions_path}")
    print(f"🎯 Min flips threshold: {args.min_flips}")
    print()
    
    # Load data
    print("📖 Reading prediction cache...")
    I, A, cost_cache, pred_cache = read_prediction_cache(cache_path)
    print(f"   Instances: {I}, Actions: {A}")
    
    print("📖 Reading actions.json...")
    with open(actions_path) as f:
        actions_dict = json.load(f)
    print(f"   Actions in JSON: {len(actions_dict)}")
    
    # Compute flip counts
    print("\n🔍 Computing flip counts...")
    flip_counts = compute_flip_counts(pred_cache)
    
    # Statistics
    print(f"\n📊 Flip Count Statistics:")
    print(f"   Min: {flip_counts.min()}")
    print(f"   Max: {flip_counts.max()}")
    print(f"   Mean: {flip_counts.mean():.2f}")
    print(f"   Median: {np.median(flip_counts):.0f}")
    
    # Distribution
    thresholds = [0, 1, 10, 50, 100, 200, 500, 1000]
    print(f"\n   Distribution:")
    for t in thresholds:
        count = np.sum(flip_counts >= t)
        pct = 100 * count / A
        print(f"   >= {t:4d} flips: {count:6d} actions ({pct:5.1f}%)")
    
    # Filter actions
    print(f"\n🔧 Filtering actions with >= {args.min_flips} flips...")
    kept_indices, new_actions, old_to_new = filter_actions_by_flip_count(
        actions_dict, flip_counts, args.min_flips
    )
    
    print(f"\n🎯 Filtering Results:")
    print(f"   Original actions: {A}")
    print(f"   Kept actions: {len(kept_indices)}")
    print(f"   Removed actions: {A - len(kept_indices)}")
    print(f"   Reduction: {100 * (1 - len(kept_indices)/A):.1f}%")
    
    if args.dry_run:
        print("\n⚠️  Dry run - no files written")
        return
    
    if len(kept_indices) == 0:
        print("\n❌ No actions meet the threshold. Try a lower --min-flips value.")
        return
    
    # Filter caches
    print("\n💾 Writing filtered files...")
    
    # Filter cost and prediction caches
    filtered_cost = cost_cache[:, kept_indices]
    filtered_pred = pred_cache[:, kept_indices]
    
    # Output paths
    cache_out = cache_path.parent / f"prediction_cache{args.output_suffix}.bin"
    actions_out = actions_path.parent / f"actions{args.output_suffix}.json"
    
    # Write filtered prediction cache
    write_prediction_cache(cache_out, filtered_cost, filtered_pred)
    print(f"   ✅ {cache_out}")
    print(f"      Shape: {filtered_cost.shape[0]} instances × {filtered_cost.shape[1]} actions")
    
    # Write filtered actions
    with open(actions_out, 'w') as f:
        json.dump(new_actions, f, indent=2)
    print(f"   ✅ {actions_out}")
    print(f"      Actions: {len(new_actions)}")
    
    # Write mapping file for reference
    mapping_out = cache_path.parent / f"action_mapping{args.output_suffix}.json"
    mapping = {
        'min_flips': args.min_flips,
        'original_actions': A,
        'kept_actions': len(kept_indices),
        'old_to_new': {str(k): v for k, v in old_to_new.items()},
        'new_to_old': {str(v): k for k, v in old_to_new.items()}
    }
    with open(mapping_out, 'w') as f:
        json.dump(mapping, f, indent=2)
    print(f"   ✅ {mapping_out}")
    
    print(f"\n✨ Done! Use these filtered files for optimization:")
    print(f"   Actions: {actions_out}")
    print(f"   Cache: {cache_out}")


if __name__ == '__main__':
    main()
