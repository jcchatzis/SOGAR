#!/usr/bin/env python3
"""
Reverse Engineering Query Tool for SOGAR Results

This script searches for instances matching specific query conditions in the 
train_instances_predicted_1.csv file (instances predicted as negative/needing recourse).

Usage:
    python reverse_engineer_query.py --dataset attrition --seed 42 --query "OverTime=1 AND EnvironmentSatisfaction_LTE_1=1 AND JobRole_ResearchScientist=1"
    
    Or with simplified syntax:
    python reverse_engineer_query.py -d attrition -s 42 -q "OverTime=1,EnvironmentSatisfaction_LTE_1=1,JobRole_ResearchScientist=1"
"""

import argparse
import os
import sys
import pandas as pd
import numpy as np
import json
import pickle
from pathlib import Path


def parse_query(query_string):
    """
    Parse query string into list of conditions.
    
    Supports formats:
    - "feature1=value1 AND feature2=value2"
    - "feature1=value1,feature2=value2"
    - "feature1<=value1 AND feature2>=value2"  (comparison operators)
    
    Returns:
        list of tuples: [(feature_name, operator, value), ...]
        where operator is one of: '=', '<=', '>=', '<', '>', '!='
    """
    conditions = []
    
    # Replace AND with comma for uniform parsing
    query_string = query_string.replace(" AND ", ",").replace(" and ", ",")
    
    # Split by comma
    parts = [p.strip() for p in query_string.split(",")]
    
    for part in parts:
        # Try to find operator (check longer operators first)
        operator = None
        feature = None
        value = None
        
        for op in ['<=', '>=', '!=', '=', '<', '>']:
            if op in part:
                split_parts = part.split(op, 1)
                if len(split_parts) == 2:
                    feature = split_parts[0].strip()
                    value = split_parts[1].strip()
                    operator = op
                    break
        
        if operator is None:
            print(f"⚠️  Warning: Skipping invalid condition '{part}' (no operator found)")
            continue
        
        # Convert value to appropriate type
        try:
            # Try integer first
            value = int(value)
        except ValueError:
            try:
                # Try float
                value = float(value)
            except ValueError:
                # Try boolean
                if value.lower() in ['true', 'false']:
                    value = value.lower() == 'true'
                # Otherwise keep as string
        
        conditions.append((feature, operator, value))
    
    return conditions


def load_actions(actions_file):
    """Load actions from actions.json"""
    with open(actions_file, 'r') as f:
        actions_dict = json.load(f)
    
    # Convert to list sorted by action index
    actions = []
    for idx in sorted(actions_dict.keys(), key=int):
        actions.append(actions_dict[idx])
    
    return actions, actions_dict


def load_context(context_file):
    """Load context.json with feature definitions"""
    with open(context_file, 'r') as f:
        return json.load(f)


def load_value_cdf_cache(cache_file):
    """Load precomputed value-level CDF cache."""
    if not os.path.exists(cache_file):
        return None
    
    try:
        with open(cache_file, 'r') as f:
            return json.load(f)
    except Exception as e:
        print(f"⚠️  Warning: Could not load value CDF cache: {e}")
        return None


def build_feature_mapping(context, feature_names):
    """
    Build mapping from binarized feature indices to original feature names.
    
    Returns:
        tuple: (binarized_to_original dict, feature_groups dict)
    """
    feature_groups = context.get('feature_groups', {})
    atomic_features = context.get('atomic_features', {})
    
    # Map binarized feature index -> original feature info
    binarized_to_original = {}
    
    for group_name, group_data in feature_groups.items():
        original_feature = group_data.get('original_feature')
        features_list = group_data.get('features', [])
        
        if original_feature is None:
            # Try original_features (plural) for categorical groups
            original_features = group_data.get('original_features', [])
            if original_features:
                # For categorical, map each binarized feature to its corresponding original feature
                for i, feat_idx in enumerate(features_list):
                    if i < len(original_features):
                        orig_idx = original_features[i]
                        if orig_idx < len(feature_names):
                            binarized_to_original[feat_idx] = {
                                'original_name': feature_names[orig_idx],
                                'group_name': group_name,
                                'group_data': group_data
                            }
        elif original_feature < len(feature_names):
            original_name = feature_names[original_feature]
            # Map each binarized feature index to original feature
            for feat_idx in features_list:
                binarized_to_original[feat_idx] = {
                    'original_name': original_name,
                    'group_name': group_name,
                    'group_data': group_data
                }
    
    # Map atomic features
    for feat_idx, feat_data in atomic_features.items():
        desc = feat_data.get('description', '')
        if desc in feature_names:
            binarized_to_original[int(feat_idx)] = {
                'original_name': desc,
                'group_name': desc,
                'group_data': feat_data
            }
    
    return binarized_to_original, feature_groups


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

    current_cdf = cdf_lookup[current_key]
    target_cdf = cdf_lookup.get(target_key)

    # If both values are in lookup, use them directly (no interpolation needed)
    if target_cdf is not None:
        return abs(current_cdf - target_cdf)

    # if current_cdf is None:
    #     current_cdf = float(interp_func(current_value))
    # if target_cdf is None:
    target_cdf = float(interp_func(target_value))

    return abs(current_cdf - target_cdf)


def apply_action_to_instance(instance_features, action, context, feature_mapping, feature_name_to_idx, actions_dict, value_cdf_cache, categorical_idx_to_name, interpolation_cache, return_component_costs=False):
    """
    Apply an action to a non-binarized instance and calculate cost.
    
    Args:
        return_component_costs: If True, return component costs for combination actions
    
    Returns:
        tuple: (modified_features numpy array, cost) or 
               (modified_features numpy array, cost, component_costs_dict) if return_component_costs=True
    """
    modified = instance_features.copy()
    action_type = action.get('type', '')
    cost = action.get('cet_transition_cost', 0.0)
    
    if action_type == 'atomic':
        value = action['value']
        original_feature_idx = action['original_feature']
        if modified[original_feature_idx] == value:
            return modified, 0.0
        modified[original_feature_idx] = value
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

        # Get current CDF (should always exist)
        current_cdf = cdf_lookup.get(current_key)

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
    
    elif action_type == 'combination':
        component_action_ids = action.get('actions', [])
        cost_aggregation = action.get('cost_aggregation', 'max')
        
        if not component_action_ids:
            if return_component_costs:
                return modified, 0.0, {}
            return modified, 0.0
        
        component_costs = []
        component_costs_dict = {}
        for component_action_id in component_action_ids:
            if component_action_id not in actions_dict:
                continue
            
            component_action = actions_dict[component_action_id]
            modified, component_cost = apply_action_to_instance(
                modified, component_action, context, feature_mapping, feature_name_to_idx, actions_dict, value_cdf_cache, categorical_idx_to_name, interpolation_cache, return_component_costs=False
            )
            component_costs.append(component_cost)
            component_costs_dict[component_action_id] = component_cost
        

        total_cost = max(component_costs) if component_costs else 0.0
        
        if return_component_costs:
            return modified, total_cost, component_costs_dict
        return modified, total_cost
    
    if return_component_costs:
        return modified, 0.0, {}
    return modified, 0.0


def find_matching_instances(csv_path, conditions, verbose=False):
    """
    Find instances in CSV that match all specified conditions.
    
    Args:
        csv_path: Path to train_instances_predicted_1.csv
        conditions: List of (feature_name, value) tuples
        verbose: If True, show detailed matching information
        
    Returns:
        DataFrame of matching instances
    """
    # Read CSV
    try:
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        print(f"❌ Error: File not found: {csv_path}")
        return None
    except Exception as e:
        print(f"❌ Error reading CSV: {e}")
        return None
    
    print(f"\n📊 Dataset Info:")
    print(f"   Total instances: {len(df)}")
    print(f"   Total features: {len(df.columns)}")
    
    # Start with all instances
    matching_df = df.copy()
    
    print(f"\n🔍 Applying Conditions:")
    for feature, operator, value in conditions:
        # Check if feature exists
        if feature not in matching_df.columns:
            print(f"   ⚠️  Feature '{feature}' not found in dataset")
            print(f"      Available features: {', '.join(sorted(df.columns)[:10])}...")
            continue
        
        # Count before filtering
        before_count = len(matching_df)
        
        # Apply condition based on operator
        if operator == '=':
            matching_df = matching_df[matching_df[feature] == value]
        elif operator == '<=':
            matching_df = matching_df[matching_df[feature] <= value]
        elif operator == '>=':
            matching_df = matching_df[matching_df[feature] >= value]
        elif operator == '<':
            matching_df = matching_df[matching_df[feature] < value]
        elif operator == '>':
            matching_df = matching_df[matching_df[feature] > value]
        elif operator == '!=':
            matching_df = matching_df[matching_df[feature] != value]
        
        # Count after filtering
        after_count = len(matching_df)
        filtered_count = before_count - after_count
        
        print(f"   ✓ {feature} {operator} {value}")
        print(f"     Remaining: {after_count} (filtered out: {filtered_count})")
        
        if after_count == 0:
            print(f"     ⚠️  No instances remaining after this condition")
            break
    
    return matching_df


def display_results(matching_df, conditions, verbose=False):
    """Display results of the query."""
    
    print(f"\n{'='*70}")
    print(f"📋 QUERY RESULTS")
    print(f"{'='*70}")
    
    print(f"\n🎯 Query Conditions:")
    for feature, operator, value in conditions:
        print(f"   • {feature} {operator} {value}")
    
    print(f"\n✅ Matching Instances Found: {len(matching_df)}")
    
    if len(matching_df) > 0 and verbose:
        print(f"\n📝 Sample Matching Instances (first 5):")
        print(matching_df.head().to_string(index=True))
        
        # Show feature values for query conditions
        print(f"\n🔎 Feature Values in Matching Instances:")
        for feature, operator, value in conditions:
            if feature in matching_df.columns:
                unique_vals = sorted(matching_df[feature].unique())
                print(f"   • {feature}: {unique_vals} (condition: {operator} {value})")
    
    print(f"\n{'='*70}")


def apply_action_to_matching_instances(matching_df, action_id, dataset_name, classifier, seed, base_folder):
    """
    Apply specified action to all matching instances and display costs.
    
    Args:
        matching_df: DataFrame of matching instances
        action_id: Action number from actions.json
        dataset_name: Dataset name
        classifier: Classifier name
        seed: Random seed
        base_folder: Base SOGAR folder path
    """
    print(f"\n{'='*70}")
    print(f"🎬 ACTION APPLICATION")
    print(f"{'='*70}")
    
    # Setup paths
    base_path = Path(base_folder)
    dataset_dir = base_path / dataset_name
    seed_dir = base_path / dataset_name / classifier / f"seed_{seed}"
    
    actions_file = dataset_dir / 'actions.json'
    context_file = dataset_dir / 'context.json'
    value_cdf_cache_file = dataset_dir / 'value_cdf_cache.json'
    concatenated_file = seed_dir / 'concatenated_instances.csv'
    
    # Verify files exist
    missing_files = []
    for file_path, file_desc in [
        (actions_file, 'actions.json'),
        (context_file, 'context.json'),
        (value_cdf_cache_file, 'value_cdf_cache.json'),
        (concatenated_file, 'concatenated_instances.csv')
    ]:
        if not file_path.exists():
            missing_files.append(f"  ❌ {file_desc}: {file_path}")
    
    if missing_files:
        print(f"\n❌ Error: Required files not found:")
        for msg in missing_files:
            print(msg)
        return
    
    print(f"\n📂 Loading action data...")
    
    # Load data
    try:
        actions, actions_dict = load_actions(str(actions_file))
        context = load_context(str(context_file))
        value_cdf_cache = load_value_cdf_cache(str(value_cdf_cache_file))
        
        # Load concatenated instances to get feature names
        concat_df = pd.read_csv(concatenated_file)
        target_col = concat_df.columns[-1]
        feature_names = list(concat_df.drop(target_col, axis=1).columns)
        
        print(f"  ✓ Loaded {len(actions)} actions")
        print(f"  ✓ Loaded context with {len(context.get('feature_groups', {}))} feature groups")
        print(f"  ✓ Loaded value CDF cache with {len(value_cdf_cache)} features")
        
    except Exception as e:
        print(f"\n❌ Error loading data: {e}")
        return
    
    # Validate action ID
    if str(action_id) not in actions_dict:
        print(f"\n❌ Error: Action {action_id} not found in actions.json")
        print(f"   Available actions: 0 to {len(actions)-1}")
        return
    
    action = actions_dict[str(action_id)]
    
    print(f"\n🎯 Action {action_id} Details:")
    print(f"   Type: {action.get('type', 'unknown')}")
    print(f"   Description: {action.get('description', 'N/A')}")
    
    # If combination action, show component actions
    if action.get('type') == 'combination':
        component_action_ids = action.get('actions', [])
        print(f"   Component actions ({len(component_action_ids)}):")
        for comp_id in component_action_ids:
            if str(comp_id) in actions_dict:
                comp_action = actions_dict[str(comp_id)]
                comp_name = comp_action.get('name', comp_action.get('description', 'N/A'))
                print(f"     • Action {comp_id}: {comp_name}")
    
    # Build feature mapping
    feature_mapping, _ = build_feature_mapping(context, feature_names)
    feature_name_to_idx = {name: idx for idx, name in enumerate(feature_names)}
    
    # Build categorical index-to-name mapping
    categorical_idx_to_name = {}
    if value_cdf_cache:
        for fname, cache_entry in value_cdf_cache.items():
            if cache_entry.get('subtype') == 'categorical':
                original_idx = cache_entry.get('original_feature')
                if original_idx is not None:
                    categorical_idx_to_name[original_idx] = fname
    
    print(f"\n💰 Applying Action to {len(matching_df)} Matching Instances:")
    print(f"{'='*70}")
    
    # Apply action to each matching instance
    costs = []
    modified_instances = []
    first_instance_component_costs = None

    interpolation_cache = {}
    try:
        from scipy.interpolate import interp1d

        for group_name, cache_entry in value_cdf_cache.items():
            distribution = cache_entry.get('distribution')
            grid = cache_entry.get('grid')
            l_buff = 1e-6
            r_buff = 1e-6
            # Only create interpolation for interval features with large grids
            if distribution == 'interval' and grid is not None: # and len(grid) > 49:
                cdf_lookup = cache_entry.get('cdf_lookup', {})

                # Build interpolation from cdf_lookup
                sorted_keys = sorted(cdf_lookup.keys(), key=lambda x: float(x))
                x_vals = np.array([float(k) for k in sorted_keys])
                y_vals = np.array([cdf_lookup[k] for k in sorted_keys])

                if len(x_vals) >= 2:
                    interpolation_cache[group_name] = interp1d(
                        x_vals, y_vals, kind='linear',
                        bounds_error=False, fill_value=(l_buff, 1.0 - r_buff)
                    )

        # print(f"  ✓ Interpolation functions: {len(interpolation_cache)} large interval features")
    except ImportError:
        print(f"  ⚠️  scipy not available - interpolation disabled")

    for i, (idx, row) in enumerate(matching_df.iterrows()):
        # Convert row to numpy array (exclude target column if present)
        if 'Attrition' in row.index:
            instance_features = row.drop('Attrition').values
        else:
            instance_features = row.values
        
        # Apply action (get component costs for first instance if combination)
        try:
            if i == 0 and action.get('type') == 'combination':
                # Get component costs for first instance
                modified_features, cost, comp_costs = apply_action_to_instance(
                    instance_features, action, context, feature_mapping, 
                    feature_name_to_idx, actions_dict, value_cdf_cache, categorical_idx_to_name, interpolation_cache, return_component_costs=True
                )
                first_instance_component_costs = comp_costs
            else:
                modified_features, cost = apply_action_to_instance(
                    instance_features, action, context, feature_mapping, 
                    feature_name_to_idx, actions_dict, value_cdf_cache, categorical_idx_to_name, interpolation_cache
                )
            costs.append(cost)
            modified_instances.append(modified_features)
        except Exception as e:
            print(f"  ⚠️  Error applying action to instance {idx}: {e}")
            costs.append(0.0)
            modified_instances.append(instance_features)
    
    # Display cost statistics
    costs_array = np.array(costs)
    
    print(f"\n📊 Cost Statistics:")
    print(f"   Total instances: {len(costs)}")
    print(f"   Mean cost: {costs_array.mean():.4f}")
    print(f"   Median cost: {np.median(costs_array):.4f}")
    print(f"   Min cost: {costs_array.min():.4f}")
    print(f"   Max cost: {costs_array.max():.4f}")
    print(f"   Std dev: {costs_array.std():.4f}")
    
    # Show cost distribution
    print(f"\n📈 Cost Distribution:")
    zero_cost = np.sum(costs_array == 0)
    low_cost = np.sum((costs_array > 0) & (costs_array <= 0.1))
    med_cost = np.sum((costs_array > 0.1) & (costs_array <= 0.3))
    high_cost = np.sum(costs_array > 0.3)
    
    print(f"   Zero cost (already at target): {zero_cost} instances ({zero_cost/len(costs)*100:.1f}%)")
    print(f"   Low cost (0 < cost ≤ 0.1): {low_cost} instances ({low_cost/len(costs)*100:.1f}%)")
    print(f"   Medium cost (0.1 < cost ≤ 0.3): {med_cost} instances ({med_cost/len(costs)*100:.1f}%)")
    print(f"   High cost (cost > 0.3): {high_cost} instances ({high_cost/len(costs)*100:.1f}%)")
    
    # Show individual costs if verbose or small number of instances
    if len(costs) <= 10:
        print(f"\n💵 Individual Costs:")
        for i, cost in enumerate(costs):
            print(f"   Instance {i}: {cost:.4f}")
    
    # ========================================================================
    # PREDICT ON MODIFIED INSTANCES
    # ========================================================================
    print(f"\n{'='*70}")
    print(f"🔮 PREDICTION ON MODIFIED INSTANCES")
    print(f"{'='*70}")
    
    # Load trained model
    model_file = seed_dir / 'trained_model.pkl'
    if not model_file.exists():
        print(f"\n⚠️  Warning: Model file not found: {model_file}")
        print(f"   Skipping prediction step")
        print(f"\n{'='*70}")
        return
    
    try:
        print(f"\n📂 Loading trained model...")
        with open(model_file, 'rb') as f:
            model = pickle.load(f)
        print(f"  ✓ Model loaded successfully")
    except Exception as e:
        print(f"\n❌ Error loading model: {e}")
        print(f"\n{'='*70}")
        return
    
    # Convert modified instances to DataFrame for prediction
    try:
        modified_df = pd.DataFrame(modified_instances, columns=feature_names)
        
        # ========================================================================
        # DISPLAY FIRST INSTANCE: BEFORE AND AFTER
        # ========================================================================
        if len(matching_df) > 0:
            print(f"\n{'='*70}")
            print(f"📋 FIRST INSTANCE: BEFORE AND AFTER ACTION")
            print(f"{'='*70}")
            
            # Get first instance (original)
            first_row = matching_df.iloc[0]
            if 'Attrition' in first_row.index:
                first_original = first_row.drop('Attrition')
            else:
                first_original = first_row
            
            # Get first modified instance
            first_modified = modified_df.iloc[0]
            
            # Find features that changed
            changes = []
            no_changes = []
            for feat_name in feature_names:
                original_val = first_original[feat_name]
                modified_val = first_modified[feat_name]
                if original_val != modified_val:
                    changes.append((feat_name, original_val, modified_val))
                elif abs(original_val - modified_val) < 1e-9:  # Check if values are essentially the same
                    # Check if this feature was targeted by the action (appears in action description)
                    action_desc = action.get('description', '')
                    if feat_name in action_desc or any(part in feat_name for part in action_desc.split()):
                        no_changes.append((feat_name, original_val))
            
            print(f"\n🔍 Original Instance (before action):")
            print(f"   Instance index: {matching_df.index[0]}")
            
            # Show only changed features + a few context features
            if changes:
                print(f"\n   Features that will change ({len(changes)}):")
                for feat_name, orig_val, mod_val in changes:
                    print(f"     • {feat_name}: {orig_val}")
            else:
                print(f"\n   (No features changed - action had no effect)")
            
            # Show features that were already at target
            if no_changes:
                print(f"\n   Features already at target value ({len(no_changes)}):")
                for feat_name, val in no_changes:
                    print(f"     • {feat_name}: {val} (no change needed)")
            
            # Show a sample of unchanged features for context
            unchanged_sample = [f for f in feature_names[:5] if f not in [c[0] for c in changes]]
            if unchanged_sample:
                print(f"\n   Sample unchanged features:")
                for feat_name in unchanged_sample[:3]:
                    print(f"     • {feat_name}: {first_original[feat_name]}")
            
            print(f"\n⬇️  AFTER APPLYING ACTION {action_id}")
            print(f"{'─'*70}")
            
            print(f"\n🔄 Modified Instance (after action):")
            
            if changes:
                print(f"\n   Changed features ({len(changes)}):")
                for feat_name, orig_val, mod_val in changes:
                    # Format the change with arrow
                    print(f"     • {feat_name}: {orig_val} → {mod_val}")
            else:
                print(f"\n   (No changes)")
            
            # Show cost for this instance
            first_cost = costs[0]
            print(f"\n   💰 Cost for this instance: {first_cost:.4f}")
            
            # If combination action, show component costs
            if action.get('type') == 'combination' and first_instance_component_costs:
                cost_aggregation = action.get('cost_aggregation', 'max')
                print(f"\n   📊 Component Action Costs (aggregation: {cost_aggregation}):")
                for comp_id, comp_cost in first_instance_component_costs.items():
                    comp_action = actions_dict.get(str(comp_id), {})
                    comp_type = comp_action.get('type', 'unknown')
                    comp_name = comp_action.get('name', '')
                    
                    # Use name field if available, otherwise build description
                    if comp_name:
                        comp_desc = comp_name
                    else:
                        comp_desc = comp_action.get('description', '')
                        if not comp_desc:
                            # Try to build description from action structure
                            if comp_type == 'atomic':
                                feature_idx = comp_action.get('feature', -1)
                                value = comp_action.get('value', '?')
                                comp_desc = f"Set feature {feature_idx} to {value}"
                            elif comp_type == 'categorical':
                                features = comp_action.get('features', [])
                                comp_desc = f"Categorical change (features: {len(features)})"
                            elif comp_type == 'ordered':
                                features = comp_action.get('features', [])
                                comp_desc = f"Ordered change (features: {len(features)})"
                            elif comp_type == 'relative':
                                shift = comp_action.get('shift', 0)
                                comp_desc = f"Relative shift by {shift}"
                            else:
                                comp_desc = f"Action type: {comp_type}"
                    
                    print(f"     • Action {comp_id} ({comp_type}): {comp_cost:.4f}")
                    print(f"       └─ {comp_desc}")
                
                # Show how total was calculated
                comp_cost_values = list(first_instance_component_costs.values())
                if cost_aggregation == 'max':
                    max_cost = max(comp_cost_values) if comp_cost_values else 0.0
                    max_action_id = max(first_instance_component_costs.items(), key=lambda x: x[1])[0] if comp_cost_values else None
                    print(f"     → Total cost (max): {max_cost:.4f} (from Action {max_action_id})")
                elif cost_aggregation == 'sum':
                    print(f"     → Total cost (sum): {sum(comp_cost_values):.4f}")
            
            # Summary of what actually changed
            if changes:
                print(f"\n   ✅ Summary: {len(changes)} feature(s) were modified by the action")
                if first_cost == 0.0:
                    print(f"      Note: Zero cost indicates instance was already at target for this action")
            else:
                print(f"\n   ℹ️  Summary: No features changed (instance already at target state)")
            
            # Show complete instance comparison
            print(f"\n{'='*70}")
            print(f"📊 COMPLETE INSTANCE COMPARISON (ALL FEATURES)")
            print(f"{'='*70}")
            
            print(f"\n🔵 BEFORE (Original Instance):")
            # Format as comma-separated values
            original_values = [f"{first_original[feat]}" for feat in feature_names]
            print(f"   {', '.join(original_values)}")
            
            print(f"\n🟢 AFTER (Modified Instance):")
            # Format as comma-separated values
            modified_values = [f"{first_modified[feat]}" for feat in feature_names]
            print(f"   {', '.join(modified_values)}")
            
            # Show feature names as reference
            print(f"\n📋 Feature Names (in order):")
            print(f"   {', '.join(feature_names)}")
            
            print(f"\n{'='*70}")
        
        print(f"\n🎯 Making predictions on {len(modified_df)} modified instances...")
        predictions = model.predict(modified_df)
        
        # Get prediction probabilities
        try:
            probabilities = model.predict_proba(modified_df)
            # probabilities[:, 0] = probability of class 0 (No Attrition)
            # probabilities[:, 1] = probability of class 1 (Attrition)
            proba_class_0 = probabilities[:, 0]
            proba_class_1 = probabilities[:, 1]
            has_probabilities = True
        except Exception as e:
            print(f"\n   ⚠️  Could not get prediction probabilities: {e}")
            has_probabilities = False
        
        # Show prediction for first instance
        if len(matching_df) > 0:
            first_prediction = predictions[0]
            print(f"\n   🔮 Prediction for first instance:")
            print(f"      Original label: 1 (Attrition)")
            print(f"      After action: {first_prediction} ({'No Attrition' if first_prediction == 0 else 'Attrition'})")
            
            if has_probabilities:
                first_proba_0 = proba_class_0[0]
                first_proba_1 = proba_class_1[0]
                print(f"      Probability of class 0 (No Attrition): {first_proba_0:.4f}")
                print(f"      Probability of class 1 (Attrition): {first_proba_1:.4f}")
            
            if first_prediction == 0:
                print(f"      ✅ Successfully flipped to 0!")
            else:
                print(f"      ❌ Failed to flip (still 1)")
            
            print(f"\n{'='*70}")
        
        # Count predictions
        pred_0_count = np.sum(predictions == 0)
        pred_1_count = np.sum(predictions == 1)
        
        print(f"\n📊 Prediction Results:")
        print(f"   Predicted as 0 (No Attrition): {pred_0_count} instances ({pred_0_count/len(predictions)*100:.1f}%)")
        print(f"   Predicted as 1 (Attrition): {pred_1_count} instances ({pred_1_count/len(predictions)*100:.1f}%)")
        
        # Show probability statistics
        if has_probabilities:
            print(f"\n📈 Prediction Probability Statistics:")
            print(f"   Mean probability of class 0 (No Attrition): {proba_class_0.mean():.4f}")
            print(f"   Mean probability of class 1 (Attrition): {proba_class_1.mean():.4f}")
            print(f"   Median probability of class 0: {np.median(proba_class_0):.4f}")
            print(f"   Median probability of class 1: {np.median(proba_class_1):.4f}")
            
            # Calculate average distance from class 0
            # For instances predicted as 0: use (1 - prob_0)
            # For instances predicted as 1: use prob_1
            sum_distance_pred_0 = np.sum(1 - proba_class_0[predictions == 0]) if pred_0_count > 0 else 0.0
            sum_distance_pred_1 = np.sum(proba_class_1[predictions == 1]) if pred_1_count > 0 else 0.0
            avg_distance = (sum_distance_pred_0 + sum_distance_pred_1) / len(predictions)
            
            print(f"\n   Average distance from class 0: {avg_distance:.4f}")
            print(f"   (sum(1 - prob_0)*{pred_0_count} + sum(prob_1)) / {len(predictions)}")
            print(f"   = ({sum_distance_pred_0:.4f} + {sum_distance_pred_1:.4f}) / {len(predictions)} = {avg_distance:.4f})")
            
            # Show probabilities for instances that flipped
            if pred_0_count > 0:
                flipped_proba_0 = proba_class_0[predictions == 0]
                print(f"\n   For instances predicted as 0 (successful flip):")
                print(f"     Mean probability of class 0: {flipped_proba_0.mean():.4f}")
                print(f"     Min probability of class 0: {flipped_proba_0.min():.4f}")
                print(f"     Max probability of class 0: {flipped_proba_0.max():.4f}")
            
            # Show probabilities for instances that didn't flip
            if pred_1_count > 0:
                not_flipped_proba_1 = proba_class_1[predictions == 1]
                print(f"\n   For instances predicted as 1 (failed flip):")
                print(f"     Mean probability of class 1: {not_flipped_proba_1.mean():.4f}")
                print(f"     Min probability of class 1: {not_flipped_proba_1.min():.4f}")
                print(f"     Max probability of class 1: {not_flipped_proba_1.max():.4f}")
        
        # Calculate flip rate (from original label=1 to predicted=0)
        flip_rate = pred_0_count / len(predictions) * 100
        print(f"\n✅ Flip Rate: {flip_rate:.1f}% of instances flipped from label=1 to label=0")
        
        # Show relationship between cost and prediction
        print(f"\n📈 Cost vs Prediction Analysis:")
        costs_pred_0 = costs_array[predictions == 0]
        costs_pred_1 = costs_array[predictions == 1]
        
        if len(costs_pred_0) > 0:
            print(f"   Instances predicted as 0 (successful flip):")
            print(f"     Count: {len(costs_pred_0)}")
            print(f"     Mean cost: {costs_pred_0.mean():.4f}")
            print(f"     Median cost: {np.median(costs_pred_0):.4f}")
        
        if len(costs_pred_1) > 0:
            print(f"   Instances predicted as 1 (failed flip):")
            print(f"     Count: {len(costs_pred_1)}")
            print(f"     Mean cost: {costs_pred_1.mean():.4f}")
            print(f"     Median cost: {np.median(costs_pred_1):.4f}")
        
        # Show individual predictions if small number
        if len(predictions) <= 10:
            print(f"\n🔍 Individual Predictions:")
            for i, (pred, cost) in enumerate(zip(predictions, costs)):
                status = "✓ Flipped to 0" if pred == 0 else "✗ Still 1"
                print(f"   Instance {i}: Prediction={pred} ({status}), Cost={cost:.4f}")
        
    except Exception as e:
        print(f"\n❌ Error during prediction: {e}")
        import traceback
        traceback.print_exc()
    
    print(f"\n{'='*70}")


def main():
    parser = argparse.ArgumentParser(
        description="Reverse Engineering Query Tool for SOGAR Results",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic query
  python reverse_engineer_query.py -d attrition -s 42 -q "OverTime=1,EnvironmentSatisfaction_LTE_1=1"
  
  # Query with AND syntax
  python reverse_engineer_query.py -d attrition -s 42 -q "OverTime=1 AND JobRole_ResearchScientist=1"
  
  # Verbose output with sample instances
  python reverse_engineer_query.py -d attrition -s 42 -q "OverTime=1" --verbose
  
  # Custom classifier and result folder
  python reverse_engineer_query.py -d attrition -s 42 -q "OverTime=1" -c xgboost -r "00-D3-N7-L10-P50"
        """
    )
    
    parser.add_argument('-d', '--dataset', required=True,
                        help='Dataset name (e.g., attrition, compas)')
    parser.add_argument('-s', '--seed', type=int, required=True,
                        help='Random seed (e.g., 42)')
    parser.add_argument('-q', '--query', required=True,
                        help='Query conditions (e.g., "OverTime=1 AND EnvironmentSatisfaction_LTE_1=1")')
    parser.add_argument('-c', '--classifier', default='lightgbm',
                        help='Classifier name (default: lightgbm)')
    parser.add_argument('-v', '--verbose', action='store_true',
                        help='Show detailed output including sample instances')
    parser.add_argument('-a', '--action', type=int, default=None,
                        help='Action number to apply to matching instances (from actions.json)')
    parser.add_argument('--base-folder', default='/Volumes/T9_A/SOGAR/mycode/sogar',
                        help='Base SOGAR folder path')
    
    args = parser.parse_args()
    
    # Construct path to result folder
    base_path = Path(args.base_folder)
    dataset_path = base_path / args.dataset / args.classifier / f"seed_{args.seed}"
    
    if not dataset_path.exists():
        print(f"❌ Error: Dataset path not found: {dataset_path}")
        sys.exit(1)
    
    # Path to train_instances_predicted_0.csv (in seed folder, not result subfolder)
    csv_path = dataset_path / "train_instances_predicted_1.csv"
    
    if not csv_path.exists():
        print(f"❌ Error: File not found: {csv_path}")
        sys.exit(1)
    
    print(f"\n{'='*70}")
    print(f"🔧 REVERSE ENGINEERING QUERY TOOL")
    print(f"{'='*70}")
    print(f"\n📁 Configuration:")
    print(f"   Dataset: {args.dataset}")
    print(f"   Seed: {args.seed}")
    print(f"   Classifier: {args.classifier}")
    print(f"   CSV File: {csv_path.name}")
    print(f"   Full Path: {csv_path}")
    
    # Parse query
    conditions = parse_query(args.query)
    
    if not conditions:
        print(f"\n❌ Error: No valid conditions found in query")
        sys.exit(1)
    
    # Find matching instances
    matching_df = find_matching_instances(csv_path, conditions, verbose=args.verbose)
    
    if matching_df is None:
        sys.exit(1)
    
    # Display results
    display_results(matching_df, conditions, verbose=args.verbose)
    
    # Apply action if specified
    if args.action is not None:
        apply_action_to_matching_instances(matching_df, args.action, args.dataset, args.classifier, args.seed, args.base_folder)
    
    # Return count for scripting
    return len(matching_df)


if __name__ == "__main__":
    count = main()
    sys.exit(0)
