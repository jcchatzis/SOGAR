#!/usr/bin/env python3
"""
Query Tool for SOGAR Results
This script searches for instances matching specific query conditions in the 
train_instances_predicted_1.csv file (instances predicted as negative/needing recourse).
Usage:
    python query.py --dataset attrition --fold 1 --query "OverTime=1 AND EnvironmentSatisfaction_LTE_1=1 AND JobRole_ResearchScientist=1"
    Or with simplified syntax:
    python query.py -d attrition -f 1 -q "OverTime=1,EnvironmentSatisfaction_LTE_1=1,JobRole_ResearchScientist=1"
"""

import argparse
import os
import sys
import pandas as pd
import numpy as np
import json
import pickle
from pathlib import Path
from util import apply_action_to_instance_nonbinarized


def safe_model_predict(model, X_df):
    try:
        return model.predict(X_df)
    except Exception:
        X_np = X_df.to_numpy(dtype=np.float32, copy=False)
        return model.predict(X_np)


def print_prediction_exception(e):
    import traceback
    print(f"\n❌ Prediction error: {type(e).__name__}: {repr(e)}")
    traceback.print_exc()


def action_to_action_expr(action, actions_dict=None):
    action_type = action.get('type')

    if action_type == 'combination':
        parts = []
        for child_id in action.get('actions', []):
            if actions_dict is None:
                continue
            child = actions_dict.get(str(child_id))
            if child is None:
                continue
            child_expr = action_to_action_expr(child, actions_dict=actions_dict)
            if child_expr:
                parts.append(child_expr)
        return " AND ".join([p for p in parts if p])

    if action_type == 'relative':
        name = action.get('original_feature_name')
        step = action.get('step', 0)
        if name is None:
            return ''
        if step >= 0:
            return f"{name} +{step}"
        return f"{name} {step}"

    if action_type == 'atomic':
        name = action.get('original_feature_name')
        value = action.get('value')
        if name is None or value is None:
            return ''
        return f"{name} = {value}"

    if action_type == 'categorical':
        # In our datasets, categorical actions are represented as one-hot columns.
        # actions.json stores the target one-hot column in original_feature_name.
        name = action.get('original_feature_name')
        if name is None:
            return ''
        return f"{name} = 1"

    if action_type == 'categorical_from_to':
        # Prefer explicit from/to one-hot names if present.
        from_name = action.get('original_feature_name_from')
        to_name = action.get('original_feature_name_to')
        if from_name is not None and to_name is not None:
            return f"{from_name} = 0 AND {to_name} = 1"
        if to_name is not None:
            return f"{to_name} = 1"
        return ''

    return ''


def load_actions_dict(actions_path):
    try:
        with open(actions_path, 'r') as f:
            return json.load(f)
    except Exception:
        return None

def load_dataset_context(base_folder, dataset_name):
    context_path = Path(base_folder) / dataset_name / 'context.json'
    if not context_path.exists():
        return None
    try:
        with open(context_path, 'r') as f:
            return json.load(f)
    except Exception:
        return None


def build_onehot_sibling_map(feature_names, context):
    """Return dict: onehot_feature_name -> list of sibling indices (including itself)."""
    if not context:
        return {}
    feature_groups = context.get('feature_groups', {})
    name_to_idx = {name: i for i, name in enumerate(feature_names)}
    sibling_map = {}

    for _, group_info in feature_groups.items():
        if group_info.get('subtype') != 'categorical':
            continue
        descriptions = group_info.get('description', [])
        sibling_idxs = [name_to_idx[n] for n in descriptions if n in name_to_idx]
        if len(sibling_idxs) <= 1:
            continue
        for n in descriptions:
            if n in name_to_idx:
                sibling_map[n] = sibling_idxs

    return sibling_map

def parse_query(query_string):
    """
    Parse query string into list of conditions.
    Supports formats:
    - "feature1 = value1 AND feature2 = value2"  (with spaces around operators)
    - "feature1 = value1, feature2 = value2"
    - "feature1 <= value1 AND feature2 >= value2"  (comparison operators)
    - "YearsAtCurrentJob:>=4 = 0"  (feature names can contain operator chars)
    
    The parser uses spaces to identify where feature names end and operators begin.
    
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
        # Use spaces to identify operator boundaries
        # Split by spaces to find operator
        tokens = part.split()
        
        if len(tokens) < 3:
            print(f"⚠️  Warning: Skipping invalid condition '{part}' (expected format: 'feature operator value')")
            continue
        
        # Find the operator token (should be one of the comparison operators)
        operator = None
        operator_idx = None
        
        for i, token in enumerate(tokens):
            if token in ['<=', '>=', '!=', '==', '=', '<', '>']:
                operator = '=' if token == '==' else token  # Normalize == to =
                operator_idx = i
                break
        
        if operator is None:
            print(f"⚠️  Warning: Skipping invalid condition '{part}' (no operator found)")
            continue
        
        # Everything before operator is the feature name
        feature = ' '.join(tokens[:operator_idx])
        # Everything after operator is the value
        value = ' '.join(tokens[operator_idx + 1:])
        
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

def parse_action_expression(action_string):
    """
    Parse action expression string into list of (feature, operator, value) tuples.
    Supports formats:
    - "MonthlyIncome +1000 AND StockOptionLevel +1"
    - "MonthlyIncome +1000, StockOptionLevel +1"
    - "OverTime = 0" (set to specific value, with spaces around =)
    
    Uses spaces to identify operators to handle feature names with special characters
    like "YearsAtCurrentJob:>=4 = 1"
    
    Returns:
        list of tuples: [(feature_name, operator, value), ...]
        where operator is one of: '+', '-', '=' (relative increase, decrease, or set)
    """
    actions = []
    # Replace AND with comma for uniform parsing
    action_string = action_string.replace(" AND ", ",").replace(" and ", ",")
    # Split by comma
    parts = [p.strip() for p in action_string.split(",")]
    
    for part in parts:
        part = part.strip()
        if not part:
            continue

        # Check for relative operators with space: "Feature +100" or "Feature -100"
        if ' +' in part:
            idx = part.rfind(' +')
            feature = part[:idx].strip()
            operator = '+'
            value = part[idx+2:].strip()
        elif ' -' in part:
            idx = part.rfind(' -')
            feature = part[:idx].strip()
            operator = '-'
            value = part[idx+2:].strip()
        elif ' = ' in part:
            # Use space-delimited = to handle feature names with special chars
            idx = part.rfind(' = ')
            feature = part[:idx].strip()
            operator = '='
            value = part[idx+3:].strip()
        else:
            continue
        # Convert value to number
        try:
            value = int(value)
        except ValueError:
            try:
                value = float(value)
            except ValueError:
                continue
        actions.append((feature, operator, value))
    return actions

def load_actions(actions_file):
    """Load actions from actions.json"""
    with open(actions_file, 'r') as f:
        actions_dict = json.load(f)
    # Convert to list sorted by action index
    actions = []
    for idx in sorted(actions_dict.keys(), key=int):
        actions.append(actions_dict[idx])
    return actions, actions_dict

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

def find_matching_instances(csv_path, conditions):
    """
    Find instances in CSV that match all specified conditions.
    Args:
        csv_path: Path to train_instances_predicted_1.csv
        conditions: List of (feature_name, value) tuples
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

    print(f"   Instances: {len(df)}")
    print(f"   Features: {len(df.columns) - 1}")  # Exclude target column
    
    # Start with all instances
    matching_df = df.copy()
    
    print(f"\n🔍  Applying Conditions:")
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

def apply_action_expression_to_instances(matching_df, action_expr, dataset_name, classifier, fold, base_folder, cost_method='MPS'):
    """
    Apply action expression directly to matching instances without using actions.json.
    Args:
        matching_df: DataFrame of matching instances
        action_expr: Action expression string (e.g., "MonthlyIncome +1000 AND StockOptionLevel +1")
        dataset_name: Dataset name
        classifier: Classifier name
        fold: Fold number
        base_folder: Base SOGAR folder path
    """
    from util import CDF, apply_action, apply_action_to_instance_nonbinarized
    
    print(f"\n{'='*70}")
    print(f"🎬 ACTION EXPRESSION APPLICATION")
    print(f"{'='*70}")

    # Parse action expression
    action_parts = parse_action_expression(action_expr)
    if not action_parts:
        print(f"\n❌ Error: No valid actions found in expression")
        print(f"   Expected formats (spaces matter):")
        print(f"   - 'Feature + 1' or 'Feature - 1'")
        print(f"   - 'Feature = 1'")
        print(f"   - join with 'AND'")
        print(f"\n{'='*70}")
        return

    print(f"\n🎯 Parsed Actions:")
    for feature, operator, value in action_parts:
        if operator == '+':
            print(f"   - {feature}: increase by {value}")
        elif operator == '-':
            print(f"   - {feature}: decrease by {value}")
        else:
            print(f"   - {feature}: set to {value}")

    target_col = matching_df.columns[-1]

    base_path = Path(base_folder)
    fold_dir = base_path / dataset_name / classifier / f"f{fold}"
    concatenated_file = fold_dir / 'concatenated_instances.csv'

    feature_names = None
    if concatenated_file.exists():
        try:
            concat_df = pd.read_csv(concatenated_file)
            concat_target_col = concat_df.columns[-1]
            feature_names = [c for c in concat_df.columns if c != concat_target_col]
        except Exception:
            feature_names = None

    if feature_names is None:
        feature_names = [c for c in matching_df.columns if c != target_col]

    # Load dataset context to enforce one-hot categorical consistency
    context = load_dataset_context(base_folder, dataset_name)
    onehot_sibling_map = build_onehot_sibling_map(feature_names, context)

    # Validate features exist
    missing_features = [feature for feature, _, _ in action_parts if feature not in feature_names]
    if missing_features:
        print(f"\n❌ Error: Features not found in dataset: {missing_features}")
        print(f"   Available features (first 20): {feature_names[:20]}")
        print(f"\n{'='*70}")
        return

    # Load model for prediction
    model_file = fold_dir / 'trained_model.pkl'

    model = None
    if model_file.exists():
        try:
            with open(model_file, 'rb') as f:
                model = pickle.load(f)
            print(f"\n📂 Loaded model: {model_file.name}")
        except Exception as e:
            print(f"\n⚠️  Could not load model: {e}")
    else:
        print(f"\n⚠️  Model file not found: {model_file}")

    # Prefer value-level cache (same cost engine used by -a)
    value_cdf_cache = None
    value_cdf_cache_file = fold_dir / 'value_cdf_cache.json'
    if value_cdf_cache_file.exists():
        try:
            value_cdf_cache = load_value_cdf_cache(str(value_cdf_cache_file))
        except Exception as e:
            print(f"\n⚠️  Could not load value_cdf_cache.json (falling back to CDF): {e}")
            value_cdf_cache = None

    interpolation_cache = {}
    if value_cdf_cache is not None:
        try:
            from scipy.interpolate import interp1d

            for group_name, cache_entry in value_cdf_cache.items():
                subtype = cache_entry.get('subtype')
                grid = cache_entry.get('grid')
                l_buff = 1e-6
                r_buff = 1e-6
                if subtype == 'ordered' and grid is not None:
                    cdf_lookup = cache_entry.get('cdf_lookup', {})

                    sorted_keys = sorted(cdf_lookup.keys(), key=lambda x: float(x))
                    x_vals = np.array([float(k) for k in sorted_keys])
                    y_vals = np.array([cdf_lookup[k] for k in sorted_keys])

                    if len(x_vals) >= 2:
                        interpolation_cache[group_name] = interp1d(
                            x_vals, y_vals, kind='linear',
                            bounds_error=False, fill_value=(l_buff, 1.0 - r_buff)
                        )
        except ImportError:
            pass

    # Fallback CDF engine (older path)
    cdf = None
    if value_cdf_cache is None:
        try:
            cdf = CDF(dataset_name, classifier, fold)
        except Exception as e:
            print(f"\n⚠️  Could not load CDF (costs will be 0 unless fallback applies): {e}")

    print(f"\n💰 Applying Action to {len(matching_df)} Matching Instances:")
    print(f"{'='*70}")

    # Apply actions to each instance and calculate costs
    modified_instances = []
    costs = []

    for _, row in matching_df.iterrows():
        # Get feature values (exclude target)
        if target_col in row.index:
            instance = row.drop(target_col).values.copy()
        else:
            instance = row.values.copy()

        instance_cost = 0.0

        for feature, operator, value in action_parts:
            feat_idx = feature_names.index(feature)

            # If setting a one-hot categorical column to 1, clear siblings to 0 first.
            if operator == '=' and value == 1 and feature in onehot_sibling_map:
                for sib_idx in onehot_sibling_map[feature]:
                    instance[sib_idx] = 0

            if operator in ['+', '-']:
                step = value if operator == '+' else -value
                action = {
                    'type': 'relative',
                    'original_feature': feat_idx,
                    'original_feature_name': feature,
                    'step': step,
                }
            else:
                action = {
                    'type': 'atomic',
                    'original_feature': feat_idx,
                    'original_feature_name': feature,
                    'value': value,
                }

            if value_cdf_cache is not None:
                try:
                    instance, cost = apply_action_to_instance_nonbinarized(
                        instance,
                        action,
                        value_cdf_cache=value_cdf_cache,
                        method=cost_method,
                        interpolation_cache=interpolation_cache,
                    )
                    instance_cost = max(instance_cost, float(cost))
                    continue
                except Exception:
                    pass

            if cdf is not None:
                try:
                    instance, cost = apply_action(instance, action, cdf, method=cost_method)
                    instance_cost = max(instance_cost, float(cost))
                    continue
                except Exception:
                    pass

            # Fallback: apply without cost
            if operator == '+':
                instance[feat_idx] = instance[feat_idx] + value
            elif operator == '-':
                instance[feat_idx] = instance[feat_idx] - value
            else:
                instance[feat_idx] = value

        modified_instances.append(instance)
        costs.append(instance_cost)

    costs_array = np.asarray(costs, dtype=float)

    print(f"\n📊 Cost Statistics ({cost_method}):")
    print(f"   Total instances: {len(costs_array)}")
    print(f"   Mean cost: {float(costs_array.mean()) if costs_array.size else 0.0:.4f}")
    print(f"   Median cost: {float(np.median(costs_array)) if costs_array.size else 0.0:.4f}")
    print(f"   Min cost: {float(costs_array.min()) if costs_array.size else 0.0:.4f}")
    print(f"   Max cost: {float(costs_array.max()) if costs_array.size else 0.0:.4f}")
    print(f"   Std dev: {float(costs_array.std()) if costs_array.size else 0.0:.4f}")

    if model is not None:
        print(f"\n🔮 PREDICTION ON MODIFIED INSTANCES")
        print(f"{'='*70}")

        modified_df = pd.DataFrame(modified_instances, columns=feature_names)
        try:
            predictions = safe_model_predict(model, modified_df)
            pred_0 = int(np.sum(predictions == 0))
            pred_1 = int(np.sum(predictions == 1))
            print(f"\n📊 Prediction Results:")
            print(f"   Predicted as 0 (flipped): {pred_0} ({(100.0*pred_0/len(predictions) if len(predictions) else 0.0):.1f}%)")
            print(f"   Predicted as 1 (not flipped): {pred_1} ({(100.0*pred_1/len(predictions) if len(predictions) else 0.0):.1f}%)")

            unflip_rate = (pred_1 / len(predictions)) if len(predictions) else 0.0
            mean_cost = float(costs_array.mean()) if costs_array.size else 0.0

            print(f"\n📊  Results:")
            print(f"   Unflip rate : {unflip_rate:.4f} ({pred_1}/{len(predictions)})")
            print(f"   Mean Cost   : {mean_cost:.4f}")
        except Exception as e:
            print_prediction_exception(e)

    print(f"\n{'='*70}")
    return


def predict_on_globe_counterfactuals(matching_df, globe_xcf_path, dataset_name, classifier, fold, base_folder, feature_values_path=None):
    print(f"\n{'='*70}")
    print(f"🌍  GLOBE COUNTERFACTUAL VERIFICATION")
    print(f"{'='*70}")

    base_path = Path(base_folder)
    fold_dir = base_path / dataset_name / classifier / f"f{fold}"
    model_file = fold_dir / 'trained_model.pkl'
    if not model_file.exists():
        print(f"\n❌ Error: Model file not found: {model_file}")
        print(f"\n{'='*70}")
        return

    try:
        with open(model_file, 'rb') as f:
            model = pickle.load(f)
        print(f"\n📂 Loaded model: {model_file.name}")
    except Exception as e:
        print(f"\n❌ Error loading model: {e}")
        print(f"\n{'='*70}")
        return

    try:
        x_cf = np.load(globe_xcf_path)
        print(f"\n📂 Loaded GLOBE x_cf: {Path(globe_xcf_path).name}")
    except Exception as e:
        print(f"\n❌ Error loading x_cf.npy: {e}")
        print(f"\n{'='*70}")
        return

    n_match = len(matching_df)
    if x_cf.shape[0] != n_match:
        print(f"\n❌ Error: x_cf rows ({x_cf.shape[0]}) != matching instances ({n_match})")
        print(f"   This usually means the x_cf export was created for a different subgroup/query.")
        print(f"\n{'='*70}")
        return

    target_col = matching_df.columns[-1]
    dataset_feature_names = [c for c in matching_df.columns if c != target_col]

    if feature_values_path is not None:
        try:
            with open(feature_values_path, 'r') as f:
                globe_feature_names = json.load(f)
        except Exception as e:
            print(f"\n❌ Error reading feature_values.json: {e}")
            print(f"\n{'='*70}")
            return
    else:
        globe_feature_names = dataset_feature_names

    if len(globe_feature_names) != x_cf.shape[1]:
        print(f"\n❌ Error: feature_values has {len(globe_feature_names)} features but x_cf has {x_cf.shape[1]} columns")
        print(f"\n{'='*70}")
        return

    if dataset_feature_names != globe_feature_names:
        print(f"\n⚠️  Warning: Dataset feature order differs from GLOBE feature_values order.")
        print(f"   Using feature_values.json order to build the counterfactual DataFrame.")

    try:
        from util import CDF

        baseline_df = matching_df[dataset_feature_names]
        baseline_pred = safe_model_predict(model, baseline_df)

        cf_df = pd.DataFrame(x_cf, columns=globe_feature_names)
        cf_pred = safe_model_predict(model, cf_df)

        context = load_dataset_context(base_folder, dataset_name)
        onehot_sibling_map = build_onehot_sibling_map(globe_feature_names, context)
        cdf = CDF(dataset_name, classifier, fold)

        per_instance_costs = []
        baseline_values = baseline_df.to_numpy(copy=False)
        cf_values = cf_df.to_numpy(copy=False)

        for i in range(n_match):
            instance_cost = 0.0
            for j, fname in enumerate(globe_feature_names):
                cur = baseline_values[i, j]
                tgt = cf_values[i, j]
                if cur == tgt:
                    continue

                if fname in onehot_sibling_map:
                    if cur == 1 and tgt == 0:
                        continue
                    if cur == 0 and tgt == 1:
                        try:
                            feat_cost, _ = cdf.mps(fname, cur, tgt)
                            instance_cost = max(instance_cost, float(feat_cost))
                        except Exception:
                            pass
                    continue

                try:
                    feat_cost, _ = cdf.mps(fname, cur, tgt)
                    instance_cost = max(instance_cost, float(feat_cost))
                except Exception:
                    pass

            per_instance_costs.append(instance_cost)

        costs_array = np.asarray(per_instance_costs, dtype=float)

        baseline_pred_1 = int(np.sum(baseline_pred == 1))
        baseline_pred_0 = int(np.sum(baseline_pred == 0))
        cf_pred_1 = int(np.sum(cf_pred == 1))
        cf_pred_0 = int(np.sum(cf_pred == 0))

        print(f"\n📊 Prediction Results (on originally matched instances):")
        print(f"   Baseline predicted 1: {baseline_pred_1} ({baseline_pred_1/len(baseline_pred)*100:.1f}%)")
        print(f"   Baseline predicted 0: {baseline_pred_0} ({baseline_pred_0/len(baseline_pred)*100:.1f}%)")
        print(f"   Counterfactual predicted 0 (flipped): {cf_pred_0} ({cf_pred_0/len(cf_pred)*100:.1f}%)")
        print(f"   Counterfactual predicted 1 (not flipped): {cf_pred_1} ({cf_pred_1/len(cf_pred)*100:.1f}%)")

        if costs_array.size > 0:
            print(f"\n💰 MPS(CDF) Cost on GLOBE counterfactuals (max-per-feature):")
            print(f"   Mean cost: {float(costs_array.mean()):.4f}")
            print(f"   Median cost: {float(np.median(costs_array)):.4f}")
            print(f"   Min cost: {float(costs_array.min()):.4f}")
            print(f"   Max cost: {float(costs_array.max()):.4f}")
    except Exception as e:
        print_prediction_exception(e)

    print(f"\n{'='*70}")
    return

def apply_action_to_matching_instances(matching_df, action_id, dataset_name, classifier, fold, base_folder, cost_method='MPS'):
    """
    Apply specified action to all matching instances and display costs.
    Args:
        matching_df: DataFrame of matching instances
        action_id: Action number from actions.json
        dataset_name: Dataset name
        classifier: Classifier name
        fold: Fold number (1, 2, ...)
        base_folder: Base SOGAR folder path
    """
    print(f"\n{'='*70}")
    print(f"🎬  APPLY ACTION")
    print(f"{'='*70}")
    
    # Setup paths
    base_path = Path(base_folder)
    dataset_dir = base_path / dataset_name
    fold_dir = base_path / dataset_name / classifier / f"f{fold}"
    
    actions_file = dataset_dir / 'actions.json'
    context_file = dataset_dir / 'context.json'
    value_cdf_cache_file = fold_dir / 'value_cdf_cache.json'
    concatenated_file = fold_dir / 'concatenated_instances.csv'
    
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
        with open(str(context_file), 'r') as f:
            context = json.load(f)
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
    print(f"   Name: {action.get('name', action.get('description', 'N/A'))}")
    
    # If combination action, show component actions
    if action.get('type') == 'combination':
        component_action_ids = action.get('actions', [])
        print(f"   Component actions ({len(component_action_ids)}):")
        for comp_id in component_action_ids:
            if str(comp_id) in actions_dict:
                comp_action = actions_dict[str(comp_id)]
                comp_name = comp_action.get('name', comp_action.get('description', 'N/A'))
                print(f"     • Action {comp_id}: {comp_name}")

    # Build categorical index-to-name mapping
    categorical_idx_to_name = {}
    if value_cdf_cache:
        for fname, cache_entry in value_cdf_cache.items():
            if cache_entry.get('subtype') == 'categorical':
                original_idx = cache_entry.get('original_feature')
                if original_idx is not None:
                    categorical_idx_to_name[original_idx] = fname
    
    print(f"\n💰  Applying Action to {len(matching_df)} Matching Instances:")
    print(f"{'='*70}")
    
    # Apply action to each matching instance
    costs = []
    modified_instances = []

    interpolation_cache = {}
    try:
        from scipy.interpolate import interp1d

        for group_name, cache_entry in value_cdf_cache.items():
            subtype = cache_entry.get('subtype')
            grid = cache_entry.get('grid')
            l_buff = 1e-6
            r_buff = 1e-6
            # Create interpolation for ordered features with grids
            if subtype == 'ordered' and grid is not None:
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
        if target_col in row.index:
            instance_features = row.drop(target_col).values
        else:
            instance_features = row.values
        
        # Apply action (get component costs for first instance if combination)
        try:
            if action.get('type') == 'combination':
                component_action_ids = action.get('actions', [])
                cost_aggregation = action.get('cost_aggregation', 'max')
                component_costs = []
                comp_costs = {}
                modified_features = instance_features.copy()
                for component_action_id in component_action_ids:
                    component_action_id = str(component_action_id)
                    if component_action_id not in actions_dict:
                        continue
                    component_action = actions_dict[component_action_id]
                    modified_features, component_cost = apply_action_to_instance_nonbinarized(
                        modified_features,
                        component_action,
                        value_cdf_cache=value_cdf_cache,
                        method=cost_method,
                        interpolation_cache=interpolation_cache,
                    )
                    component_costs.append(component_cost)
                    comp_costs[component_action_id] = component_cost

                if cost_aggregation == 'sum':
                    cost = sum(component_costs)
                else:
                    cost = max(component_costs) if component_costs else 0.0

                if i == 0:
                    first_instance_component_costs = comp_costs
            else:
                modified_features, cost = apply_action_to_instance_nonbinarized(
                    instance_features,
                    action,
                    value_cdf_cache=value_cdf_cache,
                    method=cost_method,
                    interpolation_cache=interpolation_cache,
                )
            costs.append(cost)
            modified_instances.append(modified_features)
        except Exception as e:
            print(f"  ⚠️  Error applying action to instance {idx}: {e}")
            costs.append(0.0)
            modified_instances.append(instance_features)
    
    # Display cost statistics
    costs_array = np.array(costs)
    
    print(f"\n📊  Cost Statistics:")
    print(f"   Total instances : {len(costs)}")
    print(f"   Mean cost       : {costs_array.mean():.4f}")
    print(f"   Median cost     : {np.median(costs_array):.4f}")
    print(f"   Min cost        : {costs_array.min():.4f}")
    print(f"   Max cost        : {costs_array.max():.4f}")
    print(f"   Std dev         : {costs_array.std():.4f}")

    # Load trained model
    model_file = fold_dir / 'trained_model.pkl'
    if not model_file.exists():
        print(f"\n⚠️  Warning: Model file not found: {model_file}")
        print(f"   Skipping prediction step")
        print(f"\n{'='*70}")
        return
    
    try:
        print(f"\n📂  Loading trained model...")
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
        predictions = model.predict(modified_df)
        # Count predictions
        pred_1_count = np.sum(predictions == 1)
        
        unflip_rate = pred_1_count / len(predictions)
        mean_cost = costs_array.sum() / len(costs_array)
        
        print(f"\n📊  Results:")
        print(f"   Unflip rate : {unflip_rate:.4f} ({pred_1_count}/{len(predictions)})")
        print(f"   Mean Cost   : {mean_cost:.4f}")
        
    except Exception as e:
        print(f"\n❌ Error during prediction: {e}")
        import traceback
        traceback.print_exc()
    
    print(f"\n{'='*70}")

def main():
    parser = argparse.ArgumentParser(
        description="Query Tool for SOGAR Results",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic query
  python query.py -d attrition -f 1 -q "OverTime=1,EnvironmentSatisfaction_LTE_1=1"
  
  # Query with AND syntax
  python query.py -d attrition -f 1 -q "OverTime=1 AND JobRole_ResearchScientist=1"
  
  # Custom classifier and result folder
  python query.py -d attrition -f 1 -q "OverTime=1" -c xgboost
        """
    )
    
    parser.add_argument('-d', '--dataset', required=True,
                        help='Dataset name (e.g., attrition, compas)')
    parser.add_argument('-f', '--fold', type=int, required=True,
                        help='Fold number (e.g., 1, 2, ...)')
    parser.add_argument('-q', '--query', required=True,
                        help='Query conditions (e.g., "OverTime=1 AND EnvironmentSatisfaction_LTE_1=1")')
    parser.add_argument('-c', '--classifier', default='lightgbm',
                        help='Classifier name (default: lightgbm)')
    parser.add_argument('-a', '--action', type=int, default=None,
                        help='Action number to apply to matching instances (from actions.json)')
    parser.add_argument('-e', '--action-expr', type=str, default=None,
                        help='Action expression (e.g., "MonthlyIncome +1000 AND StockOptionLevel +1")')
    parser.add_argument('--print-action-expr', type=int, default=None,
                        help='Print the query.py-compatible action expression for this action id (from actions.json)')
    parser.add_argument('--globe-xcf', type=str, default=None,
                        help='Path to GLOBE exported x_cf.npy to verify flips exactly (bypasses -a/-e)')
    parser.add_argument('--globe-feature-values', type=str, default=None,
                        help='Path to GLOBE exported feature_values.json (recommended with --globe-xcf)')
    parser.add_argument('--base-folder', default='sogar',
                        help='Base SOGAR folder path')
    parser.add_argument('--cost-method', default='MPS', choices=['MPS', 'TLPS'],
                        help='Cost method to use for cost calculation (default: MPS)')
    
    args = parser.parse_args()
    
    # Construct path to result folder
    base_path = Path(args.base_folder)
    dataset_path = base_path / args.dataset / args.classifier / f"f{args.fold}"
    
    if not dataset_path.exists():
        print(f"❌ Error: Dataset path not found: {dataset_path}")
        sys.exit(1)
    
    # Path to train_instances_predicted_1.csv (in fold folder)
    csv_path = dataset_path / "train_instances_predicted_1.csv"
    
    if not csv_path.exists():
        print(f"❌ Error: File not found: {csv_path}")
        sys.exit(1)
    
    print(f"\n{'='*70}")
    print(f"🔧  QUERY TOOL")
    print(f"{'='*70}")
    print(f"\n📁 Configuration:")
    print(f"   Dataset: {args.dataset}")
    print(f"   Fold: {args.fold}")
    print(f"   Classifier: {args.classifier}")
    print(f"   CSV File: {csv_path.name}")
    
    # Parse query
    conditions = parse_query(args.query)
    if not conditions:
        print(f"\n❌ Error: No valid conditions found in query")
        sys.exit(1)
    # Find matching instances
    matching_df = find_matching_instances(csv_path, conditions)
    if matching_df is None:
        sys.exit(1)
    # Display results
    print(f"\n✅ Matching Instances Found: {len(matching_df)}")

    if args.print_action_expr is not None:
        actions_file = (Path(args.base_folder) / args.dataset / 'actions.json')
        actions_dict = load_actions_dict(actions_file)
        if actions_dict is None:
            print(f"\n❌ Error: Could not load actions.json: {actions_file}")
            return len(matching_df)
        action_obj = actions_dict.get(str(args.print_action_expr))
        if action_obj is None:
            print(f"\n❌ Error: Action id not found in actions.json: {args.print_action_expr}")
            return len(matching_df)
        expr = action_to_action_expr(action_obj, actions_dict=actions_dict)
        print(f"\n🧾 Action {args.print_action_expr} as -e expression:")
        print(expr)
        return len(matching_df)
    if args.globe_xcf is not None:
        predict_on_globe_counterfactuals(
            matching_df,
            args.globe_xcf,
            args.dataset,
            args.classifier,
            args.fold,
            args.base_folder,
            feature_values_path=args.globe_feature_values,
        )
    else:
        if args.action is not None:
            apply_action_to_matching_instances(matching_df, args.action, args.dataset, args.classifier, args.fold, args.base_folder, cost_method=args.cost_method)
        elif args.action_expr is not None:
            apply_action_expression_to_instances(matching_df, args.action_expr, args.dataset, args.classifier, args.fold, args.base_folder, cost_method=args.cost_method)
    
    # Return count for scripting
    return len(matching_df)

if __name__ == "__main__":
    count = main()
    sys.exit(0)
