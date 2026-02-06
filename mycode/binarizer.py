import datetime
import pandas as pd
import numpy as np
import os
import json
import re
import argparse
from collections import defaultdict

sogar_dir = 'sogar'

_ALL_PREP_METADATA = None

def load_all_preparation_metadata():
    global _ALL_PREP_METADATA
    if _ALL_PREP_METADATA is not None:
        return _ALL_PREP_METADATA
    metadata_file = os.path.join(os.path.dirname(__file__), 'metadata', 'metadata.json')
    with open(metadata_file, 'r') as f:
        _ALL_PREP_METADATA = json.load(f)
    if not isinstance(_ALL_PREP_METADATA, dict):
        raise ValueError(f"Invalid combined preparation metadata format in {metadata_file}")
    return _ALL_PREP_METADATA

def get_dataset_preparation_metadata(dataset_name):
    all_meta = load_all_preparation_metadata()
    entry = all_meta.get(dataset_name)
    if not isinstance(entry, dict):
        return None

    features = entry.get('features') or {}
    if not isinstance(features, dict):
        features = {}

    metadata = {
        'atomic_features': features.get('atomic') or entry.get('atomic_features') or [],
        'integer_features': features.get('integer') or entry.get('integer_features') or [],
        'continuous_features': features.get('continuous') or entry.get('continuous_features') or [],
        'categorical_features': features.get('categorical') or entry.get('categorical_features') or [],
        'categorical_groups': features.get('categorical_groups') or entry.get('categorical_groups') or {},
        'immutable': features.get('immutable') or entry.get('immutable') or [],
        'bins': features.get('bins') or entry.get('bins') or {},
        'increase': features.get('increase') or entry.get('increase') or [],
        'decrease': features.get('decrease') or entry.get('decrease') or [],
        'target': entry.get('target') or entry.get('target_name'),
    }
    return metadata

def get_dataset_preparation_entry(dataset_name):
    all_meta = load_all_preparation_metadata()
    entry = all_meta.get(dataset_name)
    return entry if isinstance(entry, dict) else None

def auto_configs_from_metadata(metadata):
    bins_cfg = metadata.get('bins') or {}
    bin_config = {}
    distribution_info = {}
    step_config = {}

    if isinstance(bins_cfg, dict):
        for feat_name, cfg in bins_cfg.items():
            if not isinstance(cfg, dict):
                continue
            n_bins = cfg.get('n_bins')
            if isinstance(n_bins, int) and n_bins >= 2:
                bin_config[feat_name] = n_bins
                distribution_info[feat_name] = 'interval'

            max_steps = cfg.get('max_steps')
            if isinstance(max_steps, int) and max_steps >= 1:
                step_size = cfg.get('step_size', 1)
                if not isinstance(step_size, int) or step_size < 1:
                    step_size = 1
                change_direction = get_change_direction_from_metadata(metadata, feat_name)
                step_config[feat_name] = {
                    'change': change_direction,
                    'max_steps': max_steps,
                    'step_size': step_size,
                }
    return bin_config, distribution_info, step_config

def _feature_schema_from_metadata(metadata, df, target_name):
    required_keys = [
        'atomic_features',
        'integer_features',
        'continuous_features',
        'categorical_features',
        'categorical_groups',
    ]
    atomic_features = set(metadata.get('atomic_features') or [])
    integer_features = set(metadata.get('integer_features') or [])
    continuous_features = set(metadata.get('continuous_features') or [])
    categorical_features = set(metadata.get('categorical_features') or [])
    categorical_groups_meta = metadata.get('categorical_groups') or {}
    feature_columns = [c for c in df.columns if c != target_name]
    feature_set = set(feature_columns)
    ordered_groups = {}
    categorical_groups = {}
    for group_name, values in categorical_groups_meta.items():
        if not isinstance(values, list):
            continue
        cols = [f"{group_name}:{v}" for v in values]
        cols = [c for c in cols if c in feature_set]
        if len(cols) <= 1:
            continue

        if cols and all(c in categorical_features for c in cols):
            categorical_groups[group_name] = cols
            continue

        has_comparison = any(re.search(r'[<>=]', c) for c in cols)
        has_mangled_pattern = any(re.search(r'_{2,}', c) for c in cols)
        if has_comparison or has_mangled_pattern:
            ordered_groups[group_name] = cols
        else:
            categorical_groups[group_name] = cols
    atomic_features = atomic_features & feature_set
    integer_features = integer_features & feature_set
    continuous_features = continuous_features & feature_set
    categorical_features = categorical_features & feature_set
    return {
        'atomic_features': atomic_features,
        'integer_features': integer_features,
        'continuous_features': continuous_features,
        'categorical_features': categorical_features,
        'ordered_groups': ordered_groups,
        'categorical_groups': categorical_groups,
        'feature_columns': feature_columns,
    }

def select_prepared_dataset():
    print("=" * 80)
    print("BINARIZER - SELECT PREPARED DATASET")
    print("=" * 80)
    print()
    
    prepared_datasets = []
    for item in os.listdir(sogar_dir):
        item_path = os.path.join(sogar_dir, item)
        if os.path.isdir(item_path):
            csv_file = os.path.join(item_path, f"{item}.csv")
            if os.path.exists(csv_file):
                prepared_datasets.append(item)
    if not prepared_datasets:
        print(f" No prepared datasets found in {sogar_dir}/")
        return None, None, None, None
    prepared_datasets.sort()
    print(" Available prepared datasets:")
    for i, dataset_name in enumerate(prepared_datasets, 1):
        csv_file = os.path.join(sogar_dir, dataset_name, f"{dataset_name}.csv")
        try:
            df = pd.read_csv(csv_file)
            rows, cols = df.shape
            metadata_str = ""
            metadata = get_dataset_preparation_metadata(dataset_name)
            if metadata:
                target_obj = metadata.get('target')
                if isinstance(target_obj, dict):
                    target_name = target_obj.get('name', 'unknown')
                else:
                    target_name = target_obj or metadata.get('target_name', 'unknown')
                metadata_str = f" [target: {target_name}]"
            print(f"  {i:2d}. {dataset_name:30s} ({rows:,} rows × {cols} columns){metadata_str}")
        except Exception as e:
            print(f"  {i:2d}. {dataset_name:30s} (Error: {e})")
    print()
    choice = input("Select dataset number (or 'q' to quit): ").strip()
    if choice.lower() == 'q':
        return None, None, None, None
    try:
        idx = int(choice) - 1
        if 0 <= idx < len(prepared_datasets):
            dataset_name = prepared_datasets[idx]
            output_dir = os.path.join(sogar_dir, dataset_name)
            csv_file = os.path.join(output_dir, f"{dataset_name}.csv")
            
            metadata = get_dataset_preparation_metadata(dataset_name)
            
            return dataset_name, csv_file, output_dir, metadata
        else:
            print(" Invalid selection")
            return None, None, None, None
    except:
        print(" Invalid input")
        return None, None, None, None

def analyze_features(df, schema=None, max_categorical_values=5):
    features = df.columns[:-1].tolist()  # Exclude target
    feature_info = {}
    for col in features:
        unique_vals = df[col].unique()
        n_unique = len(unique_vals)
        if schema is not None:
            if col in schema.get('atomic_features', set()):
                feature_info[col] = {
                    'type': 'atomic',
                    'subtype': 'binary',
                    'n_unique': n_unique
                }
                continue
            if col in schema.get('integer_features', set()):
                feature_info[col] = {
                    'type': 'ordered',
                    'subtype': 'integer',
                    'n_unique': n_unique,
                }
                continue
            if col in schema.get('continuous_features', set()):
                sorted_vals = sorted(unique_vals)
                feature_info[col] = {
                    'type': 'ordered',
                    'subtype': 'continuous',
                    'n_unique': n_unique,
                    'range': (float(sorted_vals[0]), float(sorted_vals[-1]))
                }
                continue
            if col in schema.get('categorical_features', set()):
                feature_info[col] = {
                    'type': 'atomic',
                    'subtype': 'binary',
                    'n_unique': n_unique
                }
                continue
        if n_unique == 2 and set(unique_vals).issubset({0, 1}):
            feature_info[col] = {
                'type': 'atomic',
                'subtype': 'binary',
                'n_unique': n_unique
            }
        elif pd.api.types.is_numeric_dtype(df[col]):
            sorted_vals = sorted(unique_vals)
            
            feature_info[col] = {
                'type': 'ordered',
                'subtype': 'continuous',
                'n_unique': n_unique,
                'range': (float(sorted_vals[0]), float(sorted_vals[-1]))
            }
        else:
            feature_info[col] = {
                'type': 'categorical',
                'subtype': 'string',
                'n_unique': n_unique
            }
    
    return feature_info

def detect_ordered_groups(df, feature_info):
    binary_cols = [col for col, info in feature_info.items() if info['type'] == 'atomic']
    prefix_groups = defaultdict(list)
    for col in binary_cols:
        match = re.match(r'^(.+?)[_:](.+)$', col)
        if match:
            prefix = match.group(1)
            suffix = match.group(2)
            prefix_groups[prefix].append(col)
    ordered_groups = {}
    for prefix, cols in prefix_groups.items():
        if len(cols) > 1:
            has_comparison = any(re.search(r'[<>=]', col) for col in cols)
            has_mangled_pattern = any(re.search(r'_{2,}', col) for col in cols)  # 2+ underscores
            if has_comparison or has_mangled_pattern:
                col_sum = df[cols].sum(axis=1)
                if (col_sum == 1).all() or (col_sum <= 1).all():
                    # Sort columns to maintain order
                    ordered_groups[prefix] = sorted(cols)
    return ordered_groups

def detect_categorical_groups(df, feature_info):
    binary_cols = [col for col, info in feature_info.items() if info['type'] == 'atomic']
    prefix_groups = defaultdict(list)
    for col in binary_cols:
        match = re.match(r'^(.+?)[_:](.+)$', col)
        if match:
            prefix = match.group(1)
            suffix = match.group(2)
            prefix_groups[prefix].append(col)
    categorical_groups = {}
    for prefix, cols in prefix_groups.items():
        if len(cols) > 1:  # Any group with 2+ columns
            has_comparison = any(re.search(r'[<>=]', col) for col in cols)
            has_mangled_pattern = any(re.search(r'_{2,}', col) for col in cols)  # 2+ underscores
            if has_comparison or has_mangled_pattern:
                continue  # Skip ordered groups
            col_sum = df[cols].sum(axis=1)
            if (col_sum == 1).all() or (col_sum <= 1).all():  # Exactly one or at most one
                categorical_groups[prefix] = cols
    return categorical_groups

def calculate_bins_for_feature(df, col, n_bins=5, min_bins=2, distribution_type=None):
    values = df[col].values
    col_min, col_max = values.min(), values.max()
    n_distinct = len(np.unique(values))
    
    if distribution_type in ['interval', 'skewed_custom']:
        if n_bins >= n_distinct:
            unique_vals = sorted(np.unique(values))
            bin_descriptions = []
            for val in unique_vals:
                threshold_val = int(val) if val == int(val) else round(val, 2)
                bin_descriptions.append(f"{col}_LTE_{threshold_val}")
            return bin_descriptions
        
        quantiles = np.linspace(0, 1, n_bins + 1)
        bin_edges = np.quantile(values, quantiles)
        bin_edges_unique = np.unique(bin_edges)
        
        if len(bin_edges_unique) < n_bins + 1:
            unique_vals = sorted(np.unique(values))
            if len(unique_vals) >= n_bins:
                indices = np.linspace(0, len(unique_vals) - 1, n_bins, dtype=int)
                selected_vals = [unique_vals[i] for i in indices]
                
                bin_descriptions = []
                for val in selected_vals:
                    threshold_val = int(val) if val == int(val) else round(val, 2)
                    bin_descriptions.append(f"{col}_LTE_{threshold_val}")
                return bin_descriptions

        bin_descriptions = []
        for i in range(1, len(bin_edges_unique)):  # Start from 1 to skip first edge
            threshold = bin_edges_unique[i]
            threshold_val = int(threshold) if threshold == int(threshold) else round(threshold, 2)
            bin_descriptions.append(f"{col}_LTE_{threshold_val}")
        
        return bin_descriptions

    if n_bins == n_distinct:
        unique_vals = sorted(np.unique(values))
        bin_descriptions = []
        for val in unique_vals:
            formatted_val = int(val) if val == int(val) else round(val, 2)
            bin_descriptions.append(f"{col}_{formatted_val}")
        return bin_descriptions
    
    value_counts = pd.Series(values).value_counts(normalize=True)
    max_freq = value_counts.iloc[0] if len(value_counts) > 0 else 0
    most_common_value = value_counts.index[0] if len(value_counts) > 0 else None
    
    if max_freq >= 0.95:
        # Convert to binary feature: 0 = dominant value, 1 = any other value
        dominant_val = int(most_common_value) if most_common_value == int(most_common_value) else round(most_common_value, 2)
        # Return single binary feature (will be handled specially in binarization)
        return [f"{col}_binary"]
    
    quantiles = np.linspace(0, 1, n_bins + 1)
    bin_edges = np.quantile(values, quantiles)
    bin_edges = np.unique(bin_edges)
    
    bin_descriptions = []
    for i in range(1, len(bin_edges)):  # Start from 1 to skip first edge
        threshold = bin_edges[i]
        threshold_val = int(threshold) if threshold == int(threshold) else round(threshold, 2)
        bin_descriptions.append(f"{col}_LTE_{threshold_val}")
    return bin_descriptions

def save_context_json(context, context_file):
    def format_json_compact_arrays(obj, indent=0, key_name=""):
        lines = []
        indent_str = "  " * indent
        if isinstance(obj, dict):
            lines.append("{")
            items = list(obj.items())
            for i, (key, value) in enumerate(items):
                comma = "," if i < len(items) - 1 else ""
                if isinstance(value, (list, dict)):
                    lines.append(f'{indent_str}  "{key}": {format_json_compact_arrays(value, indent + 1, key)}{comma}')
                else:
                    lines.append(f'{indent_str}  "{key}": {json.dumps(value)}{comma}')
            lines.append(f"{indent_str}}}")
            return "\n".join(lines)
        elif isinstance(obj, list):
            if key_name == "values" and obj and len(obj) > 0 and isinstance(obj[0], list):
                lines.append("[")
                for i, sub_array in enumerate(obj):
                    comma = "," if i < len(obj) - 1 else ""
                    lines.append(f"{indent_str}  {json.dumps(sub_array)}{comma}")
                lines.append(f"{indent_str}]")
                return "\n".join(lines)
            else:
                return json.dumps(obj)
        else:
            return json.dumps(obj)
    formatted_json = format_json_compact_arrays(context)
    with open(context_file, 'w') as f:
        f.write(formatted_json)

def restore_comparison_operators(col_name):
    if re.search(r'____', col_name):
        col_name = re.sub(r'^(.+?)_(\d+)____(\d+)$', r'\1:\2<=_<\3', col_name)
    elif re.search(r'___', col_name):
        col_name = re.sub(r'^(.+?)___(\d+)$', r'\1:>=\2', col_name)
    elif re.search(r'__', col_name):
        col_name = re.sub(r'^(.+?)__(\d+)$', r'\1:<\2', col_name)
    return col_name

def get_change_direction_from_metadata(metadata, feat_name):
    if not metadata:
        return 'both'
    def _norm(s):
        if s is None:
            return ''
        s = str(s).strip().lower()
        s = re.sub(r'[^a-z0-9]+', '', s)
        s = s.replace('current', 'curr')
        return s
    increase_only_raw = metadata.get('increase') or []
    decrease_only_raw = metadata.get('decrease') or []
    increase_only = {_norm(x) for x in increase_only_raw}
    decrease_only = {_norm(x) for x in decrease_only_raw}
    feat_key = _norm(feat_name)
    if feat_key in increase_only and feat_key in decrease_only:
        return 'both'
    if feat_key in increase_only:
        return 'increase'
    if feat_key in decrease_only:
        return 'decrease'
    return 'both'

def configure_step_changes(feat_name, feat_data, n_distinct, distribution_type='distinct', change_direction_override=None):
    print(f"\n  Configure step-based changes for {feat_name} :")
    # Get min and max values
    min_val = feat_data.min()
    max_val = feat_data.max()
    value_range = max_val - min_val
    if distribution_type == 'distinct':
        print(f"    Value range: {min_val} to {max_val} ({n_distinct} distinct values)")
    else:  # interval
        print(f"    Value range: {min_val} to {max_val} ({n_distinct} bins)")
    if change_direction_override is not None:
        change_direction = change_direction_override
    else:
        change_direction = 'both'

    max_possible_steps = n_distinct - 1
    while True:
        max_steps_input = input(f"    Enter max steps (default={max_possible_steps}): ").strip()
        if max_steps_input == '':
            max_steps = max_possible_steps
            break
        try:
            max_steps = int(max_steps_input)
            if max_steps < 1:
                print(f"       Max steps must be >= 1")
                continue
            break
        except ValueError:
            print(f"       Invalid input. Enter a number.")

    suggested_step_size = max(1, int(value_range / max_steps))
    print(f"    Step size :")
    print(f"      Value range: {min_val} to {max_val}")
    print(f"      Max steps : {max_steps}")
    print(f"      Suggested step_size: {suggested_step_size} (computed as range/{max_steps})")
    while True:
        step_size_input = input(f"    Enter step_size (default={suggested_step_size}): ").strip()
        if step_size_input == '':
            step_size = suggested_step_size
            break
        try:
            step_size = int(step_size_input)
            if step_size < 1:
                print(f"       Step size must be >= 1")
                continue
            break
        except ValueError:
            print(f"       Invalid input. Enter a number.")
    config = {
        'change': change_direction,
        'max_steps': max_steps,
        'step_size': step_size
    }
    print(f"  ✓ Step configuration: {change_direction}, max_steps={max_steps}, step_size={step_size}")
    return config

def select_bins_for_ordered_features(df, immutable_features=None, output_dir=None, dataset_name=None):
    if immutable_features is None:
        immutable_features = set()
    metadata = None
    if dataset_name and output_dir:
        metadata = get_dataset_preparation_metadata(dataset_name)

    step_config = {}  # {feature_name: {'change': 'both'|'increase'|'decrease', 'max_steps': int, 'step_size': int}}

    existing_context = None
    if output_dir and dataset_name:
        context_file = os.path.join(output_dir, 'context.json')
        if os.path.exists(context_file):
            try:
                with open(context_file, 'r') as f:
                    existing_context = json.load(f)
            except Exception as e:
                print(f"    Failed to load context.json: {e}")
                print("  Starting from scratch...")
                existing_context = None

    bin_config = {}
    distribution_info = {}
    if existing_context:
        # Extract from feature_groups
        if 'feature_groups' in existing_context:
            for group_name, group_data in existing_context['feature_groups'].items():
                if group_data.get('subtype') == 'ordered':
                    orig_feature_idx = group_data.get('original_feature')
                    if orig_feature_idx is not None and orig_feature_idx < len(df.columns):
                        orig_feature_name = df.columns[orig_feature_idx]

                        features_list = group_data.get('features', [])
                        n_bins = len(features_list)

                        dist_type = group_data.get('distribution', 'interval')
                        
                        bin_config[orig_feature_name] = n_bins
                        distribution_info[orig_feature_name] = dist_type

                        if 'change' in group_data and 'max_steps' in group_data:
                            step_config[orig_feature_name] = {
                                'change': group_data['change'],
                                'max_steps': group_data['max_steps'],
                                'step_size': group_data.get('step_size', 1)
                            }
    feature_cols = [col for col in df.columns if col != df.columns[-1]]

    if dataset_name and output_dir:
        if metadata:
            schema = _feature_schema_from_metadata(metadata, df, df.columns[-1])
            ordered_features = [
                col for col in feature_cols
                if col in schema['integer_features'] or col in schema['continuous_features']
            ]
        else:
            ordered_features = []
    else:
        ordered_features = []

    if not ordered_features:
        # Fallback (old inference) if metadata isn't available
        ordered_features = []
        for col in feature_cols:
            col_data = df[col]
            n_unique = col_data.nunique()
            if pd.api.types.is_numeric_dtype(col_data):
                if not (n_unique == 2 and set(col_data.unique()).issubset({0, 1})):
                    ordered_features.append(col)
    
    if not ordered_features:
        print("  No ordered features found. Using default bins.")
        return {}, {}, {}

    if not existing_context:
        print(" Analyzing features for automatic configuration...")
        bin_config = {}
        distribution_info = {}
        configured_indices = set()
        
        auto_configured = []
        for idx, feat_name in enumerate(ordered_features):
            feat_data = df[feat_name]
            n_distinct = feat_data.nunique()
            
            if n_distinct <= 2:
                bin_config[feat_name] = n_distinct
                distribution_info[feat_name] = 'distinct'
                configured_indices.add(idx)
                auto_configured.append((feat_name, n_distinct))

                if feat_name not in immutable_features:
                    min_val = feat_data.min()
                    max_val = feat_data.max()
                    value_range = max_val - min_val
                    max_steps = int(value_range / 1) if value_range > 0 else 1
                    change_direction = get_change_direction_from_metadata(metadata, feat_name)
                    step_config[feat_name] = {
                        'change': change_direction,
                        'max_steps': max_steps,
                        'step_size': 1  # Default value
                    }
        
        if auto_configured:
            print(f"\n Auto-configured {len(auto_configured)} features with ≤10 distinct values as distinct:")
            for feat_name, n_vals in auto_configured:
                step_info = ""
                if feat_name in step_config:
                    sc = step_config[feat_name]
                    step_info = f" [change={sc['change']}, max_steps={sc['max_steps']}, step_size={sc['step_size']}]"
                print(f"   - {feat_name}: {n_vals} bins (distinct distribution){step_info}")
    else:
        configured_indices = set()
        for idx, feat_name in enumerate(ordered_features):
            if feat_name in bin_config:
                configured_indices.add(idx)

    while True:
        remaining = len(ordered_features) - len(configured_indices)
        print(f"\n Configured: {len(configured_indices)}/{len(ordered_features)} features\n")
        
        for idx, feat_name in enumerate(ordered_features):
            feat_num = idx + 1
            
            immutable_marker = " [IMMUTABLE]" if feat_name in immutable_features else ""
            if feat_name in bin_config:
                dist_type = distribution_info.get(feat_name, 'interval')
                base_info = f"  {feat_num:3d}. {feat_name:35s} (bins: {bin_config[feat_name]:2d}){immutable_marker}"
                
                # Add step configuration info if available
                if feat_name in step_config:
                    step_info = step_config[feat_name]
                    step_display = f" [change={step_info['change']}, max_steps={step_info['max_steps']}, step_size={step_info['step_size']}]"
                    print(base_info + step_display)
                else:
                    print(base_info)
            else:
                print(f"  {feat_num:3d}. {feat_name:35s}{immutable_marker}")
        
        selection = input(f"\nSelect feature number (1-{len(ordered_features)}) or 'done': ").strip().lower()
        
        if selection == 'done':
            for idx, feat in enumerate(ordered_features):
                if idx not in configured_indices:
                    if feat not in bin_config:
                        bin_config[feat] = 5
                        distribution_info[feat] = 'distinct'

                    if feat not in immutable_features and feat not in step_config:
                        feat_data = df[feat]
                        min_val = feat_data.min()
                        max_val = feat_data.max()
                        value_range = max_val - min_val
                        max_steps = int(value_range / 1) if value_range > 0 else 1
                        change_direction = get_change_direction_from_metadata(metadata, feat)
                        step_config[feat] = {
                            'change': change_direction,
                            'max_steps': max_steps,
                            'step_size': 1  # Default value
                        }
            print(f"\n   Remaining {remaining} features will use defaults (or keep loaded context values)")
            break
        
        try:
            feat_idx = int(selection) - 1
            if feat_idx < 0 or feat_idx >= len(ordered_features):
                print(f"   Invalid selection. Choose 1-{len(ordered_features)}")
                continue
            
            feat_name = ordered_features[feat_idx]
            feat_data = df[feat_name]

            print(f"\n{'=' * 80}")
            print(f"Feature: {feat_name}")
            print(f"{'=' * 80}")
            
            n_distinct = feat_data.nunique()
            min_val = feat_data.min()
            max_val = feat_data.max()
            median_val = feat_data.median()

            is_integer = all(feat_data == feat_data.astype(int))
            values_type = "integer" if is_integer else "continuous"

            print(f"  Type     : {values_type}")
            print(f"  Distinct : {n_distinct}")
            print(f"  Min      : {min_val}")
            print(f"  Max      : {max_val}")
            print(f"  Median   : {median_val}")

            while True:
                n_bins_input = input(f"\n  Enter number of bins (2-{n_distinct}) or Enter to skip: ").strip()
                if n_bins_input == '':
                    if feat_name in bin_config:
                        dist_type = distribution_info.get(feat_name, 'interval')
                        msg = f"  ↩️  Kept {feat_name}: {bin_config[feat_name]} bins ({dist_type})"
                        if feat_name in step_config:
                            sc = step_config[feat_name]
                            msg += f" [change={sc['change']}, max_steps={sc['max_steps']}, step_size={sc['step_size']}]"
                        print(msg)
                        configured_indices.add(feat_idx)
                    else:
                        print(f"  ⏭️  Skipped {feat_name} (will use default 5 bins)")
                    break
                try:
                    n_bins = int(n_bins_input)
                    if n_bins < 2:
                        print(f"     Must be at least 2 bins")
                        continue
                    if n_bins > n_distinct:
                        print(f"     Cannot exceed {n_distinct} (number of distinct values)")
                        continue
                    bin_config[feat_name] = n_bins
                    distribution_info[feat_name] = 'interval'
                    configured_indices.add(feat_idx)
                    bin_descriptions = calculate_bins_for_feature(df, feat_name, n_bins=n_bins, distribution_type='interval')
                    print(f"  Binarized features:")
                    for desc in bin_descriptions:
                        print(f"    {desc}")

                    if feat_name not in immutable_features:
                        change_direction = get_change_direction_from_metadata(metadata, feat_name)
                        step_config[feat_name] = configure_step_changes(feat_name, feat_data, n_bins, 'interval', change_direction_override=change_direction)

                    break
                except ValueError:
                    print(f"     Invalid input. Enter a number.")
        
        except ValueError:
            print(f"   Invalid input. Enter a number or 'done'.")
    return bin_config, distribution_info, step_config

def create_context_json(df, output_dir, dataset_name, metadata=None, bin_config=None, immutable_features=None, step_config=None, distribution_info=None, target_name='target', Verbose=True):
    if bin_config is None:
        bin_config = {}
    if immutable_features is None:
        immutable_features = set()
    if step_config is None:
        step_config = {}
    if distribution_info is None:
        distribution_info = {}
    
    schema = _feature_schema_from_metadata(metadata, df, target_name)
    feature_info = analyze_features(df, schema=schema)
    
    context_file = os.path.join(output_dir, 'context.json')
    if os.path.exists(context_file):
        try:
            with open(context_file, 'r') as f:
                existing_context = json.load(f)
            
            if 'feature_groups' in existing_context:
                for group_name, group_data in existing_context['feature_groups'].items():
                    if group_name in feature_info:
                        if 'ranges' in group_data:
                            feature_info[group_name]['ranges'] = group_data['ranges']
                        if 'distribution' in group_data:
                            feature_info[group_name]['distribution'] = group_data['distribution']
                        if 'original_feature' in group_data:
                            feature_info[group_name]['original_feature'] = group_data['original_feature']
            
        except Exception as e:
            print(f"    Failed to load existing context: {e}")
    
    if distribution_info:
        for feat_name, dist_type in distribution_info.items():
            if feat_name in feature_info:
                feature_info[feat_name]['distribution'] = dist_type
                feature_info[feat_name]['original_feature'] = df.columns.get_loc(feat_name)
    
    ordered_groups = schema['ordered_groups']
    categorical_groups = schema['categorical_groups']

    for feat_name in ordered_groups.keys():
        if feat_name in feature_info and feature_info[feat_name].get('distribution') == 'interval':
            if feat_name in df.columns:
                n_bins = bin_config.get(feat_name, 5)
                col_data = df[feat_name]
                
                quantiles = np.linspace(0, 1, n_bins + 1)
                bin_edges = np.quantile(col_data.values, quantiles)
                bin_edges = np.unique(bin_edges)
                
                ranges = []
                for i in range(len(bin_edges) - 1):
                    min_val = bin_edges[i]
                    max_val = bin_edges[i + 1]
                    min_formatted = int(min_val) if min_val == int(min_val) else round(min_val, 2)
                    max_formatted = int(max_val) if max_val == int(max_val) else round(max_val, 2)
                    ranges.append([min_formatted, max_formatted])
                
                feature_info[feat_name]['ranges'] = ranges
    
    n_instances = len(df)
    n_original_features = len([col for col in df.columns if col != target_name])

    n_binary = 0
    n_integer = 0
    n_continuous = 0
    
    for col, info in feature_info.items():
        if info['type'] == 'atomic' and info.get('subtype') == 'binary':
            n_binary += 1
        elif info['type'] == 'ordered':
            col_data = df[col].dropna()
            if (col_data == col_data.astype(int)).all():
                n_integer += 1
            else:
                n_continuous += 1
        elif info['type'] == 'categorical':
            n_integer += 1  # Count as discrete
    
    context = {
        'feature_groups': {},
        'atomic_features': {},
        'description': f'{dataset_name} dataset for SOGAR actionable recourse',
        'date': datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'target': target_name,
        'n_instances': n_instances,
        'n_original_features': n_original_features,
        'n_features': 0,
        'n_binary': n_binary,
        'n_continuous': n_continuous,
        'n_integer': n_integer
    }
    
    grouped_columns = set()
    for group_name, cols in ordered_groups.items():
        grouped_columns.update(cols)
    for group_name, cols in categorical_groups.items():
        grouped_columns.update(cols)
    
    current_feature_idx = 0
    
    feature_columns = [col for col in df.columns if col != target_name]
    
    col_to_original_idx = {col: idx for idx, col in enumerate(feature_columns)}
    
    for col in feature_columns:
        info = feature_info.get(col)
        if not info:
            continue
        
        ordered_group_name = None
        for gname, gcols in ordered_groups.items():
            if col in gcols:
                ordered_group_name = gname
                break
        
        categorical_group_name = None
        for gname, gcols in categorical_groups.items():
            if col in gcols:
                categorical_group_name = gname
                break
        
        if ordered_group_name and ordered_group_name not in context['feature_groups']:
            cols = ordered_groups[ordered_group_name]
            restored_cols = [restore_comparison_operators(col) for col in cols]
            feature_indices = list(range(current_feature_idx, current_feature_idx + len(cols)))
            original_indices = [col_to_original_idx[c] for c in cols]
            
            context['feature_groups'][ordered_group_name] = {
                'type': 'group',
                'subtype': 'ordered',
                'features': feature_indices,
                'mutable': ordered_group_name not in immutable_features,
                'original_features': original_indices,  # Original feature indices from dataset
                'description': restored_cols  # Use restored names with <, <=, >= operators
            }
            current_feature_idx += len(cols)

        elif categorical_group_name and categorical_group_name not in context['feature_groups']:
            cols = categorical_groups[categorical_group_name]
            feature_indices = list(range(current_feature_idx, current_feature_idx + len(cols)))
            original_indices = [col_to_original_idx[c] for c in cols]
            
            context['feature_groups'][categorical_group_name] = {
                'type': 'group',
                'subtype': 'categorical',
                'values_type': 'binary',
                'features': feature_indices,
                'mutable': categorical_group_name not in immutable_features,
                'original_features': original_indices,  # Original feature indices from dataset
                'description': cols
            }
            current_feature_idx += len(cols)

        elif info['type'] == 'ordered' and col not in grouped_columns:
            feature_n_bins = bin_config.get(col, 5)
            distribution_type = distribution_info.get(col)
            bin_descriptions = calculate_bins_for_feature(df, col, feature_n_bins, distribution_type=distribution_type)
            
            col_data = df[col].dropna()
            n_distinct = col_data.nunique()
            
            def format_stat(value):
                if value == int(value):
                    return int(value)
                else:
                    return round(float(value), 4)
            
            stats = {
                'n_distinct': n_distinct,
                'mean': round(float(col_data.mean()), 4),
                'median': format_stat(col_data.median()),
                'std': round(float(col_data.std()), 4),
                'min': format_stat(col_data.min()),
                'max': format_stat(col_data.max())
            }

            distribution = distribution_info.get(col, "distinct" if feature_n_bins == n_distinct else "interval")
            
            values_type = "integer" if all(col_data == col_data.astype(int)) else "continuous"
            
            if len(bin_descriptions) == 1 and bin_descriptions[0].endswith('_binary'):
                value_counts = col_data.value_counts(normalize=True)
                most_common_value = value_counts.index[0]
                dominant_val = format_stat(most_common_value)
                dominant_freq = round(float(value_counts.iloc[0]), 4)
                
                context['atomic_features'][str(current_feature_idx)] = {
                    'type': 'atomic',
                    'values_type': 'binary',
                    'description': col,
                    'feature': current_feature_idx,  # Store the feature index
                    'mutable': col not in immutable_features,
                    'original_feature': col_to_original_idx[col],  # Original feature index from dataset
                    'binary_encoding': {
                        'dominant_value': dominant_val,
                        'meaning': f'0 = {dominant_val}, 1 = any other value'
                    },
                    'stats': {**stats, 'dominant_freq': dominant_freq}
                }
                current_feature_idx += 1
            else:
                feature_indices = list(range(current_feature_idx, current_feature_idx + len(bin_descriptions)))
                
                if distribution == "distinct":
                    distinct_values = []
                    for desc in bin_descriptions:
                        value_str = desc.split('_')[-1]
                        try:
                            if '.' in value_str:
                                distinct_values.append(float(value_str))
                            else:
                                distinct_values.append(int(value_str))
                        except ValueError:
                            distinct_values.append(value_str)
                    
                    context_entry = {
                        'type': 'group',
                        'subtype': 'ordered',
                        'distribution': distribution,
                        'values_type': values_type,
                        'features': feature_indices,
                        'mutable': col not in immutable_features,
                        'original_feature': col_to_original_idx[col],  # Original feature index from dataset
                        'description': bin_descriptions,
                        'values': distinct_values
                    }
                    
                    if col in step_config:
                        context_entry['change'] = step_config[col]['change']
                        context_entry['max_steps'] = step_config[col]['max_steps']
                        context_entry['step_size'] = step_config[col].get('step_size', 1)  # Default to 1
                    
                    context['feature_groups'][col] = context_entry
                else:
                    has_lte_format = any('_LTE_' in desc for desc in bin_descriptions)
                    if has_lte_format or distribution in ['interval', 'skewed_custom']:
                        context_entry = {
                            'type': 'group',
                            'subtype': 'ordered',
                            'distribution': distribution,
                            'values_type': values_type,
                            'features': list(range(current_feature_idx, current_feature_idx + len(bin_descriptions))),
                            'mutable': col not in immutable_features,
                            'original_feature': col_to_original_idx[col],
                            'description': bin_descriptions,
                            'stats': stats
                        }
                        
                        if col in step_config:
                            context_entry['change'] = step_config[col]['change']
                            context_entry['max_steps'] = step_config[col]['max_steps']
                            context_entry['step_size'] = step_config[col].get('step_size', 1)  # Default to 1
                        
                        context['feature_groups'][col] = context_entry
                        current_feature_idx += len(bin_descriptions)
                        continue  # Skip the pd.qcut binning logic below
                    
                    dist_type = distribution_info.get(col, 'interval')
                    is_skewed = dist_type in ['skewed_binary', 'skewed_custom']

                    value_counts_series = col_data.value_counts(normalize=True)
                    dominant_freq = value_counts_series.iloc[0] if len(value_counts_series) > 0 else 0
                    is_highly_skewed = dominant_freq > 0.70

                    if is_skewed or (is_highly_skewed and feature_n_bins == 2):
                        is_skewed = True
                        
                        dominant_value = value_counts_series.index[0]
                        dominant_freq = value_counts_series.iloc[0]
                        
                        if dominant_freq > 0.70 and feature_n_bins >= 2:
                            non_dominant = col_data[col_data != dominant_value]
                            
                            if len(non_dominant) > 0 and feature_n_bins == 2:
                                if dominant_value == col_data.min():
                                    bin_edges = [dominant_value, dominant_value + 0.5, col_data.max() + 0.5]
                                elif dominant_value == col_data.max():
                                    bin_edges = [col_data.min() - 0.5, dominant_value - 0.5, dominant_value]
                                else:
                                    bin_edges = [col_data.min() - 0.5, dominant_value + 0.5, col_data.max() + 0.5]
                            elif len(non_dominant) > 0 and feature_n_bins > 2:
                                non_dom_edges = pd.qcut(non_dominant, q=feature_n_bins-1, retbins=True, duplicates='drop')[1]
                                bin_edges = [col_data.min(), dominant_value] + list(non_dom_edges[1:])
                            else:
                                bin_edges = pd.qcut(col_data, q=feature_n_bins, retbins=True, duplicates='drop')[1]
                        else:
                            bin_edges = pd.qcut(col_data, q=feature_n_bins, retbins=True, duplicates='drop')[1]
                    else:
                        bin_edges = pd.qcut(col_data, q=feature_n_bins, retbins=True, duplicates='drop')[1]
                    
                    ranges = []
                    values_per_bin = []
                    updated_descriptions = []
                    
                    for i in range(len(bin_edges) - 1):
                        bin_start = bin_edges[i]
                        bin_end = bin_edges[i + 1]

                        if i == len(bin_edges) - 2:  # Last bin: [start, end]
                            mask = (col_data >= bin_start) & (col_data <= bin_end)
                        else:  # All other bins: [start, end)
                            mask = (col_data >= bin_start) & (col_data < bin_end)
                        
                        values_in_bin = sorted(col_data[mask].unique())
                        
                        if values_in_bin:
                            min_val = values_in_bin[0]
                            max_val = values_in_bin[-1]

                            min_formatted = int(min_val) if min_val == int(min_val) else round(min_val, 2)
                            max_formatted = int(max_val) if max_val == int(max_val) else round(max_val, 2)
                            
                            ranges.append([min_formatted, max_formatted])
                            values_per_bin.append([int(v) if v == int(v) else round(v, 2) for v in values_in_bin])

                            if is_skewed or len(bin_edges) <= 3:
                                updated_descriptions.append(f"{col}_{min_formatted}_{max_formatted}")
                            else:
                                updated_descriptions.append(f"{col}_LTE_{max_formatted}")
                    
                    context_entry = {
                        'type': 'group',
                        'subtype': 'ordered',
                        'distribution': distribution,
                        'values_type': values_type,
                        'features': feature_indices,
                        'mutable': col not in immutable_features,
                        'original_feature': col_to_original_idx[col],  # Original feature index from dataset
                        'description': updated_descriptions,
                        'ranges': ranges,  # [[min_actual, max_actual], ...] - actual min/max values in each bin
                        'values': values_per_bin,  # [[val1, val2, ...], ...] - all actual values in each bin
                        'stats': stats
                    }
                    
                    if col in step_config:
                        context_entry['change'] = step_config[col]['change']
                        context_entry['max_steps'] = step_config[col]['max_steps']
                        context_entry['step_size'] = step_config[col].get('step_size', 1)  # Default to 1
                    
                    context['feature_groups'][col] = context_entry
                
                current_feature_idx += len(bin_descriptions)

        elif info['type'] == 'categorical' and col not in grouped_columns:
            unique_vals = sorted(df[col].unique())
            bin_descriptions = [f"{col}_{val}" for val in unique_vals]
            feature_indices = list(range(current_feature_idx, current_feature_idx + len(bin_descriptions)))
            
            context['feature_groups'][col] = {
                'type': 'group',
                'subtype': 'categorical',
                'values_type': 'binary',
                'features': feature_indices,
                'mutable': col not in immutable_features,
                'original_feature': col_to_original_idx[col],  # Original feature index from dataset
                'description': bin_descriptions
            }
            current_feature_idx += len(bin_descriptions)

        elif info['type'] == 'atomic' and col not in grouped_columns:
            context['atomic_features'][str(current_feature_idx)] = {
                'type': 'atomic',
                'values_type': 'binary',
                'description': col,
                'feature': current_feature_idx,  # Store the feature index
                'mutable': col not in immutable_features,
                'original_feature': col_to_original_idx[col]  # Original feature index from dataset
            }
            current_feature_idx += 1

    context['n_features'] = current_feature_idx
    
    context_file = os.path.join(output_dir, 'context.json')
    save_context_json(context, context_file)

    print(f"\n### Context JSON created: {context_file}")
    print(f"     Feature groups    : {len(context['feature_groups'])}")
    print(f"     Atomic features   : {len(context['atomic_features'])}")
    print(f"     Features binarized: {current_feature_idx}")
    print(f"     Features original : {len(feature_columns)}")
    print(f"     Target            : {target_name} (1 = {(df[target_name] == 1).sum()}, 0 = {(df[target_name] == 0).sum()})")
    print(f"     Instances         : {len(df)}")
    return context_file, context

def binarize_dataset(cleaned_csv, context, output_dir, dataset_name, target_name='target'):
    df = pd.read_csv(cleaned_csv)
    X = df.drop(target_name, axis=1)
    y = df[target_name]
    
    binarized_data = {}
    
    for group_name, group_data in context.get('feature_groups', {}).items():
        descriptions = group_data.get('description', [])
        subtype = group_data.get('subtype', '')
        
        if group_name in X.columns:
            original_col = X[group_name]
            
            if subtype == 'ordered':
                is_threshold_encoding = any('_LTE_' in desc or '_lte_' in desc for desc in descriptions)
                
                if is_threshold_encoding:
                    for desc in descriptions:
                        if '_LTE_' in desc:
                            threshold_str = desc.split('_LTE_')[-1]
                        elif '_lte_' in desc:
                            threshold_str = desc.split('_lte_')[-1]
                        else:
                            continue
                        try:
                            threshold = float(threshold_str)
                            binarized_data[desc] = (original_col <= threshold).astype(int)
                        except ValueError:
                            pass
                else:
                    for desc in descriptions:
                        parts = desc.split('_')
                        
                        try:
                            min_val = float(parts[-2])
                            max_val = float(parts[-1])
                            if desc == descriptions[-1]:
                                binarized_data[desc] = ((original_col >= min_val) & (original_col <= max_val)).astype(int)
                            else:
                                binarized_data[desc] = ((original_col >= min_val) & (original_col < max_val)).astype(int)
                        except (ValueError, IndexError):
                            try:
                                value = float(parts[-1])
                                binarized_data[desc] = (original_col == value).astype(int)
                            except (ValueError, IndexError):
                                pass
            
            elif subtype == 'categorical':
                for desc in descriptions:
                    parts = desc.split('_')
                    if len(parts) >= 2:
                        value_str = '_'.join(parts[1:])  # Handle values with underscores
                        try:
                            value = float(value_str)
                            binarized_data[desc] = (original_col == value).astype(int)
                        except ValueError:
                            binarized_data[desc] = (original_col == value_str).astype(int)
        
        else:
            for desc in descriptions:
                if desc in X.columns:
                    binarized_data[desc] = X[desc].astype(int)
                else:
                    mangled_desc = desc.replace(':<', '__')
                    mangled_desc = mangled_desc.replace(':>=', '___')
                    mangled_desc = mangled_desc.replace('<=_<', '____')
                    mangled_desc = mangled_desc.replace(':', '_')
                    
                    if mangled_desc in X.columns:
                        binarized_data[desc] = X[mangled_desc].astype(int)
    
    for feat_idx, feat_data in context.get('atomic_features', {}).items():
        desc = feat_data.get('description', '')
        if desc and desc in X.columns:
            if 'binary_encoding' in feat_data:
                dominant_val = feat_data['binary_encoding']['dominant_value']
                binarized_data[desc] = (X[desc] != dominant_val).astype(int)
            else:
                binarized_data[desc] = X[desc].astype(int)
    
    df_bin = pd.DataFrame(binarized_data)
    df_bin[target_name] = y.values
    
    binarized_file = os.path.join(output_dir, 'binarized.csv')
    df_bin.to_csv(binarized_file, index=False)
    print(f"   Binarized dataset created: {binarized_file}")
    updated_context = update_context_after_binarization(binarized_file, context, output_dir, target_name)
    return binarized_file, updated_context

def update_context_after_binarization(binarized_csv, original_context, output_dir, target_name='target'):
    df = pd.read_csv(binarized_csv)

    column_to_index = {}
    for col_idx, col_name in enumerate(df.columns):
        if col_name != target_name:
            column_to_index[col_name] = col_idx
    
    for group_name, group_data in original_context.get('feature_groups', {}).items():
        descriptions = group_data.get('description', [])
        
        new_indices = []
        for desc in descriptions:
            if desc in column_to_index:
                new_indices.append(column_to_index[desc])
            else:
                print(f"    Warning: Feature '{desc}' not found in binarized.csv")
        
        group_data['features'] = new_indices
    
    atomic_features_to_update = {}
    for feat_idx, feat_data in original_context.get('atomic_features', {}).items():
        desc = feat_data.get('description', '')
        
        if desc in column_to_index:
            actual_idx = column_to_index[desc]
            feat_data['feature'] = actual_idx
            atomic_features_to_update[str(actual_idx)] = feat_data
        else:
            print(f"    Warning: Atomic feature '{desc}' not found in binarized.csv")
    
    original_context['atomic_features'] = atomic_features_to_update
    save_context_json(original_context, os.path.join(output_dir, 'context.json'))
    return original_context

def main_interactive():
    dataset_name, cleaned_csv, output_dir, metadata = select_prepared_dataset()
    if not dataset_name:
        print("\n No dataset selected. Exiting.")
        return
    
    df_cleaned = pd.read_csv(cleaned_csv)
    target_name = df_cleaned.columns[-1]  # Target is always last column
    
    print(f" Dataset {dataset_name}:")
    print(f"   Rows      : {len(df_cleaned):,}")
    print(f"   Features  : {len(df_cleaned.columns) - 1}")
    print(f"   Target    : {target_name}")
    
    target_flipped = False

    if not metadata:
        raise ValueError("Missing preparation metadata (metadata.json)")
    immutable_features = set(metadata.get('immutable') or [])
    bin_config, distribution_info, step_config = select_bins_for_ordered_features(
        df_cleaned, immutable_features, output_dir=output_dir, dataset_name=dataset_name
    )
    context_file, context = create_context_json(df_cleaned, output_dir, dataset_name, metadata=metadata, bin_config=bin_config, immutable_features=immutable_features, step_config=step_config, distribution_info=distribution_info, target_name=target_name)
    context['target_flipped'] = target_flipped
    save_context_json(context, context_file)
    binarize_dataset(cleaned_csv, context, output_dir, dataset_name, target_name)
    print(f"\n Binarization complete!")

def main_batch(skip_existing=True):
    all_meta = load_all_preparation_metadata()
    for dataset_name in sorted(all_meta.keys()):
        entry = get_dataset_preparation_entry(dataset_name)
        if not entry.get('exp', False):
            continue
        output_dir = os.path.join(sogar_dir, dataset_name)
        cleaned_csv = os.path.join(output_dir, f"{dataset_name}.csv")
        context_file = os.path.join(output_dir, 'context.json')
        binarized_file = os.path.join(output_dir, 'binarized.csv')
        if not os.path.exists(cleaned_csv):
            continue
        if skip_existing and os.path.exists(context_file) and os.path.exists(binarized_file):
            continue
        df_cleaned = pd.read_csv(cleaned_csv)
        target_name = df_cleaned.columns[-1]
        metadata = get_dataset_preparation_metadata(dataset_name)
        immutable_features = set(metadata.get('immutable') or [])
        bin_config, distribution_info, step_config = auto_configs_from_metadata(metadata)
        if (not os.path.exists(context_file)) or (not skip_existing):
            os.makedirs(output_dir, exist_ok=True)
            _, context = create_context_json(
                df_cleaned,
                output_dir,
                dataset_name,
                metadata=metadata,
                bin_config=bin_config,
                immutable_features=immutable_features,
                step_config=step_config,
                distribution_info=distribution_info,
                target_name=target_name,
            )
        else:
            with open(context_file, 'r') as f:
                context = json.load(f)
        if (not os.path.exists(binarized_file)) or (not skip_existing):
            binarize_dataset(cleaned_csv, context, output_dir, dataset_name, target_name)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(add_help=True)
    parser.add_argument('--interactive', action='store_true', help='Run interactive mode (select dataset and bins via prompts).')
    parser.add_argument('--force', action='store_true', help='Rebuild context.json and binarized.csv even if they already exist (batch mode).')
    args = parser.parse_args()
    if args.interactive:
        main_interactive()
    else:
        main_batch(skip_existing=not args.force)

