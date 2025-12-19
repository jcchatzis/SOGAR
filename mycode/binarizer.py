#!/usr/bin/env python3
"""
Binarizer Script for STREED Actionable Recourse

This script handles phases 3-5 of dataset preparation:
3. Immutability selection (select which features cannot be changed)
4. Bin configuration (configure bins for ordered features)
5. Binarization and file generation

This script can:
- Run independently by selecting a prepared dataset from sogar/<dataset>/<dataset>.csv
- Be called from prepare.py after phases 1-2 are complete

Prerequisites:
- Dataset must be prepared using prepare.py
- Dataset should exist in sogar/<dataset>/<dataset>.csv format
"""

import pandas as pd
import numpy as np
import os
import sys
import json
import re
from collections import defaultdict

sogar_dir = 'sogar'

def select_prepared_dataset():
    """
    Interactive selection of prepared datasets from sogar/ directory
    Returns: (dataset_name, csv_file_path, output_dir, metadata)
    """
    print("=" * 80)
    print("BINARIZER - SELECT PREPARED DATASET")
    print("=" * 80)
    print()
    
    if not os.path.exists(sogar_dir):
        print(f"❌ Directory not found: {sogar_dir}")
        print(f"   Please run prepare.py first")
        return None, None, None, None
    
    prepared_datasets = []
    for item in os.listdir(sogar_dir):
        item_path = os.path.join(sogar_dir, item)
        if os.path.isdir(item_path):
            csv_file = os.path.join(item_path, f"{item}.csv")
            if os.path.exists(csv_file):
                prepared_datasets.append(item)
    
    if not prepared_datasets:
        print(f"❌ No prepared datasets found in {sogar_dir}/")
        return None, None, None, None
    
    prepared_datasets.sort()
    
    print(f"📂 Available prepared datasets:")
    for i, dataset_name in enumerate(prepared_datasets, 1):
        csv_file = os.path.join(sogar_dir, dataset_name, f"{dataset_name}.csv")
        metadata_file = os.path.join(sogar_dir, dataset_name, 'preparation_metadata.json')

        try:
            df = pd.read_csv(csv_file)
            rows, cols = df.shape
            metadata_str = ""
            if os.path.exists(metadata_file):
                with open(metadata_file, 'r') as f:
                    metadata = json.load(f)
                    target_name = metadata.get('target_name', 'unknown')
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
            metadata_file = os.path.join(output_dir, 'preparation_metadata.json')
            
            metadata = None
            if os.path.exists(metadata_file):
                with open(metadata_file, 'r') as f:
                    metadata = json.load(f)
            
            print(f"\n✓ Selected: {dataset_name}")
            return dataset_name, csv_file, output_dir, metadata
        else:
            print("❌ Invalid selection")
            return None, None, None, None
    except:
        print("❌ Invalid input")
        return None, None, None, None



# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def analyze_features(df, max_categorical_values=5):
    """
    Analyze features to determine if they are ordered, categorical, or atomic
    
    NEW LOGIC: Only binary (0/1) columns are treated as binary.
    All other numeric columns are treated as continuous/ordered.
    Categorical columns are only those detected from header names (groups with prefixes).
    
    Args:
        df: DataFrame with features
        max_categorical_values: Max unique values for a feature to be considered categorical (default 5)
    """
    features = df.columns[:-1].tolist()  # Exclude target
    feature_info = {}
    
    for col in features:
        unique_vals = df[col].unique()
        n_unique = len(unique_vals)
        
        # Check if binary (ONLY 0 and 1)
        if n_unique == 2 and set(unique_vals).issubset({0, 1}):
            feature_info[col] = {
                'type': 'atomic',
                'subtype': 'binary',
                'n_unique': n_unique
            }
        # Check if numeric - ALL numeric columns (except binary) are treated as continuous/ordered
        elif pd.api.types.is_numeric_dtype(df[col]):
            sorted_vals = sorted(unique_vals)
            
            # All numeric columns that are not binary (0/1) are treated as continuous/ordered
            feature_info[col] = {
                'type': 'ordered',
                'subtype': 'continuous',
                'n_unique': n_unique,
                'range': (float(sorted_vals[0]), float(sorted_vals[-1]))
            }
        # Categorical (string columns only)
        else:
            feature_info[col] = {
                'type': 'categorical',
                'subtype': 'string',
                'n_unique': n_unique
            }
    
    return feature_info


def detect_ordered_groups(df, feature_info):
    """
    Detect if multiple binary columns form an ORDERED group based on comparison operators
    (e.g., CheckingAccountBalance:<0, CheckingAccountBalance:0<=_<200, CheckingAccountBalance:>=200)
    
    Also detects mangled patterns where pandas replaced operators with underscores:
    - CheckingAccountBalance__0 (was <0)
    - CheckingAccountBalance_0____200 (was 0<=_<200)
    - CheckingAccountBalance___200 (was >=200)
    
    Returns dict of {group_name: sorted_columns_list}
    """
    binary_cols = [col for col, info in feature_info.items() if info['type'] == 'atomic']
    
    # Group by prefix
    prefix_groups = defaultdict(list)
    for col in binary_cols:
        # Try to find prefix (before : or _)
        match = re.match(r'^(.+?)[_:](.+)$', col)
        if match:
            prefix = match.group(1)
            suffix = match.group(2)
            prefix_groups[prefix].append(col)
    
    # Find groups with comparison operators (ordered groups)
    ordered_groups = {}
    for prefix, cols in prefix_groups.items():
        if len(cols) > 1:
            # Check if ANY column has comparison operators (<, <=, >=, >)
            # OR mangled patterns (multiple consecutive underscores suggesting replaced operators)
            has_comparison = any(re.search(r'[<>=]', col) for col in cols)
            has_mangled_pattern = any(re.search(r'_{2,}', col) for col in cols)  # 2+ underscores
            
            if has_comparison or has_mangled_pattern:
                # Verify they are mutually exclusive (one-hot encoded)
                col_sum = df[cols].sum(axis=1)
                if (col_sum == 1).all() or (col_sum <= 1).all():
                    # Sort columns to maintain order
                    ordered_groups[prefix] = sorted(cols)
    
    return ordered_groups


def detect_categorical_groups(df, feature_info):
    """
    Detect if multiple binary columns form a categorical group
    (e.g., JobRole_HealthcareRepresentative, JobRole_Manager, etc.)
    
    This detects ALREADY one-hot encoded categorical features.
    The max_distinct limit does NOT apply here - we take all columns in the group.
    
    EXCLUDES groups with comparison operators (those are ordered groups).
    """
    binary_cols = [col for col, info in feature_info.items() if info['type'] == 'atomic']
    
    # Group by prefix
    prefix_groups = defaultdict(list)
    for col in binary_cols:
        # Try to find prefix (before : or _)
        match = re.match(r'^(.+?)[_:](.+)$', col)
        if match:
            prefix = match.group(1)
            suffix = match.group(2)
            prefix_groups[prefix].append(col)
    
    # Find groups with multiple columns (NO max_distinct limit for already-encoded features)
    categorical_groups = {}
    for prefix, cols in prefix_groups.items():
        if len(cols) > 1:  # Any group with 2+ columns
            # EXCLUDE groups with comparison operators (those are ordered)
            has_comparison = any(re.search(r'[<>=]', col) for col in cols)
            has_mangled_pattern = any(re.search(r'_{2,}', col) for col in cols)  # 2+ underscores
            
            if has_comparison or has_mangled_pattern:
                continue  # Skip ordered groups
            
            # Verify they are mutually exclusive (one-hot encoded)
            col_sum = df[cols].sum(axis=1)
            if (col_sum == 1).all() or (col_sum <= 1).all():  # Exactly one or at most one
                categorical_groups[prefix] = cols
    
    return categorical_groups


def calculate_bins_for_feature(df, col, n_bins=5, min_bins=2, distribution_type=None):
    """
    Calculate bin ranges for a continuous/ordered feature with smart skewness detection
    Returns list of bin descriptions
    
    Strategy selection:
    1. Check if user explicitly chose 'interval' → Use LTE threshold encoding
    2. Check if n_bins equals distinct values → Integer distribution (one bin per value)
    3. Check if highly skewed (>80% in one value) → Use smart binning with separate bin for dominant value
    4. Try quantile binning
    5. If too few bins → Fall back to uniform binning
    
    Args:
        min_bins: Minimum number of bins to create (default 2)
        distribution_type: User's manual choice ('interval', 'distinct', etc.)
    """
    values = df[col].values
    col_min, col_max = values.min(), values.max()
    n_distinct = len(np.unique(values))
    
    # Check if user explicitly chose 'interval' or 'skewed_custom' distribution
    # If so, ALWAYS use LTE threshold encoding regardless of n_bins == n_distinct
    if distribution_type in ['interval', 'skewed_custom']:
        # Force interval/LTE encoding even if n_bins == n_distinct
        
        # Special case: if n_bins >= n_distinct, use actual distinct values as thresholds
        # This ensures we get exactly n_distinct bins without quantile collapse
        # (User may request 4 bins but data only has 3 distinct values)
        if n_bins >= n_distinct:
            unique_vals = sorted(np.unique(values))
            bin_descriptions = []
            for val in unique_vals:
                threshold_val = int(val) if val == int(val) else round(val, 2)
                bin_descriptions.append(f"{col}_LTE_{threshold_val}")
            return bin_descriptions
        
        # Otherwise, use quantile-based binning (n_bins < n_distinct)
        quantiles = np.linspace(0, 1, n_bins + 1)
        bin_edges = np.quantile(values, quantiles)
        bin_edges_unique = np.unique(bin_edges)
        
        # Check if quantiles collapsed (fewer unique edges than requested)
        if len(bin_edges_unique) < n_bins + 1:
            # Quantiles collapsed due to skewed data
            # Use actual distinct values as thresholds instead
            unique_vals = sorted(np.unique(values))
            if len(unique_vals) >= n_bins:
                # Select n_bins evenly-spaced values as thresholds (not edges)
                # This will create exactly n_bins bins
                indices = np.linspace(0, len(unique_vals) - 1, n_bins, dtype=int)
                selected_vals = [unique_vals[i] for i in indices]
                
                # Create bin descriptions directly from selected values
                bin_descriptions = []
                for val in selected_vals:
                    threshold_val = int(val) if val == int(val) else round(val, 2)
                    bin_descriptions.append(f"{col}_LTE_{threshold_val}")
                return bin_descriptions
            # else: use whatever unique edges we got (will result in fewer bins)
        
        # Create bin descriptions using THRESHOLD encoding
        bin_descriptions = []
        for i in range(1, len(bin_edges_unique)):  # Start from 1 to skip first edge
            threshold = bin_edges_unique[i]
            threshold_val = int(threshold) if threshold == int(threshold) else round(threshold, 2)
            bin_descriptions.append(f"{col}_LTE_{threshold_val}")
        
        return bin_descriptions
    
    # Check if this is integer distribution (one bin per distinct value)
    # ONLY if user didn't explicitly choose 'interval'
    if n_bins == n_distinct:
        # Create one bin per distinct value: <Feature_name>_<value>
        unique_vals = sorted(np.unique(values))
        bin_descriptions = []
        for val in unique_vals:
            formatted_val = int(val) if val == int(val) else round(val, 2)
            bin_descriptions.append(f"{col}_{formatted_val}")
        return bin_descriptions
    
    # Check for highly skewed distribution (e.g., many zeros)
    value_counts = pd.Series(values).value_counts(normalize=True)
    max_freq = value_counts.iloc[0] if len(value_counts) > 0 else 0
    most_common_value = value_counts.index[0] if len(value_counts) > 0 else None
    
    # If >95% of values are the same (extremely skewed) → Convert to simple binary
    if max_freq >= 0.95:
        # Convert to binary feature: 0 = dominant value, 1 = any other value
        dominant_val = int(most_common_value) if most_common_value == int(most_common_value) else round(most_common_value, 2)
        
        # Return single binary feature (will be handled specially in binarization)
        return [f"{col}_binary"]
    
    # DISABLED: Smart binning for skewed features was creating too few bins
    # Just use normal quantile-based binning for all features
    # if max_freq > 0.8:
    #     ... (smart binning code removed)
    
    # ALWAYS use quantile-based binning (percentile-only)
    # Accept whatever number of bins result after removing duplicates
    quantiles = np.linspace(0, 1, n_bins + 1)
    bin_edges = np.quantile(values, quantiles)
    bin_edges = np.unique(bin_edges)
    
    # No fallback to uniform binning - pure percentile approach
    
    # Create bin descriptions using THRESHOLD encoding
    bin_descriptions = []
    for i in range(1, len(bin_edges)):  # Start from 1 to skip first edge
        threshold = bin_edges[i]
        threshold_val = int(threshold) if threshold == int(threshold) else round(threshold, 2)
        bin_descriptions.append(f"{col}_LTE_{threshold_val}")
    
    return bin_descriptions


def save_context_json(context, context_file):
    """
    Save context.json with compact array formatting
    - Simple arrays on single lines
    - Arrays of arrays (like 'values') with each sub-array on a new line
    
    Args:
        context: Context dictionary to save
        context_file: Output file path (sogar directory)
        sogar_file: Deprecated parameter (kept for compatibility)
    """
    def format_json_compact_arrays(obj, indent=0, key_name=""):
        """Format JSON with smart array formatting"""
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
            # Check if this is an array of arrays (like 'values' field)
            if key_name == "values" and obj and len(obj) > 0 and isinstance(obj[0], list):
                # Format array of arrays with each sub-array on new line
                lines.append("[")
                for i, sub_array in enumerate(obj):
                    comma = "," if i < len(obj) - 1 else ""
                    lines.append(f"{indent_str}  {json.dumps(sub_array)}{comma}")
                lines.append(f"{indent_str}]")
                return "\n".join(lines)
            else:
                # Format simple arrays on single line
                return json.dumps(obj)
        else:
            return json.dumps(obj)
    
    formatted_json = format_json_compact_arrays(context)
    
    # Save to sogar location
    with open(context_file, 'w') as f:
        f.write(formatted_json)

def restore_comparison_operators(col_name):
    """
    Restore comparison operators in column names that were mangled by pandas
    
    Examples:
        CheckingAccountBalance__0 → CheckingAccountBalance:<0
        CheckingAccountBalance_0____200 → CheckingAccountBalance:0<=_<200
        CheckingAccountBalance___200 → CheckingAccountBalance:>=200
        YearsAtCurrentJob__1 → YearsAtCurrentJob:<1
        YearsAtCurrentJob___4 → YearsAtCurrentJob:>=4
        YearsAtCurrentJob_1____4 → YearsAtCurrentJob:1<=_<4
    """
    # Pattern 3 MUST come first (most specific): prefix_number____number → prefix:number<=_<number
    if re.search(r'____', col_name):
        col_name = re.sub(r'^(.+?)_(\d+)____(\d+)$', r'\1:\2<=_<\3', col_name)
    # Pattern 2: prefix___number → prefix:>=number (3 underscores)
    elif re.search(r'___', col_name):
        col_name = re.sub(r'^(.+?)___(\d+)$', r'\1:>=\2', col_name)
    # Pattern 1: prefix__number → prefix:<number (2 underscores)
    elif re.search(r'__', col_name):
        col_name = re.sub(r'^(.+?)__(\d+)$', r'\1:<\2', col_name)
    
    return col_name



# ============================================================================
# PHASE 3: IMMUTABILITY SELECTION
# ============================================================================

def select_immutable_features_early(df, target_name='target'):
    """
    Let user select which features should be immutable (before context creation)
    Works directly on DataFrame
    For categorical groups, shows only the prefix (immutability applies to entire group)
    """
    print("=" * 80)
    print("PHASE 3: IMMUTABILITY SELECTION")
    print("=" * 80)
    
    # Get feature columns (exclude target)
    feature_cols = [col for col in df.columns if col != target_name]
    
    if not feature_cols:
        print("  No features available")
        return set()
    
    # Detect categorical groups (columns with same prefix)
    prefix_groups = defaultdict(list)
    prefix_first_occurrence = {}
    for idx, col in enumerate(feature_cols):
        match = re.match(r'^(.+?)[_:](.+)$', col)
        if match:
            prefix = match.group(1)
            if prefix not in prefix_first_occurrence:
                prefix_first_occurrence[prefix] = idx
            prefix_groups[prefix].append(col)
    
    # Identify categorical groups (2+ columns with same prefix, mutually exclusive)
    categorical_groups = {}
    for prefix, cols in prefix_groups.items():
        if len(cols) > 1:
            # Check if mutually exclusive (one-hot encoded)
            col_sum = df[cols].sum(axis=1)
            if (col_sum == 1).all() or (col_sum <= 1).all():
                categorical_groups[prefix] = cols
    
    # Build display list: show prefix for categorical groups, individual columns otherwise
    # Maintain original dataset column order
    display_list = []
    grouped_columns = set()
    for prefix, cols in categorical_groups.items():
        grouped_columns.update(cols)
    
    # Track which prefixes we've already added
    added_prefixes = set()
    
    # Process features in original column order
    for col in feature_cols:
        # Check if this column is part of a categorical group
        is_in_group = False
        for prefix, cols in categorical_groups.items():
            if col in cols and prefix not in added_prefixes:
                # Add the group (first occurrence)
                display_list.append({
                    'name': prefix,
                    'type': 'categorical',
                    'is_group': True,
                    'columns': cols
                })
                added_prefixes.add(prefix)
                is_in_group = True
                break
        
        # If not in a group, add as individual feature
        if not is_in_group and col not in grouped_columns:
            display_list.append({
                'name': col,
                'type': 'feature',
                'is_group': False,
                'columns': [col]
            })
    
    print(f"\n📋 Available features ({len(display_list)} items):")
    print("   Select features/groups to mark as IMMUTABLE (cannot be changed in optimization)")
    print()
    
    # Display in 2-column format for readability (wider entries)
    num_cols = 2
    rows_per_col = (len(display_list) + num_cols - 1) // num_cols
    
    for row in range(rows_per_col):
        line_parts = []
        for col in range(num_cols):
            idx = row + col * rows_per_col
            if idx < len(display_list):
                feat_num = idx + 1
                item = display_list[idx]
                if item['is_group']:
                    entry = f"{feat_num:3d}. {item['name']:35s} [categorical]"
                else:
                    entry = f"{feat_num:3d}. {item['name']:35s}"
                line_parts.append(entry)
            else:
                line_parts.append("")
        if line_parts[0]:
            print("".join(f"{part:65s}" for part in line_parts))
    print()
    
    print("-" * 80)
    print("Enter numbers separated by commas (e.g., 1,3,5) or press Enter for all mutable")
    print("-" * 80)
    
    selection = input("Your selection: ").strip()
    
    if not selection:
        print("  ✓ All features are mutable")
        return set()
    
    try:
        indices = [int(x.strip()) - 1 for x in selection.split(',')]
        immutable_features = set()
        
        for idx in indices:
            if 0 <= idx < len(display_list):
                item = display_list[idx]
                # Add all columns for this item (group or individual)
                for col in item['columns']:
                    immutable_features.add(col)
                
                if item['is_group']:
                    # IMPORTANT: Also add the group name (prefix) so context.json checks work correctly
                    immutable_features.add(item['name'])
                    print(f"  ✓ Immutable: {item['name']} [categorical, {len(item['columns'])} columns]")
                else:
                    print(f"  ✓ Immutable: {item['name']}")
            else:
                print(f"  ⚠️  Invalid index: {idx + 1}")
        
        return immutable_features
        
    except ValueError:
        print("  ❌ Invalid input format")
        return set()

# ============================================================================
# PHASE 4: BIN CONFIGURATION
# ============================================================================

def configure_step_changes(feat_name, feat_data, n_distinct, distribution_type='distinct'):
    """
    Configure step-based changes for distinct or interval features
    
    Args:
        feat_name: Feature name
        feat_data: Feature data (Series)
        n_distinct: Number of distinct values or bins
        distribution_type: 'distinct' or 'interval'
    
    Returns:
        dict: {'change': str, 'max_steps': int, 'step_size': int}
    """
    print(f"\n  Configure step-based changes for {feat_name} ({distribution_type}):")
    
    # Get min and max values
    min_val = feat_data.min()
    max_val = feat_data.max()
    value_range = max_val - min_val
    
    if distribution_type == 'distinct':
        print(f"    Value range: {min_val} to {max_val} ({n_distinct} distinct values)")
    else:  # interval
        print(f"    Value range: {min_val} to {max_val} ({n_distinct} bins)")
    
    # 1. Ask for change direction
    print(f"\n    Change direction:")
    print(f"      1. Both increase and decrease")
    print(f"      2. Only increase")
    print(f"      3. Only decrease")
    
    while True:
        direction_choice = input(f"    Your choice (1/2/3, default=1): ").strip()
        if direction_choice == '' or direction_choice == '1':
            change_direction = 'both'
            break
        elif direction_choice == '2':
            change_direction = 'increase'
            break
        elif direction_choice == '3':
            change_direction = 'decrease'
            break
        else:
            print(f"      ❌ Invalid choice. Enter 1, 2, or 3.")
    
    # 2. Ask for maximum number of steps (in bins)
    # Max possible steps = number of bins - 1
    max_possible_steps = n_distinct - 1
    
    print(f"\n    Maximum number of steps (max possible: {max_possible_steps} bins):")
    print(f"      Each step moves by 1 bin")
    print(f"      Total bins: {n_distinct}")
    while True:
        max_steps_input = input(f"    Enter max steps (default={max_possible_steps}): ").strip()
        if max_steps_input == '':
            max_steps = max_possible_steps
            break
        try:
            max_steps = int(max_steps_input)
            if max_steps < 1:
                print(f"      ❌ Max steps must be >= 1")
                continue
            
            # Validate: max_steps should not exceed number of bins
            if max_steps > max_possible_steps:
                print(f"      ⚠️  Warning: max_steps({max_steps}) exceeds max possible bins ({max_possible_steps})")
                print(f"      Some actions may not be applicable from edge bins")
            
            break
        except ValueError:
            print(f"      ❌ Invalid input. Enter a number.")
    
    # 4. Ask for step_size (value change per bin step)
    # Compute suggested default based on value range and number of bins
    suggested_step_size = max(1, int(value_range / n_distinct))
    
    print(f"\n    Step size (value change per bin):")
    print(f"      This defines how much the original value changes per bin step")
    print(f"      Value range: {min_val} to {max_val} (range = {value_range})")
    print(f"      Number of bins: {n_distinct}")
    print(f"      Suggested step_size: {suggested_step_size} (computed as range/{n_distinct})")
    print(f"      For example: MonthlyIncome with range 10000 and 5 bins → step_size=2000")
    
    while True:
        step_size_input = input(f"    Enter step_size (default={suggested_step_size}): ").strip()
        if step_size_input == '':
            step_size = suggested_step_size
            break
        try:
            step_size = int(step_size_input)
            if step_size < 1:
                print(f"      ❌ Step size must be >= 1")
                continue
            break
        except ValueError:
            print(f"      ❌ Invalid input. Enter a number.")
    
    config = {
        'change': change_direction,
        'max_steps': max_steps,
        'step_size': step_size
    }
    
    print(f"  ✓ Step configuration: {change_direction}, max_steps={max_steps}, step_size={step_size}")
    
    return config


def select_bins_for_ordered_features(df, immutable_features=None, output_dir=None, dataset_name=None):
    """
    Interactive bin selection for ordered features
    
    Args:
        df: DataFrame with features
        immutable_features: Set of feature names that are immutable
        output_dir: Output directory to check for existing context.json
        dataset_name: Dataset name for finding context file
    
    Returns:
        tuple: (bin_config, distribution_info, step_config)
    """
    if immutable_features is None:
        immutable_features = set()
    
    # Track step configuration for distinct features
    step_config = {}  # {feature_name: {'change': 'both'|'increase'|'decrease', 'max_steps': int, 'step_size': int}}
    
    print("=" * 80)
    print("PHASE 4: BIN CONFIGURATION")
    print("=" * 80)
    
    # Check if context.json already exists
    existing_context = None
    if output_dir and dataset_name:
        context_file = os.path.join(output_dir, 'context.json')
        if os.path.exists(context_file):
            print(f"\n🔍 Found existing context.json file: {context_file}")
            print("\nOptions:")
            print("  [L] Load existing context and modify it")
            print("  [N] Start from scratch (ignore existing file)")
            print()
            
            choice = input("Your choice [L/n]: ").strip().lower()
            if choice in ['', 'l', 'load']:
                print("  ✓ Loading existing context.json...")
                try:
                    with open(context_file, 'r') as f:
                        existing_context = json.load(f)
                    print(f"  ✅ Loaded existing configuration")
                except Exception as e:
                    print(f"  ⚠️  Failed to load context.json: {e}")
                    print(f"  Starting from scratch...")
                    existing_context = None
            else:
                print("  ✓ Starting from scratch")
    
    # If we loaded existing context, extract bin configuration
    bin_config = {}
    distribution_info = {}
    if existing_context:
        print("\n📋 Extracting configuration from existing context.json...")
        
        # Extract from feature_groups
        if 'feature_groups' in existing_context:
            for group_name, group_data in existing_context['feature_groups'].items():
                if group_data.get('subtype') == 'ordered':
                    # Get original feature name
                    orig_feature_idx = group_data.get('original_feature')
                    if orig_feature_idx is not None and orig_feature_idx < len(df.columns):
                        orig_feature_name = df.columns[orig_feature_idx]
                        
                        # Get number of bins
                        features_list = group_data.get('features', [])
                        n_bins = len(features_list)
                        
                        # Get distribution type
                        dist_type = group_data.get('distribution', 'interval')
                        
                        bin_config[orig_feature_name] = n_bins
                        distribution_info[orig_feature_name] = dist_type
                        
                        # Extract step configuration if available
                        if 'change' in group_data and 'max_steps' in group_data:
                            step_config[orig_feature_name] = {
                                'change': group_data['change'],
                                'max_steps': group_data['max_steps'],
                                'step_size': group_data.get('step_size', 1)
                            }
                        
                        print(f"  • {orig_feature_name}: {n_bins} bins ({dist_type})", end="")
                        if orig_feature_name in step_config:
                            sc = step_config[orig_feature_name]
                            print(f" [change={sc['change']}, max_steps={sc['max_steps']}, step_size={sc['step_size']}]")
                        else:
                            print()
        
        print(f"\n  ✅ Loaded {len(bin_config)} ordered features from existing context")
        print(f"\n  You can now modify these settings or keep them as-is.\n")
    
    # Build feature list (exclude target, show only ordered features)
    feature_cols = [col for col in df.columns if col != df.columns[-1]]
    
    # Detect categorical groups
    prefix_groups = defaultdict(list)
    prefix_first_occurrence = {}
    for idx, col in enumerate(feature_cols):
        match = re.match(r'^(.+?)[_:](.+)$', col)
        if match:
            prefix = match.group(1)
            if prefix not in prefix_first_occurrence:
                prefix_first_occurrence[prefix] = idx
            prefix_groups[prefix].append(col)
    
    categorical_groups = {}
    categorical_group_cols = set()
    for prefix, cols in prefix_groups.items():
        if len(cols) > 1:
            all_binary = all(
                df[col].nunique() == 2 and set(df[col].unique()).issubset({0, 1})
                for col in cols
            )
            if all_binary:
                col_sum = df[cols].sum(axis=1)
                if (col_sum == 1).all() or (col_sum <= 1).all():
                    categorical_groups[prefix] = (prefix_first_occurrence[prefix], cols)
                    categorical_group_cols.update(cols)
    
    # Build ordered features list in original order
    ordered_features = []
    for idx, col in enumerate(feature_cols):
        # Skip categorical group columns
        if col in categorical_group_cols:
            continue
        
        col_data = df[col]
        n_unique = col_data.nunique()
        
        # Only include ordered (numeric, non-binary) features
        if pd.api.types.is_numeric_dtype(col_data):
            if not (n_unique == 2 and set(col_data.unique()).issubset({0, 1})):
                ordered_features.append(col)
    
    if not ordered_features:
        print("  No ordered features found. Using default bins.")
        return {}
    
    print(f"\n📋 Ordered features ({len(ordered_features)} total):")
    print(f"   Configure bins for each ordered feature individually.\n")
    
    # Auto-configure features with ≤10 distinct values as distinct distribution
    # (Skip if we already loaded from existing context)
    if not existing_context:
        print("🔍 Analyzing features for automatic configuration...")
        bin_config = {}  # feature_name -> n_bins
        distribution_info = {}  # feature_name -> 'distinct' or 'interval'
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
                
                # Auto-configure step changes for mutable distinct features
                if feat_name not in immutable_features:
                    min_val = feat_data.min()
                    max_val = feat_data.max()
                    value_range = max_val - min_val
                    max_steps = int(value_range / 1) if value_range > 0 else 1
                    
                    step_config[feat_name] = {
                        'change': 'both',
                        'max_steps': max_steps,
                        'step_size': 1  # Default value
                    }
        
        if auto_configured:
            print(f"\n✅ Auto-configured {len(auto_configured)} features with ≤10 distinct values as distinct:")
            for feat_name, n_vals in auto_configured:
                step_info = ""
                if feat_name in step_config:
                    sc = step_config[feat_name]
                    step_info = f" [change={sc['change']}, max_steps={sc['max_steps']}, step_size={sc['step_size']}]"
                print(f"   - {feat_name}: {n_vals} bins (distinct distribution){step_info}")
    else:
        # Mark features that are already configured from loaded context
        configured_indices = set()
        for idx, feat_name in enumerate(ordered_features):
            if feat_name in bin_config:
                configured_indices.add(idx)
    
    print("\n" + "-" * 80)
    print("Configure bins for remaining features:")
    print("  - Select a feature by number")
    print("  - View statistics and choose number of bins")
    print("  - Type 'done' when finished (remaining features will use 5 bins)")
    print("-" * 80)
    
    while True:
        remaining = len(ordered_features) - len(configured_indices)
        print(f"\n📊 Configured: {len(configured_indices)}/{len(ordered_features)} features ({remaining} remaining)\n")
        
        # Display ordered features in single column for readability
        for idx, feat_name in enumerate(ordered_features):
            feat_num = idx + 1
            
            # Show bin count, distribution, and immutability status
            immutable_marker = " [IMMUTABLE]" if feat_name in immutable_features else ""
            if feat_name in bin_config:
                dist_type = distribution_info.get(feat_name, 'interval')
                base_info = f"  {feat_num:3d}. {feat_name:35s} (bins: {bin_config[feat_name]:2d}, {dist_type:8s}){immutable_marker}"
                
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
            # Set default bins for remaining features
            for idx, feat in enumerate(ordered_features):
                if idx not in configured_indices:
                    # Only set default bin_config if not already loaded from context
                    if feat not in bin_config:
                        bin_config[feat] = 5
                        distribution_info[feat] = 'distinct'
                    
                    # Auto-configure step changes for mutable features
                    # ONLY if not already loaded from context.json
                    if feat not in immutable_features and feat not in step_config:
                        feat_data = df[feat]
                        min_val = feat_data.min()
                        max_val = feat_data.max()
                        value_range = max_val - min_val
                        max_steps = int(value_range / 1) if value_range > 0 else 1
                        
                        step_config[feat] = {
                            'change': 'both',
                            'max_steps': max_steps,
                            'step_size': 1  # Default value
                        }
            print(f"\n  ✓ Remaining {remaining} features will use defaults (or keep loaded context values)")
            break
        
        try:
            feat_idx = int(selection) - 1
            if feat_idx < 0 or feat_idx >= len(ordered_features):
                print(f"  ❌ Invalid selection. Choose 1-{len(ordered_features)}")
                continue
            
            feat_name = ordered_features[feat_idx]
            feat_data = df[feat_name]
            
            # Display feature statistics
            print(f"\n{'=' * 80}")
            print(f"Feature: {feat_name}")
            print(f"{'=' * 80}")
            
            n_distinct = feat_data.nunique()
            min_val = feat_data.min()
            max_val = feat_data.max()
            median_val = feat_data.median()
            
            # Determine if values are integer or continuous (real)
            is_integer = all(feat_data == feat_data.astype(int))
            values_type = "integer" if is_integer else "continuous"
            
            # DETECT SKEWNESS: Check if feature has dominant value
            value_counts = feat_data.value_counts(normalize=True)
            dominant_value = value_counts.index[0]
            dominant_freq = value_counts.iloc[0]
            is_highly_skewed = dominant_freq > 0.70  # More than 70% is one value
            
            print(f"  Subtype: ordered")
            print(f"  Values type: {values_type}")
            print(f"  Distinct values: {n_distinct}")
            print(f"  Min: {min_val}")
            print(f"  Max: {max_val}")
            print(f"  Median: {median_val}")
            
            # Show skewness warning if detected
            if is_highly_skewed:
                print(f"\n  ⚠️  HIGHLY SKEWED: {dominant_freq*100:.1f}% of values are {dominant_value}")
                print(f"      Quantile-based binning may collapse to 1 bin!")
            
            # Show up to 30 distinct values
            unique_vals = sorted(feat_data.unique())
            if len(unique_vals) <= 30:
                print(f"  Values: {unique_vals}")
            else:
                print(f"  First 30 values: {unique_vals[:30]}")
            
            # SUGGEST BINS based on skewness
            print(f"\n  Options:")
            if is_highly_skewed:
                # Suggest binary split or custom bins for skewed features
                print(f"    1. Use 2 bins (RECOMMENDED for skewed): [{dominant_value}] vs [others]")
                print(f"    2. Use {min(n_distinct, 4)} bins (custom split with dominant value separate)")
                print(f"    3. Use {n_distinct} bins (one per distinct value)")
                print(f"    4. Specify custom number of bins")
            else:
                # Normal suggestions for non-skewed features
                print(f"    1. Use {n_distinct} bins (one per distinct value)")
                print(f"    2. Specify custom number of bins (quantile-based)")
            print(f"    [Enter] Skip this feature (will use default 5 bins later)")
            
            if is_highly_skewed:
                bin_choice = input(f"\n  Your choice (1/2/3/4 or Enter to skip): ").strip()
            else:
                bin_choice = input(f"\n  Your choice (1/2 or Enter to skip): ").strip()
            
            if bin_choice == '':
                # Skip this feature
                print(f"  ⏭️  Skipped {feat_name} (will use default 5 bins)")
            elif bin_choice == '1':
                if is_highly_skewed:
                    # Option 1 for skewed: Binary split
                    bin_config[feat_name] = 2
                    distribution_info[feat_name] = 'skewed_binary'
                    configured_indices.add(feat_idx)
                    print(f"  ✓ {feat_name}: 2 bins (skewed binary: [{dominant_value}] vs [others])")
                    
                    # Configure step changes for mutable features
                    if feat_name not in immutable_features:
                        step_config[feat_name] = configure_step_changes(feat_name, feat_data, 2, 'interval')
                else:
                    # Option 1 for normal: Distinct values
                    bin_config[feat_name] = n_distinct
                    distribution_info[feat_name] = 'distinct'
                    configured_indices.add(feat_idx)
                    print(f"  ✓ {feat_name}: {n_distinct} bins (distinct distribution)")
                    
                    # Configure step changes for mutable distinct features
                    if feat_name not in immutable_features:
                        step_config[feat_name] = configure_step_changes(feat_name, feat_data, n_distinct, 'distinct')
            elif bin_choice == '2':
                if is_highly_skewed:
                    # Option 2 for skewed: Custom bins with dominant separate
                    # Let user choose number of bins instead of hardcoding to 4
                    while True:
                        n_bins_input = input(f"  Enter number of bins (2-{n_distinct}): ").strip()
                        try:
                            n_bins = int(n_bins_input)
                            if n_bins < 2:
                                print(f"    ❌ Must be at least 2 bins")
                            elif n_bins > n_distinct:
                                print(f"    ❌ Cannot exceed {n_distinct} distinct values")
                            else:
                                break
                        except ValueError:
                            print(f"    ❌ Invalid input")
                    
                    bin_config[feat_name] = n_bins
                    distribution_info[feat_name] = 'skewed_custom'
                    configured_indices.add(feat_idx)
                    print(f"  ✓ {feat_name}: {n_bins} bins (custom split with dominant value separate)")
                    
                    if feat_name not in immutable_features:
                        step_config[feat_name] = configure_step_changes(feat_name, feat_data, n_bins, 'interval')
                else:
                    # Option 2 for normal: Custom bins
                    while True:
                        n_bins_input = input(f"  Enter number of bins (2-{n_distinct}): ").strip()
                        try:
                            n_bins = int(n_bins_input)
                            if n_bins < 2:
                                print(f"    ❌ Must be at least 2 bins")
                                continue
                            if n_bins > n_distinct:
                                print(f"    ❌ Cannot exceed {n_distinct} (number of distinct values)")
                                continue
                            bin_config[feat_name] = n_bins
                            distribution_info[feat_name] = 'interval'
                            configured_indices.add(feat_idx)
                            print(f"  ✓ {feat_name}: {n_bins} bins (interval distribution)")
                            
                            # Configure step changes for mutable interval features
                            if feat_name not in immutable_features:
                                step_config[feat_name] = configure_step_changes(feat_name, feat_data, n_bins, 'interval')
                            
                            break
                        except ValueError:
                            print(f"    ❌ Invalid input. Enter a number.")
            elif bin_choice == '3' and is_highly_skewed:
                # Option 3 for skewed: All distinct values
                bin_config[feat_name] = n_distinct
                distribution_info[feat_name] = 'distinct'
                configured_indices.add(feat_idx)
                print(f"  ✓ {feat_name}: {n_distinct} bins (distinct distribution)")
                
                if feat_name not in immutable_features:
                    step_config[feat_name] = configure_step_changes(feat_name, feat_data, n_distinct, 'distinct')
            elif bin_choice == '4' and is_highly_skewed:
                # Option 4 for skewed: Custom number
                while True:
                    n_bins_input = input(f"  Enter number of bins (2-{n_distinct}): ").strip()
                    try:
                        n_bins = int(n_bins_input)
                        if n_bins < 2:
                            print(f"    ❌ Must be at least 2 bins")
                            continue
                        if n_bins > n_distinct:
                            print(f"    ❌ Cannot exceed {n_distinct} (number of distinct values)")
                            continue
                        bin_config[feat_name] = n_bins
                        distribution_info[feat_name] = 'interval'
                        configured_indices.add(feat_idx)
                        print(f"  ✓ {feat_name}: {n_bins} bins (interval distribution)")
                        
                        if feat_name not in immutable_features:
                            step_config[feat_name] = configure_step_changes(feat_name, feat_data, n_bins, 'interval')
                        
                        break
                    except ValueError:
                        print(f"    ❌ Invalid input. Enter a number.")
            else:
                print(f"  ❌ Invalid choice. Skipping feature.")
        
        except ValueError:
            print(f"  ❌ Invalid input. Enter a number or 'done'.")
    
    return bin_config, distribution_info, step_config

# (create_context_json function is already defined above)


def create_context_json(df, output_dir, dataset_name, bin_config=None, immutable_features=None, step_config=None, distribution_info=None, target_name='target'):
    """
    Create context.json from the cleaned dataset with pre-calculated bins
    Args:
        df: DataFrame with features
        output_dir: Output directory
        dataset_name: Name of dataset
        bin_config: Dict mapping feature_name -> n_bins (default: 5 bins for all)
        immutable_features: Set of feature names that are immutable
        step_config: Dict mapping feature_name -> step configuration for distinct features
        distribution_info: Dict mapping feature_name -> distribution type ('distinct', 'interval', 'skewed_binary', 'skewed_custom')
        target_name: Original name of the target column
    """
    if bin_config is None:
        bin_config = {}
    if immutable_features is None:
        immutable_features = set()
    if step_config is None:
        step_config = {}
    if distribution_info is None:
        distribution_info = {}
    print(f"📋 Creating context.json...")
    
    # Analyze features
    feature_info = analyze_features(df)
    
    # CRITICAL: Load existing context.json to get ranges and distribution info for interval features
    context_file = os.path.join(output_dir, 'context.json')
    if os.path.exists(context_file):
        try:
            with open(context_file, 'r') as f:
                existing_context = json.load(f)
            
            # Enrich feature_info with ranges and distribution from existing context
            if 'feature_groups' in existing_context:
                for group_name, group_data in existing_context['feature_groups'].items():
                    if group_name in feature_info:
                        # Add ranges if they exist
                        if 'ranges' in group_data:
                            feature_info[group_name]['ranges'] = group_data['ranges']
                        # Add distribution type
                        if 'distribution' in group_data:
                            feature_info[group_name]['distribution'] = group_data['distribution']
                        # Add original_feature index
                        if 'original_feature' in group_data:
                            feature_info[group_name]['original_feature'] = group_data['original_feature']
            
        except Exception as e:
            print(f"  ⚠️  Failed to load existing context: {e}")
    
    # Enrich feature_info with distribution type from distribution_info parameter
    if distribution_info:
        for feat_name, dist_type in distribution_info.items():
            if feat_name in feature_info:
                feature_info[feat_name]['distribution'] = dist_type
                # Add original_feature index (column position in df)
                feature_info[feat_name]['original_feature'] = df.columns.get_loc(feat_name)
    
    # Detect ordered groups (with comparison operators like <, <=, >=)
    ordered_groups = detect_ordered_groups(df, feature_info)
    
    # Detect categorical groups (without comparison operators)
    categorical_groups = detect_categorical_groups(df, feature_info)
    
    # For interval features, we need to compute ranges BEFORE CDF computation
    # This is needed for the interval CDF formula to work
    for feat_name in ordered_groups.keys():
        if feat_name in feature_info and feature_info[feat_name].get('distribution') == 'interval':
            # Compute bin ranges for this interval feature
            if feat_name in df.columns:
                n_bins = bin_config.get(feat_name, 5)
                col_data = df[feat_name]
                
                # Use quantile-based binning to get bin edges
                quantiles = np.linspace(0, 1, n_bins + 1)
                bin_edges = np.quantile(col_data.values, quantiles)
                bin_edges = np.unique(bin_edges)
                
                # Create ranges [[min, max], ...] for each bin
                ranges = []
                for i in range(len(bin_edges) - 1):
                    min_val = bin_edges[i]
                    max_val = bin_edges[i + 1]
                    # Format values
                    min_formatted = int(min_val) if min_val == int(min_val) else round(min_val, 2)
                    max_formatted = int(max_val) if max_val == int(max_val) else round(max_val, 2)
                    ranges.append([min_formatted, max_formatted])
                
                # Add ranges to feature_info for CDF computation
                feature_info[feat_name]['ranges'] = ranges
    
    # Build context structure
    n_instances = len(df)
    n_original_features = len([col for col in df.columns if col != target_name])
    
    # Count feature types from feature_info
    # n_binary: atomic binary features (0/1 only)
    # n_integer: ordered features with integer values (discrete numeric like Education 1-5)
    # n_continuous: ordered features with float/continuous values
    n_binary = 0
    n_integer = 0
    n_continuous = 0
    
    for col, info in feature_info.items():
        if info['type'] == 'atomic' and info.get('subtype') == 'binary':
            n_binary += 1
        elif info['type'] == 'ordered':
            # Check if values are all integers
            col_data = df[col].dropna()
            if (col_data == col_data.astype(int)).all():
                n_integer += 1
            else:
                n_continuous += 1
        elif info['type'] == 'categorical':
            # String categorical features (rare in binarized data)
            n_integer += 1  # Count as discrete
    
    context = {
        'feature_groups': {},
        'atomic_features': {},
        'description': f'{dataset_name} dataset for SOGAR actionable recourse',
        'version': '1.0',
        'target': target_name,
        'target_flipped': False,  # Will be updated later if target was flipped
        'n_instances': n_instances,
        'n_original_features': n_original_features,
        'n_features': 0,  # Will be updated after binarization
        'n_binary': n_binary,
        'n_continuous': n_continuous,
        'n_integer': n_integer
    }
    
    # Track which columns are in groups and their assigned indices
    grouped_columns = set()
    for group_name, cols in ordered_groups.items():
        grouped_columns.update(cols)
    for group_name, cols in categorical_groups.items():
        grouped_columns.update(cols)
    
    # Track current feature index (starts from 0)
    current_feature_idx = 0
    
    # Process features in ORIGINAL CSV COLUMN ORDER (excluding target)
    feature_columns = [col for col in df.columns if col != target_name]
    
    # Create mapping from column name to original feature index (0-based)
    col_to_original_idx = {col: idx for idx, col in enumerate(feature_columns)}
    
    for col in feature_columns:
        info = feature_info.get(col)
        if not info:
            continue
        
        # Check if this column is part of an ordered group (with comparison operators)
        ordered_group_name = None
        for gname, gcols in ordered_groups.items():
            if col in gcols:
                ordered_group_name = gname
                break
        
        # Check if this column is part of a categorical group (already one-hot encoded)
        categorical_group_name = None
        for gname, gcols in categorical_groups.items():
            if col in gcols:
                categorical_group_name = gname
                break
        
        if ordered_group_name and ordered_group_name not in context['feature_groups']:
            # Add ORDERED group (already binarized with comparison operators)
            cols = ordered_groups[ordered_group_name]
            # Restore comparison operators in column names for description
            restored_cols = [restore_comparison_operators(col) for col in cols]
            feature_indices = list(range(current_feature_idx, current_feature_idx + len(cols)))
            # Get original feature indices for this group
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
            # print(f"  {ordered_group_name}: ordered group with {len(cols)} features (indices {feature_indices[0]}-{feature_indices[-1]})")
        
        elif categorical_group_name and categorical_group_name not in context['feature_groups']:
            # Add categorical group (already one-hot encoded)
            cols = categorical_groups[categorical_group_name]
            feature_indices = list(range(current_feature_idx, current_feature_idx + len(cols)))
            # Get original feature indices for this group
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
            # print(f"  {categorical_group_name}: categorical group with {len(cols)} features (indices {feature_indices[0]}-{feature_indices[-1]})")
        
        elif info['type'] == 'ordered' and col not in grouped_columns:
            # Add ordered feature with pre-calculated bins
            # Use configured bins or default to 5
            feature_n_bins = bin_config.get(col, 5)
            # Pass distribution_type from distribution_info to respect user's manual choice
            distribution_type = distribution_info.get(col)
            bin_descriptions = calculate_bins_for_feature(df, col, feature_n_bins, distribution_type=distribution_type)
            
            # Calculate statistics for ordered features
            col_data = df[col].dropna()
            n_distinct = col_data.nunique()
            
            # Helper function to format numbers (integers without decimals)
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
            
            # Determine distribution type: distinct (one bin per value) or interval (multiple values per bin)
            # Respect user's manual configuration from distribution_info if available
            distribution = distribution_info.get(col, "distinct" if feature_n_bins == n_distinct else "interval")
            
            # Determine values_type: integer or continuous (based on actual data type)
            values_type = "integer" if all(col_data == col_data.astype(int)) else "continuous"
            
            # Check if this is a binary feature (extremely skewed ≥90%)
            if len(bin_descriptions) == 1 and bin_descriptions[0].endswith('_binary'):
                # Binary feature - store as atomic feature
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
                # print(f"  {col}: binary atomic (index {current_feature_idx-1}, dominant={dominant_val})")
            else:
                # Regular ordered group with multiple bins
                feature_indices = list(range(current_feature_idx, current_feature_idx + len(bin_descriptions)))
                
                # For distinct distribution (one bin per value), include values instead of stats
                if distribution == "distinct":
                    # Extract distinct values from bin descriptions (format: Feature_value)
                    distinct_values = []
                    for desc in bin_descriptions:
                        # Extract value from "Feature_value" format
                        value_str = desc.split('_')[-1]
                        try:
                            # Try to parse as int first, then float
                            if '.' in value_str:
                                distinct_values.append(float(value_str))
                            else:
                                distinct_values.append(int(value_str))
                        except ValueError:
                            distinct_values.append(value_str)
                    
                    # Build context entry for distinct distribution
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
                    
                    # Add step configuration if available (only for mutable distinct features)
                    if col in step_config:
                        context_entry['change'] = step_config[col]['change']
                        context_entry['max_steps'] = step_config[col]['max_steps']
                        context_entry['step_size'] = step_config[col].get('step_size', 1)  # Default to 1
                    
                    context['feature_groups'][col] = context_entry
                else:
                    # For interval distribution (multiple values per bin), include stats
                    # Get actual values in each bin
                    
                    # CRITICAL: Check if bin_descriptions already contains LTE format
                    # If so, use those descriptions directly instead of recalculating with pd.qcut
                    # This happens when distribution_type is 'interval' or 'skewed_custom'
                    has_lte_format = any('_LTE_' in desc for desc in bin_descriptions)
                    if has_lte_format or distribution in ['interval', 'skewed_custom']:
                        # Use the bin_descriptions from calculate_bins_for_feature directly
                        # This preserves all bins without pd.qcut collapse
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
                        
                        # Add step configuration if available
                        if col in step_config:
                            context_entry['change'] = step_config[col]['change']
                            context_entry['max_steps'] = step_config[col]['max_steps']
                            context_entry['step_size'] = step_config[col].get('step_size', 1)  # Default to 1
                        
                        context['feature_groups'][col] = context_entry
                        current_feature_idx += len(bin_descriptions)
                        continue  # Skip the pd.qcut binning logic below
                    
                    # Check if this is a skewed feature requiring special binning
                    dist_type = distribution_info.get(col, 'interval')
                    is_skewed = dist_type in ['skewed_binary', 'skewed_custom']
                    
                    # CRITICAL FIX: Also detect skewness here to prevent pd.qcut collapse
                    # Check if feature has dominant value (>70% of data)
                    value_counts_series = col_data.value_counts(normalize=True)
                    dominant_freq = value_counts_series.iloc[0] if len(value_counts_series) > 0 else 0
                    is_highly_skewed = dominant_freq > 0.70
                    
                    # Use skewed binning ONLY if:
                    # 1. Explicitly marked as skewed in distribution_info (user selected skewed option), OR
                    # 2. Detected as skewed AND requesting exactly 2 bins (likely user wants binary split)
                    if is_skewed or (is_highly_skewed and feature_n_bins == 2):
                        # SPECIAL HANDLING FOR SKEWED FEATURES
                        # Update is_skewed flag for later use in description format
                        is_skewed = True
                        
                        # Detect dominant value and create custom bins
                        dominant_value = value_counts_series.index[0]
                        dominant_freq = value_counts_series.iloc[0]
                        
                        if dominant_freq > 0.70 and feature_n_bins >= 2:
                            # Create bins: [dominant_value] and [others]
                            non_dominant = col_data[col_data != dominant_value]
                            
                            if len(non_dominant) > 0 and feature_n_bins == 2:
                                # Binary split: dominant vs others
                                # Handle case where dominant_value equals min or max
                                if dominant_value == col_data.min():
                                    # Dominant is minimum: [min, min] and [min+epsilon, max]
                                    bin_edges = [dominant_value, dominant_value + 0.5, col_data.max() + 0.5]
                                elif dominant_value == col_data.max():
                                    # Dominant is maximum: [min, max-epsilon] and [max, max]
                                    bin_edges = [col_data.min() - 0.5, dominant_value - 0.5, dominant_value]
                                else:
                                    # Dominant is in middle: [min, dominant] and [dominant+epsilon, max]
                                    bin_edges = [col_data.min() - 0.5, dominant_value + 0.5, col_data.max() + 0.5]
                            elif len(non_dominant) > 0 and feature_n_bins > 2:
                                # Multi-bin: dominant separate, then quantiles on rest
                                non_dom_edges = pd.qcut(non_dominant, q=feature_n_bins-1, retbins=True, duplicates='drop')[1]
                                # Combine: [min, dominant_value] + non_dominant bins
                                bin_edges = [col_data.min(), dominant_value] + list(non_dom_edges[1:])
                            else:
                                # Fallback to regular quantile binning
                                bin_edges = pd.qcut(col_data, q=feature_n_bins, retbins=True, duplicates='drop')[1]
                        else:
                            # Not actually skewed enough, use regular binning
                            bin_edges = pd.qcut(col_data, q=feature_n_bins, retbins=True, duplicates='drop')[1]
                    else:
                        # Regular quantile-based binning for non-skewed features
                        bin_edges = pd.qcut(col_data, q=feature_n_bins, retbins=True, duplicates='drop')[1]
                    
                    # Find actual values that fall in each bin
                    ranges = []
                    values_per_bin = []
                    updated_descriptions = []
                    
                    for i in range(len(bin_edges) - 1):
                        bin_start = bin_edges[i]
                        bin_end = bin_edges[i + 1]
                        
                        # Get values in this bin using [start, end) convention
                        # Left-inclusive, right-exclusive (except for last bin which is right-inclusive)
                        if i == len(bin_edges) - 2:  # Last bin: [start, end]
                            mask = (col_data >= bin_start) & (col_data <= bin_end)
                        else:  # All other bins: [start, end)
                            mask = (col_data >= bin_start) & (col_data < bin_end)
                        
                        values_in_bin = sorted(col_data[mask].unique())
                        
                        if values_in_bin:
                            min_val = values_in_bin[0]
                            max_val = values_in_bin[-1]
                            
                            # Format values
                            min_formatted = int(min_val) if min_val == int(min_val) else round(min_val, 2)
                            max_formatted = int(max_val) if max_val == int(max_val) else round(max_val, 2)
                            
                            ranges.append([min_formatted, max_formatted])
                            values_per_bin.append([int(v) if v == int(v) else round(v, 2) for v in values_in_bin])
                            
                            # Choose description format based on distribution type
                            if is_skewed or len(bin_edges) <= 3:
                                # INTERVAL format: Feature_min_max
                                # Use for: (1) skewed features, (2) features with ≤2 bins
                                # This creates mutually exclusive bins (only one can be 1)
                                updated_descriptions.append(f"{col}_{min_formatted}_{max_formatted}")
                            else:
                                # THRESHOLD format for normal features with many bins: Feature_LTE_threshold (PySTREED style)
                                # This creates cumulative encoding where multiple bins can be 1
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
                    
                    # Add step configuration if available (only for mutable interval features)
                    if col in step_config:
                        context_entry['change'] = step_config[col]['change']
                        context_entry['max_steps'] = step_config[col]['max_steps']
                        context_entry['step_size'] = step_config[col].get('step_size', 1)  # Default to 1
                    
                    context['feature_groups'][col] = context_entry
                
                current_feature_idx += len(bin_descriptions)
                # print(f"  {col}: ordered with {len(bin_descriptions)} bins (indices {feature_indices[0]}-{feature_indices[-1]})")
        
        elif info['type'] == 'categorical' and col not in grouped_columns:
            # Add categorical feature with value-based bins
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
            # print(f"  {col}: categorical with {len(bin_descriptions)} values (indices {feature_indices[0]}-{feature_indices[-1]})")
        
        elif info['type'] == 'atomic' and col not in grouped_columns:
            # Add atomic feature (binary)
            context['atomic_features'][str(current_feature_idx)] = {
                'type': 'atomic',
                'values_type': 'binary',
                'description': col,
                'feature': current_feature_idx,  # Store the feature index
                'mutable': col not in immutable_features,
                'original_feature': col_to_original_idx[col]  # Original feature index from dataset
            }
            # print(f"  {col}: atomic binary (index {current_feature_idx})")
            current_feature_idx += 1
    
    # Update n_features with final count after binarization
    context['n_features'] = current_feature_idx
    
    # Save context.json with compact arrays to both directories
    context_file = os.path.join(output_dir, 'context.json')
    save_context_json(context, context_file)

    print(f"\n  ✅ Context JSON created: {context_file}")
    print(f"     Feature groups    : {len(context['feature_groups'])}")
    print(f"     Atomic features   : {len(context['atomic_features'])}")
    print(f"     Features binarized: {current_feature_idx}")
    print(f"     Features original : {len(feature_columns)}")
    print(f"     Target            : {target_name} (1 = {(df[target_name] == 1).sum()}, 0 = {(df[target_name] == 0).sum()})")
    print(f"     Instances         : {len(df)}")
    return context_file, context

def check_duplicates_and_conflicts(df, target_name='target'):
    duplicates = df.duplicated(keep='first')
    n_duplicates = duplicates.sum()
    
    if n_duplicates > 0:
        print(f"  ⚠️  Found {n_duplicates} duplicate row(s)")

    feature_cols = [col for col in df.columns if col != target_name]
    grouped = df.groupby(feature_cols, dropna=False)[target_name].apply(lambda x: x.unique())
    conflict_groups = grouped[grouped.apply(len) > 1]
    
    if len(conflict_groups) > 0:
        total_conflict_rows = 0
        for features_tuple, target_values in conflict_groups.items():
            if len(feature_cols) == 1:
                mask = (df[feature_cols[0]] == features_tuple).values
            else:
                mask = pd.Series([True] * len(df), index=df.index)
                for col, val in zip(feature_cols, features_tuple):
                    mask = mask & (df[col] == val)
            total_conflict_rows += mask.sum()
        print(f"  ⚠️  Found {len(conflict_groups)} conflict group(s) ({total_conflict_rows} rows)")

def binarize_dataset(cleaned_csv, context, output_dir, dataset_name, target_name='target'):
    """
    Binarize the dataset based on context.json structure
    Creates binary (0/1) columns according to the bins defined in context
    Args:
        target_name: Name of the target column (default='target')
    """
    # Load data
    df = pd.read_csv(cleaned_csv)
    X = df.drop(target_name, axis=1)
    y = df[target_name]
    
    # Create binarized dataframe with columns from context descriptions
    binarized_data = {}
    
    # Process each feature group from context
    for group_name, group_data in context.get('feature_groups', {}).items():
        descriptions = group_data.get('description', [])
        subtype = group_data.get('subtype', '')
        
        # Check if this group corresponds to an original column
        if group_name in X.columns:
            original_col = X[group_name]
            
            if subtype == 'ordered':
                # For ordered features, create bins based on descriptions
                # Support TWO encoding types:
                # 1. THRESHOLD encoding: "FeatureName_LTE_value" → cumulative (value <= threshold)
                # 2. INTERVAL encoding: "FeatureName_min_max" or "FeatureName_value" → one-hot
                
                # Check if using threshold encoding (LTE in description)
                is_threshold_encoding = any('_LTE_' in desc or '_lte_' in desc for desc in descriptions)
                
                if is_threshold_encoding:
                    # THRESHOLD ENCODING (PySTREED style)
                    # Each column represents: value <= threshold
                    # Multiple columns can be 1 (cumulative)
                    for desc in descriptions:
                        # Extract threshold value from "FeatureName_LTE_value"
                        if '_LTE_' in desc:
                            threshold_str = desc.split('_LTE_')[-1]
                        elif '_lte_' in desc:
                            threshold_str = desc.split('_lte_')[-1]
                        else:
                            continue
                        
                        try:
                            threshold = float(threshold_str)
                            # Create binary column: 1 if value <= threshold, 0 otherwise
                            binarized_data[desc] = (original_col <= threshold).astype(int)
                        except ValueError:
                            # If parsing fails, skip this column
                            pass
                else:
                    # INTERVAL ENCODING (one-hot style)
                    # Each column represents: value in [min, max)
                    # Only ONE column = 1 per instance
                    for desc in descriptions:
                        # Extract min and max from description
                        parts = desc.split('_')
                        
                        # Try to parse as range bin (last 2 parts are numbers)
                        try:
                            min_val = float(parts[-2])
                            max_val = float(parts[-1])
                            # Successfully parsed as range bin
                            # Create binary column: 1 if value in range [min, max), 0 otherwise
                            # Use >= for min (inclusive) and < for max (exclusive) to avoid overlaps
                            # Exception: for the last bin, use <= to include the maximum value
                            if desc == descriptions[-1]:
                                # Last bin: include upper boundary
                                binarized_data[desc] = ((original_col >= min_val) & (original_col <= max_val)).astype(int)
                            else:
                                # Other bins: exclude upper boundary
                                binarized_data[desc] = ((original_col >= min_val) & (original_col < max_val)).astype(int)
                        except (ValueError, IndexError):
                            # Not a range bin, try single value bin (last part is number)
                            try:
                                value = float(parts[-1])
                                # Successfully parsed as single value bin
                                # Create binary column: 1 if value equals exactly, 0 otherwise
                                binarized_data[desc] = (original_col == value).astype(int)
                            except (ValueError, IndexError):
                                # If parsing fails, skip this column
                                pass
            
            elif subtype == 'categorical':
                # For categorical features, create one column per value
                # Description format: "FeatureName_value"
                for desc in descriptions:
                    # Extract value from description
                    parts = desc.split('_')
                    if len(parts) >= 2:
                        value_str = '_'.join(parts[1:])  # Handle values with underscores
                        try:
                            # Try numeric comparison
                            value = float(value_str)
                            binarized_data[desc] = (original_col == value).astype(int)
                        except ValueError:
                            # String comparison
                            binarized_data[desc] = (original_col == value_str).astype(int)
        
        else:
            # Already one-hot encoded columns (like JobRole_*, Department_*)
            # OR ordered groups with comparison operators (German dataset)
            for desc in descriptions:
                # Try direct match first
                if desc in X.columns:
                    # Already binary, just copy
                    binarized_data[desc] = X[desc].astype(int)
                else:
                    # Try to find mangled version (operators replaced with underscores)
                    # Convert restored name back to mangled form
                    mangled_desc = desc.replace(':<', '__')
                    mangled_desc = mangled_desc.replace(':>=', '___')
                    mangled_desc = mangled_desc.replace('<=_<', '____')
                    mangled_desc = mangled_desc.replace(':', '_')
                    
                    if mangled_desc in X.columns:
                        # Found mangled version, copy it but use restored name as key
                        binarized_data[desc] = X[mangled_desc].astype(int)
    
    # Process atomic features
    for feat_idx, feat_data in context.get('atomic_features', {}).items():
        desc = feat_data.get('description', '')
        if desc and desc in X.columns:
            # Check if this is a binary-encoded feature (from skewed ordered feature)
            if 'binary_encoding' in feat_data:
                # Binary encoding: 0 = dominant value, 1 = any other value
                dominant_val = feat_data['binary_encoding']['dominant_value']
                binarized_data[desc] = (X[desc] != dominant_val).astype(int)
            else:
                # Already binary, just copy
                binarized_data[desc] = X[desc].astype(int)
    
    # Create binarized dataframe
    df_bin = pd.DataFrame(binarized_data)
    df_bin[target_name] = y.values
    
    # Save initial binarized.csv (before cleaning) to both directories
    binarized_file = os.path.join(output_dir, 'binarized.csv')
    df_bin.to_csv(binarized_file, index=False)
    print(f"  ✅ Binarized dataset created: {binarized_file}")
    # Check for duplicates and conflicts (without removing)
    check_duplicates_and_conflicts(df_bin, target_name)
    # Remap feature indices in context to match binarized.csv
    updated_context = update_context_after_binarization(binarized_file, context, output_dir, target_name)
    return binarized_file, updated_context

def update_context_after_binarization(binarized_csv, original_context, output_dir, target_name='target'):
    """
    Remap feature indices in context to match actual binarized.csv column positions
    Args:
        target_name: Name of the target column to exclude
    """
    # Load binarized dataset to remap feature indices
    df = pd.read_csv(binarized_csv)
    
    # Create mapping: column_name -> actual_column_index in binarized.csv
    column_to_index = {}
    for col_idx, col_name in enumerate(df.columns):
        if col_name != target_name:
            column_to_index[col_name] = col_idx
    
    # CRITICAL: Remap feature indices in feature groups to match binarized.csv
    for group_name, group_data in original_context.get('feature_groups', {}).items():
        descriptions = group_data.get('description', [])
        
        # Map descriptions to actual column indices
        new_indices = []
        for desc in descriptions:
            if desc in column_to_index:
                new_indices.append(column_to_index[desc])
            else:
                print(f"  ⚠️  Warning: Feature '{desc}' not found in binarized.csv")
        
        # Update feature indices to match binarized.csv
        group_data['features'] = new_indices
    
    # CRITICAL: Remap atomic feature indices to match binarized.csv
    atomic_features_to_update = {}
    for feat_idx, feat_data in original_context.get('atomic_features', {}).items():
        desc = feat_data.get('description', '')
        
        if desc in column_to_index:
            actual_idx = column_to_index[desc]
            # Update the feature index to match binarized.csv
            feat_data['feature'] = actual_idx
            # Store with actual index as key
            atomic_features_to_update[str(actual_idx)] = feat_data
        else:
            print(f"  ⚠️  Warning: Atomic feature '{desc}' not found in binarized.csv")
    
    # Replace atomic_features with remapped version
    original_context['atomic_features'] = atomic_features_to_update
    
    # Save updated context to both directories
    save_context_json(original_context, os.path.join(output_dir, 'context.json'))
    
    return original_context



# ============================================================================
# MAIN WORKFLOW
# ============================================================================
def main():
    """
    Main workflow for binarizer (Phases 3-5)
    Selects a prepared dataset from sogar/ and proceeds with binarization
    """
    
    # Select prepared dataset from sogar/
    dataset_name, cleaned_csv, output_dir, metadata = select_prepared_dataset()
    if not dataset_name:
        print("\n❌ No dataset selected. Exiting.")
        return
    
    # Load the prepared dataset
    df_cleaned = pd.read_csv(cleaned_csv)
    target_name = df_cleaned.columns[-1]  # Target is always last column
    
    print(f"\n📊 Dataset loaded:")
    print(f"   Rows: {len(df_cleaned):,}")
    print(f"   Features: {len(df_cleaned.columns) - 1}")
    print(f"   Target: {target_name}")
    
    # Load metadata if available
    target_flipped = False

    if metadata:
        target_flipped = metadata.get('target_flipped', False)
        
        if target_flipped:
            print(f"   Target was flipped during preparation")
    
    print()
    
    # Check if context.json exists - offer to load it before Phase 3
    context_file_path = os.path.join(output_dir, 'context.json')
    load_existing = False
    existing_context_data = None
    
    if os.path.exists(context_file_path):
        print("\n" + "=" * 80)
        print("EXISTING CONFIGURATION DETECTED")
        print("=" * 80)
        print(f"\n🔍 Found existing context.json file: {context_file_path}")
        print("\nOptions:")
        print("  [L] Load existing context and modify it (skip to Phase 4)")
        print("  [N] Start from scratch (Phases 3 & 4)")
        print()
        
        choice = input("Your choice [L/n]: ").strip().lower()
        if choice in ['', 'l', 'load']:
            print("  ✓ Loading existing context.json...")
            try:
                with open(context_file_path, 'r') as f:
                    existing_context_data = json.load(f)
                print(f"  ✅ Loaded existing configuration")
                load_existing = True
            except Exception as e:
                print(f"  ⚠️  Failed to load context.json: {e}")
                print(f"  Starting from scratch...")
                load_existing = False
        else:
            print("  ✓ Starting from scratch")
    
    if load_existing and existing_context_data:
        # Extract immutable features from existing context
        immutable_features = set()
        
        # From feature_groups
        if 'feature_groups' in existing_context_data:
            for group_name, group_data in existing_context_data['feature_groups'].items():
                if not group_data.get('mutable', True):
                    # Handle both 'original_feature' (ordered) and 'original_features' (categorical)
                    orig_feature_idx = group_data.get('original_feature')  # Ordered groups (singular)
                    orig_feature_indices = group_data.get('original_features')  # Categorical groups (plural)
                    
                    if orig_feature_idx is not None and orig_feature_idx < len(df_cleaned.columns):
                        # Ordered group - single original feature
                        orig_feature_name = df_cleaned.columns[orig_feature_idx]
                        immutable_features.add(orig_feature_name)
                        print(f"  DEBUG: Added immutable ordered group: {group_name} -> {orig_feature_name}")
                    elif orig_feature_indices is not None and len(orig_feature_indices) > 0:
                        # Categorical group - multiple original features
                        # Add all original feature names from the group
                        for orig_idx in orig_feature_indices:
                            if orig_idx < len(df_cleaned.columns):
                                orig_feature_name = df_cleaned.columns[orig_idx]
                                immutable_features.add(orig_feature_name)
                        # CRITICAL: Also add the group name itself for context.json checks
                        immutable_features.add(group_name)
                        print(f"  DEBUG: Added immutable categorical group: {group_name} -> {[df_cleaned.columns[i] for i in orig_feature_indices if i < len(df_cleaned.columns)]}")
        
        # From atomic_features
        if 'atomic_features' in existing_context_data:
            for feat_id, feat_data in existing_context_data['atomic_features'].items():
                if not feat_data.get('mutable', True):
                    orig_feature_idx = feat_data.get('original_feature')
                    if orig_feature_idx is not None and orig_feature_idx < len(df_cleaned.columns):
                        orig_feature_name = df_cleaned.columns[orig_feature_idx]
                        immutable_features.add(orig_feature_name)
        
        print(f"\n  ✅ Loaded immutable settings from existing context")
        if immutable_features:
            print(f"     Immutable features/groups: {', '.join(sorted(immutable_features))}")
        else:
            print(f"     No immutable features found in existing context")
        
        # Go directly to Phase 4 with loaded immutability
        bin_config, distribution_info, step_config = select_bins_for_ordered_features(
            df_cleaned, immutable_features, output_dir=output_dir, dataset_name=dataset_name
        )
    else:
        # Normal flow: Phase 3 then Phase 4
        # Phase 3: Immutability Selection (before bin configuration)
        immutable_features = select_immutable_features_early(df_cleaned, target_name)
        
        # Phase 4: Bin Configuration - Interactive bin selection
        bin_config, distribution_info, step_config = select_bins_for_ordered_features(
            df_cleaned, immutable_features, output_dir=output_dir, dataset_name=dataset_name
        )
    
    context_file, context = create_context_json(df_cleaned, output_dir, dataset_name, bin_config=bin_config, immutable_features=immutable_features, step_config=step_config, distribution_info=distribution_info, target_name=target_name)
    
    # Update context with target flip information
    context['target_flipped'] = target_flipped
    save_context_json(context, context_file)
    
    # Phase 5: Binarization and File Generation
    binarize_dataset(cleaned_csv, context, output_dir, dataset_name, target_name)
    print(f"\n✅ Binarization complete!")
    print()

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
