import pandas as pd
import numpy as np
import os
import sys
import shutil
import re
from tabulate import tabulate


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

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
# PHASE 1: DATASET SELECTION AND CLEANING
# ============================================================================

def select_target_column(file_path):
    """
    Let user select which column is the target from the original CSV file
    Returns: (target_column_name, target_index)
    """
    df = pd.read_csv(file_path)
    
    print(f"\n  📌 Select target column (prediction target):")
    print(f"     Available columns:")
    
    # Prepare column info
    col_info = []
    num_columns = len(df.columns)
    
    for i, col in enumerate(df.columns, 1):
        # Restore comparison operators for display
        display_name = restore_comparison_operators(col)
        
        # Check if binary (0/1)
        unique_vals = df[col].dropna().unique()
        is_binary = len(unique_vals) == 2 and set(unique_vals).issubset({0, 1, 0.0, 1.0})
        
        # Show frequency only for first and last columns if binary
        if is_binary and (i == 1 or i == num_columns):
            # Compute frequency of 1s
            freq_1 = (df[col] == 1).sum() / len(df)
            col_info.append((i, display_name, f"(1s: {freq_1:.1%})"))
        else:
            col_info.append((i, display_name, ""))
    
    # Display in 3 columns
    num_cols = 3
    rows_per_col = (len(col_info) + num_cols - 1) // num_cols
    
    for row in range(rows_per_col):
        line_parts = []
        for col_idx in range(num_cols):
            idx = row + col_idx * rows_per_col
            if idx < len(col_info):
                num, name, extra = col_info[idx]
                # Truncate long names
                display = name[:25] + "..." if len(name) > 28 else name
                line_parts.append(f"  {num:2d}. {display:28s} {extra:12s}")
            else:
                line_parts.append(" " * 45)
        print("".join(line_parts))
    
    # Default to last column
    default_idx = len(df.columns)
    target_choice = input(f"\n     Select target column number (default={default_idx}, last column): ").strip()
    
    if target_choice == '':
        target_idx = default_idx - 1
    else:
        try:
            target_idx = int(target_choice) - 1
            if target_idx < 0 or target_idx >= len(df.columns):
                print(f"❌ Invalid selection. Using last column as default.")
                target_idx = len(df.columns) - 1
        except ValueError:
            print(f"❌ Invalid input. Using last column as default.")
            target_idx = len(df.columns) - 1
    
    target_col = df.columns[target_idx]
    print(f"  ✓ Selected target column: '{target_col}'")
    
    return target_col, target_idx


def select_dataset(data_dir="../cet_data"):
    """
    Interactive dataset selection from available CSV files
    """
    print("=" * 80)
    print("PHASE 1: DATASET SELECTION")
    print("=" * 80)
    print()
    
    # Get all CSV files from data directory
    if not os.path.exists(data_dir):
        print(f"❌ Data directory not found: {data_dir}")
        return None, None
    
    csv_files = sorted([f for f in os.listdir(data_dir) if f.endswith('.csv')])
    
    if not csv_files:
        print(f"❌ No CSV files found in {data_dir}")
        return None, None
    
    print(f"📂 Available datasets in {data_dir}:")
    print()
    
    for i, filename in enumerate(csv_files, 1):
        filepath = os.path.join(data_dir, filename)
        try:
            df = pd.read_csv(filepath)
            n_rows, n_cols = df.shape
            print(f"  {i}. {filename:30s} ({n_rows:,} rows × {n_cols} columns)")
        except Exception as e:
            print(f"  {i}. {filename:30s} (Error reading file: {e})")
    
    print()
    
    while True:
        try:
            choice = input("Select dataset number (or 'q' to quit): ").strip()
            
            if choice.lower() == 'q':
                return None, None
            
            idx = int(choice) - 1
            if 0 <= idx < len(csv_files):
                selected_file = csv_files[idx]
                dataset_name = os.path.splitext(selected_file)[0]
                filepath = os.path.join(data_dir, selected_file)
                
                print(f"\n✅ Selected: {selected_file}")
                return dataset_name, filepath
            else:
                print(f"❌ Invalid choice. Please enter a number between 1 and {len(csv_files)}")
        
        except ValueError:
            print("❌ Invalid input. Please enter a number or 'q' to quit.")
        except KeyboardInterrupt:
            print("\n\n⚠️  Selection cancelled")
            return None, None


def clean_dataset(input_file, dataset_name, output_dir, target_col_name, target_col_idx, sogar_dir=None):
    """
    Clean dataset: check nulls, remove duplicates, fix headers, move target column to end
    
    The target column (already selected by user) is moved to the last position.
    This ensures compatibility with STREED logic that expects the target column to be at the end.
    
    Args:
        target_col_name: Name of the target column (from original CSV)
        target_col_idx: Index of the target column (from original CSV)
        sogar_dir: Optional SOGAR directory to also save the cleaned dataset
    
    Returns: path to cleaned CSV file, cleaned DataFrame, target_name
    """
    print(f"\n📋 Cleaning dataset: {dataset_name}")
    print(f"   Target column: '{target_col_name}' (position {target_col_idx + 1})")
    
    # Load dataset
    df = pd.read_csv(input_file)
    original_rows = len(df)
    original_cols = len(df.columns)
    
    print(f"  Original shape: {original_rows} rows × {original_cols} columns")
    
    # Check for null columns
    null_columns = df.columns[df.isnull().all()].tolist()
    if null_columns:
        print(f"❌ Found null columns: {null_columns}")
        print("   Exiting - please fix null columns in source data")
        sys.exit(1)
    
    # Check for columns with any nulls
    columns_with_nulls = df.columns[df.isnull().any()].tolist()
    if columns_with_nulls:
        print(f"⚠️  Warning: Columns with some null values: {columns_with_nulls}")
        null_counts = df[columns_with_nulls].isnull().sum()
        for col in columns_with_nulls:
            print(f"     - {col}: {null_counts[col]} nulls ({null_counts[col]/len(df)*100:.2f}%)")
        
        # Ask user what to do
        action = input("   Action: (d)rop rows with nulls, (f)ill with mode, (e)xit: ").strip().lower()
        if action == 'e':
            sys.exit(1)
        elif action == 'd':
            df = df.dropna()
            print(f"   Dropped rows with nulls. New shape: {len(df)} rows")
        elif action == 'f':
            for col in columns_with_nulls:
                df[col].fillna(df[col].mode()[0], inplace=True)
            print(f"   Filled nulls with mode values")
    
    # Fix headers: remove quotes, replace spaces with underscores
    print(f"  Fixing column headers...")
    original_headers = df.columns.tolist()
    new_headers = []
    for col in original_headers:
        # Remove quotes
        col = col.strip('"').strip("'")
        # Replace spaces with underscores
        col = col.replace(' ', '_')
        # Remove any remaining problematic characters
        col = re.sub(r'[^\w\-]', '_', col)
        new_headers.append(col)
    
    df.columns = new_headers
    
    # Show header changes if any
    changes = [(old, new) for old, new in zip(original_headers, new_headers) if old != new]
    if changes:
        print(f"  Header changes:")
        for old, new in changes[:5]:  # Show first 5
            print(f"    '{old}' → '{new}'")
        if len(changes) > 5:
            print(f"    ... and {len(changes) - 5} more")
    else:
        print(f"  ✓ Headers already clean")
    
    # Find the target column in the cleaned dataframe (after header fixes)
    # The target_col_name might have been cleaned, so find it by position
    print(f"\n  📌 Locating target column...")
    
    # After header cleaning, column names may have changed
    # Use the original index to find the target column
    if target_col_idx < len(df.columns):
        target_col = df.columns[target_col_idx]
        print(f"  ✓ Target column found: '{target_col}' at position {target_col_idx + 1}")
    
    # Move target column to the end if it's not already there
    if target_col_idx != len(df.columns) - 1:
        print(f"  Moving '{target_col}' from position {target_col_idx + 1} to end (position {len(df.columns)})...")
        cols = df.columns.tolist()
        cols.append(cols.pop(target_col_idx))
        df = df[cols]
        print(f"  ✓ Target column moved to end")
    else:
        print(f"  ✓ Target column already at end")
    
    # Keep original target column name (do NOT rename to 'target')
    target_name = df.columns[-1]
    print(f"  ✓ Target column name: '{target_name}' (keeping original name)")
    
    # Verify target is binary
    unique_targets = df[target_name].unique()
    if len(unique_targets) != 2:
        print(f"❌ Error: Target column must be binary, found {len(unique_targets)} unique values: {unique_targets}")
        sys.exit(1)
    
    # Ensure target is 0/1
    if not set(unique_targets).issubset({0, 1}):
        print(f"  Converting target to binary 0/1...")
        df[target_name] = (df[target_name] == unique_targets[1]).astype(int)
    
    # Show target distribution
    target_counts = df[target_name].value_counts().sort_index()
    print(f"  ✓ Target is binary: {sorted(df[target_name].unique())}")
    print(f"    Distribution: 0={target_counts.get(0, 0)} ({target_counts.get(0, 0)/len(df)*100:.1f}%), 1={target_counts.get(1, 0)} ({target_counts.get(1, 0)/len(df)*100:.1f}%)")
    
    # Ask user if they want to flip target
    flip_response = input(f"\n  Flip target values (0↔1)? [y/N]: ").strip().lower()
    should_flip = flip_response in ['y', 'yes']
    
    # Apply flip if requested
    if should_flip:
        df[target_name] = 1 - df[target_name]
        target_counts = df[target_name].value_counts().sort_index()
        print(f"  ✓ Target flipped!")
        print(f"    New distribution: 0={target_counts.get(0, 0)} ({target_counts.get(0, 0)/len(df)*100:.1f}%), 1={target_counts.get(1, 0)} ({target_counts.get(1, 0)/len(df)*100:.1f}%)")
    else:
        print(f"  ✓ Target kept as-is")
    
    # Check for duplicate rows (after target flip decision)
    print(f"\n  🔍 Checking for duplicate rows...")
    duplicates_found = df.duplicated().sum()
    duplicates_removed = 0
    if duplicates_found > 0:
        print(f"  ⚠️  Found {duplicates_found} duplicate row(s) (exact duplicates across all columns)")
        print(f"\n  ❓ Remove duplicates?")
        print(f"     (y) Yes - Remove {duplicates_found} duplicate(s) and proceed (keeps first occurrence)")
        print(f"     (n) No - Keep duplicates and proceed")
        
        action = input(f"\n  Your choice [y/N]: ").strip().lower()
        
        if action in ['y', 'yes']:
            df = df.drop_duplicates()
            duplicates_removed = duplicates_found
            print(f"  ✓ Removed {duplicates_found} duplicate rows")
            print(f"  ✓ New shape: {len(df)} rows × {len(df.columns)} columns")
        else:
            print(f"  ✓ Keeping duplicates")
    else:
        print(f"  ✓ No duplicate rows found")
    
    # Check for feature conflicts (same features, different targets)
    print(f"\n  🔍 Checking for feature conflicts...")
    has_conflicts, indices_to_remove, num_conflict_groups, total_conflict_rows = check_feature_conflicts(df, target_name)
    conflicts_found = len(indices_to_remove) if has_conflicts else 0
    conflicts_removed = 0
    
    if has_conflicts:
        print(f"\n  ⚠️  WARNING: Found {num_conflict_groups} conflict group(s) with {total_conflict_rows} total conflicting rows")
        print(f"     Conflicts: Same features but different target values")
        print(f"     Strategy: Keep first occurrence, remove {len(indices_to_remove)} duplicate(s)")
        print(f"\n  📋 Conflict details:")
        
        # Get all conflicting rows for display
        feature_cols = [col for col in df.columns if col != target_name]
        
        # Find all rows involved in conflicts (not just ones to remove)
        all_conflict_indices = []
        for features_tuple, _ in df.groupby(feature_cols, dropna=False)[target_name].apply(lambda x: x.unique()).items():
            if len(_) > 1:
                if len(feature_cols) == 1:
                    mask = df[feature_cols[0]] == features_tuple
                else:
                    mask = pd.Series([True] * len(df), index=df.index)
                    for col, val in zip(feature_cols, features_tuple):
                        mask &= (df[col] == val)
                all_conflict_indices.extend(df[mask].index.tolist())
        
        conflict_df = df.loc[all_conflict_indices].sort_values(by=df.columns.tolist())
        
        # Group and show first few conflict groups
        shown = 0
        max_show = 3
        for features_tuple, group in conflict_df.groupby(feature_cols):
            if shown >= max_show:
                remaining = num_conflict_groups - max_show
                if remaining > 0:
                    print(f"\n     ... and {remaining} more conflict group(s)")
                break
            
            print(f"\n     Conflict group {shown + 1}:")
            targets = group[target_name].unique()
            print(f"       Same features → Different targets: {targets}")
            print(f"       Total rows: {len(group)} (will keep 1, remove {len(group)-1})")
            print(f"       Indices: {group.index.tolist()[:5]}{'...' if len(group) > 5 else ''}")
            shown += 1
        
        print(f"\n  ❓ Remove conflicts?")
        print(f"     (y) Yes - Remove {len(indices_to_remove)} conflicting row(s) and proceed (keeps first occurrence)")
        print(f"     (n) No - Keep conflicts and proceed")
        
        action = input(f"\n  Your choice [y/N]: ").strip().lower()
        
        if action in ['y', 'yes']:
            # Remove duplicate conflicting rows (keep first occurrence)
            df = df.drop(indices_to_remove)
            df = df.reset_index(drop=True)
            conflicts_removed = len(indices_to_remove)
            print(f"\n  ✓ Removed {len(indices_to_remove)} duplicate conflicting row(s)")
            print(f"  ✓ Kept {num_conflict_groups} row(s) (first occurrence from each conflict group)")
            print(f"  ✓ New shape: {len(df)} rows × {len(df.columns)} columns")
            
            # Show updated target distribution
            target_counts = df[target_name].value_counts().sort_index()
            print(f"  ✓ Updated target distribution: 0={target_counts.get(0, 0)} ({target_counts.get(0, 0)/len(df)*100:.1f}%), 1={target_counts.get(1, 0)} ({target_counts.get(1, 0)/len(df)*100:.1f}%)")
        else:
            print(f"  ✓ Keeping conflicts")
            print(f"  ⚠️  Warning: Dataset contains {num_conflict_groups} conflict group(s) with inconsistent targets")
    else:
        print(f"  ✓ No feature conflicts found")
    
    # Save cleaned dataset to both directories
    output_file = os.path.join(output_dir, f"{dataset_name}.csv")
    df.to_csv(output_file, index=False)
    print(f"\n  ✅ Cleaned dataset saved: {output_file}")
    
    if sogar_dir:
        output_file_sogar = os.path.join(sogar_dir, f"{dataset_name}.csv")
        df.to_csv(output_file_sogar, index=False)
        print(f"  ✅ Cleaned dataset saved: {output_file_sogar}")
    
    print(f"     Target column: '{target_name}' (last column)")
    
    return output_file, df, target_name, should_flip, duplicates_found, duplicates_removed, conflicts_found, conflicts_removed


def check_feature_conflicts(df, target_name):
    """
    Check for rows with identical features but different target values (conflicts).
    
    Returns:
        has_conflicts: Boolean
        indices_to_remove: List of row indices to remove
        num_conflict_groups: Number of conflict groups found
        total_conflict_rows: Total number of rows involved in conflicts
    """
    # Get feature columns (exclude target)
    feature_cols = [c for c in df.columns if c != target_name]
    
    # Group by features and check for multiple target values
    grouped = df.groupby(feature_cols)[target_name].apply(lambda x: x.unique())
    
    # Find groups with multiple target values
    conflicts = grouped[grouped.apply(len) > 1]
    
    if len(conflicts) == 0:
        return False, [], 0, 0
    
    # For each conflict group, keep the majority class
    indices_to_remove = []
    
    for features, target_values in conflicts.items():
        # Get all rows with these features
        mask = pd.Series([True] * len(df))
        for col, val in zip(feature_cols, features):
            mask &= (df[col] == val)
        
        conflict_rows = df[mask]
        
        # Count target values
        target_counts = conflict_rows[target_name].value_counts()
        majority_class = target_counts.idxmax()
        
        # Mark minority class rows for removal
        minority_indices = conflict_rows[conflict_rows[target_name] != majority_class].index.tolist()
        indices_to_remove.extend(minority_indices)
    
    return True, sorted(indices_to_remove), len(conflicts), len(df[df.index.isin(indices_to_remove)])


def display_feature_summary(df, target_name):
    """
    Display a comprehensive feature summary table showing all features with their types and distinct values.
    Pauses for user confirmation before proceeding.
    """
    print("\n" + "=" * 80)
    print("FEATURE SUMMARY")
    print("=" * 80)
    
    # Prepare feature information
    feature_info = []
    
    for col in df.columns:
        if col == target_name:
            continue
        
        unique_vals = df[col].dropna().unique()
        n_unique = len(unique_vals)
        
        # Determine feature type
        if n_unique == 2 and set(unique_vals).issubset({0, 1, 0.0, 1.0}):
            feat_type = "Binary"
            detail = "0/1"
        elif n_unique <= 10:
            feat_type = "Categorical"
            detail = f"{n_unique} values"
        else:
            feat_type = "Continuous"
            detail = f"{n_unique} values"
        
        feature_info.append({
            'Feature': col,
            'Type': feat_type,
            'Detail': detail
        })
    
    # Display in table format
    print(f"\n📊 Dataset: {len(df):,} rows × {len(df.columns)-1} features (+ target)")
    print()
    
    # Group by type
    binary_features = [f for f in feature_info if f['Type'] == 'Binary']
    categorical_features = [f for f in feature_info if f['Type'] == 'Categorical']
    continuous_features = [f for f in feature_info if f['Type'] == 'Continuous']
    
    print(f"Feature breakdown:")
    print(f"  • Binary: {len(binary_features)}")
    print(f"  • Categorical: {len(categorical_features)}")
    print(f"  • Continuous: {len(continuous_features)}")
    print()
    
    # Display all features in table
    if feature_info:
        table_data = [[f['Feature'], f['Type'], f['Detail']] for f in feature_info]
        print(tabulate(table_data, headers=['Feature', 'Type', 'Detail'], tablefmt='simple'))
    
    print("\n" + "=" * 80)
    input("Press Enter to continue to feature exclusion selection...")


# ============================================================================
# PHASE 2: FEATURE EXCLUSION SELECTION
# ============================================================================

def select_excluded_features(df):
    """
    Let user select which features to exclude from optimization
    Works directly on DataFrame before context creation
    """
    print("=" * 80)
    print("PHASE 2: FEATURE EXCLUSION SELECTION")
    print("=" * 80)
    
    # Build feature list from DataFrame columns (exclude target)
    feature_cols = [col for col in df.columns if col != df.columns[-1]]  # Assume target is last
    features_list = []
    
    # Detect categorical groups (columns with common prefixes like Department_, JobRole_)
    from collections import defaultdict
    prefix_groups = defaultdict(list)
    prefix_first_occurrence = {}  # Track first occurrence of each prefix
    for idx, col in enumerate(feature_cols):
        # Check if column has a prefix pattern (e.g., Department_Sales)
        match = re.match(r'^(.+?)[_:](.+)$', col)
        if match:
            prefix = match.group(1)
            if prefix not in prefix_first_occurrence:
                prefix_first_occurrence[prefix] = idx
            prefix_groups[prefix].append(col)
    
    # Identify which columns are part of categorical groups
    categorical_groups = {}  # prefix -> (first_idx, list of columns)
    categorical_group_cols = set()
    for prefix, cols in prefix_groups.items():
        if len(cols) > 1:
            # Check if they are binary and mutually exclusive (one-hot encoded)
            all_binary = all(
                df[col].nunique() == 2 and set(df[col].unique()).issubset({0, 1})
                for col in cols
            )
            if all_binary:
                col_sum = df[cols].sum(axis=1)
                if (col_sum == 1).all() or (col_sum <= 1).all():
                    categorical_groups[prefix] = (prefix_first_occurrence[prefix], cols)
                    categorical_group_cols.update(cols)
    
    # Build features list in original dataset order
    for idx, col in enumerate(feature_cols):
        # Check if this column is the first of a categorical group
        is_group_added = False
        for prefix, (first_idx, cols) in categorical_groups.items():
            if idx == first_idx:
                # Add the categorical group here
                features_list.append({
                    'name': prefix,
                    'type': 'categorical',
                    'key': cols  # Store all columns in the group
                })
                is_group_added = True
                break
        
        if is_group_added:
            continue
        
        # Skip if this column is part of a categorical group (but not the first)
        if col in categorical_group_cols:
            continue
        
        # Add individual feature
        col_data = df[col]
        n_unique = col_data.nunique()
        
        # Determine type for display
        if n_unique == 2 and set(col_data.unique()).issubset({0, 1}):
            type_str = "binary"
        elif pd.api.types.is_numeric_dtype(col_data):
            type_str = "ordered"
        else:
            type_str = "categorical"
        
        features_list.append({
            'name': col,
            'type': type_str,
            'key': [col]  # Store as list for consistency
        })
    
    if not features_list:
        print("  No features available for exclusion")
        return []
    
    print(f"📋 Available features ({len(features_list)} total):")
    print()
    
    # Display in 3-column format with type
    num_cols = 3
    rows_per_col = (len(features_list) + num_cols - 1) // num_cols
    
    # Prepare data in columns
    for row in range(rows_per_col):
        line_parts = []
        for col in range(num_cols):
            idx = row + col * rows_per_col
            if idx < len(features_list):
                feat = features_list[idx]
                feat_num = idx + 1
                # Format: " #. Name (type)"
                entry = f"{feat_num:3d}. {feat['name']:30s} ({feat['type']:11s})"
                line_parts.append(entry)
            else:
                line_parts.append("")
        # Join with proper spacing between columns
        if line_parts[0]:  # Only print if first column has content
            print("".join(f"{part:50s}" for part in line_parts))
    print()
    
    print("-" * 80)
    print("Select features to EXCLUDE")
    print("Excluded features will be removed from the dataset and context")
    print("Enter numbers separated by commas (e.g., 1,3,5) or press Enter to keep all features")
    print("-" * 80)
    
    selection = input("Your selection: ").strip()
    
    if selection.lower() == 'none' or not selection:
        print("  ✓ No features excluded - all features will be available")
        return []
    
    # Parse selection
    try:
        indices = [int(x.strip()) - 1 for x in selection.split(',')]
        excluded = []
        
        for idx in indices:
            if 0 <= idx < len(features_list):
                feat = features_list[idx]
                # feat['key'] is now a list of columns
                excluded.extend(feat['key'])
                if feat['type'] == 'categorical':
                    print(f"  ✓ Excluded: {feat['name']} (categorical group, {len(feat['key'])} features)")
                else:
                    print(f"  ✓ Excluded: {feat['name']}")
            else:
                print(f"  ⚠️  Invalid index: {idx + 1}")
        
        return excluded
        
    except ValueError:
        print("  ❌ Invalid input format")
        return []


def apply_feature_exclusions(df, excluded_features, output_dir):
    """
    Remove excluded features from DataFrame
    
    Args:
        df: DataFrame with features
        excluded_features: List of feature names to exclude
        output_dir: Directory to save updated CSV
    
    Returns:
        Updated DataFrame with excluded features removed
    """
    if not excluded_features:
        return df
    
    print(f"\n  Removing {len(excluded_features)} excluded features...")
    
    # Remove excluded features
    df_filtered = df.drop(columns=excluded_features)
    
    print(f"  ✅ Features removed: {len(excluded_features)}")
    print(f"     Remaining features: {len(df_filtered.columns) - 1} (+ target)")
    
    return df_filtered


def create_cdf_transformed_csv(df, dataset_name, output_dir, target_name):
    """
    Create a CDF-transformed version of the dataset where continuous (non-binary) 
    features are transformed to their cumulative distribution function values.
    
    Args:
        df: DataFrame with features
        dataset_name: Name of the dataset
        output_dir: Directory to save the CDF CSV
        target_name: Name of the target column
    
    Returns:
        Path to the created CDF CSV file
    """
    print(f"\n{'=' * 80}")
    print("CREATING CDF-TRANSFORMED CSV")
    print(f"{'=' * 80}")
    
    # Create a copy of the dataframe
    df_cdf = df.copy()
    
    # Track transformations
    continuous_features = []
    binary_features = []
    
    # Process each feature (exclude target)
    for col in df.columns:
        if col == target_name:
            continue
        
        unique_vals = df[col].dropna().unique()
        n_unique = len(unique_vals)
        
        # Check if binary (0/1 only)
        is_binary = n_unique == 2 and set(unique_vals).issubset({0, 1, 0.0, 1.0})
        
        if is_binary:
            # Keep binary features as-is
            binary_features.append(col)
        else:
            # Transform continuous features to CDF
            continuous_features.append(col)
            
            # Compute empirical CDF
            # For each value, CDF = (number of values <= current value) / total values
            sorted_vals = np.sort(df[col].dropna())
            
            def compute_cdf(x):
                if pd.isna(x):
                    return x
                # Count how many values are <= x
                count = np.sum(sorted_vals <= x)
                return count / len(sorted_vals)
            
            # Apply CDF transformation
            df_cdf[col] = df[col].apply(compute_cdf)
    
    # Round continuous features to 4 decimal places
    for col in continuous_features:
        df_cdf[col] = df_cdf[col].round(4)
    
    # Save CDF-transformed CSV with 4 decimal precision
    cdf_csv_path = os.path.join(output_dir, f"{dataset_name}_cdf.csv")
    df_cdf.to_csv(cdf_csv_path, index=False, float_format='%.4f')
    
    # Print summary
    print(f"\n📊 CDF Transformation Summary:")
    print(f"   - Binary features (kept as-is): {len(binary_features)}")
    print(f"   - Continuous features (CDF transformed): {len(continuous_features)}")
    print(f"\n📄 CDF-transformed CSV saved: {cdf_csv_path}")
    
    if continuous_features:
        print(f"\n   Continuous features transformed to CDF:")
        for i, feat in enumerate(continuous_features[:10], 1):
            print(f"      {i}. {feat}")
        if len(continuous_features) > 10:
            print(f"      ... and {len(continuous_features) - 10} more")
    
    print(f"\n✅ CDF transformation complete!")
    
    return cdf_csv_path


# ============================================================================
# MAIN WORKFLOW
# ============================================================================

def main():
    """
    Main workflow for Phase 1 & 2: Dataset preparation
    """
    print("\n" + "=" * 80)
    print("DATASET PREPARATION - PHASE 1 & 2")
    print("=" * 80)
    print()
    
    # Phase 1: Dataset Selection and Cleaning
    dataset_name, original_file = select_dataset()
    if not dataset_name:
        print("\n❌ No dataset selected. Exiting.")
        return
    
    # Select target column from ORIGINAL file (before copying)
    target_col_name, target_col_idx = select_target_column(original_file)
    
    # Create output directories
    output_dir = os.path.join("tmp", dataset_name)
    sogar_dir = os.path.join("sogar", dataset_name)
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(sogar_dir, exist_ok=True)
    print(f"\n📁 Output directory: {output_dir}")
    print(f"📁 SOGAR directory: {sogar_dir}")
    
    # Copy original file to both directories
    original_copy = os.path.join(output_dir, f"{dataset_name}_original.csv")
    original_copy_sogar = os.path.join(sogar_dir, f"{dataset_name}_original.csv")
    if original_file != original_copy:
        shutil.copy2(original_file, original_copy)
        shutil.copy2(original_file, original_copy_sogar)
        print(f"  ✓ Original file copied to: {output_dir}")
        print(f"  ✓ Original file copied to: {sogar_dir}")
    
    # Clean dataset (target column already selected)
    cleaned_csv, df_cleaned, target_name, target_flipped, duplicates_found, duplicates_removed, conflicts_found, conflicts_removed = clean_dataset(
        original_copy, dataset_name, output_dir, target_col_name, target_col_idx, sogar_dir
    )
    
    # Display feature summary and pause for user confirmation
    display_feature_summary(df_cleaned, target_name)
    
    # Phase 2: Feature Exclusion Selection
    excluded_features = select_excluded_features(df_cleaned)
    df_cleaned = apply_feature_exclusions(df_cleaned, excluded_features, output_dir)
    
    # Save final cleaned dataset to both directories
    final_csv = os.path.join(output_dir, f"{dataset_name}.csv")
    final_csv_sogar = os.path.join(sogar_dir, f"{dataset_name}.csv")
    df_cleaned.to_csv(final_csv, index=False)
    df_cleaned.to_csv(final_csv_sogar, index=False)
    
    # Create CDF-transformed CSV in both directories
    cdf_csv_path = create_cdf_transformed_csv(df_cleaned, dataset_name, output_dir, target_name)
    cdf_csv_path_sogar = create_cdf_transformed_csv(df_cleaned, dataset_name, sogar_dir, target_name)
    
    # Save metadata to both directories (convert numpy types to native Python types for JSON serialization)
    import json
    metadata = {
        'dataset_name': dataset_name,
        'target_name': target_name,
        'target_flipped': bool(target_flipped),
        'duplicates_found': int(duplicates_found),
        'duplicates_removed': int(duplicates_removed),
        'conflicts_found': int(conflicts_found),
        'conflicts_removed': int(conflicts_removed),
        'excluded_features': excluded_features,
        'n_rows': int(len(df_cleaned)),
        'n_features': int(len(df_cleaned.columns) - 1),
        'cdf_csv_created': True
    }
    
    metadata_file = os.path.join(output_dir, 'preparation_metadata.json')
    metadata_file_sogar = os.path.join(sogar_dir, 'preparation_metadata.json')
    with open(metadata_file, 'w') as f:
        json.dump(metadata, f, indent=2)
    with open(metadata_file_sogar, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    # Final Summary
    print("\n" + "=" * 80)
    print("PHASE 1 & 2 COMPLETED SUCCESSFULLY")
    print("=" * 80)
    print(f"\n📁 Output directories:")
    print(f"   - {output_dir}")
    print(f"   - {sogar_dir}")
    print(f"\n📄 Files created in both directories:")
    print(f"   - {dataset_name}_original.csv (original copy)")
    print(f"   - {dataset_name}.csv (cleaned, ready for binarization)")
    print(f"   - {dataset_name}_cdf.csv (CDF-transformed continuous features)")
    print(f"   - preparation_metadata.json (metadata)")
    print(f"\n📊 Dataset statistics:")
    print(f"   - Rows: {len(df_cleaned):,}")
    print(f"   - Features: {len(df_cleaned.columns) - 1}")
    print(f"   - Target: {target_name}")
    if target_flipped:
        print(f"   - Target flipped: Yes (0↔1)")
    if excluded_features:
        print(f"   - Excluded features: {len(excluded_features)}")
    
    print(f"\n✅ Dataset preparation complete!")
    print(f"\n📋 Next steps:")
    print(f"   Continue to binarization (Phases 3-7)?")
    print(f"   - Immutability selection")
    print(f"   - Bin configuration")
    print(f"   - Binarization")
    print(f"   - Context JSON creation")
    print()
    
    choice = input("Continue to binarizer.py? [Y/n]: ").strip().lower()
    if choice in ['', 'y', 'yes']:
        print(f"\n{'=' * 80}")
        print(f"Launching binarizer.py...")
        print(f"{'=' * 80}\n")
        
        # Import and run binarizer directly (pass dataset info)
        try:
            import subprocess
            result = subprocess.run([sys.executable, 'binarizer.py'], cwd=os.path.dirname(__file__) or '.')
            sys.exit(result.returncode)
        except Exception as e:
            print(f"\n❌ Error launching binarizer: {e}")
            print(f"\nYou can run it manually with: python binarizer.py")
    else:
        print(f"\n   You can run binarizer.py later with: python binarizer.py")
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
