import json
import os
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde as kde
from scipy.interpolate import interp1d
from util import CompactArrayEncoder

# ============================================================================
# KDE-BASED CDF COMPUTATION
# ============================================================================
base_dir = '../sogar'
def generate_grid(X_feature, feature_type='C', max_candidates=50):
    if feature_type == 'B':
        # binary (0, 1)
        return np.array([0, 1])

    X_min = X_feature.min()
    X_max = X_feature.max()

    if feature_type == 'I':
        # integer
        return np.arange(X_min, X_max + 1, 1)

    # continuous
    step = (X_max - X_min)/max_candidates
    return np.arange(X_min, X_max + step, step)

def compute_cdf_function(grid, X_feature, l_buff=1e-6, r_buff=1e-6):
    # Step 1: Estimate PDF using Gaussian KDE
    kde_estimator = kde(X_feature)
    pdf = kde_estimator(grid)
    # Step 2: Compute raw CDF via cumulative sum
    cdf_raw = np.cumsum(pdf)
    # Step 3: Normalize CDF to [0, 1] with buffers
    total = cdf_raw[-1] + l_buff + r_buff
    cdf = (l_buff + cdf_raw) / total
    # Step 4: Create interpolation function
    return interp1d(
        x=grid,
        y=cdf,
        copy=False,
        fill_value=(l_buff, 1.0 - r_buff),
        bounds_error=False,
        assume_sorted=False
    )

def compute_value_cdf_kde(values, sorted_unique_values, grid, feature_type='C'):
    cdf_func = compute_cdf_function(grid, values)
    cdf_dict = {}
    for val in sorted_unique_values:
        key = str(float(val)) if feature_type == 'C' else str(int(val))
        cdf_dict[key] = float(cdf_func(val))
    return cdf_dict

def precompute_value_cdfs(dataset_name, model_name='lightgbm', fold=1, max_candidates=50):
    """
    Precompute value-level CDFs for all ordered interval features.
    Args:
        dataset_name: Dataset name (e.g., 'attrition')
        model_name: Model name (e.g., 'lightgbm')
        fold: Fold number (1-10)
    """
    # Paths
    model_dir = os.path.join(base_dir, dataset_name, model_name, f'f{fold}')
    context_file = os.path.join(base_dir, dataset_name, 'context.json')
    data_file = os.path.join(model_dir, 'train_data.csv')
    output_file = os.path.join(model_dir, 'value_cdf_cache.json')
    context = json.load(open(context_file, 'r'))
    df = pd.read_csv(data_file)
    # Compute CDFs
    value_cdf_cache = {}
    atomic_features = context.get('atomic_features', {})
    for atomic_id, atomic_data in atomic_features.items():
        if not atomic_data['mutable']:
            continue
        atomic_name = atomic_data['description']
        original_feature_idx = atomic_data['original_feature']
        column_values = df.iloc[:, original_feature_idx].values
        # Get unique values and sort
        unique_values = np.unique(column_values)
        grid = generate_grid(unique_values, feature_type='B')
        cdf_dict = compute_value_cdf_kde(
            column_values,
            unique_values,
            grid=grid,
            feature_type='B'
        )
        value_cdf_cache[atomic_name] = {
            'original_feature': original_feature_idx,
            'subtype': 'atomic',
            'values_type': atomic_data['values_type'],
            'cdf_lookup': cdf_dict,
            'mps_cost': abs(cdf_dict['0'] - cdf_dict['1']),
            'tlps_cost': abs(np.log2((1 - cdf_dict['1']) / (1 - cdf_dict['0'])))
        }
    feature_groups = context.get('feature_groups', {})
    for group_name, group_data in feature_groups.items():
        if not group_data['mutable']:
            continue
        feature_type = group_data['subtype']
        if feature_type == 'categorical':
            # Categorical feature (multiple binary columns)
            # Each binary column becomes a separate entry in the cache
            original_feature_indices = group_data['original_features']
            # For categorical features, each binary column has values 0 or 1
            # We create a separate cache entry for each binary column
            for idx in original_feature_indices:
                # Get the column name from the CSV
                column_name = df.columns[idx]
                column_values = df.iloc[:, idx].values
                # Binary features should only have values 0 and 1
                unique_values = np.unique(column_values)
                grid = generate_grid(column_values, feature_type='B')
                cdf_dict = compute_value_cdf_kde(
                    column_values,
                    unique_values,
                    grid=grid,
                    feature_type='B'
                )
                value_cdf_cache[column_name] = {
                    'original_feature': idx,
                    'subtype': 'categorical',
                    'values_type': group_data['values_type'],
                    'cdf_lookup': cdf_dict,
                    'mps_cost': abs(cdf_dict['0'] - cdf_dict['1']),
                    'tlps_cost': abs(np.log2((1 - cdf_dict['1']) / (1 - cdf_dict['0'])))
                }
        else:
            original_feature_idx = group_data['original_feature']
            column_values = df.iloc[:, original_feature_idx].values
            unique_values = np.unique(column_values)
            # Get feature metadata from context
            values_type = group_data['values_type']
            feature_type = 'I' if values_type == 'integer' else 'C'
            grid = generate_grid(column_values, feature_type=feature_type, max_candidates=max_candidates)
            cdf_dict = compute_value_cdf_kde(
                column_values,
                unique_values,
                grid=grid,
                feature_type=feature_type
            )
            # Store min/max as integer or float based on values_type
            if values_type == 'integer':
                min_val = int(unique_values.min())
                max_val = int(unique_values.max())
            else:
                min_val = float(unique_values.min())
                max_val = float(unique_values.max())
            cache_entry = {
                'original_feature': original_feature_idx,
                'subtype': 'ordered',
                'values_type': values_type,
                'cdf_lookup': cdf_dict,
                'min_value': min_val,
                'max_value': max_val,
                'num_unique_values': len(unique_values),
                'grid': grid.tolist()
            }
            value_cdf_cache[group_name] = cache_entry
    # Save cache
    open(output_file, 'w').write(json.dumps(value_cdf_cache, cls=CompactArrayEncoder, indent=2))

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description='Precompute value-level CDF for ordered interval features',
        usage='%(prog)s <dataset_name> --model <model> --fold <fold>',
        epilog='Examples:\n  python cdf.py attrition --model lightgbm --fold 1\n',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('dataset_name', type=str, help='Dataset name (e.g., attrition)')
    parser.add_argument('--model', type=str, default='lightgbm', help='Model name (default: lightgbm)')
    parser.add_argument('--fold', type=int, default=1, help='Fold number (default: 1)')
    args = parser.parse_args()
    precompute_value_cdfs(args.dataset_name, model_name=args.model, fold=args.fold, max_candidates=50)
