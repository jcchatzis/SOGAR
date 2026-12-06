import pandas as pd
import numpy as np
import os
import json
from tabulate import tabulate

data_dir = "../data"
sogar_dir = os.path.join(os.path.dirname(str(__file__)), '..', 'results', 'sogar')
datasets_file = os.path.join(os.path.dirname(str(__file__)), '..', 'metadata', 'datasets.json')

with open(datasets_file, 'r') as datasets_fp:
  DATASETS = json.load(datasets_fp)


def clean_dataset(input_file, target_col_idx):
  df = pd.read_csv(input_file)
  if target_col_idx != len(df.columns) - 1:
    cols = df.columns.tolist()
    cols.append(cols.pop(target_col_idx))
    df = df[cols]
    print(f"  - Target column moved to end")
  target_name = df.columns[-1]
  target_counts = df[target_name].value_counts().sort_index()
  print(f"            Rows : {len(df)}")
  print(f"        Features : {len(df.columns) - 1}")
  print(f"          Target : {target_name}")
  print(
    f"    Distribution : 0 = {target_counts.get(0, 0)} ({target_counts.get(0, 0) / len(df) * 100:.1f}%), 1 = {target_counts.get(1, 0)} ({target_counts.get(1, 0) / len(df) * 100:.1f}%)")
  return df, target_name


def analyze_features(df, target_name):
  feature_info = []
  categorical_features = []
  categorical_groups = {}
  for col in df.columns:
    if col == target_name:
      continue
    if ':' in col:
      category, value = col.split(':', 1)
      categorical_features.append(col)
      if category not in categorical_groups:
        categorical_groups[category] = []
      if value not in categorical_groups[category]:
        categorical_groups[category].append(value)
    unique_vals = df[col].dropna().unique()
    n_unique = len(unique_vals)
    if n_unique == 2 and set(unique_vals).issubset({0, 1, 0.0, 1.0}):
      feat_type = "Binary"
      detail = "0/1"
    else:
      col_series = df[col].dropna()
      if pd.api.types.is_numeric_dtype(col_series):
        is_integer_valued = np.isclose((col_series.astype(float) % 1), 0).all()
        feat_type = "Integer" if is_integer_valued else "Continuous"
      else:
        feat_type = "Continuous"
      detail = f"{n_unique} values"
    feature_info.append({
      'Feature': col,
      'Type': feat_type,
      'Detail': detail
    })
  binary_features = [f for f in feature_info if f['Type'] == 'Binary']
  integer_features = [f for f in feature_info if f['Type'] == 'Integer']
  continuous_features = [f for f in feature_info if f['Type'] == 'Continuous']
  atomic_features = [f for f in binary_features if ':' not in f['Feature']]
  categorical_groups_json = categorical_groups
  print(f"\nFeatures breakdown :")
  print(f"  • Binary      : {len(binary_features)}")
  print(f"  • Atomic      : {len(atomic_features)}")
  print(f"  • Categorical : {len(categorical_features)}")
  print(f"  • Categories  : {len(categorical_groups)}")
  print(f"  • Integer     : {len(integer_features)}")
  print(f"  • Continuous  : {len(continuous_features)}")
  print()
  table_data = [[f['Feature'], f['Type'], f['Detail']] for f in feature_info]
  print(tabulate(table_data, headers=['Feature', 'Type', 'Detail'], tablefmt='simple'))
  return binary_features, atomic_features, integer_features, continuous_features, categorical_features, categorical_groups_json

def prepare_single_dataset(dataset_name, original_file):
  dataset_config = DATASETS.get(dataset_name) or {}
  exp_enabled = bool(dataset_config.get('exp'))
  target_config = dataset_config.get('target') or {}
  target_col_name = target_config.get('name')
  if not target_col_name:
    raise ValueError(f"No target configuration found for dataset '{dataset_name}' in datasets.json")
  df_header = pd.read_csv(original_file, nrows=0)
  if target_col_name not in df_header.columns:
    raise ValueError(
      f"Configured target column '{target_col_name}' not found in dataset '{dataset_name}'. "
      f"Available columns: {list(df_header.columns)}"
    )
  target_col_idx = df_header.columns.tolist().index(target_col_name)
  dataset_dir = os.path.join(sogar_dir, dataset_name)
  df_cleaned, target_name = clean_dataset(original_file, target_col_idx)
  binary_features, atomic_features, integer_features, continuous_features, categorical_features, categorical_groups = analyze_features(
    df_cleaned, target_name)
  if exp_enabled:
    os.makedirs(dataset_dir, exist_ok=True)
    final_csv_sogar = os.path.join(dataset_dir, f"{dataset_name}.csv")
    df_cleaned.to_csv(final_csv_sogar, index=False)
  distribution = {
    '0': int(len(df_cleaned[df_cleaned[target_name] == 0])),
    '1': int(len(df_cleaned[df_cleaned[target_name] == 1]))
  }
  metadata = {
    'n_rows': int(len(df_cleaned)),
    'n_features': int(len(df_cleaned.columns) - 1),
    'n_atomic': int(len(atomic_features)),
    'n_integer': int(len(integer_features)),
    'n_continuous': int(len(continuous_features)),
    'n_categorical': int(len(categorical_features)),
    'n_categories': int(len(categorical_groups))
  }
  dataset_entry = DATASETS[dataset_name]
  features = {
    'atomic': [f['Feature'] for f in atomic_features],
    'integer': [f['Feature'] for f in integer_features],
    'continuous': [f['Feature'] for f in continuous_features],
    'categorical': list(categorical_features),
    'categorical_groups': categorical_groups,
    'immutable': dataset_entry['immutable'] if 'immutable' in dataset_entry else [],
    'bins': dataset_entry['bins'] if 'bins' in dataset_entry else {},
    'increase': dataset_entry['increase'] if 'increase' in dataset_entry else []
  }
  dataset_entry.pop('immutable', None)
  dataset_entry.pop('bins', None)
  dataset_entry.pop('increase', None)
  dataset_entry['target']['distribution'] = distribution
  dataset_entry['metadata'] = metadata
  dataset_entry['features'] = features
  if exp_enabled:
    print(f"\n Output directory : {dataset_dir}")
    print(f" File created     : {dataset_name}.csv")
  return dataset_entry

metadata_datasets_file = os.path.join(os.path.dirname(str(__file__)), '..', 'metadata', 'metadata.json')


def _prepare(dataset_name):
  original_file = os.path.join(data_dir, f"{dataset_name}.csv")
  print("\n" + "=" * 80)
  print(f"PREPARE DATASET: {dataset_name}")
  print("=" * 80)
  return prepare_single_dataset(dataset_name, original_file)


def _write_metadata(metadata_datasets):
  from util import CompactArrayEncoder
  with open(metadata_datasets_file, 'w') as f:
    f.write(json.dumps(metadata_datasets, cls=CompactArrayEncoder, indent=2))


def prepare_dataset(dataset_name):
  # prepare one dataset and update only its entry in metadata.json
  metadata_datasets = {}
  if os.path.exists(metadata_datasets_file):
    with open(metadata_datasets_file) as f:
      metadata_datasets = json.load(f)
  metadata_datasets[dataset_name] = _prepare(dataset_name)
  _write_metadata(metadata_datasets)


def main():
  metadata_datasets = {}
  for dataset_name in sorted(DATASETS.keys()):
    if DATASETS[dataset_name]['exp']:
      metadata_datasets[dataset_name] = _prepare(dataset_name)
  _write_metadata(metadata_datasets)


if __name__ == '__main__':
  main()
