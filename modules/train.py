import sys
import os
# deterministic cuBLAS for reproducible DNN training (must be set before CUDA is initialized)
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import time
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import json


SEED = 0
BASE_DIR = os.path.join(os.path.dirname(str(__file__)), '..', 'results', 'sogar')
RANDOM_STATE = None
SHUFFLE = False
METRICS_FILE = 'train_metrics.json'
TABNET_VAL_SIZE = 0.1
DATASETS_FILE = os.path.join(os.path.dirname(str(__file__)), '..', 'metadata', 'datasets.json')
np.random.seed(SEED)

from util_gpu import DNNClassifier, MyTabNetClassifier

def get_feature_types(df):
  feature_types = []
  for col in df.columns:
    unique_vals = df[col].dropna().unique()
    if len(unique_vals) <= 2 and set(unique_vals).issubset({0, 1, 0.0, 1.0}):
      feature_types.append('B')
    elif df[col].dtype in ['int64', 'int32'] or (df[col] == df[col].astype(int)).all():
      feature_types.append('I')
    else:
      feature_types.append('C')
  return feature_types

def create_model(model_type, feature_types=None):
  if model_type == 'lightgbm':
    import lightgbm as lgb
    return lgb.LGBMClassifier(
      n_estimators=100,
      num_leaves=16,
      objective='binary',
      class_weight='balanced',
      random_state=RANDOM_STATE,
      verbose=-1,
      n_jobs=10,
      # CPU: repeatable and the same model with or without a GPU (CUDA training differs run to run)
      device='cpu'
    )

  if model_type == 'tabnet':
    if feature_types is None:
      raise ValueError("feature_types is required for TabNet model")
    from util_gpu import MyTabNetClassifier
    return MyTabNetClassifier(
      feature_types=feature_types,
      verbose=0,
      class_weight='balanced',
      seed=SEED,
      num_workers=0,
      mask_type='sparsemax',
      max_epochs=1000,  # 1000
      patience=50,  # 50
      n_jobs=8,
      device_name='cuda'
    )

  if model_type == 'xgboost':
    import xgboost as xgb
    return xgb.XGBClassifier(
      n_estimators=100,
      max_depth=4,
      learning_rate=0.1,
      random_state=RANDOM_STATE,
      scale_pos_weight=1,
      verbosity=0,
      n_jobs=8,
      tree_method='hist',
      # CPU: the same model with or without a GPU
      device='cpu'
    )

  if model_type == 'dnn':
    raise ValueError("dnn must be constructed with input_dim")
  raise ValueError(f"Unknown model type: {model_type}. Supported: lightgbm, tabnet, xgboost, dnn")


def save_model(model, model_type, output_dir):
  if model_type == 'xgboost':
    path = os.path.join(output_dir, 'trained_model.json')
    model.get_booster().save_model(path)
  elif model_type == 'lightgbm':
    path = os.path.join(output_dir, 'trained_model.txt')
    model.booster_.save_model(path)
  elif model_type == 'dnn':
    import torch
    path = os.path.join(output_dir, 'trained_model.pt')
    torch.save({
      'params': {
        'input_dim': model.input_dim, 'width': model.width, 'depth': model.depth,
        'dropout': model.dropout, 'lr': model.lr, 'batch_size': model.batch_size,
        'epochs': model.epochs, 'weight_decay': model.weight_decay, 'seed': model.seed,
      },
      'norm_mean': model.norm_mean,
      'norm_std': model.norm_std,
      'state_dict': model.state_dict(),
    }, path)
  elif model_type == 'tabnet':
    path = model.classifier.save_model(os.path.join(output_dir, 'trained_model'))
  else:
    raise ValueError(f"Unknown model type: {model_type}")
  return path


def load_model(model_type, output_dir, device='cuda'):
  if model_type == 'xgboost':
    import xgboost as xgb
    model = xgb.XGBClassifier()
    model.load_model(os.path.join(output_dir, 'trained_model.json'))
    model.set_params(device=device)
    return model
  if model_type == 'lightgbm':
    import lightgbm as lgb
    return lgb.Booster(model_file=os.path.join(output_dir, 'trained_model.txt'))
  if model_type == 'dnn':
    import torch
    ckpt = torch.load(os.path.join(output_dir, 'trained_model.pt'), map_location='cpu', weights_only=False)
    model = DNNClassifier(**ckpt['params'], device=device)
    model.set_normalization(ckpt['norm_mean'], ckpt['norm_std'])
    model.load_state_dict(ckpt['state_dict'])
    return model
  if model_type == 'tabnet':
    from pytorch_tabnet.tab_model import TabNetClassifier
    clf = TabNetClassifier(device_name=device)
    clf.load_model(os.path.join(output_dir, 'trained_model.zip'))
    return clf
  raise ValueError(f"Unknown model type: {model_type}")


def load_datasets_config():
  with open(DATASETS_FILE) as f:
    return json.load(f)


def main():
  datasets = load_datasets_config()
  parser = argparse.ArgumentParser(description='Train models with StratifiedKFold cross-validation')
  parser.add_argument('dataset', choices=sorted(datasets), help='Dataset name (e.g., attrition)')
  parser.add_argument('--model', required=True, choices=['lightgbm', 'tabnet', 'xgboost', 'dnn'],
                      help='Model type to train')
  parser.add_argument('--fold', required=True, type=int, help='Fold to train (1..n_folds of the dataset)')
  args = parser.parse_args()
  n_splits = datasets[args.dataset]['n_folds']
  if not 1 <= args.fold <= n_splits:
    parser.error(f"--fold must be between 1 and {n_splits} for dataset '{args.dataset}'")
  if train_fold(args.dataset, args.model, args.fold, n_splits) is None:
    sys.exit(1)


def train_fold(dataset, model_type, fold, n_splits):
  # trains one fold, writes its outputs to sogar/<dataset>/<model>/f<fold>/ and returns the fitted model
  dataset_dir = os.path.join(BASE_DIR, dataset)
  data_file = os.path.join(dataset_dir, f"{dataset}.csv")
  if not os.path.exists(data_file):
    print(f" Data file not found: {data_file}")
    return None
  binarized_path = os.path.join(dataset_dir, 'binarized.csv')
  if not os.path.exists(binarized_path):
    print(f"  Binarized.csv not found at {binarized_path}")
    return None
  print(f"\n{'=' * 80}")
  print(f"K-FOLD TRAINING, fold {fold} of {n_splits} splits")
  print(f"{'=' * 80}")
  print(f"\nDataset : {dataset}")
  print(f"Model     : {model_type}")
  print(f"Fold      : {fold}")
  print(f"Data file : {data_file}")

  df = pd.read_csv(data_file)
  target_col = df.columns[-1]
  x = df.drop(target_col, axis=1)
  y = df[target_col]

  print(f"\nData shape         : {df.shape}")
  print(f"Target column      : {target_col}")
  print(f"Class distribution : {y.value_counts().to_dict()}")

  if model_type == 'tabnet':
    feature_types = get_feature_types(x)
  else:
    feature_types = None
  skf = StratifiedKFold(n_splits=n_splits, shuffle=SHUFFLE, random_state=RANDOM_STATE)
  fold_t0 = time.time()
  train_idx, test_idx = list(skf.split(x, y))[fold - 1]
  print(f"\n{'=' * 60}")
  print(f"FOLD {fold}/{n_splits}")
  print(f"{'=' * 60}")

  x_train, x_test = x.iloc[train_idx], x.iloc[test_idx]
  y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

  output_dir = os.path.join(dataset_dir, model_type, f"f{fold}")
  os.makedirs(output_dir, exist_ok=True)

  print(f"\nTraining {model_type} model...\n")
  if model_type == 'dnn':
    model = DNNClassifier(input_dim=x.shape[1])
  else:
    model = create_model(model_type, feature_types)

  x_vl_fit = None
  y_vl_fit = None
  if model_type == 'tabnet':
    # early stopping / best-epoch selection uses a split of the training fold, never the test fold
    x_tr, x_vl, y_tr, y_vl = train_test_split(x_train, y_train, test_size=TABNET_VAL_SIZE, stratify=y_train,
                                              random_state=SEED)
    x_train_fit = x_tr.values.astype(np.float32)
    y_train_fit = y_tr.values
    x_vl_fit = x_vl.values.astype(np.float32)
    y_vl_fit = y_vl.values
  elif model_type in ('lightgbm', 'xgboost'):
    x_train_fit = x_train.values
    y_train_fit = y_train.values
  elif model_type == 'dnn':
    x_train_raw = x_train.to_numpy(dtype=np.float32)

    norm_mean = x_train_raw.mean(axis=0)
    norm_std = x_train_raw.std(axis=0)
    norm_std = np.where(norm_std == 0, 1.0, norm_std)

    assert isinstance(model, DNNClassifier)
    model.set_normalization(norm_mean, norm_std)

    x_train_fit = x_train_raw
    y_train_fit = y_train.values
  else:
    raise ValueError(f"Unknown model : {model_type}")

  if model_type == 'tabnet':
    assert isinstance(model, MyTabNetClassifier)
    model.fit(x_train_fit, y_train_fit, x_vl=x_vl_fit, y_vl=y_vl_fit)
    print(f"TabNet device: {next(model.classifier.network.parameters()).device}")
  else:
    model.fit(x_train_fit, y_train_fit)

  save_model(model, model_type, output_dir)

  train_data: pd.DataFrame = pd.concat([x_train, y_train], axis=1)
  train_data_path = os.path.join(output_dir, 'train_data.csv')
  train_data.to_csv(train_data_path, index=False)

  if model_type == 'tabnet':
    train_preds = model.predict(x_train.values.astype(np.float32))
    test_preds = model.predict(x_test.values.astype(np.float32))
  elif model_type == 'lightgbm':
    train_preds = model.predict(x_train.values)
    test_preds = model.predict(x_test.values)
  elif model_type == 'dnn':
    train_preds = model.predict(x_train_fit)
    test_preds = model.predict(x_test.values.astype(np.float32))
  else:
    train_preds = model.predict(x_train.values)
    test_preds = model.predict(x_test.values)

  train_pred_1_mask = train_preds == 1
  train_pred_1: pd.DataFrame = pd.concat([x_train.loc[train_pred_1_mask], y_train.loc[train_pred_1_mask]], axis=1)
  train_pred_1_path = os.path.join(output_dir, 'train_instances_predicted_1.csv')
  train_pred_1.to_csv(train_pred_1_path, index=False)

  test_pred_1_mask = test_preds == 1
  test_pred_1: pd.DataFrame = pd.concat([x_test.loc[test_pred_1_mask], y_test.loc[test_pred_1_mask]], axis=1)
  test_pred_1_path = os.path.join(output_dir, 'test_instances_predicted_1.csv')
  test_pred_1.to_csv(test_pred_1_path, index=False)

  concatenated: pd.DataFrame = pd.concat([train_pred_1, test_pred_1], ignore_index=True)
  concatenated_path = os.path.join(output_dir, 'concatenated_instances.csv')
  concatenated.to_csv(concatenated_path, index=False)

  binarized_df = pd.read_csv(binarized_path)

  train_pred_1_indices = train_pred_1.index.tolist()
  test_pred_1_indices = test_pred_1.index.tolist()

  train_binarized = binarized_df.loc[train_pred_1_indices].copy()
  test_binarized = binarized_df.loc[test_pred_1_indices].copy()

  target_col_bin = binarized_df.columns[-1]

  train_binarized[target_col_bin] = 1
  test_binarized[target_col_bin] = 1

  cols = [target_col_bin] + [c for c in train_binarized.columns if c != target_col_bin]
  train_binarized = train_binarized[cols]
  test_binarized = test_binarized[cols]

  train_streed_path = os.path.join(output_dir, 'train_instances_predicted_1_streed.csv')
  train_binarized.to_csv(train_streed_path, index=False, header=False, sep=' ')

  test_streed_path = os.path.join(output_dir, 'test_instances_predicted_1_streed.csv')
  test_binarized.to_csv(test_streed_path, index=False, header=False, sep=' ')

  fold_seconds = time.time() - fold_t0
  fm = {
    'train_acc': float(accuracy_score(y_train.values, train_preds)),
    'test_acc': float(accuracy_score(y_test.values, test_preds)),
    'test_precision': float(precision_score(y_test.values, test_preds)),
    'test_recall': float(recall_score(y_test.values, test_preds)),
    'test_f1': float(f1_score(y_test.values, test_preds)),
    'train_pred_1': int(np.count_nonzero(train_pred_1_mask)),
    'test_pred_1': int(np.count_nonzero(test_pred_1_mask)),
    'train_size': len(x_train),
    'test_size': len(x_test),
  }
  with open(os.path.join(output_dir, METRICS_FILE), 'w') as f:
    json.dump(fm, f, indent=2)

  summary_lines = [
    f"   Fold              : {fold} from {n_splits}",
    f"   Model             : {model_type}",
    f"   Dataset           : {dataset} ({len(df)} x {len(x.columns)})",
    f"   Target            : {target_col} (0 = {(y == 0).sum()}, 1 = {(y == 1).sum()})",
    f"   Train size        : {len(x_train)} ({len(x_train) / len(x) * 100:.1f}%)",
    f"   Test size         : {len(x_test)} ({len(x_test) / len(x) * 100:.1f}%)",
    f"   Fold time (s)     : {fold_seconds:.2f}",
    f"   Train accuracy    : {fm['train_acc']:.6f}",
    f"   Test accuracy     : {fm['test_acc']:.6f}",
    f"   Test precision    : {fm['test_precision']:.6f}",
    f"   Test recall       : {fm['test_recall']:.6f}",
    f"   Test F1 score     : {fm['test_f1']:.6f}",
    f"   Train predicted=1 : {fm['train_pred_1']}",
    f"   Test predicted=1  : {fm['test_pred_1']}"
  ]

  lines = '\n'.join(summary_lines)
  print(lines)
  open(os.path.join(output_dir, 'train.log'), 'w').write(lines)

  print(f"\n{'=' * 80}")
  print(f"### TRAINING COMPLETE - fold {fold}")
  print(f"{'=' * 80}")
  print(f"\nResults saved in: {output_dir}")
  print(f"Contains:")
  print(f"  - trained_model.(json|txt|pt|zip) - xgboost|lightgbm|dnn|tabnet")
  print(f"  - train_data.csv")
  print(f"  - train_instances_predicted_1.csv - for debug")
  print(f"  - test_instances_predicted_1.csv - for debug")
  print(f"  - concatenated_instances.csv - train + test predicted 1 streed format to create prediction_cache.bin from cache.py")
  print(f"  - train_instances_predicted_1_streed.csv - used by STREED")
  print(f"  - test_instances_predicted_1_streed.csv - used by STREED")
  print(f"  - train.log")
  print(f"  - {METRICS_FILE}")
  report(dataset, model_type, n_splits, target_col, df, x, (y == 0).sum(), (y == 1).sum())
  return model

def report(dataset, model_type, n_splits, target_col, df, x, y_0, y_1):
  model_dir = os.path.join(BASE_DIR, dataset, model_type)
  folds = []
  for k in range(1, n_splits + 1):
    path = os.path.join(model_dir, f"f{k}", METRICS_FILE)
    if os.path.exists(path):
      with open(path) as f:
        folds.append(json.load(f))
  if not folds:
    return

  def mean(key):
    return float(np.mean([fm[key] for fm in folds]))

  header = f"""
     Training Results - mean values for folds - {dataset}

Shape: {len(df)} x {len(x.columns)} (0 = {y_0}, 1 = {y_1}), Train = {folds[0]['train_size']}, Test = {folds[0]['test_size']}, Target = {target_col}

| Model | Folds | Train Acc | Test Acc | Test Precision | Test Recall | Test F1 | Train Pred=1 | Test Pred=1 |
|-------|------:|----------:|----------:|---------------:|------------:|--------:|-------------:|------------:|
"""

  model_row: str = f"| **{model_type}** | {len(folds)}/{n_splits} | {mean('train_acc'):.6f} | {mean('test_acc'):.6f} | {mean('test_precision'):.6f} | {mean('test_recall'):.6f} | {mean('test_f1'):.6f} | {int(round(mean('train_pred_1')))} | {int(round(mean('test_pred_1')))} |\n"
  train_md_path = os.path.join(BASE_DIR, dataset, 'train.md')
  if os.path.exists(train_md_path):
    lines = open(train_md_path, 'r').readlines()
    model_rows = {}
    for line in lines:
      if line.startswith('| ') and not line.startswith('| Model'):
        model_name = line.split('|')[1].strip().strip('*')
        model_rows[model_name] = line
    model_rows[model_type] = model_row
    content = header + ''.join(model_rows.values())
  else:
    content = header + model_row
  open(train_md_path, 'w').write(content)


if __name__ == '__main__':
  main()
