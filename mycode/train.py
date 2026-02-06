import sys
import os
import argparse
import pickle
import time
import warnings
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import gc

warnings.filterwarnings('ignore', message='Best weights from best epoch are automatically used!')
warnings.filterwarnings('ignore', message='Loading weights from unsupervised pretraining')
warnings.filterwarnings('ignore', message='torch.utils._pytree._register_pytree_node is deprecated')
warnings.filterwarnings('ignore', message='X does not have valid feature names, but LGBMClassifier was fitted with feature names')

SEED = 0
BASE_DIR = 'sogar'
RANDOM_STATE = None
SHUFFLE = False
N_SPLITS = 10
np.random.seed(SEED) # for numpy

from util import DNNClassifier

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
            n_jobs=10
        )
    
    if model_type == 'logistic':
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(
            C=1.0,
            random_state=RANDOM_STATE,
            solver='liblinear'
        )

    if model_type == 'tabnet':
        if feature_types is None:
            raise ValueError("feature_types is required for TabNet model")
        from util import MyTabNetClassifier
        return MyTabNetClassifier(
            feature_types=feature_types,
            verbose=0,
            class_weight='balanced',
            seed=SEED,
            num_workers=0,
            mask_type='sparsemax',
            device_name='cpu'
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
            n_jobs=10
        )

    if model_type == 'mlp':
        from sklearn.neural_network import MLPClassifier
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        mdl = MLPClassifier(hidden_layer_sizes=(50,), max_iter=500, activation='relu', alpha=0.0001)
        return Pipeline(
            steps=[
                ('scaler', StandardScaler()),
                (
                    'mlp',
                    MLPClassifier(
                        hidden_layer_sizes=(50,),
                        activation='relu',
                        alpha=0.0001,
                        max_iter=500,
                        random_state=RANDOM_STATE,
                        verbose=False,
                    ),
                ),
            ]
        )
    if model_type == 'dnn':
        raise ValueError("dnn must be constructed with input_dim")
    raise ValueError(f"Unknown model type: {model_type}. Supported: lightgbm, logistic, tabnet, xgboost, mlp, dnn")

def main():
    parser = argparse.ArgumentParser(description='Train models with StratifiedKFold cross-validation')
    parser.add_argument('dataset', help='Dataset name (e.g., attrition)')
    parser.add_argument('--model', required=True, choices=['lightgbm', 'logistic', 'tabnet', 'xgboost', 'mlp', 'dnn'], help='Model type to train')
    args = parser.parse_args()
    # Paths - base folder is sogar/
    dataset_dir = os.path.join(BASE_DIR, args.dataset)
    data_file = os.path.join(dataset_dir, f"{args.dataset}.csv")
    # Check if data file exists
    if not os.path.exists(data_file):
        print(f" Data file not found: {data_file}")
        sys.exit(1)
    binarized_path = os.path.join(dataset_dir, 'binarized.csv')
    if not os.path.exists(binarized_path):
        print(f"  Binarized.csv not found at {binarized_path}")
        sys.exit(1)
    print(f"\n{'=' * 80}")
    print(f"K-FOLD TRAINING, {N_SPLITS} splits")
    print(f"{'=' * 80}")
    print(f"\nDataset : {args.dataset}")
    print(f"Model     : {args.model}")
    print(f"Data file : {data_file}")

    df = pd.read_csv(data_file)
    target_col = df.columns[-1]
    X = df.drop(target_col, axis=1)
    y = df[target_col]
    
    print(f"\nData shape         : {df.shape}")
    print(f"Target column      : {target_col}")
    print(f"Class distribution : {dict(y.value_counts())}")
    
    if args.model == 'tabnet':
        feature_types = get_feature_types(X)
    else:
        feature_types = None
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=SHUFFLE, random_state=RANDOM_STATE)

    m = {
        'train_acc': [],
        'test_acc': [],
        'test_precision': [],
        'test_recall': [],
        'test_f1': [],
        'train_pred_1': [],
        'test_pred_1': [],
        'dataset': args.dataset,
        'model': args.model,
        'n_splits': N_SPLITS,
        'target': target_col,
        'train_size': [],
        'test_size': []
    }

    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), start=1):
        fold_t0 = time.time()
        print(f"\n{'='*60}")
        print(f"FOLD {fold}/{N_SPLITS}")
        print(f"{'='*60}")
        
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        output_dir = os.path.join(dataset_dir, args.model, f"f{fold}")
        os.makedirs(output_dir, exist_ok=True)

        print(f"\nTraining {args.model} model...\n")
        if args.model == 'dnn':
            model = DNNClassifier(input_dim=X_train.shape[1])
        else:
            model = create_model(args.model, feature_types)
        
        if args.model == 'tabnet':
            X_train_fit = X_train.values.astype(np.float32)
            y_train_fit = y_train.values.astype(np.int64)
        elif args.model == 'lightgbm':
            X_train_fit = X_train.values
            y_train_fit = y_train.values
        elif args.model == 'dnn':
            X_train_raw = X_train.values.astype(np.float32)
            X_test_raw = X_test.values.astype(np.float32)

            norm_mean = X_train_raw.mean(axis=0)
            norm_std = X_train_raw.std(axis=0)
            norm_std = np.where(norm_std == 0, 1.0, norm_std)

            model.set_normalization(norm_mean, norm_std)

            X_train_fit = X_train_raw
            X_test_fit = X_test_raw
            y_train_fit = y_train.values.astype(np.int64)
        else:
            X_train_fit = X_train.values
            y_train_fit = y_train.values

        if args.model == 'tabnet':
            X_vl_fit = X_test.values.astype(np.float32)
            y_vl_fit = y_test.values.astype(np.int64)
            model.fit(X_train_fit, y_train_fit, X_vl=X_vl_fit, y_vl=y_vl_fit)
        else:
            model.fit(X_train_fit, y_train_fit)
        
        if args.model == 'dnn':
            with open(os.path.join(output_dir, 'trained_model.pkl'), 'wb') as p:
                pickle.dump(model, p)
        else:
            with open(os.path.join(output_dir, 'trained_model.pkl'), 'wb') as p:
                pickle.dump(model, p)
        
        train_data = pd.concat([X_train, y_train], axis=1)
        train_data_path = os.path.join(output_dir, 'train_data.csv')
        train_data.to_csv(train_data_path, index=False)
        
        if args.model == 'tabnet':
            train_preds = model.predict(X_train.values.astype(np.float32))
            test_preds = model.predict(X_test.values.astype(np.float32))
        elif args.model == 'lightgbm':
            train_preds = model.predict(X_train.values)
            test_preds = model.predict(X_test.values)
        elif args.model == 'dnn':
            train_preds = model.predict(X_train_fit)
            test_preds = model.predict(X_test_fit)
        else:
            train_preds = model.predict(X_train.values)
            test_preds = model.predict(X_test.values)
        
        # Get train instances predicted as 1
        train_pred_1_mask = train_preds == 1
        train_pred_1 = pd.concat([X_train[train_pred_1_mask], y_train[train_pred_1_mask]], axis=1)
        train_pred_1_path = os.path.join(output_dir, 'train_instances_predicted_1.csv')
        train_pred_1.to_csv(train_pred_1_path, index=False)
        
        # Get test instances predicted as 1
        test_pred_1_mask = test_preds == 1
        test_pred_1 = pd.concat([X_test[test_pred_1_mask], y_test[test_pred_1_mask]], axis=1)
        test_pred_1_path = os.path.join(output_dir, 'test_instances_predicted_1.csv')
        test_pred_1.to_csv(test_pred_1_path, index=False)
        
        concatenated = pd.concat([train_pred_1, test_pred_1], ignore_index=True)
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

        m['train_acc'].append(accuracy_score(y_train.values, train_preds))
        m['test_acc'].append(accuracy_score(y_test.values, test_preds))
        m['test_precision'].append(precision_score(y_test.values, test_preds))
        m['test_recall'].append(recall_score(y_test.values, test_preds))
        m['test_f1'].append(f1_score(y_test.values, test_preds))
        m['train_pred_1'].append(train_pred_1_mask.sum())
        m['test_pred_1'].append(test_pred_1_mask.sum())
        m['train_size'].append(len(X_train))
        m['test_size'].append(len(X_test))
        
        idx = fold - 1
        fold_seconds = time.time() - fold_t0
        summary_lines = [
            f"   Fold              : {fold} from {N_SPLITS}",
            f"   Model             : {args.model}",
            f"   Dataset           : {args.dataset} ({len(df)} x {len(X.columns)})",
            f"   Target            : {target_col} (0 = {(y == 0).sum()}, 1 = {(y == 1).sum()})",
            f"   Train size        : {len(X_train)} ({len(X_train)/len(X)*100:.1f}%)",
            f"   Test size         : {len(X_test)} ({len(X_test)/len(X)*100:.1f}%)",
            f"   Fold time (s)     : {fold_seconds:.2f}",
            f"   Train accuracy    : {m['train_acc'][idx]:.6f}",
            f"   Test accuracy     : {m['test_acc'][idx]:.6f}",
            f"   Test precision    : {m['test_precision'][idx]:.6f}",
            f"   Test recall       : {m['test_recall'][idx]:.6f}",
            f"   Test F1 score     : {m['test_f1'][idx]:.6f}",
            f"   Train predicted=1 : {m['train_pred_1'][idx]}",
            f"   Test predicted=1  : {m['test_pred_1'][idx]}"
        ]

        lines = '\n'.join(summary_lines)
        print(lines)
        open(os.path.join(output_dir, 'train.log'), 'w').write(lines)
        if args.model == 'tabnet':
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
            except Exception:
                pass
            del model
            gc.collect()

    print(f"\n{'=' * 80}")
    print(f"### TRAINING COMPLETE")
    print(f"{'=' * 80}")
    print(f"\nResults saved in: {dataset_dir}/{args.model}/f1 to f{N_SPLITS}")
    print(f"Each fold contains:")
    print(f"  - trained_model.pkl")
    print(f"  - train_data.csv")
    print(f"  - train_instances_predicted_1.csv - for debug")
    print(f"  - test_instances_predicted_1.csv - for debug")
    print(f"  - concatenated_instances.csv - train + test predicted 1 streed format to create prediction_cache.bin from cache.py")
    print(f"  - train_instances_predicted_1_streed.csv - used by STREED")
    print(f"  - test_instances_predicted_1_streed.csv - used by STREED")
    print(f"  - train.log")
    report(df, m, X, (y == 0).sum(), (y == 1).sum())

def report(df, m, X, y_0, y_1):
    header = f"""# Training Results - mean values for {m['n_splits']} folds- {m['dataset']}

Shape: {len(df)} x {len(X.columns)} (0 = {y_0}, 1 = {y_1}), Train = {m['train_size'][0]}, Test = {m['test_size'][0]}, Target = {m['target']}

| Model | Train Acc | Test Acc | Test Precision | Test Recall | Test F1 | Train Pred=1 | Test Pred=1 |
|-------|----------:|----------:|---------------:|------------:|--------:|-------------:|------------:|
"""

    model_row = f"| **{m['model']}** | {np.mean(m['train_acc']):.6f} | {np.mean(m['test_acc']):.6f} | {np.mean(m['test_precision']):.6f} | {np.mean(m['test_recall']):.6f} | {np.mean(m['test_f1']):.6f} | {int(round(np.mean(m['train_pred_1'])))} | {int(round(np.mean(m['test_pred_1'])))} |\n"
    train_md_path = os.path.join(os.path.join(BASE_DIR, m['dataset']), 'train.md')
    if os.path.exists(train_md_path):
        lines = open(train_md_path, 'r').readlines()
        model_rows = {}
        for line in lines:
            if line.startswith('| ') and not line.startswith('| Model'):
                model_name = line.split('|')[1].strip().strip('*')
                model_rows[model_name] = line
        model_rows[m['model']] = model_row
        content = header + ''.join(model_rows.values())
    else:
        content = header + model_row
    open(train_md_path, 'w').write(content)

if __name__ == '__main__':
    main()

