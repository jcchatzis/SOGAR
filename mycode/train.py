"""
Train models with StratifiedKFold cross-validation
Usage:
    python train.py <dataset> --model <model>
Examples:
    python train.py attrition --model lightgbm
    python train.py attrition --model logistic
    python train.py attrition --model tabnet
"""
import sys
import os
import argparse
import pickle
import warnings
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from util import MyTabNetClassifier

# Suppress TabNet warnings
warnings.filterwarnings('ignore', message='Best weights from best epoch are automatically used!')
warnings.filterwarnings('ignore', message='Loading weights from unsupervised pretraining')
warnings.filterwarnings('ignore', message='torch.utils._pytree._register_pytree_node is deprecated')

np.random.seed(0)
def get_feature_types(df):
    """
    Infer feature types from dataframe.
    Returns list of 'B' (binary), 'I' (integer), or 'C' (continuous) for each feature.
    """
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
    """
    Create a model instance based on model type.
    Args:
        model_type: 'lightgbm', 'logistic', or 'tabnet'
        feature_types: List of feature types (required for tabnet)
    Returns:
        Model instance
    """
    if model_type == 'lightgbm':
        import lightgbm as lgb
        return lgb.LGBMClassifier(
            n_estimators=100,
            num_leaves=16,
            # for compute hinge, 01, logloss (for hinge predict with raw_score=True)
            objective='binary',
            class_weight='balanced',
            verbose=-1,
            n_jobs=1
        )
    
    elif model_type == 'logistic':
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(
            # for compute hinge, 01, logloss (for hinge predict with decision_function())
            penalty='l2',
            C=1.0,
            solver='liblinear'
        )
    
    elif model_type == 'tabnet':
        if feature_types is None:
            raise ValueError("feature_types is required for TabNet model")
        
        return MyTabNetClassifier(
            # for compute hinge, 01, logloss (for hinge use model.network())
            feature_types=feature_types,
            verbose=0,
            class_weight='balanced',
            device_name='cuda'  # 'auto', 'cuda', 'cuda:0', 'cpu'
        )
    
    elif model_type == 'xgboost':
        import xgboost as xgb
        return xgb.XGBClassifier(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.1,
            # for compute hinge, 01, logloss (for hinge predict with output_margin=True)
            objective='binary:logistic',
            scale_pos_weight=1,  # Adjust for class imbalance if needed
            use_label_encoder=False,
            eval_metric='logloss',
            verbosity=0,
            n_jobs=1
        )
    
    else:
        raise ValueError(f"Unknown model type: {model_type}. Supported: lightgbm, logistic, tabnet, xgboost")


def main():
    parser = argparse.ArgumentParser(description='Train models with StratifiedKFold cross-validation')
    parser.add_argument('dataset', help='Dataset name (e.g., attrition)')
    parser.add_argument('--model', required=True, choices=['lightgbm', 'logistic', 'tabnet', 'xgboost'], help='Model type to train')
    args = parser.parse_args()
    # Paths - base folder is sogar/
    dataset_dir = os.path.join('sogar', args.dataset)
    data_file = os.path.join(dataset_dir, f"{args.dataset}.csv")
    # Check if data file exists
    if not os.path.exists(data_file):
        print(f"❌ Data file not found: {data_file}")
        sys.exit(1)
    n_splits = 10
    print(f"\n{'=' * 80}")
    print(f"K-FOLD TRAINING, {n_splits} splits")
    print(f"{'=' * 80}")
    print(f"\nDataset : {args.dataset}")
    print(f"Model     : {args.model}")
    print(f"Data file : {data_file}")
    
    # Load data
    df = pd.read_csv(data_file)
    target_col = df.columns[-1]
    X = df.drop(target_col, axis=1)
    y = df[target_col]
    
    print(f"\nData shape        : {df.shape}")
    print(f"Target column      : {target_col}")
    print(f"Class distribution : {dict(y.value_counts())}")
    
    # Get feature types for TabNet
    feature_types = get_feature_types(X)
    
    # StratifiedKFold with 10 splits
    skf = StratifiedKFold(n_splits=n_splits)

    for fold_num, (train_idx, test_idx) in enumerate(skf.split(X, y), start=1):
        print(f"\n{'='*60}")
        print(f"FOLD {fold_num}/{n_splits}")
        print(f"{'='*60}")
        
        # Split data
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        
        print(f"Train size : {len(X_train)} ({len(X_train)/len(X)*100:.1f}%)")
        print(f"Test size  : {len(X_test)} ({len(X_test)/len(X)*100:.1f}%)")
        
        # Create output directory
        output_dir = os.path.join(dataset_dir, args.model, f"f{fold_num}")
        os.makedirs(output_dir, exist_ok=True)

        # Create and train model
        print(f"\nTraining {args.model} model...")
        model = create_model(args.model, feature_types)
        
        # Convert to numpy for TabNet
        if args.model.lower() == 'tabnet':
            X_train_fit = X_train.values.astype(np.float32)
            y_train_fit = y_train.values.astype(np.int64)
            model.fit(X_train_fit, y_train_fit)
        else:
            model.fit(X_train, y_train)
        
        # Save trained model
        model_path = os.path.join(output_dir, 'trained_model.pkl')
        with open(model_path, 'wb') as f:
            pickle.dump(model, f)
        
        # Save train data
        train_data = pd.concat([X_train, y_train], axis=1)
        train_data_path = os.path.join(output_dir, 'train_data.csv')
        train_data.to_csv(train_data_path, index=False)
        
        # Predict on train data
        if args.model.lower() == 'tabnet':
            train_preds = model.predict(X_train.values.astype(np.float32))
        else:
            train_preds = model.predict(X_train)
        
        # Get train instances predicted as 1
        train_pred_1_mask = train_preds == 1
        train_pred_1 = pd.concat([X_train[train_pred_1_mask], y_train[train_pred_1_mask]], axis=1)
        train_pred_1_path = os.path.join(output_dir, 'train_instances_predicted_1.csv')
        train_pred_1.to_csv(train_pred_1_path, index=False)
        
        # Predict on test data
        if args.model.lower() == 'tabnet':
            test_preds = model.predict(X_test.values.astype(np.float32))
        else:
            test_preds = model.predict(X_test)
        
        # Get test instances predicted as 1
        test_pred_1_mask = test_preds == 1
        test_pred_1 = pd.concat([X_test[test_pred_1_mask], y_test[test_pred_1_mask]], axis=1)
        test_pred_1_path = os.path.join(output_dir, 'test_instances_predicted_1.csv')
        test_pred_1.to_csv(test_pred_1_path, index=False)
        
        # Concatenate train and test predicted=1
        concatenated = pd.concat([train_pred_1, test_pred_1], ignore_index=True)
        concatenated_path = os.path.join(output_dir, 'concatenated_instances.csv')
        concatenated.to_csv(concatenated_path, index=False)
        
        # Create STREED format files from binarized.csv
        binarized_path = os.path.join(dataset_dir, 'binarized.csv')
        if os.path.exists(binarized_path):
            binarized_df = pd.read_csv(binarized_path)
            
            # Get indices of predicted=1 instances in the SAME ORDER as non-STREED files
            # X_train and X_test preserve original indices, so we use them directly
            train_pred_1_indices = train_pred_1.index.tolist()
            test_pred_1_indices = test_pred_1.index.tolist()
            
            # Get binarized rows in same order as non-STREED files
            train_binarized = binarized_df.loc[train_pred_1_indices].copy()
            test_binarized = binarized_df.loc[test_pred_1_indices].copy()
            
            # Get target column name (last column)
            target_col_bin = binarized_df.columns[-1]
            
            # Set target to 1 for all (since these are predicted=1)
            train_binarized[target_col_bin] = 1
            test_binarized[target_col_bin] = 1
            
            # Reorder columns: target first, then features
            cols = [target_col_bin] + [c for c in train_binarized.columns if c != target_col_bin]
            train_binarized = train_binarized[cols]
            test_binarized = test_binarized[cols]
            
            # Save as STREED format (space-separated, no header)
            train_streed_path = os.path.join(output_dir, 'train_instances_predicted_1_streed.csv')
            train_binarized.to_csv(train_streed_path, index=False, header=False, sep=' ')

            test_streed_path = os.path.join(output_dir, 'test_instances_predicted_1_streed.csv')
            test_binarized.to_csv(test_streed_path, index=False, header=False, sep=' ')
        else:
            print(f"⚠️  binarized.csv not found at {binarized_path}, skipping STREED files")

        # Print fold summary
        train_acc = (train_preds == y_train.values).mean()
        test_acc = (test_preds == y_test.values).mean()
        print(f"\n📊  Fold {fold_num} Summary:")
        print(f"   Train accuracy    : {train_acc:.4f}")
        print(f"   Test accuracy     : {test_acc:.4f}")
        print(f"   Train predicted=1 : {train_pred_1_mask.sum()}/{len(train_preds)}")
        print(f"   Test predicted=1  : {test_pred_1_mask.sum()}/{len(test_preds)}")
    
    print(f"\n{'=' * 80}")
    print(f"✅ TRAINING COMPLETE")
    print(f"{'=' * 80}")
    print(f"\nResults saved in: {dataset_dir}/{args.model}/f1 to f{n_splits}")
    print(f"Each fold contains:")
    print(f"  - trained_model.pkl")
    print(f"  - train_data.csv")
    print(f"  - train_instances_predicted_1.csv")
    print(f"  - test_instances_predicted_1.csv")
    print(f"  - concatenated_instances.csv")
    print(f"  - train_instances_predicted_1_streed.csv (STREED format)")
    print(f"  - test_instances_predicted_1_streed.csv (STREED format)")
    print(f"  - value_cdf_cache.json")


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
