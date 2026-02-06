import argparse
import os
import subprocess
import sys
import time

PARAMS = {
    'attrition': {
        'max_depth': 2,
        'min_leaf_size': 10
    },
    'bank': {
        'max_depth': 3,
        'min_leaf_size': 10
    },
    'german': {
        'max_depth': 3,
        'min_leaf_size': 10
    },
    'adult': {
        'max_depth': 3,
        'min_leaf_size': 100
    }
}
TIME = 7200
FOLDS = 10
def main():
    parser = argparse.ArgumentParser(add_help=True)
    parser.add_argument("--dataset", required=True, type=str, choices=["attrition", "bank", "german", "adult"])
    parser.add_argument(
        "--model",
        required=True,
        type=str,
        choices=["lightgbm", "logistic", "tabnet", "xgboost", "mlp", "dnn"],
    )
    parser.add_argument("--max-depth", type=int, choices=[2, 3], default=3)
    parser.add_argument("--time", type=int, default=TIME)
    args = parser.parse_args()

    if args.max_depth is None:
        args.max_depth = PARAMS[args.dataset]["max_depth"]

    script_dir = os.path.dirname(os.path.abspath(__file__))
    py = sys.executable or "python3"
    train_py = os.path.join(script_dir, "train.py")
    cache_py = os.path.join(script_dir, "cache.py")
    streed_py = os.path.join(script_dir, "streed.py")
    log_dir = os.path.join(script_dir, "sogar", args.dataset, args.model)
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, "sogar.log")
    t0 = time.time()
    print(f"### Dataset {args.dataset} ##########")
    print(f" - Log File sogar/{args.dataset}/{args.model}/sogar.log")
    print(f" - Train model {args.model} 10 folds")
    with open(log_path, 'w', buffering=1) as LOGF:
        subprocess.run([py, "-u", train_py, args.dataset, "--model", args.model], cwd=script_dir, check=True, stdout=LOGF)
        LOGF.flush()
    print(f"  * Model trained in {time.time() - t0:.2f} seconds for 10 folds\n")
    for fold in range(1, FOLDS + 1):
        t1 = time.time()
        print(f"### FOLD {fold} ##########")
        print(" - Create cache...")
        t2 = time.time()
        with open(log_path, 'a', buffering=1) as LOGF:
            ret = subprocess.run([py, "-u", cache_py, args.dataset, "--model", args.model, "--fold", str(fold)], cwd=script_dir, stdout=LOGF)
            if (ret.returncode != 0):
                print(f"  * STreeD failed with return code {ret.returncode}, details in {log_path}")
                sys.exit(ret.returncode)
            LOGF.flush()
        print(f"  * Cache created in {time.time() - t2:.2f} seconds")
        print(" - Run STreeD...")
        t3 = time.time()
        with open(log_path, 'a', buffering=1) as LOGF:
            ret = subprocess.run([py, "-u", streed_py,
                "--dataset", args.dataset, "--model", args.model, "--fold", str(fold),
                "--max-depth", str(args.max_depth), "--min-leaf-size", str(PARAMS[args.dataset]['min_leaf_size']),
                "--time", str(args.time)
                ], cwd=script_dir, stdout=LOGF, stderr=subprocess.STDOUT
            )
            if (ret.returncode != 0):
                print(f"  * STreeD failed with return code {ret.returncode}, details in {log_path}")
                sys.exit(ret.returncode)
            LOGF.flush()
        print(f"  * Solutions found in {time.time() - t3:.2f} seconds")
        print(f"### Fold {fold} in {time.time() - t1:.2f} seconds\n")
    print(f"Completed successfully in {time.time() - t0:.2f} seconds")
    sys.exit(0)

if __name__ == "__main__":
    main()

