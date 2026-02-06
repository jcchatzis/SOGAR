### Prerequisites

 * Python 3.11/12
   * MacOS (Apple Silicon or Intel) or Linux x86_64
 * 32GB RAM or more

### Installation

```bash
cd <SOGAR-DIREVCTORY>
deactivate
python3 -m venv .venv
pip install -r requirements.txt
```

 - Build the STreeD binary with Recourse task - see [BUILD.md](BUILD.md)


### Usage

- Initialize
```bash
cd mycode
python init.py
```

- Run:
```bash
python sogar.py --dataset <DATASET> --model <MODEL>
```

- Stats:
```bash
python stats.py
```

### Project Structure

The `mycode/sogar/` folder contains dataset-specific subdirectories with preprocessed data and results:

```
sogar/
├── attrition/          # Employee attrition dataset
│   ├── attrition.csv       # Original dataset
│   ├── binarized.csv       # Binarized features
│   ├── actions.json        # Precomputed recourse actions
│   ├── context.json        # Dataset metadata and configuration
│   ├── results.md          # Summary of results
│   ├── lightgbm/           # LightGBM model results
│   │   ├── f1/             # Fold 1 results
│   │   │   ├── trained_model.pkl           # Trained LightGBM model
│   │   │   ├── train_data.csv              # Training data for this fold
│   │   │   ├── prediction_cache.bin        # Cached predictions
│   │   │   ├── concatenated_instances.csv  # All instances
│   │   │   ├── train_instances_predicted_1.csv        # Training predictions
│   │   │   ├── train_instances_predicted_1_streed.csv # Training data for STreeD
│   │   │   ├── test_instances_predicted_1.csv         # Test predictions
│   │   │   ├── test_instances_predicted_1_streed.csv  # Test data for STreeD
│   │   │   ├── train.log                   # Training log
│   │   │   └── result/                     # STreeD optimization results
│   │   │       └── D3-N7-L10/              
│   │   │           ├── streed_output.txt   # Raw STreeD solver output
│   │   │           ├── results.md          # Detailed results analysis
│   │   │           ├── top_10_solutions.md # Top 10 solutions summary
│   │   │           ├── pareto_frontier.png # Pareto frontier visualization
│   │   │           ├── train_vs_test_correlation.png
│   │   │           ├── top_solutions_comparison.png
│   │   │           └── plots/              # Additional visualizations
│   │   ├── f2/             # Fold 2 results
│   │   └── ...             # Additional folds (f3-f10)
│   └── xgboost/            # XGBoost model results
│       ├── f1/             # Fold 1 results
│       ├── f2/             # Fold 2 results
│       └── ...             # Additional folds
...

```


Tests on
 - Linux
 - 24 Cores
 - 128 GB RAM
 - NVIDIA RTX 4090 24GB VRAM


