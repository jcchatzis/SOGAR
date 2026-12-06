# SOGAR: Optimal Recourse Summaries via Bi-Objective Decision Tree Learning

[![arXiv](https://img.shields.io/badge/arXiv-2605.07598-b31b1b.svg)](https://arxiv.org/abs/2605.07598)

Official code for the paper [*Optimal Recourse Summaries via Bi-Objective Decision Tree Learning*](https://arxiv.org/abs/2605.07598).

![The end-to-end pipeline of SOGAR](assets/pipeline.png)

```bibtex
@article{chatzis2026optimal,
  title={Optimal Recourse Summaries via Bi-Objective Decision Tree Learning},
  author={Chatzis, Ioannis and Liartis, Jason and Voulodimos, Athanasios and Stamou, Giorgos},
  journal={arXiv preprint arXiv:2605.07598},
  year={2026}
}
```

### Requirements

* One of:
    * **Linux x86_64 with an NVIDIA GPU**: RTX 4090, RTX 5090 or better, with a driver for CUDA 13 (R580 or newer).
    * **Linux x86_64 without an NVIDIA GPU**
    * **macOS on Apple Silicon (M-series)**
* 24 GB RAM or more
* Python 3.11
* Build tools for the STreeD module: all build information is in [streed/BUILD.md](streed/BUILD.md)

### Installation

Linux:

```bash
cd <SOGAR-DIRECTORY>
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streed/build.sh
```

macOS:

```bash
cd <SOGAR-DIRECTORY>
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements-mac.txt
# one OpenMP runtime: torch's bundled libomp crashes next to LightGBM/XGBoost's (redo after reinstalling torch)
T=$(python -c "import torch, os; print(os.path.join(os.path.dirname(torch.__file__), 'lib'))")
mv $T/libomp.dylib $T/libomp.dylib.torch && ln -s "$(brew --prefix libomp)/lib/libomp.dylib" $T/libomp.dylib
streed/build.sh
```

- `streed/build.sh` builds the STreeD `cstreed` Python module for the machine it runs on (NVIDIA, CPU or Metal
  variant) into `streed/build/`, where `modules/streed.py` imports it: see [streed/BUILD.md](streed/BUILD.md)
- On another machine run the installation there; don't copy `.venv/` or `streed/build/`

### Usage

- Run (from the SOGAR-V4 folder):
```bash
python sogar.py --model <MODEL> [--device <DEVICE>] [--fold <K>] <DATASET>
```
* `<MODEL>`: `lightgbm`, `xgboost`, `tabnet` or `dnn`
* `<DATASET>`: a dataset of `metadata/datasets.json` with `"exp": true` (`german`, `adult`, `bank`, `attrition`);
  its CSV is in `data/`
* `<DEVICE>`: `auto` (default) uses an NVIDIA GPU when it can run the pipeline, else an Apple GPU, else the CPU;
  the console shows the one in use (` - Device ...`)

  | device  | cost cache                             | STreeD task      |
       |---------|----------------------------------------|------------------|
  | `gpu`   | `modules/cache.py`, kept in GPU memory | `recourse-gpu`   |
  | `metal` | `modules/cache_metal.py` (macOS)       | `recourse-metal` |
  | `cpu`   | `modules/cache_cpu.py`                 | `recourse`       |

* `--fold <K>`: run only fold K (default: all folds)
* prepares and binarizes the dataset and creates the actions, then for every fold trains the model, builds the cost
  cache (in memory, no `prediction_cache.bin`) and runs STreeD in-process
* per-dataset settings (`n_folds`, solver `max_depth` / `min_leaf_size` / `time`, cache `loss` / `cost`, actions)
  are in `metadata/datasets.json`
* the console shows the progress and the STreeD output; everything is logged in
  `results/sogar/<DATASET>/<MODEL>/sogar.log`

- Stats (from the SOGAR-V4 folder):
```bash
python modules/stats.py
```
* writes the summaries over models and folds into each dataset folder of `results/sogar/`: `results.md` (depth 3),
  `results-d2.md` (depth 2) and `results-d4.md` (depth 4), from each run's `solutions.json` (result folders of
  runs from before `solutions.json` hold `streed_output.txt` instead and are left out until run again)

- Sample output of `python sogar.py --model lightgbm german`: [examples/german_lightgbm/](examples/german_lightgbm/)

### Project Structure

```
SOGAR-V4/
├── sogar.py                # Pipeline entry point
├── requirements.txt        # Python packages, Linux (venv)
├── requirements-mac.txt    # Python packages, macOS (no CUDA packages)
├── data/                   # Original dataset CSVs (adult, attrition, bank, german)
├── metadata/
│   ├── datasets.json           # Per-dataset configuration (folds, solver, cache, actions, bins, immutable features)
│   └── metadata.json           # Prepared-dataset metadata, written by prepare.py
├── modules/                # Pipeline modules, imported by sogar.py
│   ├── prepare.py              # Prepare a dataset from data/
│   ├── binarizer.py            # Binarize the features (binarized.csv, context.json)
│   ├── actions.py              # Generate the recourse actions (actions.json)
│   ├── train.py                # Train a model on one fold
│   ├── cache.py                # Cost/flip cache on an NVIDIA GPU (kept in GPU memory, or prediction_cache.bin)
│   ├── cache_metal.py          # Cost/flip cache on an Apple GPU (Metal)
│   ├── cache_cpu.py            # Cost/flip cache on the CPU
│   ├── streed.py               # Run STreeD in-process (cstreed) and write solutions.json, the reports and plots
│   ├── stats.py                # Summaries over models and folds (results.md)
│   ├── query.py                # Query tool: apply actions to matching instances of a fold
│   ├── util.py, util_gpu.py    # Losses, action costs (CDF), DNN and TabNet classifiers (CPU / GPU)
│   └── reporting/              # solutions.json, result reports and plots
├── streed/                 # STreeD C++ solver
│   ├── src/, include/          # Sources (bindings.cpp: the cstreed module; tasks/recourse*: the recourse tasks;
│   │                           #   src/solver/solver-orig.cpp: an earlier version of solver.cpp, not built)
│   ├── CMakeLists.txt
│   ├── build.sh                # Builds the cstreed module
│   ├── build/                  # Build folder (created by build.sh): cstreed*.so, the module streed.py imports
│   ├── CMakeUserPresets.json   # CLion preset (same build/ folder)
│   └── BUILD.md                # Build instructions
├── examples/german_lightgbm/   # Sample output of `python sogar.py --model lightgbm german`
└── results/sogar/          # Results, one folder per dataset (empty; filled by runs)
```

A run writes dataset-specific subdirectories with preprocessed data and results into `results/sogar/` (with
`--debug`; without it, only fold 1's folder is kept, as `<model>/result`):

```
results/sogar/
├── attrition/                  # Employee attrition dataset
│   ├── attrition.csv               # Prepared dataset
│   ├── binarized.csv               # Binarized features
│   ├── actions.json                # Precomputed recourse actions
│   ├── context.json                # Dataset metadata and configuration
│   ├── train.md                    # Training results, mean over the folds, per model
│   ├── results.md                  # Summary of results (stats.py)
│   ├── lightgbm/                   # LightGBM model results
│   │   ├── sogar.log                   # Log of sogar.py
│   │   ├── f1/                         # Fold 1 results
│   │   │   ├── trained_model.txt           # Trained model (lightgbm .txt, xgboost .json, dnn .pt, tabnet .zip)
│   │   │   ├── train_data.csv              # Training data for this fold
│   │   │   ├── train.log                   # Training log
│   │   │   ├── train_metrics.json          # Training metrics
│   │   │   ├── concatenated_instances.csv  # Train + test instances predicted 1, input of the cost cache
│   │   │   ├── value_cdf_cache.json        # Feature value CDFs used for the action costs
│   │   │   ├── train_instances_predicted_1.csv        # Training instances predicted 1
│   │   │   ├── train_instances_predicted_1_streed.csv # Training data for STreeD
│   │   │   ├── test_instances_predicted_1.csv         # Test instances predicted 1
│   │   │   ├── test_instances_predicted_1_streed.csv  # Test data for STreeD
│   │   │   └── result/                     # STreeD optimization results
│   │   │       └── D3-N7-L10/                  # max depth 3, max 7 nodes, min leaf size 10
│   │   │           ├── solutions.json      # The STreeD solutions (exact per-leaf sums), input of all below
│   │   │           ├── results.md          # All solutions; only with WRITE_RESULTS_MD in reporting/generate_results_report.py
│   │   │           ├── top_10_solutions.md # Top 10 solutions summary
│   │   │           ├── pareto_frontier.png # Pareto frontier visualization
│   │   │           ├── train_vs_test_correlation.png
│   │   │           ├── top_solutions_comparison.png
│   │   │           └── plots/              # Tree plots of the top solutions
│   │   ├── f2/                         # Fold 2 results
│   │   └── ...                         # Additional folds (f3-f10)
│   └── xgboost/                    # XGBoost model results
│       ├── f1/                         # Fold 1 results
│       ├── f2/                         # Fold 2 results
│       └── ...                         # Additional folds
...

```

`prediction_cache.bin` (the cost cache on disk) is only written when `modules/cache.py`, `modules/cache_metal.py` or
`modules/cache_cpu.py` is run on its own; `sogar.py` keeps the cache in memory.


### Tested on

- Linux x86_64 (Oracle Linux 10), Intel i9-14900KS (24 cores), 128 GB RAM, NVIDIA RTX 4090 24 GB VRAM
- macOS, Apple M5, 24 GB RAM

### Acknowledgement

The STreeD solver source in `streed/` is taken from the STreeD GitHub project,
[AlgTUDelft/pystreed](https://github.com/AlgTUDelft/pystreed) (commit
[709bf48](https://github.com/AlgTUDelft/pystreed/commit/709bf48b82f2c16d54bff4bb72b49df7e92c3a9f), September 2025),
and modified for SOGAR; the added recourse task files (`streed/*/tasks/recourse*`) are marked IKC.

### References

- **STreeD** (the solver in `streed/`, [code](https://github.com/AlgTUDelft/pystreed)): J. van der Linden, M. de Weerdt, E. Demirović. *Necessary and Sufficient Conditions for Optimal Decision Trees using Dynamic Programming*. NeurIPS 2023.

### License

MIT (see [LICENSE](LICENSE)). The STreeD code in `streed/` is © 2023 J. G. M. van der Linden, TU Delft,
MIT-licensed (see [streed/LICENSE](streed/LICENSE)).
