# MTMVO: Multi-Task Multi-View Ordinal Learning

This project provides a flexible and powerful framework for training and evaluating deep learning models for **Multi-Task, Multi-View Ordinal (MTMVO)** classification problems. The architecture is designed to handle complex datasets where each task (e.g., predicting a clinical outcome for a specific group of patients) is informed by multiple sources of data (views), such as lab tests, prescribed drugs, and clinical exams.

---

## Key Configurations

* **Hyperparameter Sweeping:** Includes a script to automate the process of running experiments with multiple combinations of hyperparameters.
* **Configuration-Driven:** Runs are controlled by simple and clean YAML configuration files, making experiments reproducible and easy to manage.

---
## Project Structure

The project is organized into modular scripts, each with a specific responsibility:

```
.
├── configs/
│   └── configA.yaml          # Hyperparameters for dataset A (as example)
├── data/
│   └── datasetA/ 			  # Example dataset directory: refer to dataset readme within this folder 
│       ├── task1/
│       │   ├── X_drugs.csv
│       │   ├── X_exams.csv
│       │   ├── X....
│       │   └── Y.csv
│       └── task2/
│           └── ...
├── results/                  # Output directory for models, logs, and metrics
├── aggregate_metrics.py      # Aggregates results from multiple runs
├── sweep_hyps.py             # Runs hyperparameter sweeps
├── main.py                   # Main entry point for a single training run
├── model.py                  # Defines the neural network architectures (MTMVOModel)
├── train.py                  # Contains the training loop for a single epoch
├── evaluation.py             # Contains the evaluation logic and metric calculation
├── dataset.py                # Handles raw data loading and preprocessing
├── dataloader.py             # Defines the custom PyTorch Dataset and Collate function
└── utils.py                  # Contains utility functions (e.g., set_seed, split_dataset)
└── mimic_preprocessing.py    # Creates a two-task four-views and with four-ordinal classes dataset from MIMIC-III database
```
---

## Installation

```bash
pip install -r requirements.txt
```

### Requirements
- Python >= 3.8
- PyTorch >= 2.0
- dlordinal
- scikit-learn
- pandas
- numpy
- pyyaml
- openpyxl
- tqdm

---
## Configuration

Experiments are controlled via YAML files located in the `configs/` directory. These files allow you to specify all aspects of a run without changing the code.

**Key Configuration Parameters (`configA.yaml`):**

* `data_path`: Path to the root directory of your dataset.
* `device`: `cpu` or `cuda`.
* `seed`: Random seed for reproducibility.
* `num_classes`: The number of ordinal classes for the target variable.
* `val_split`, `test_split`: Proportions for the validation and test sets.
* `epochs`, `patience`: Training duration and early stopping criteria.
* **Model Hyperparameters:**
    * `batch_size`: Number of samples per batch.
    * `lr`: Learning rate.
    * `weight_decay`: L2 regularization strength.
    * `shared_dim`: The core embedding dimension used throughout the model. This is a key parameter for controlling model complexity and computational cost.
* **Run-Specific Settings:**
    * `loss_function`: The ordinal loss to use (e.g., `triangular`, `ce`).
    * `output_layer`: The type of output layer (e.g., `linear`, `clm`).
* **Paths:**
    * `log_path`: Where to save the log file for a run.
    * `model_save_path`: Where to save the best model checkpoint.
    * `metrics_excel_path`: Where to save the final evaluation metrics.

---
## Usage

### Single Experiment

To run a single training experiment using a specific configuration file:

```bash
python main.py --config configs/configA.yaml
```

The script will read the configuration, prepare the data, train the model with early stopping based on validation QWK, and finally save the best model checkpoint and an Excel file with the test metrics.

### Hyperparameter Sweep

The `sweep_hyps.py` script allows you to automate testing multiple hyperparameter combinations.

1.  **Define the Grid:** Open `sweep_hyps.py` and modify the `grid` dictionary to define the values you want to test for each hyperparameter.

    ```python
    # in sweep_hyps.py
    grid = {
        'batch_size': [32, 64],
        'lr': [1e-3, 1e-4],
        'shared_dim': [32, 64],
        'seed': list(range(1, 6)) # Run each combo with 5 different seeds
    }
    ```

2.  **Run the Sweep:**
    Execute the script from your terminal. It will iterate through every possible combination defined in the grid, launching a separate training run for each one.

    ```bash
    python sweep_hyps.py
    ```
### Step 3: Aggregating Results

After the hyperparameter sweep has finished, you will have many individual `..._metrics.xlsx` files. The `aggregate_metrics.py` script consolidates all of them into a single, easy-to-read summary file.

1.  **Configure the Path:** Before running, open `aggregate_metrics.py` and ensure the `base_directory` variable points to the folder containing all your results (e.g., `results/datasetB/allresults/`).
2.  **Run Aggregation:**

    ```bash
    python aggregate_metrics.py --input_dir results/sweep --output_file results/summary.xlsx
    ```

This will produce a new Excel file (e.g., `seed_level_mean_across_tasks.xlsx`) where each sheet corresponds to a metric, rows correspond to seeds, and columns correspond to the different methodologies you tested.


## Model configurations
Possible combinations are: 
multi-task multi-view with ordinal losses
* `loss_function`: Triangular/Beta/Binomial/Exponential
* `output_layer`: Linear

Or with cumulative link models:

* `loss_function`: CE/QWK
* `output_layer`: CLM

---
## Ablation settings

| Configuration | Description |
|---------------|-------------|
| MTMV | Multi-task multi-view (non-ordinal): `loss_function: ce`, `output_layer: linear` |
| MTO | Multi-task ordinal (single-view): Use `main_singleview.py` |
| MVO | Multi-view ordinal (single-task): Use `main_singletask.py` |
| O | Ordinal only (single-task, single-view): Baseline |

To exclude the ordinal branch please use :
* `loss_function`: CE
* `output_layer`: linear

* **Multi-Task / Multi-task Ordinal Learning (MT/MTO):** Train a multi task model, allowing for knowledge sharing between tasks.
- change main.py to main_singleview.py

* **Multi-View / Multi-view Ordinal Learning (MV/MVO):** Natively handles input data from multiple sources (views), learning to fuse them effectively.
- change main.py to main_singletask.py and within main_singletask.py uncomment #Multi view single task 
- change train.py to train_single.py and within train_single.py uncomment #Multi view single task 
- change evaluation.py to evaluation_singletask.py and within evaluation_single.py uncomment #Multi view single task 
- change dataloader.py to dataloader_single.py and within dataloader_single.py uncomment #Multi view single task
- update model.py uncomment #Multi view single task 

* **Ordinal Classification (O):** Utilizes specialized ordinal loss functions (e.g., Triangular, Binomial) and ordinal layer to model the ordered nature of class labels.
- change main.py to main_singletask.py and within main_singletask.py uncomment #single view single task 
- change train.py to train_single.py and within train_single.py uncomment #single view single task 
- change evaluation.py to evaluation_single.py and within evaluation_single.py uncomment #single view single task 
- change dataloader.py to dataloader_single.py and within dataloader_single.py uncomment #single view single task 
- update model.py uncomment #single view single task  

---

## Baselines

The `baselines/` folder contains scripts for training and evaluating XGBoost baseline used for comparison with MTMVO.

XGBoost classifiers are trained independently for each task using the same train/test splits as MTMVO, enabling fair comparison.

**Setup:** Copy the baseline scripts to the main directory before running:
```bash
cp baselines/XGBoost_baseline.py .
cp baselines/aggregate_XGB-CM_featIMP.py .
```

**Usage:**
```bash
# Train XGBoost baseline
python XGBoost_baseline.py --config configs/config_xgb.yaml

# Aggregate results from multiple runs
python CM_featIMP.py --input_dir results/xgb --output_file results/xgb_summary.xlsx
```

**Configuration:** Create `configs/config_XGB.yaml` with the following structure:
```yaml
data_path: "data/"
num_classes: 5
n_estimators: 100
max_depth: 6
lr: 0.1
sub_sample: 0.8
colsample_bytree: 0.8
seed: 42
val_split: 0.2
test_split: 0.3
metrics_excel_path: "results/xgb/metrics.xlsx"
```

## Data Format

The framework expects data organized as:

```
dataset/
├── task1/
│   ├── X_view1.csv
│   ├── X_view2.csv
│   └── Y.csv
└── task2/
    ├── X_view1.csv
    ├── X_view2.csv
    └── Y.csv
```

Each CSV should include an `IdAna` column for patient/sample IDs. The label file `Y.csv` must contain an `ordinal_class` column with integer class labels.

---
 
## Results
 
Results are averaged across 20 independent runs with different random seeds. All metrics are task-averaged. ↓ = lower is better, ↑ = higher is better.
 
### Dataset B — MIMIC-III Critical Care (publicly reproducible)
 
Dataset B is publicly available and can be reproduced by running the preprocessing script followed by the sweep and aggregation pipeline.
 
**Step 1 — Preprocess MIMIC-III:**
```bash
python mimic_preprocessing.py --mimic_path data/mimic-iii/ --output_path data/datasetB/
```
 
**Step 2 — Run the hyperparameter sweep:**
```bash
python sweep_hyps.py --config configs/configB.yaml --output_dir results/datasetB/
```
 
**Step 3 — Aggregate results:**
```bash
python aggregate_metrics.py --input_dir results/datasetB/ --output_file results/datasetB/summary.xlsx
```

 The table below reports mean results over 20 runs for MTMVO variants and baselines on Dataset B.
 
| Method | Loss | Output | MAE ↓ | AMAE ↓ | ACC@1 ↑ | QWK ↑ | BA ↑ | MinSens ↑ | GMSEC ↑ |
|--------|------|--------|--------|---------|---------|-------|------|-----------|---------|
| **MTMVO** | Triangular | Linear | **0.388** | **0.256** | 0.988 | 0.801 | **0.756** | 0.624 | 0.835 |
| **MTMVO** | Beta | Linear | 0.719 | 0.345 | 0.972 | 0.739 | 0.677 | 0.294 | 0.906 |
| **MTMVO** | Binomial | Linear | 1.437 | 0.612 | 0.747 | 0.557 | 0.547 | 0.000 | **0.915** |
| **MTMVO** | Exponential | Linear | 1.754 | 0.891 | 0.590 | 0.393 | 0.461 | 0.000 | 0.626 |
| **MTMVO** | CE | CLM | **0.381** | 0.277 | 0.984 | 0.804 | 0.743 | **0.649** | 0.795 |
| **MTMVO** | QWK | CLM | 0.499 | 0.303 | **0.990** | 0.824 | 0.710 | 0.516 | 0.741 |
| DL | CE | Linear | 0.640 | 0.357 | 0.985 | 0.801 | 0.665 | 0.397 | 0.646 |
| XGBoost | — | — | 0.610 | 0.325 | 0.986 | **0.831** | 0.694 | 0.408 | 0.711 |
  
---

## Citation

```bibtex
[Citation will be added after publication]
```
