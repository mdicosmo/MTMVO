#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hyperparameter sweep script for MTMVO experiments.

This script runs multiple training configurations by iterating over
combinations of hyperparameters defined in the grid dictionary.

Usage:
    python sweep_hyps.py
"""


import os
import yaml
import itertools
import subprocess


# Configuration
CONFIG_PATH = "configs/config.yaml"
OUTPUT_DIR = "results/sweep"
MAIN_SCRIPT = "main.py"

# Load base configuration
with open(CONFIG_PATH, "r") as f:
    base_cfg = yaml.safe_load(f)
    

# Define hyperparameters to sweep
grid = {
    'batch_size': [64],
    'lr': [1e-3],
    'weight_decay': [1e-5],
    'shared_hidden_dim': [64],
    'seed': list(range(1, 21)),
    'epochs': [100],
    'loss_function': ['triangular'],       
    'output_layer': ['linear']             
}

# Build all combinations
keys, values = zip(*grid.items())
combinations = list(itertools.product(*values))

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Run each combination
for i, combo in enumerate(combinations):
    cfg = base_cfg.copy()
    for k, v in zip(keys, combo):
        cfg[k] = v

    # Unique run identifier with loss and output layer included
    run_name = (
        f"run_{i}_seed{cfg['seed']}_bs{cfg['batch_size']}_lr{cfg['lr']}_"
        f"wd{cfg['weight_decay']}_dim{cfg['shared_hidden_dim']}_"
        f"{cfg['loss_function']}_{cfg['output_layer']}"
    )

    cfg["log_path"] = f"{OUTPUT_DIR}/{run_name}.log"
    cfg["model_save_path"] = f"{OUTPUT_DIR}/{run_name}.pth"
    cfg["metrics_excel_path"] = f"{OUTPUT_DIR}/{run_name}_metrics.xlsx"

    # Save temp config
    temp_config_path = "configs/temp_config.yaml"
    with open(temp_config_path, "w") as f:
        yaml.dump(cfg, f)

    # Run experiment
    print(f"Running: {run_name}")
    subprocess.run(["python", MAIN_SCRIPT, "--config", temp_config_path])