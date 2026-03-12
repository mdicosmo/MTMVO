#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import glob
import re
import pandas as pd

# Input files
files = glob.glob("results/run_*_metrics.xlsx")
output_dir = "results/"
os.makedirs(output_dir, exist_ok=True)
output_file = os.path.join(output_dir, "seed_level_mean_across_tasks.xlsx")

# Container to collect all metrics_summary dataframes
all_metrics = []

for file in files:
    filename = os.path.basename(file)
    match = re.search(r"seed(\d+)", filename)
    if not match:
        print(f"Skipping file: {filename}")
        continue
    seed = int(match.group(1))

    try:
        df = pd.read_excel(file, sheet_name="metrics_summary")
        df["seed"] = seed
        all_metrics.append(df)
    except Exception as e:
        print(f"Failed to read {file}: {e}")

# Combine and compute mean across seeds
if all_metrics:
    df_all = pd.concat(all_metrics, ignore_index=True)

    # Convert to numeric (especially if using comma as decimal separator in CSV export)
    for col in df_all.columns:
        if col not in ["Task", "seed"]:
            df_all[col] = pd.to_numeric(df_all[col], errors="coerce")

    mean_df = (
        df_all.groupby("Task")
              .mean(numeric_only=True)
              .reset_index()
              .drop(columns=["seed"], errors="ignore")
    )

    # Compute mean and std across tasks (complications)
    metric_cols = [col for col in mean_df.columns if col != "Task"]
    mean_across_tasks = mean_df[metric_cols].mean().to_frame().T
    mean_across_tasks.insert(0, "Task", "mean_across_tasks")

    std_across_tasks = mean_df[metric_cols].std().to_frame().T
    std_across_tasks.insert(0, "Task", "std_across_tasks")

    # Append to mean_df
    mean_df = pd.concat([mean_df, mean_across_tasks, std_across_tasks], ignore_index=True)


    # Save to Excel
    mean_df.to_excel(output_file, index=False, sheet_name="metrics_summary")
    print(f"Averaged metrics saved to: {output_file}")
else:
    print("No metrics_summary sheets were loaded.")