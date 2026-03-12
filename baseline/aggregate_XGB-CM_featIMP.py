#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Aggregate XGBoost results across multiple runs.

This script reads multiple XGBoost result files and computes:
- Average confusion matrix for each task
- Average feature importance across all tasks and runs

Usage:
    python aggregate_xgb_results.py --input_dir results/xgb --output_file results/xgb_summary.xlsx
"""

import os
import argparse
import glob
import pandas as pd
from collections import defaultdict

def aggregate_xgb_results(input_dir: str, output_file: str):
    """
    Finds all run files, averages the confusion matrices and feature
    importance scores, and saves them to a single Excel file.
    """
    # --- Configuration ---
    # ❗️ Adjust these paths to match your project structure
    input_pattern = os.path.join(input_dir, "run_*_metrics.xlsx")
    output_file = os.path.join(output_dir, "averaged_outputs_XGB_featImp_CM.xlsx")
    
    # --- Initialization ---
    os.makedirs(output_dir, exist_ok=True)
    files = glob.glob(input_pattern)
    
    if not files:
        print(f"No files found matching the pattern: {input_pattern}")
        return

    print(f"Found {len(files)} files to process...")

    # Collect data from all files
    confusion_matrices_by_task = defaultdict(list)
    all_importances = []

    for file_path in files:
        try:
            xls = pd.ExcelFile(file_path)
            for sheet_name in xls.sheet_names:
                # Collect Confusion Matrices
                if sheet_name.endswith("_confusion"):
                    task_name = sheet_name.removesuffix("_confusion")
                    # index_col=0 is crucial to read the row headers correctly
                    df_cm = pd.read_excel(xls, sheet_name=sheet_name, index_col=0)
                    confusion_matrices_by_task[task_name].append(df_cm)
                
                # Collect Feature Importance
                elif sheet_name.endswith("_importance"):
                    df_importance = pd.read_excel(xls, sheet_name=sheet_name)
                    all_importances.append(df_importance)
        except Exception as e:
            print(f"Could not process file {os.path.basename(file_path)}: {e}")

    # Save aggregated results
    with pd.ExcelWriter(output_file, engine="openpyxl") as writer:
        
        # Process and Save Averaged Confusion Matrices
        if confusion_matrices_by_task:
            print("\n Averaging Confusion Matrices...")
            for task, cm_list in confusion_matrices_by_task.items():
                # Sum all matrices and compute average
                avg_cm_df = pd.concat(cm_list).groupby(level=0).sum()
                output_sheet_name = f"{task}_avg_confusion"
                avg_cm_df.to_excel(writer, sheet_name=output_sheet_name)
                print(f"  - Saved averaged confusion matrix for '{task}'")
        else:
            print("No confusion matrix sheets were found.")
            
        # Average feature importance
        if all_importances:
            print("\n Averaging Feature Importance...")
            # Combine all importance data into a single DataFrame
            df_all_importances = pd.concat(all_importances, ignore_index=True)

            # Group by feature and calculate the mean importance
            avg_importance_df = (
                df_all_importances.groupby("Feature")["Importance"]
                .sum()
                .reset_index()
                .sort_values(by="Importance", ascending=False)
                .reset_index(drop=True)
            )
            
            # Save to a dedicated sheet
            avg_importance_df.to_excel(writer, sheet_name="average_feature_importance", index=False)
            print("  - Saved averaged feature importances.")
        else:
            print("No feature importance sheets were found.")

    print(f"\n All averaged results have been saved to: {output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Aggregate XGBoost results from multiple runs"
    )
    parser.add_argument(
        '--input_dir', 
        type=str, 
        default='results/xgb',
        help='Directory containing run result files'
    )
    parser.add_argument(
        '--output_file', 
        type=str, 
        default='results/xgb_summary.xlsx',
        help='Output file path'
    )
    args = parser.parse_args()

    aggregate_xgb_results(args.input_dir, args.output_file)
