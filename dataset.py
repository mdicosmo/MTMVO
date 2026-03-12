#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Dataset loader for MTMVO experiments (here called dataset A and based on MIMIC-III-derived dataset as an example).

This module loads multi-task multi-view datasets for ordinal classification.
The implementation uses MIMIC-III derived data as reference, but can be
adapted for other datasets with similar structure.

Expected directory structure:
    data_path/
    ├── Task_1/
    │   ├── view_demo.csv      # Demographics view
    │   ├── view_comorb.csv    # Comorbidities view
    │   ├── view_lab.csv       # Laboratory tests view
    │   ├── view_vital.csv     # Vital signs view
    │   └── Y_task1.csv        # Ordinal labels
    └── Task_2/
        ├── view_demo.csv
        ├── view_comorb.csv
        ├── view_lab.csv
        ├── view_vital.csv
        └── Y_task2.csv

Requirements:
    - Each view CSV must contain a 'SUBJECT_ID' or 'IdAna' column (patient ID)
    - Label files must have ordinal class as the last column
    - Ordinal classes should be integers starting from 0
"""

import pandas as pd
import os
from collections import defaultdict

def load_dataset_raw(data_path):
    """
    Load raw multi-task multi-view dataset from directory structure.
    
    This function loads data organized in task subdirectories, each containing
    four view files (demo, comorb, lab, vital) and a label file.
    """
    
    out = {}
    
    for task_dir in sorted(os.listdir(data_path)):
        task_path = os.path.join(data_path, task_dir)
        if not os.path.isdir(task_path):
            continue
        
        # Load view DataFrames
        X_demo   = pd.read_csv(os.path.join(task_path, "view_demo.csv"))
        X_comorb = pd.read_csv(os.path.join(task_path, "view_comorb.csv"))
        X_lab    = pd.read_csv(os.path.join(task_path, "view_lab.csv"))
        X_vital  = pd.read_csv(os.path.join(task_path, "view_vital.csv"))

        # Load labels (naming convention: Y_task{id}.csv)
        task_id = task_dir.split("_")[-1]  
        Y = pd.read_csv(os.path.join(task_path, f"Y_task{task_id}.csv"))

        # Standardize ID column to 'IdAna'
        if 'SUBJECT_ID' in Y.columns:
            Y = Y.drop(columns="SUBJECT_ID", errors='ignore')
            Y = Y.rename(columns={'SUBJECT_ID': 'IdAna'})
        if 'IdAna' not in Y.columns:
            Y.insert(0, 'IdAna', range(len(Y)))
                          
        for df in [X_demo, X_comorb, X_lab, X_vital]:
            if 'SUBJECT_ID' in df.columns:
                df.rename(columns={'SUBJECT_ID': 'IdAna'}, inplace=True)
            elif 'IdAna' not in df.columns:
                df.insert(0, 'IdAna', Y['IdAna'].values) 
        
        # Process each view: fill NaN and convert to float
        for view_name, df in zip(["demo", "comorb", "lab", "vital"], 
                                 [X_demo, X_comorb, X_lab, X_vital]):
            cols = [c for c in df.columns if c != "IdAna"]

            # Fill NaN
            nan_before = df[cols].isna().sum().sum()
            if nan_before > 0:
                print(f"[{task_dir}/{view_name}] NaN trovati: {nan_before}, sostituiti con 0")
            df[cols] = df[cols].fillna(0)

            # Convert feature columns to float
            for c in cols:
                if not pd.api.types.is_float_dtype(df[c]):
                    df[c] = df[c].astype(float)
            print(f"[{task_dir}/{view_name}] Colonne convertite a float")


        # Rename last column of Y to 'ordinal_class'
        label_col = Y.columns[-1]
        Y = Y.rename(columns={label_col: "ordinal_class"})


        out[task_dir] = {
            "X": {
                "demo":   X_demo,
                "comorb": X_comorb,
                "lab":    X_lab,
                "vital":  X_vital
            },
            "Y": Y[["IdAna", "ordinal_class"]].copy()
        }
    
    return out

def prepare_datasetA(data_path):
    """
    Load and prepare multi-task multi-view dataset for training.
    
    This is the main entry point for loading the dataset. It calls
    load_dataset_raw() and performs final preprocessing steps.
    """
    raw_data = load_dataset_raw(data_path)
    
    # Reset index e assicurati che tutte le viste abbiano 'IdAna'
    for t in raw_data:
        for v in raw_data[t]['X']:
            raw_data[t]['X'][v] = raw_data[t]['X'][v].reset_index(drop=True)
        raw_data[t]['Y'] = raw_data[t]['Y'].reset_index(drop=True)

    return raw_data