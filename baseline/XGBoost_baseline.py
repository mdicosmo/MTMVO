#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
XGBoost baseline for multi-task ordinal classification.

This script trains independent XGBoost classifiers for each task using
the same train/test splits as the MTMVO framework, enabling fair comparison.

Usage:
    python XGBoost_baseline.py --config configs/configXGB.yaml
"""

import argparse
import os
import yaml
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import confusion_matrix, cohen_kappa_score, balanced_accuracy_score
from dlordinal.metrics.metrics import mmae, amae, accuracy_off1, minimum_sensitivity, gmsec, ranked_probability_score
from dataset import prepare_datasetA

from utils import split_dataset, set_seed

def get_config():
    """Load configuration from YAML file."""
    p = argparse.ArgumentParser()
    p.add_argument('--config', type=str, default='configs/configXGB.yaml')
    args = p.parse_args()
    with open(args.config) as f:
        return yaml.safe_load(f)

def flatten_views(data_view):
    """Concatenate all views for a task (excluding IdAna)."""
    return pd.concat([v.drop(columns="IdAna") for v in data_view.values()], axis=1)

def evaluate_xgb(task, X_train, y_train, X_test, y_test, cfg):
    """Train and evaluate XGBoost classifier for a single task. """
    model = xgb.XGBClassifier(
        objective='multi:softprob',
        num_class=cfg['num_classes'],
        eval_metric='mlogloss',
        n_estimators=cfg['n_estimators'],
        max_depth=cfg['max_depth'],
        learning_rate=cfg['lr'],
        subsample=cfg['sub_sample'],
        colsample_bytree=cfg['colsample_bytree'],
        random_state=cfg['seed']
    )
    model.fit(X_train, y_train)
    y_proba = model.predict_proba(X_test)
    y_pred = np.argmax(y_proba, axis=1)

    # Return both metrics and confusion matrix
    metrics = {
        'Task': task,
        'MAE': mmae(y_test, y_pred),
        'AMAE': amae(y_test, y_pred),
        'ACC@1': accuracy_off1(y_test, y_pred),
        'QWK': cohen_kappa_score(y_test, y_pred, weights='quadratic'),
        'BA': balanced_accuracy_score(y_test, y_pred),
        'MinSens': minimum_sensitivity(y_test, y_pred),
        'GMSEC': gmsec(y_test, y_pred),
        'RPS': ranked_probability_score(y_test, y_proba)
    }

    conf_mat = confusion_matrix(y_test, y_pred, labels=list(range(cfg['num_classes'])))
    conf_df = pd.DataFrame(
        conf_mat,
        index=[f"True_{i}" for i in range(cfg['num_classes'])],
        columns=[f"Pred_{i}" for i in range(cfg['num_classes'])]
    )
    
    # Get feature importance
    feature_names = X_train.columns
    importances = model.feature_importances_
    importance_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
    importance_df = importance_df.sort_values(by='Importance', ascending=False).reset_index(drop=True)


    return metrics, conf_df, importance_df

def main():
    cfg = get_config()
    set_seed(cfg['seed'])
    
    # Load dataset (implement your own data loading function)
    mtl_views = prepare_datasetA(data_path=cfg['data_path'])
    
    # Split dataset using same splits as MTMVO
    splits = split_dataset(mtl_views, cfg['val_split'], cfg['test_split'], cfg['seed'])
    train_views, test_views = splits['train'], splits['test']

    all_metrics = []
    confusion_matrices = {}
    all_feature_importances = {}

    # Train and evaluate XGBoost for each task independently
    for task in train_views.keys():
        X_train = flatten_views(train_views[task]['X'])
        y_train = train_views[task]['Y']['ordinal_class'].values
        X_test = flatten_views(test_views[task]['X'])
        y_test = test_views[task]['Y']['ordinal_class'].values

        metrics, conf_df, importance_df = evaluate_xgb(task, X_train, y_train, X_test, y_test, cfg)
        all_metrics.append(metrics)
        confusion_matrices[task] = conf_df
        all_feature_importances[task] = importance_df 

    df = pd.DataFrame(all_metrics)
    os.makedirs(os.path.dirname(cfg["metrics_excel_path"]), exist_ok=True)
    out_path = cfg["metrics_excel_path"]

    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        # Metrics summary
        df.to_excel(writer, index=False, sheet_name="metrics_summary")

        # Confusion matrix per task
        for task, cm_df in confusion_matrices.items():
            cm_df.to_excel(writer, sheet_name=f"{task}_confusion")
        
        # Feature importance per task
        for task, imp_df in all_feature_importances.items():
            imp_df.to_excel(writer, sheet_name=f"{task}_importance", index=False)

    print(f"XGBoost results saved to {out_path}")

if __name__ == "__main__":
    main()