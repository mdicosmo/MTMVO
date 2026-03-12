#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Main entry point for single-view model training and evaluation.

Usage:
    python main_singleview.py --config configs/config.yaml
"""
# main.py

import os
import logging
import argparse
import yaml
import torch
import pandas as pd
from torch.utils.data import DataLoader

from dataset import prepare_datasetA

from dataloader import MultiTaskMultiViewDataset, multitask_collate, multitask_collate_concat_views
from model import MTMVOModel, MTOrdinalModel
from train_singleview import train_model_single_view
from evaluation_singleview import evaluate_model_singleview
from utils import set_seed, split_dataset, save_checkpoint

def get_config():
    p = argparse.ArgumentParser()
    p.add_argument('--config', type=str, default='configs/config.yaml')
    args = p.parse_args()
    with open(args.config) as f:
        return yaml.safe_load(f)

def setup_logging(log_path=None):
    fmt = '%(asctime)s %(levelname)8s: %(message)s'
    handlers = [logging.StreamHandler()]
    if log_path:
        handlers.append(logging.FileHandler(log_path))
    logging.basicConfig(level=logging.INFO, format=fmt, handlers=handlers)

def main():
    cfg = get_config()
    setup_logging(cfg.get('log_path'))
    set_seed(cfg['seed'])
    device = torch.device(cfg['device'])
    
    # Load dataset (implement your own data loading function)
    logging.info("Loading multi-task multi-view dataset…")
    #DATASET A (as example)
    mtl_views = prepare_datasetA(data_path=cfg['data_path'])


    # Log class distribution
    for task, data in mtl_views.items():
        label_counts = data['Y']['ordinal_class'].value_counts().sort_index()
        logging.info(f"Task '{task}' label distribution:\n{label_counts}")
        
    # Split dataset into train/val/test
    logging.info("Splitting into train/val/test…")
    splits      = split_dataset(
        mtl_views,
        cfg['val_split'],    
        cfg['test_split'],
        cfg['seed']
        
    )
    train_views = splits['train']
    val_views   = splits['val']
    test_views  = splits['test']
    
    # Compute class weights
    class_weights = {}

    for task, data in train_views.items():
        labels = data['Y']['ordinal_class']
        class_counts = labels.value_counts().sort_index()
        total = class_counts.sum()
        weights = total / (len(class_counts) * class_counts)  # Inverse frequency
        weights = weights / weights.sum()  # Normalize
        class_weights[task] = torch.tensor(weights.values, dtype=torch.float32).to(device)

    # Infer task and view names
    tasks = list(train_views.keys())
    views = list(train_views[tasks[0]]['X'].keys())

    # Create DataLoaders
    logging.info("Creating DataLoaders…")
    train_ds = MultiTaskMultiViewDataset(train_views, tasks, views)
    val_ds   = MultiTaskMultiViewDataset(val_views,   tasks, views)
    test_ds  = MultiTaskMultiViewDataset(test_views,  tasks, views)

    ablation_mode = cfg.get('ablation_mode', 'full')
    print(ablation_mode)

    # Choose collate function
    collate_fn = multitask_collate_concat_views

    train_loader = DataLoader(train_ds, batch_size=cfg['batch_size'], shuffle=True, collate_fn=collate_fn)
    val_loader   = DataLoader(val_ds,   batch_size=cfg['batch_size'], shuffle=False, collate_fn=collate_fn)
    test_loader  = DataLoader(test_ds,  batch_size=cfg['batch_size'], shuffle=False, collate_fn=collate_fn)

    input_dim_per_task = {}

    for t in tasks:
        concat_dim = sum([
            df.drop(columns=['IdAna'], errors='ignore').shape[1]
            for df in train_views[t]['X'].values()
            ])
        input_dim_per_task[t] = {'all': concat_dim}

    logging.info(f"[DEBUG] Task '{t}' concat_dim: {concat_dim}")
    
    # Build model 
    model = MTOrdinalModel(
        input_dim_per_task=input_dim_per_task,
        shared_dim=cfg['shared_hidden_dim'],
        num_classes={t: cfg['num_classes'] for t in tasks},
        task_list=tasks,
        output_layer_type=cfg['output_layer'],
        loss_function_type=cfg['loss_function'],
        class_weights=class_weights
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['lr'], weight_decay=float(cfg['weight_decay']))

    logging.info("Checking for NaNs in first training batch…")
    for batch in train_loader:
        for task, data in batch.items():
            x_data = data['X']
            if torch.isnan(x_data).any():
                logging.warning(f"[NaN DETECTED] Task '{task}' has NaN values in X")
            else:
                logging.info(f"[OK] Task '{task}' has no NaNs")
        break

    best_val = float('-inf')
    no_improve = 0

    for epoch in range(1, cfg['epochs'] + 1):
        train_loss = train_model_single_view(model, train_loader, optimizer, device)
        val_metrics, _ = evaluate_model_singleview(model, val_loader, device, return_loss=False)
        val_qwk_mean = sum([m['QWK'] for m in val_metrics.values()]) / len(val_metrics)
        logging.info(f"Epoch {epoch:02d} — train={train_loss:.4f}, val_qwk={val_qwk_mean:.4f}")

        if val_qwk_mean > best_val:
            best_val = val_qwk_mean
            no_improve = 0
            save_checkpoint(model, optimizer, epoch, cfg['model_save_path'], val_qwk_mean)
        else:
            no_improve += 1
            logging.info(f"No improvement for {no_improve}/{cfg.get('patience', 5)} epochs")
            if no_improve >= cfg.get('patience'):
                logging.info("Early stopping triggered.")
                break
                
    # Final evaluation
    ckpt = torch.load(cfg['model_save_path'], map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])
    logging.info(f"Loaded best (epoch {ckpt['epoch']}, val_loss={ckpt['val_loss']:.4f})")

    test_metrics, test_confmats = evaluate_model_singleview(model, test_loader, device, return_loss=False)
    logging.info(f"Test metrics: {test_metrics}")

    metrics_df = pd.DataFrame.from_dict(test_metrics, orient='index')
    metrics_df.index.name = 'Task'

    excel_path = cfg.get('metrics_excel_path')
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        metrics_df.to_excel(writer, sheet_name="metrics_summary")
        for task, cm_df in test_confmats.items():
            cm_df.to_excel(writer, sheet_name=f"{task}_confusion")
    logging.info(f"Metrics written to {excel_path}")

if __name__ == "__main__":
    main()