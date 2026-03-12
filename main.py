#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Main entry point for MTMVO model training and evaluation.

Usage:
    python main.py --config configs/config.yaml
"""

import os
import logging
import argparse
import yaml
import torch
import pandas as pd
import time
import csv

from dataset import prepare_datasetA
from torch.utils.data import DataLoader
from dataloader import MultiTaskMultiViewDataset, multitask_collate
from model import MTMVOModel

from train import train_model
from evaluation import evaluate_model
from utils import set_seed, split_dataset, save_checkpoint

def get_config():
    p = argparse.ArgumentParser()
    p.add_argument('--config', type=str, default='configs/configA.yaml')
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

# =============================================================================
#             # Export prepared dataset
#     export_dir = cfg.get('export_dir', 'exported_dataset')
#     os.makedirs(export_dir, exist_ok=True)
#     
#     for task, data in mtl_views.items():
#         task_dir = os.path.join(export_dir, task)
#         os.makedirs(task_dir, exist_ok=True)
#         
#         # Save X views
#         for view_name, df in data['X'].items():
#             df.to_csv(os.path.join(task_dir, f"X_{view_name}.csv"), index=False)
#         
#         # Save labels
#         data['Y'].to_csv(os.path.join(task_dir, f"Y.csv"), index=False)
#     
#     logging.info(f"Exported preprocessed multi-view dataset to: {export_dir}")
#         
# =============================================================================
    # Log class distribution
    for task, data in mtl_views.items():
        label_counts = data['Y']['ordinal_class'].value_counts().sort_index()
        logging.info(f"Task '{task}' label distribution:\n{label_counts}")
        
    # Split dataset into train/val/test
    logging.info("Splitting into train/val/test…")
    splits = split_dataset(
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
    num_classes = cfg['num_classes'] 
    
    print("INFO: Calculating weights for each task...")
    for task, data in train_views.items():
        labels = data['Y']['ordinal_class']
        class_counts = labels.value_counts()
    
        weights = torch.zeros(num_classes, dtype=torch.float32)
    
        if not class_counts.empty:
            present_classes = class_counts.index.to_list()
            counts_for_present = torch.tensor(class_counts.values, dtype=torch.float32)
            total_present = counts_for_present.sum()
            
            # Inverse frequency weighting
            weights_for_present = total_present / (len(present_classes) * counts_for_present)
            weights_for_present = weights_for_present / weights_for_present.sum()
    
            for i, cls_idx in enumerate(present_classes):
                weights[cls_idx] = weights_for_present[i]
        
        print(f"INFO: Task '{task}' - Calculated weights (size {weights.shape[0]}): {weights.numpy()}")
        class_weights[task] = weights.to(device)
    
    # Infer task and view names
    tasks = list(train_views.keys())
    views = list(train_views[tasks[0]]['X'].keys())

    # Create DataLoaders
    logging.info("Creating DataLoaders…")
    train_ds = MultiTaskMultiViewDataset(train_views, tasks, views)
    val_ds   = MultiTaskMultiViewDataset(val_views,   tasks, views)
    test_ds  = MultiTaskMultiViewDataset(test_views,  tasks, views)

    # Choose collate function
    collate_fn = multitask_collate

    train_loader = DataLoader(train_ds, batch_size=cfg['batch_size'], shuffle=True, collate_fn=collate_fn)
    val_loader   = DataLoader(val_ds,   batch_size=cfg['batch_size'], shuffle=False, collate_fn=collate_fn)
    test_loader  = DataLoader(test_ds,  batch_size=cfg['batch_size'], shuffle=False, collate_fn=collate_fn)

    # Full view-specific setting
    view_dims_per_task = {
        t: {v: data['X'][v].shape[1]-1 for v in data['X'].keys()}
        for t, data in train_views.items()
        }
        
    # Build model        
    model = MTMVOModel(
        view_dims_per_task,
        cfg['shared_hidden_dim'],
        {t: cfg['num_classes'] for t in train_views},
        list(train_views.keys()),
        output_layer_type=cfg['output_layer'],
        loss_function_type=cfg['loss_function'],
        class_weights=class_weights
        ).to(device)
       
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr = cfg['lr'],
        weight_decay = float(cfg['weight_decay'])
    )

    # Debug: Check for NaNs in first batch of training data
    logging.info("Checking for NaNs in first training batch…")
    for batch in train_loader:
        for task, data in batch.items():
            for vname, tensor in data['X'].items():
                if torch.isnan(tensor).any():
                    logging.warning(f"[NaN DETECTED] Task '{task}' - View '{vname}' has NaN values in X")
                else:
                    logging.info(f"[OK] Task '{task}' - View '{vname}' has no NaNs")
        break  # only check the first batch
        
    # Training with early stopping
    best_val   = float('-inf')
    no_improve = 0
    
    for epoch in range(1, cfg['epochs']+1):
        train_loss = train_model(model, train_loader, optimizer, device)
        
        #val_curr_loss = evaluate_model(model, val_loader, device, return_loss=True)
        val_metrics, _ = evaluate_model(model, val_loader, device, return_loss=False)
        val_qwk_mean = sum([m['QWK'] for m in val_metrics.values()]) / len(val_metrics)
        #logging.info(f"Epoch {epoch:02d} — train={train_loss:.4f}, val_loss={val_curr_loss:.4f}, val_qwk={val_qwk_mean:.4f}")
        
        logging.info(f"Epoch {epoch:02d} — train={train_loss:.4f}, val_qwk={val_qwk_mean:.4f}")

        if val_qwk_mean > best_val:    
            best_val   = val_qwk_mean
            no_improve = 0
            save_checkpoint(model, optimizer, epoch,
                            cfg['model_save_path'], val_qwk_mean)
        else:
            no_improve += 1
            logging.info(f"No improvement for {no_improve}/{cfg.get('patience',5)} epochs")
            if no_improve >= cfg.get('patience'):
                logging.info("Early stopping triggered.")
                break

    # Final evaluation
    ckpt = torch.load(cfg['model_save_path'], map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])
    logging.info(f"Loaded best (epoch {ckpt['epoch']}, val_loss={ckpt['val_loss']:.4f})")  
    
    start_test_time = time.time()    
    test_metrics, test_confmats = evaluate_model(model, test_loader, device, return_loss=False)
    end_test_time = time.time()   
    logging.info(f"Test metrics: {test_metrics}")
    
    # Measuring testing time
    total_test_time = end_test_time - start_test_time
    num_test_samples = sum(len(data['Y']) for data in test_views.values())
    avg_test_time = total_test_time / num_test_samples if num_test_samples > 0 else float('nan')
    logging.info(f"Total prediction time (test): {total_test_time:.2f} s")
    logging.info(f"Average prediction time per sample (test): {avg_test_time*1000:.2f} ms")
    
    # Save results (dict to DataFrame, one row per task)
    metrics_df = pd.DataFrame.from_dict(test_metrics, orient='index')
    metrics_df.index.name = 'Task'

    excel_path = cfg.get('metrics_excel_path')
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        # 1. Summary sheet with all metrics
        metrics_df.to_excel(writer, sheet_name="metrics_summary")

        # 2. Confusion matrix per task
        for task, cm_df in test_confmats.items():
            cm_df.to_excel(writer, sheet_name=f"{task}_confusion")
    logging.info(f"Metrics written to {excel_path}")

if __name__ == "__main__":
    main()