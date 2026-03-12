#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Main entry point for Single Task Ordinal model training and evaluation.
Usage:
    python main_singletask.py --config configs/config.yaml
"""

# main_singletask.py

import os
import logging
import argparse
import yaml
import torch
import pandas as pd
from torch.utils.data import DataLoader

from dataset import prepare_datasetA # customize

from dataloader_single import SingleTaskOrdinalDataset, collate_views
from model import SingleTaskOrdinalModel
from train_single import train_single_task_model
from evaluation_singletask import evaluate_model_single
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
    logging.info("Loading dataset..."))
    #DATASET A
    mtl_views = prepare_datasetA(data_path=cfg['data_path'])

    tasks = list(mtl_views.keys())
    views = list(mtl_views[tasks[0]]['X'].keys())
    

    logging.info("Splitting dataset…")
    splits = split_dataset(mtl_views, cfg['val_split'], cfg['test_split'], cfg['seed'])
    train_views, val_views, test_views = splits['train'], splits['val'], splits['test']

    results_dir = cfg.get('results_dir', 'results_single')
    os.makedirs(results_dir, exist_ok=True)
    all_task_metrics = {}

    for task in tasks:
        logging.info(f"==== Training SingleTaskOrdinalModel for task: {task} ====")
        ### Single view single task (ST-DL)###
        total_input_dim = sum(mtl_views[task]['X'][v].shape[1] - 1 for v in views)
        
        ### Multi view single task ###
        # view_dims = {
        #      v: mtl_views[task]['X'][v].drop(columns='IdAna', errors='ignore').shape[1]
        #      for v in views
        #      }

        train_ds = SingleTaskOrdinalDataset(train_views[task], view_names=views)
        val_ds   = SingleTaskOrdinalDataset(val_views[task], view_names=views)
        test_ds  = SingleTaskOrdinalDataset(test_views[task], view_names=views)
        
        ### Single view single task (ST-DL)###
        train_loader = DataLoader(train_ds, batch_size=cfg['batch_size'], shuffle=True)
        val_loader   = DataLoader(val_ds, batch_size=cfg['batch_size'], shuffle=False)
        test_loader  = DataLoader(test_ds, batch_size=cfg['batch_size'], shuffle=False)


        ### Multi view single task ###
        # train_loader = DataLoader(train_ds, batch_size=cfg['batch_size'], shuffle=True, collate_fn=collate_views)
        # val_loader   = DataLoader(val_ds, batch_size=cfg['batch_size'], shuffle=False, collate_fn=collate_views)
        # test_loader  = DataLoader(test_ds, batch_size=cfg['batch_size'], shuffle=False, collate_fn=collate_views)


        ### Single view single task (ST-DL)###
        model = SingleTaskOrdinalModel(
            input_dim=total_input_dim,
            shared_dim=cfg['shared_hidden_dim'],
            num_classes=cfg['num_classes'],
            output_layer_type=cfg['output_layer'],
            loss_function_type=cfg['loss_function']
        ).to(device)
        
        ### Multi view single task ###
        # model = SingleTaskOrdinalModel(
        #     view_dims=view_dims,
        #     shared_dim=cfg['shared_hidden_dim'],
        #     num_classes=cfg['num_classes'],
        #     output_layer_type=cfg['output_layer'],
        #     loss_function_type=cfg['loss_function']
        #     ).to(device)

        optimizer = torch.optim.Adam(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])

        best_val = float('-inf')
        no_improve = 0
        for epoch in range(1, cfg['epochs']+1):
            train_loss = train_single_task_model(model, train_loader, optimizer, device)
            val_metrics = evaluate_model_single(model, val_loader, device)
            val_qwk = val_metrics['QWK']

            #logging.info(f"[{task}] Epoch {epoch:02d} — train_loss={train_loss:.4f}, val_qwk={val_qwk:.4f}")

            if val_qwk > best_val:
                best_val = val_qwk
                no_improve = 0
                save_checkpoint(model, optimizer, epoch, os.path.join(results_dir, f"{task}_best.pt"), val_qwk)
            else:
                no_improve += 1
                if no_improve >= cfg.get('patience', 5):
                    logging.info(f"[{task}] Early stopping triggered.")
                    break

        # Final test evaluation
        ckpt_path = os.path.join(results_dir, f"{task}_best.pt")
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt['model_state_dict'])

        test_metrics = evaluate_model_single(model, test_loader, device)
        logging.info(f"[{task}] Final test metrics: {test_metrics}")
        all_task_metrics[task] = test_metrics

        # After the loop
    summary_df = pd.DataFrame.from_dict(all_task_metrics, orient='index')
    summary_df.index.name = 'Task'
    excel_path = cfg.get('metrics_excel_path')
    # Write to Excel
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        # 1. Summary sheet with all metrics
        summary_df.to_excel(writer, sheet_name="metrics_summary")

if __name__ == "__main__":
    main()