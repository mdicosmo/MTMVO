#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Training function for Multi-task single-view  models.
"""

# train.py

import torch
from tqdm import tqdm

def train_model_single_view(model, dataloader, optimizer, device):
    """
    One epoch of MTMVO training with debug checks for NaN loss.
    """
    model.train()
    total_loss = 0.0

    for i, batch in enumerate(tqdm(dataloader, desc="Train")):
        optimizer.zero_grad()

        all_outputs = {}
        all_targets = {}
        for task, data in batch.items():
            # Move views to device
            x_input = data['X'].to(device)  # shape: [B x total_input_dim]
            y_target = data['y'].to(device)
            # Check for NaNs or Infs in input
            # for vname, xt in x_views.items():
            #     if torch.isnan(xt).any() or torch.isinf(xt).any():
            #         print(f"[ERROR] NaN or Inf in input {vname} for task {task} at batch {i}")
            # if torch.isnan(y_target).any() or torch.isinf(y_target).any():
            #     print(f"[ERROR] NaN or Inf in target for task {task} at batch {i}")

            # Forward pass
            logits = model(task, x_input)
            # if torch.isnan(logits).any() or torch.isinf(logits).any():
            #     print(f"[ERROR] NaN or Inf in output logits for task {task} at batch {i}")
            #     print("Logits sample:", logits)

            all_outputs[task] = logits
            all_targets[task] = y_target

        # Loss computation
        loss = model.loss(all_outputs, all_targets)

        # if torch.isnan(loss) or torch.isinf(loss):
        #     print(f"[ERROR] NaN or Inf loss at batch {i}")
        #     print("All outputs:", all_outputs)
        #     print("All targets:", all_targets)
        #     return float('nan')

        loss.backward()

        # Optional: gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(dataloader)