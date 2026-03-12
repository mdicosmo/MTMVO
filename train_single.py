#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Training function for Multi-task models (single and multi views, uncomment to select).
"""

# train_single.py

import torch
from tqdm import tqdm

### Single view single task (ST-DL) ###

def train_single_task_model(model, dataloader, optimizer, device):
    """
    One epoch of training for a SingleTaskOrdinalModel.
    Assumes DataLoader returns: { 'X': Tensor, 'y': Tensor }
    """
    model.train()
    total_loss = 0.0

    for batch in tqdm(dataloader, desc="Train (SingleTask)"):
        optimizer.zero_grad()

        # Move data to device
        x_input = batch['X'].to(device)
        y_target = batch['y'].to(device)

        # Forward
        logits = model(x_input)  # shape: [B x C] or scalar + CLM

        # Loss
        loss = model.loss(logits, y_target)
        loss.backward()

        # Optional gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(dataloader)


### Multi view Single task ###

# def train_single_task_model(model, dataloader, optimizer, device):
#     """
#     One epoch of training for a SingleTaskOrdinalModel.
#     Assumes DataLoader returns: (x_views, y_target) where:
#         - x_views: dict of view → Tensor [B x dim]
#         - y_target: Tensor [B]
#     """
#     model.train()
#     total_loss = 0.0

#     for x_views, y_target in tqdm(dataloader, desc="Train (SingleTask)"):
#         optimizer.zero_grad()

#         # Move views and targets to device
#         x_views = {v: x.to(device) for v, x in x_views.items()}
#         y_target = y_target.to(device)

#         # Forward
#         logits = model(x_views)  # model must accept dict input

#         # Loss
#         loss = model.loss(logits, y_target)
#         loss.backward()

#         torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
#         optimizer.step()
#         total_loss += loss.item()

#     return total_loss / len(dataloader)