#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PyTorch Dataset and DataLoader utilities for multi-task multi-view data.

This module provides:
- MultiTaskMultiViewDataset: Dataset for MTMVO training
- SingleTaskOrdinalDataset: Dataset for single-task baselines
- Collate functions for batching
"""

# dataloader.py
import torch
from torch.utils.data import Dataset, DataLoader
from typing import List, Dict, Any

class MultiTaskMultiViewDataset(Dataset):
    def __init__(self,
                 mtl_dataset_views: Dict[str, Dict[str, Any]],
                 task_list: List[str],
                 view_list: List[str]):
        """
        Flatten out all (task, sample) pairs.
        
        Dataset for multi-task multi-view ordinal classification.
        Flattens all (task, sample) pairs into a single list for iteration.
        
        Args:
            mtl_dataset_views: Dict mapping task -> {'X': {view: DataFrame}, 'Y': DataFrame}
            task_list: List of task names to include
            view_list: List of view names to include
        """
        self.samples = []
        for task in task_list:
            views_df = mtl_dataset_views[task]['X']
            labels   = mtl_dataset_views[task]['Y']['ordinal_class'].values
            n        = len(labels)
            # for each view build a (n × dim) tensor
            view_tensors = {
                v: torch.from_numpy(views_df[v].drop(columns='IdAna').values).float()
                for v in view_list
            }
            for i in range(n):
                # pack one sample: (task, {view→tensor[i]}, label)
                self.samples.append((
                    task,
                    {v: view_tensors[v][i] for v in view_list},
                    int(labels[i])
                ))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def multitask_collate(batch):
    """
    Collate function for multi-task multi-view batches.
    Args:
        batch: List of (task, {view:Tensor}, label) tuples.
    Returns: 
        dict[task] → { 'X': {view: batched Tensor}, 'y': Tensor }
    """
    by_task = {}
    for task, views, y in batch:
        if task not in by_task:
            by_task[task] = {'views': [], 'labels': []}
        by_task[task]['views'].append(views)
        by_task[task]['labels'].append(y)

    out = {}
    for task, data in by_task.items():
        # data['views'] is a list of dict(view→Tensor)
        # corner: we assume all views dims match within one task
        # stack each view separately
        stacked_views = {
            v: torch.stack([sample[v] for sample in data['views']], dim=0)
            for v in data['views'][0].keys()
        }
        out[task] = {
            'X': stacked_views,
            'y': torch.tensor(data['labels'], dtype=torch.long)
        }
    return out


def multitask_collate_concat_views(batch):
    """
    Collate function for Multi-Task single-view (concatenated) batches (i.e. ordinal,no multi-view).
    Concatenates all view tensors into a single input tensor.
    Returns: dict[task] → { 'X': Tensor [B×total_dim], 'y': Tensor [B] }
    """
    by_task = {}
    for task, views, y in batch:
        if task not in by_task:
            by_task[task] = {'concat_views': [], 'labels': []}
        # Concatenate views at the sample level (dim=0)
        x_concat = torch.cat([views[v] for v in sorted(views.keys())], dim=0)
        by_task[task]['concat_views'].append(x_concat)
        by_task[task]['labels'].append(y)

    out = {}
    for task, data in by_task.items():
        out[task] = {
            'X': torch.stack(data['concat_views'], dim=0),  # [B×total_dim]
            'y': torch.tensor(data['labels'], dtype=torch.long)
        }
    return out