"""PyTorch Dataset and DataLoader utilities for multi-task multi-view data.

This module provides SingleTaskOrdinalDataset for single-task baselines: both single view single task and multi view multitask (uncomment the chosen baseline)

"""
# dataloader_single.py

import torch
from torch.utils.data import Dataset
from typing import List, Dict, Any


#single view single task (ST-DL)
class SingleTaskOrdinalDataset(Dataset):
    def __init__(self, task_data: Dict[str, Any], view_names: List[str]):
        """
        Dataset for a single-task ordinal classification with multiple views concatenated into one input vector.
        Args:
            task_data: Dict with 'X' (view DataFrames) and 'Y' (labels DataFrame)
            view_names: List of view names to concatenate
        """
        self.X = []
        self.y = []

        views_df = task_data['X']
        labels = task_data['Y']['ordinal_class'].values

        # Convert and concatenate all view tensors
        view_tensors = {
            v: torch.from_numpy(views_df[v].drop(columns='IdAna').values).float()
            for v in view_names
        }

        for i in range(len(labels)):
            x_concat = torch.cat([view_tensors[v][i] for v in sorted(view_names)], dim=0)
            self.X.append(x_concat)
            self.y.append(int(labels[i]))

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return {
            'X': self.X[idx],
            'y': self.y[idx]
        }
    

#multi-view single task    
    
# class SingleTaskOrdinalDataset(Dataset):
#     def __init__(self, task_data: Dict[str, Any], view_names: List[str]):
#         """
#         Dataset for a single task with multiple views (not concatenated).
#         Returns: for each sample a dict of views and a label

#         """
#         self.samples = []

#         views_df = task_data['X']
#         labels = task_data['Y']['ordinal_class'].values

#         # Build view tensors: dict of view → [n_samples x dim]
#         view_tensors = {
#             v: torch.from_numpy(views_df[v].drop(columns='IdAna', errors='ignore').values).float()
#             for v in view_names
#         }

#         for i in range(len(labels)):
#             x_views = {v: view_tensors[v][i] for v in view_names}
#             y_label = int(labels[i])
#             self.samples.append((x_views, y_label))

#     def __len__(self):
#         return len(self.samples)

#     def __getitem__(self, idx):
#         return self.samples[idx]    
    
    
    
def collate_views(batch):
    """
    Collate function for multi-view single-task setting.
    Input: List of (x_views: Dict[str, Tensor], y: int)
    Output: Tuple of (Dict[str, Tensor], Tensor)
    """
    view_names = batch[0][0].keys()
    x_views = {v: torch.stack([sample[0][v] for sample in batch]) for v in view_names}
    y = torch.tensor([sample[1] for sample in batch], dtype=torch.long)
    return x_views, y