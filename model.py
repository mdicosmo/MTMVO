#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Multi-Task Multi-View Ordinal (MTMVO) Neural Network Models.

This module implements the core architectures for ordinal classification
in multi-task multi-view settings:
- MTMVOModel: Full multi-task multi-view ordinal model
- MTOrdinalModel: Multi-task ordinal model (single-view ablation)
- SingleTaskOrdinalModel: Single-task ordinal baseline
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from dlordinal.output_layers import CLM
from dlordinal.losses import (
    TriangularLoss,
    BetaLoss,
    BinomialLoss,
    ExponentialLoss,
    WKLoss
)

def get_output_head(output_layer_type, input_dim, num_classes):
    """
    Factory function to create output head based on configuration.
    
    Args:
        output_layer_type: 'linear' or 'clm'
        input_dim: Input dimension from shared layer
        num_classes: Number of ordinal classes
    
    Returns:
        nn.Module: Output head layer
    """
    if output_layer_type == "clm":
        return nn.Sequential(
            nn.Linear(input_dim, 1),                         # First reduce to scalar
            CLM(num_classes=num_classes, link_function="logit")  # Then apply CLM
        )
    else:
        return nn.Linear(input_dim, num_classes)

def get_loss_function(loss_function_type, num_classes, class_weight=None):
    """
    Factory function to create loss function based on configuration.
    
    Args:
        loss_function_type: One of 'triangular', 'beta', 'binomial', 
                           'exponential', 'wk', 'ce'
        num_classes: Number of ordinal classes
        class_weight: Optional class weights for imbalanced data
    
    Returns:
        Loss function module
    """
    if loss_function_type == "triangular":
        return TriangularLoss(base_loss=nn.CrossEntropyLoss(weight=class_weight), num_classes=num_classes)
    elif loss_function_type == "beta":
        return BetaLoss(base_loss=nn.CrossEntropyLoss(weight=class_weight), num_classes=num_classes)
    elif loss_function_type == "binomial":
        return BinomialLoss(base_loss=nn.CrossEntropyLoss(weight=class_weight), num_classes=num_classes)
    elif loss_function_type == "exponential":
        return ExponentialLoss(base_loss=nn.CrossEntropyLoss(weight=class_weight), num_classes=num_classes)
    elif loss_function_type == "wk":
        return WKLoss(num_classes=num_classes)
    elif loss_function_type == "ce":
        return nn.CrossEntropyLoss(weight=class_weight)
    else:
        raise ValueError(f"Unsupported loss type: {loss_function_type}")

class MTMVOModel(nn.Module):
    """
    Multi-Task Multi-View Ordinal Model.
    
    Implements view-specific encoders, task-specific shared layers,
    and ordinal output heads for multi-task multi-view classification.
    
    Args:
        view_dims_per_task: Dict mapping task -> view -> input dimension
        shared_dim: Hidden dimension for shared representations
        num_classes: Dict mapping task -> number of ordinal classes
        task_list: List of task names
        output_layer_type: 'linear' or 'clm'
        loss_function_type: Type of ordinal loss function
        class_weights: Optional dict mapping task -> class weight tensor
    """
    def __init__(
        self,
        view_dims_per_task: dict,   # e.g. {'task1':{'view1':58,...}, 'task2':{...}, ...}
        shared_dim: int,            # e.g. 64
        num_classes: dict,          # e.g. {'task1':5, 'task2':5, …}
        task_list: list,            # e.g. ['task1','task2',…]
        output_layer_type: str,
        loss_function_type: str,
        class_weights: dict = None 
        
    ):
        super().__init__()

        self.tasks = task_list
        self.view_names = list(next(iter(view_dims_per_task.values())).keys())
        
        # Per-task, per-view encoders normalized
        self.view_encoders = nn.ModuleDict({
            t: nn.ModuleDict({
                v: nn.Sequential(
                    nn.Linear(view_dims_per_task[t][v], shared_dim),
                    nn.LayerNorm(shared_dim),
                    nn.ReLU()
                    )
                for v in self.view_names
                })
            for t in self.tasks
        })

        total_cat = len(self.view_names) * shared_dim

        # Per-task shared layer
        self.shared_layers = nn.ModuleDict({
            t: nn.Linear(total_cat, shared_dim)
            for t in self.tasks
        })

        self.output_heads = nn.ModuleDict({
             t: get_output_head(output_layer_type, shared_dim, num_classes[t])
             for t in self.tasks
         })
        
       
        self.criterion = nn.ModuleDict({
            t: get_loss_function(loss_function_type, num_classes[t],
                         class_weights[t] if class_weights and t in class_weights else None)
            for t in self.tasks
            })
        self.num_classes = num_classes

    def forward(self, task: str, x_views: dict):
        h = []
        for v in self.view_names:
            xv = x_views[v]  # [B×D_v]
            zv = self.view_encoders[task][v](xv)

            h.append(zv)
        h_cat = torch.cat(h, dim=1)              # [B×(views*shared_dim)]
        hs = F.relu(self.shared_layers[task](h_cat))  # [B×shared_dim]

        output = self.output_heads[task](hs)
        #return output
        
        # CLM returns a structured output, not plain logits
        if hasattr(output, "logits"):
            return output.logits        # [B × num_classes]
        elif hasattr(output, "class_logits"):
            return output.class_logits
        else:
            return output               # linear case
        #if hasattr(output, "class_probs"):
        #    return output.class_probs       


    def loss(self, outputs, targets):
        total = 0.0
        for t in outputs.keys():
            #print(f"[{t}] output: {outputs[t].shape}, target: {targets[t].shape}")

            total += self.criterion[t](outputs[t], targets[t])  
        return total


class MTOrdinalModel(nn.Module):
    """
    Multi-Task Ordinal Model (Single-View Ablation).
    
    Multi-task model where all views are concatenated into a single input.
    Used for ablation studies comparing against full multi-view model.
    """
    def __init__(
        self,
        input_dim_per_task: dict,   # e.g. {'task1': total_concat_dim, 'task2': ...}
        shared_dim: int,
        num_classes: dict,
        task_list: list,
        output_layer_type: str,
        loss_function_type: str,
        class_weights: dict = None
    ):
        super().__init__()
        self.tasks = task_list
        # Shared layer per task
        self.shared_layers = nn.ModuleDict({
        t: nn.Sequential(
            nn.Linear(input_dim_per_task[t]['all'], shared_dim),
            nn.LayerNorm(shared_dim),
            nn.ReLU()
            #nn.LeakyReLU(negative_slope=0.01)
        )
        for t in self.tasks
    })

        # Output heads
        self.output_heads = nn.ModuleDict({
            t: get_output_head(output_layer_type, shared_dim, num_classes[t])
            for t in self.tasks
        })

        self.criterion = nn.ModuleDict({
            t: get_loss_function(loss_function_type, num_classes[t],
                                 class_weights[t] if class_weights and t in class_weights else None)
            for t in self.tasks
        })
        self.num_classes = num_classes

    def forward(self, task: str, x_concat: torch.Tensor):
        h = self.shared_layers[task](x_concat)  # [B × shared_dim]
        return self.output_heads[task](h)

    def loss(self, outputs, targets):
        return sum(self.criterion[t](outputs[t], targets[t]) for t in outputs)

### Single view single task (ST-DL) ###
class SingleTaskOrdinalModel(nn.Module):
    """
    Single-Task Single view Ordinal Model (Baseline).
    """
    def __init__(self, input_dim, shared_dim, num_classes, output_layer_type, loss_function_type, class_weight=None):
        super().__init__()
        self.shared_layer = nn.Sequential(
            nn.Linear(input_dim, shared_dim),
            nn.LayerNorm(shared_dim),
            nn.ReLU()
            #nn.LeakyReLU(negative_slope=0.01)

        )
        self.output_head = get_output_head(output_layer_type, shared_dim, num_classes)
        self.criterion = get_loss_function(loss_function_type, num_classes, class_weight)

    def forward(self, x_concat):
        h = self.shared_layer(x_concat)
        return self.output_head(h)

    def loss(self, output, target):
        return self.criterion(output, target)
    
    
### Multi view single task (ST-DL) ###    
# class SingleTaskOrdinalModel(nn.Module):
#    """
#    Single-Task Multi view Ordinal Model.
#    """
#     def __init__(self, view_dims: dict, shared_dim, num_classes, output_layer_type, loss_function_type, class_weight=None):
#         super().__init__()
#         self.view_names = list(view_dims.keys())

#         self.view_encoders = nn.ModuleDict({
#             v: nn.Sequential(
#                 nn.Linear(view_dims[v], shared_dim),
#                 nn.LayerNorm(shared_dim),
#                 nn.ReLU()
#             ) for v in self.view_names
#         })

#         total_cat_dim = len(self.view_names) * shared_dim

#         self.shared_layer = nn.Sequential(
#             nn.Linear(total_cat_dim, shared_dim),
#             nn.LayerNorm(shared_dim),
#             nn.ReLU()
#         )

#         self.output_head = get_output_head(output_layer_type, shared_dim, num_classes)
#         self.criterion = get_loss_function(loss_function_type, num_classes, class_weight)

#     def forward(self, x_views: dict):
#         h = []
#         for v in self.view_names:
#             h.append(self.view_encoders[v](x_views[v]))
#         h_cat = torch.cat(h, dim=1)
#         z = self.shared_layer(h_cat)
#         return self.output_head(z)

#     def loss(self, output, target):
#         return self.criterion(output, target)