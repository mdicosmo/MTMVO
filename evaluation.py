#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Evaluation functions for MTMVO models.

This module provides evaluation functions computing ordinal classification
metrics including MAE, AMAE, QWK, Balanced Accuracy, and MinSens.
"""
# evaluation.py
import torch
from sklearn.metrics import cohen_kappa_score, balanced_accuracy_score
from dlordinal.metrics.metrics import mmae, amae, accuracy_off1, minimum_sensitivity, gmsec, ranked_probability_score  # from dlordinal repo
from sklearn.metrics import confusion_matrix
import pandas as pd
def evaluate_model(model, dataloader, device, return_loss=False):
    """
    Evaluate multi-task multi-view model.Run validation or test.
    
    Args:
        model: MTMVOModel instance
        dataloader: DataLoader with multi-task multi-view batches
        device: torch device
    
    Returns:
        If return_loss=True: average MTMVO loss (float)
        Otherwise: tuple of (metrics_dict, confusion_matrices_dict)
    """
    model.eval()
    total_loss = 0.0

    # for metrics
    preds, trues = {t: [] for t in model.tasks}, {t: [] for t in model.tasks}
    probs_dict = {t: [] for t in model.tasks}   # [B×num_classes]
    truths_dict = {t: [] for t in model.tasks}
    with torch.no_grad():
        for batch in dataloader:
            # forward pass
            all_outputs = {}
            all_targets = {}
            for task, data in batch.items():
                x_views = {v: data['X'][v].to(device) for v in data['X'].keys()}
                logits = model(task, x_views)
                all_outputs[task] = logits
                all_targets[task] = data['y'].to(device)

            # collect loss
            if return_loss:
                loss = model.loss(all_outputs, all_targets)
                total_loss += loss.item()
            else:
                # collect predictions & labels for metrics
                for t in all_outputs.keys():
                    probs = torch.softmax(all_outputs[t], dim=1)              
                    probs_np = probs.cpu().numpy()                            
                    true_classes = all_targets[t].cpu().numpy().tolist()     
                    pred_classes = probs_np.argmax(axis=1).tolist()          

                    preds[t].extend(pred_classes)
                    trues[t].extend(true_classes)

                    # Store for RPS
                    probs_dict[t].extend(probs_np.tolist())
                    truths_dict[t].extend(true_classes)
                    

    if return_loss:
        return total_loss / len(dataloader)

    # compute final metrics per task
    summary = {}
    confusion_matrices = {}

    for t in model.tasks:
        y_pred = preds[t]
        y_true = trues[t]
        

        summary[t] = {
            'MAE'    : mmae(y_true, y_pred),
            'AMAE'   : amae(y_true, y_pred),
            'ACC@1'  : accuracy_off1(y_true, y_pred),
            'QWK'    : cohen_kappa_score(y_true, y_pred, weights='quadratic'),
            'BA'     : balanced_accuracy_score(y_true, y_pred),
            'MinSens': minimum_sensitivity(y_true, y_pred),
            'GMSEC'  : gmsec(y_true, y_pred),
            'RPS'    : ranked_probability_score(truths_dict[t], probs_dict[t])  
        }
        # compute confusion matrix
        cm = confusion_matrix(y_true, y_pred, labels=list(range(model.num_classes[t])))
        confusion_matrices[t] = pd.DataFrame(
            cm,
            index=[f"True_{i}" for i in range(cm.shape[0])],
            columns=[f"Pred_{i}" for i in range(cm.shape[1])]
        )

    return summary, confusion_matrices