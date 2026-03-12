"""
Evaluation functions for single-task ordinal model (both multi-view and single-view, uncomment to select).

This module provides evaluation functions computing ordinal classification
metrics including MAE, AMAE, QWK, Balanced Accuracy, and MinSens.
"""
# evaluation_single.py
import torch
from sklearn.metrics import cohen_kappa_score, balanced_accuracy_score, confusion_matrix
from dlordinal.metrics.metrics import mmae, amae, accuracy_off1, minimum_sensitivity, gmsec, ranked_probability_score
import numpy as np
import pandas as pd


### Single view single task (ST-DL)###
def evaluate_model_single(model, dataloader, device):
    model.eval()
    y_true_all = []
    y_pred_all = []
    probs_all = []

    with torch.no_grad():
        for batch in dataloader:
            x_input = batch['X'].to(device)  # [B x D]
            y_true = batch['y'].to(device)   # [B]

            logits = model(x_input)
            probs = torch.softmax(logits, dim=1)  # [B x num_classes]

            y_pred = torch.argmax(probs, dim=1)

            y_true_all.extend(y_true.cpu().tolist())
            y_pred_all.extend(y_pred.cpu().tolist())
            probs_all.extend(probs.cpu().tolist())

    # Convert to numpy
    y_true_all = np.array(y_true_all)
    y_pred_all = np.array(y_pred_all)
    probs_all = np.array(probs_all)

    # One-hot encoding of true labels
    y_true_onehot = np.zeros_like(probs_all)
    y_true_onehot[np.arange(len(y_true_all)), y_true_all] = 1

    metrics = {
        'MAE'      : mmae(y_true_all, y_pred_all),
        'AMAE'     : amae(y_true_all, y_pred_all),
        'ACC@1'    : accuracy_off1(y_true_all, y_pred_all),
        'QWK'      : cohen_kappa_score(y_true_all, y_pred_all, weights='quadratic'),
        'BA'       : balanced_accuracy_score(y_true_all, y_pred_all),
        'MinSens'  : minimum_sensitivity(y_true_all, y_pred_all),
        'GMSEC'    : gmsec(y_true_all, y_pred_all),
        'RPS'      : ranked_probability_score(y_true_all, probs_all)
    }

    return metrics


### Multi view single task ###
# def evaluate_model_single(model, dataloader, device):
#     model.eval()
#     y_true_all = []
#     y_pred_all = []
#     probs_all = []

#     with torch.no_grad():
#         for x_views, y_true in dataloader:
#             # Move to device
#             x_views = {v: x.to(device) for v, x in x_views.items()}
#             y_true = y_true.to(device)

#             # Forward
#             logits = model(x_views)
#             probs = torch.softmax(logits, dim=1)

#             y_pred = torch.argmax(probs, dim=1)

#             y_true_all.extend(y_true.cpu().tolist())
#             y_pred_all.extend(y_pred.cpu().tolist())
#             probs_all.extend(probs.cpu().tolist())

#     y_true_all = np.array(y_true_all)
#     y_pred_all = np.array(y_pred_all)
#     probs_all = np.array(probs_all)

#     y_true_onehot = np.zeros_like(probs_all)
#     y_true_onehot[np.arange(len(y_true_all)), y_true_all] = 1

#     metrics = {
#         'MAE'      : mmae(y_true_all, y_pred_all),
#         'AMAE'     : amae(y_true_all, y_pred_all),
#         'ACC@1'    : accuracy_off1(y_true_all, y_pred_all),
#         'QWK'      : cohen_kappa_score(y_true_all, y_pred_all, weights='quadratic'),
#         'BA'       : balanced_accuracy_score(y_true_all, y_pred_all),
#         'MinSens'  : minimum_sensitivity(y_true_all, y_pred_all),
#         'GMSEC'    : gmsec(y_true_all, y_pred_all),
#         'RPS'      : ranked_probability_score(y_true_all, probs_all)
#     }

#     return metrics

