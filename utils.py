#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Utility functions for MTMVO experiments.

This module provides:
- set_seed: Reproducibility utilities
- split_dataset: Train/val/test splitting
- save_checkpoint: Model checkpoint saving

"""


import torch, random, numpy as np
from sklearn.model_selection import train_test_split

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)

    # torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False

def split_dataset(mtl_views, test_size, val_size, seed=42):
    """Return {'train':…, 'val':…, 'test':…} each a dict[task]->{'X':…, 'Y':…}."""
    out = {'train':{}, 'val':{}, 'test':{}}
    for t, d in mtl_views.items():
        ids = d['Y']['IdAna'].tolist()
        tr_ids, te_ids = train_test_split(ids, test_size=test_size, random_state=seed)
        tr_ids, va_ids = train_test_split(tr_ids,
                                          test_size=val_size/(1-test_size),
                                          random_state=seed)
        def subset(idset):
            return {
              'X': {v:df[df['IdAna'].isin(idset)].reset_index(drop=True)
                    for v,df in d['X'].items()},
              'Y': d['Y'][d['Y']['IdAna'].isin(idset)].reset_index(drop=True)
            }
        out['train'][t] = subset(tr_ids)
        out['val'][t]   = subset(va_ids)
        out['test'][t]  = subset(te_ids)
    return out

def save_checkpoint(model, opt, epoch, path, val_loss=None):
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': opt.state_dict(),
        'epoch': epoch,
        'val_loss': val_loss
    }, path)