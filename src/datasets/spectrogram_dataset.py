# src/datasets/spectrogram_dataset.py
"""
SpectrogramDataset
------------------
Lightweight PyTorch Dataset that wraps pre-computed RGB spectrogram images.

Handles:
  - optional per-sample normalisation (ImageNet stats or dataset stats)
  - optional data augmentation (horizontal flip, gaussian noise)
  - deterministic train/val/test splitting by index

Usage
-----
    from src.datasets.spectrogram_dataset import SpectrogramDataset, make_splits

    # X_imgs : (N, 3, H, W)  float32 in [0,1]
    # y      : (N,)           int labels

    train_ds, val_ds, test_ds = make_splits(X_imgs, y, val_ratio=0.15, test_ratio=0.15)

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True,  num_workers=4)
    val_loader   = DataLoader(val_ds,   batch_size=64, shuffle=False, num_workers=4)
    test_loader  = DataLoader(test_ds,  batch_size=64, shuffle=False, num_workers=4)
"""

from __future__ import annotations
from typing import Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class SpectrogramDataset(Dataset):
    """
    Parameters
    ----------
    images : np.ndarray, shape (N, 3, H, W), float32 in [0, 1]
    labels : np.ndarray, shape (N,), int
    augment : bool
        If True, applies random horizontal flip + small gaussian noise.
        Set True only for the training split.
    """

    def __init__(
        self,
        images:  np.ndarray,
        labels:  np.ndarray,
        augment: bool = False,
    ):
        assert images.shape[0] == labels.shape[0]
        self.images  = torch.from_numpy(images).float()
        self.labels  = torch.from_numpy(labels).long()
        self.augment = augment

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img   = self.images[idx].clone()
        label = self.labels[idx]

        if self.augment:
            # Random horizontal flip (time axis, dim=2)
            if torch.rand(1).item() > 0.5:
                img = torch.flip(img, dims=[2])

            # Small gaussian noise
            noise = torch.randn_like(img) * 0.02
            img   = torch.clamp(img + noise, 0.0, 1.0)

        return img, label


# ---------------------------------------------------------------------------
# Split helper
# ---------------------------------------------------------------------------

def make_splits(
    images:     np.ndarray,
    labels:     np.ndarray,
    val_ratio:  float = 0.15,
    test_ratio: float = 0.15,
    random_state: int = 42,
    augment_train: bool = True,
) -> Tuple[SpectrogramDataset, SpectrogramDataset, SpectrogramDataset]:
    """
    Stratified train / val / test split.

    Returns
    -------
    train_ds, val_ds, test_ds
    """
    idx = np.arange(len(labels))

    # first cut out test
    idx_trainval, idx_test = train_test_split(
        idx, test_size=test_ratio,
        stratify=labels, random_state=random_state,
    )
    # then cut val from trainval
    relative_val = val_ratio / (1.0 - test_ratio)
    idx_train, idx_val = train_test_split(
        idx_trainval, test_size=relative_val,
        stratify=labels[idx_trainval], random_state=random_state,
    )

    train_ds = SpectrogramDataset(images[idx_train], labels[idx_train], augment=augment_train)
    val_ds   = SpectrogramDataset(images[idx_val],   labels[idx_val],   augment=False)
    test_ds  = SpectrogramDataset(images[idx_test],  labels[idx_test],  augment=False)

    return train_ds, val_ds, test_ds


# ---------------------------------------------------------------------------
# Quick test
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    rng    = np.random.default_rng(0)
    N      = 5000
    images = rng.random((N, 3, 64, 64)).astype('float32')
    labels = rng.integers(0, 4, size=N).astype('int64')

    train_ds, val_ds, test_ds = make_splits(images, labels)

    print(f'Train : {len(train_ds):5d} samples')
    print(f'Val   : {len(val_ds):5d} samples')
    print(f'Test  : {len(test_ds):5d} samples')

    img, lbl = train_ds[0]
    print(f'Image shape : {tuple(img.shape)}, dtype: {img.dtype}')
    print(f'Label       : {lbl.item()}')

    loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    batch_img, batch_lbl = next(iter(loader))
    print(f'Batch shape : {tuple(batch_img.shape)}')
    print('OK')