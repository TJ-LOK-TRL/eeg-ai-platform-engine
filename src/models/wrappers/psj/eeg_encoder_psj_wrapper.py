# src/models/wrappers/eeg_encoder_psj_wrapper.py
"""
EEGEncoderPSJWrapper — PSJ initialisation for EEGEncoder without PSJHead.

Unlike PSJWrapper (which injects a new PSJHead replacing the classifier),
this wrapper applies PSJ directly to the EEGEncoder's existing dense_layers.

This preserves the EEGEncoder's multi-window architecture:
    backbone → 5x (TCN + Transformer) → 5x dense_layers → average fusion

PSJ initialises the weights of each dense_layer using class means computed
from the corresponding window's features (tcn_out + trm_out).

Pipeline:
    1. clone()          — fresh NNWrapper, Glorot init
    2. _apply_psj()     — extract per-window features, compute class means,
                          apply FFT transform, write dense_layers weights
    3. fit()            — full training with PSJ-initialised dense_layers
"""

from __future__ import annotations

from typing import Optional, Literal

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split

from src.models.core.i_model import IModel
from src.models.wrappers.nn_wrapper import NNWrapper


class EEGEncoderPSJWrapper(IModel):
    """
    PSJ initialisation for EEGEncoder that preserves the original architecture.

    Instead of injecting a PSJHead (which replaces the multi-window classifier),
    this wrapper applies PSJ directly to each of the n_windows dense_layers.

    For each window i:
        - extract window_feats[i] from the backbone (tcn_out + trm_out)
        - compute class means of those features
        - apply PSJ FFT transform → initialise dense_layers[i].linear.weight

    Parameters
    ----------
    model : NNWrapper
        Base EEGEncoder NNWrapper.
    psj_fc1_amp : float
        Target std for dense_layer weights. Use a small value for EEGEncoder
        since features have std ~1.0 after internal normalisation.
    feature_norm : {'none', 'zscore', 'l2'}
        Normalisation of window features before PSJ class means.
    batch_size : int
        Batch size for feature extraction.
    verbose : bool
    """

    def __init__(
        self,
        model: NNWrapper,
        psj_fc1_amp: float = 0.001,
        feature_norm: Literal['none', 'zscore', 'l2'] = 'zscore',
        batch_size: int = 64,
        verbose: bool = True,
    ):
        super().__init__()
        if not isinstance(model, NNWrapper):
            raise TypeError('EEGEncoderPSJWrapper requires a NNWrapper instance.')
        self._base_model  = model
        self.psj_fc1_amp  = float(psj_fc1_amp)
        self.feature_norm = feature_norm
        self.batch_size   = batch_size
        self.verbose      = verbose
        self._fitted_model: Optional[NNWrapper] = None

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _get_arch(self, wrapper: NNWrapper) -> nn.Module:
        return wrapper.model._arch

    def _get_device(self, wrapper: NNWrapper) -> torch.device:
        try:
            return next(self._get_arch(wrapper).parameters()).device
        except StopIteration:
            return torch.device('cpu')

    def _normalize_features(self, feats: np.ndarray, eps: float = 1e-8) -> np.ndarray:
        x = feats.astype(np.float64)
        if self.feature_norm == 'zscore':
            mean = np.mean(x, axis=0, keepdims=True)
            std  = np.std(x,  axis=0, keepdims=True)
            return ((x - mean) / (std + eps)).astype(np.float32)
        if self.feature_norm == 'l2':
            norm = np.linalg.norm(x, axis=1, keepdims=True)
            return (x / (norm + eps)).astype(np.float32)
        return feats.astype(np.float32)

    def _compute_class_means(
        self,
        feats: np.ndarray,
        y_int: np.ndarray,
        n_classes: int,
    ) -> np.ndarray:
        feat_dim = feats.shape[1]
        means    = np.zeros((n_classes, feat_dim), dtype=np.float64)
        for c in range(n_classes):
            idx = np.where(y_int == c)[0]
            if idx.size > 0:
                means[c] = np.mean(feats[idx].astype(np.float64), axis=0)
        return means

    def _write_weight(self, layer: nn.Module, kernel: np.ndarray) -> None:
        """Write kernel to layer.weight — works for LinearL2 and nn.Linear."""
        # LinearL2 wraps nn.Linear inside .linear
        linear = getattr(layer, 'linear', layer)
        n_out, n_in = linear.weight.shape
        if kernel.shape[0] < n_out:
            kernel = np.tile(kernel, (int(np.ceil(n_out / kernel.shape[0])), 1))
        if kernel.shape[1] < n_in:
            kernel = np.tile(kernel, (1, int(np.ceil(n_in / kernel.shape[1]))))
        kernel = kernel[:n_out, :n_in].astype(np.float32)
        with torch.no_grad():
            linear.weight.copy_(torch.from_numpy(kernel).to(linear.weight.device))
            if linear.bias is not None:
                linear.bias.zero_()

    def _extract_window_features(
        self,
        wrapper: NNWrapper,
        X_norm: np.ndarray,
    ) -> list[np.ndarray]:
        """
        Extract per-window features from EEGEncoder backbone.
        Returns list of n_windows arrays, each (n_samples, tcn_filters).
        """
        arch    = self._get_arch(wrapper)
        device  = self._get_device(wrapper)
        adapter = wrapper.model.input_adapter

        arch.eval()
        all_window_feats = [[] for _ in range(arch.n_windows)]

        with torch.no_grad():
            for i in range(0, len(X_norm), self.batch_size):
                xb = adapter.transform(X_norm[i:i + self.batch_size]).to(device)
                # Use _encode_windows to get per-window features
                window_feats = arch._encode_windows(xb)
                for w, feats in enumerate(window_feats):
                    all_window_feats[w].append(feats.cpu().numpy())

        return [np.vstack(wf) for wf in all_window_feats]

    def _apply_psj(
        self,
        wrapper: NNWrapper,
        X_fit: np.ndarray,
        y_fit: np.ndarray,
    ) -> None:
        """
        Apply PSJ to each dense_layer using its window's class means.
        """
        label_enc = wrapper._label_encoder
        y_int     = label_enc.transform(y_fit)
        n_classes = len(label_enc.classes_)
        arch      = self._get_arch(wrapper)

        X_norm = _normalize_01(X_fit)
        window_feats_list = self._extract_window_features(wrapper, X_norm)

        if self.verbose:
            print(f'[EEGEncoderPSJ] {arch.n_windows} windows | '
                  f'feat_dim per window={window_feats_list[0].shape[1]} | '
                  f'feature_norm={self.feature_norm}')

        for w, (window_feats, dense_layer) in enumerate(
            zip(window_feats_list, arch.dense_layers)
        ):
            feats_norm = self._normalize_features(window_feats)
            class_means = self._compute_class_means(feats_norm, y_int, n_classes)

            # PSJ transform → dense_layer weights
            n_out = dense_layer.linear.out_features if hasattr(dense_layer, 'linear') \
                    else dense_layer.out_features
            Z = _psj_transform_vectors(
                class_means, n_out=n_out, psj_fc1_amp=self.psj_fc1_amp
            )
            self._write_weight(dense_layer, Z)

            if self.verbose:
                print(f'[EEGEncoderPSJ] window {w+1}/{arch.n_windows} | '
                      f'class_means std={class_means.std():.4f} | '
                      f'weight std={Z.std():.6f}')

    # ------------------------------------------------------------------
    # IModel interface
    # ------------------------------------------------------------------

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        **kwargs,
    ) -> None:
        self._fitted_model = self._base_model.clone()
        self._fitted_model._label_encoder.fit(y)

        X_fit, _, y_fit, _ = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=42
        )

        if self.verbose:
            print(f'\n[EEGEncoderPSJ] Initialising dense_layers with PSJ '
                  f'(amp={self.psj_fc1_amp}, norm={self.feature_norm}) ...')

        self._apply_psj(self._fitted_model, X_fit, y_fit)

        if self.verbose:
            print('[EEGEncoderPSJ] Initialisation complete — starting training ...\n')

        self._fitted_model.fit(X, y, X_val=X_val, y_val=y_val)
        self.is_fitted = True

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted or self._fitted_model is None:
            raise RuntimeError('EEGEncoderPSJWrapper not fitted yet.')
        return self._fitted_model.predict(X)

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        return float(np.mean(self.predict(X) == y))

    def clone(self) -> 'EEGEncoderPSJWrapper':
        return EEGEncoderPSJWrapper(
            model=self._base_model.clone(),
            psj_fc1_amp=self.psj_fc1_amp,
            feature_norm=self.feature_norm,
            batch_size=self.batch_size,
            verbose=self.verbose,
        )

    def get_hyperparams(self) -> dict:
        return {
            **self._base_model.get_hyperparams(),
            'psj_fc1_amp':  self.psj_fc1_amp,
            'feature_norm': self.feature_norm,
        }
    
    def get_specs(self):
        return self._base_model.get_specs()

    def extract_features(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted or self._fitted_model is None:
            raise RuntimeError('EEGEncoderPSJWrapper not fitted yet.')
        return self._fitted_model.extract_features(X)

    def save(self, path: str) -> None:
        if self._fitted_model is not None:
            self._fitted_model.save(path)

    @classmethod
    def load(cls, path: str) -> 'EEGEncoderPSJWrapper':
        raise NotImplementedError(
            'Use NNWrapper.load(path) to load the inner model directly.'
        )

    @property
    def name(self) -> str:
        base = (self._fitted_model or self._base_model).name
        return f'EEGEncoderPSJ({base})'