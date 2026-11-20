# src/preprocessing/transforms/normalization.py

from typing import Optional, Tuple

import numpy as np
from sklearn.preprocessing import StandardScaler
from src.preprocessing.base_preprocessor import BasePreprocessor


class ZScoreNormalizer(BasePreprocessor):
    """Z-score normalization per trial."""

    def fit(self, X: np.ndarray) -> 'ZScoreNormalizer':
        return self   # stateless — no fitting needed

    def transform(self, X: np.ndarray) -> np.ndarray:
        mean = X.mean(axis=-1, keepdims=True)
        std = X.std(axis=-1, keepdims=True) + 1e-8
        return (X - mean) / std

    def __repr__(self) -> str:
        return 'ZScoreNormalizer()'
    
class ChannelScaler:
    """
    StandardScaler per channel, fitted on training data.
    Replicates the paper's preprocessing exactly:
        - fit on X_train, channel by channel
        - transform both X_train and X_test using train statistics
 
    This is NOT stateless — must be fitted before transforming.
 
    Args:
        X: shape (n_trials, n_channels, n_times)
 
    Example:
        >>> scaler = ChannelScaler()
        >>> X_train = scaler.fit_transform(X_train)
        >>> X_test  = scaler.transform(X_test)
    """
 
    def __init__(self):
        self._scalers: list[StandardScaler] = []
        self._is_fitted: bool = False
 
    def fit(self, X: np.ndarray) -> 'ChannelScaler':
        """
        Fit one StandardScaler per channel using X_train.
 
        Args:
            X: shape (n_trials, n_channels, n_times)
        """
        n_channels = X.shape[1]
        self._scalers = []
        for j in range(n_channels):
            scaler = StandardScaler()
            scaler.fit(X[:, j, :])   # fit across trials for channel j
            self._scalers.append(scaler)
        self._is_fitted = True
        return self
 
    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Transform X using the fitted scalers.
        Can be called on both train and test sets after fit().
 
        Args:
            X: shape (n_trials, n_channels, n_times)
 
        Returns:
            X_scaled: shape (n_trials, n_channels, n_times)
        """
        if not self._is_fitted:
            raise RuntimeError('ChannelScaler is not fitted yet, call fit() first.')
        X_out = X.copy()
        for j, scaler in enumerate(self._scalers):
            X_out[:, j, :] = scaler.transform(X[:, j, :])
        return X_out
 
    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)
 
    def __repr__(self) -> str:
        status = f'fitted={len(self._scalers)} channels' if self._is_fitted else 'not fitted'
        return f'ChannelScaler({status})'


# trials per float64 chunk when computing the statistics, so no float64 copy of all the trials is made
_CHUNK = 256


class ChannelStandardization(BasePreprocessor):
    """
    One mean and one standard deviation per channel, over all the trials it is fitted on and all
    their time points: X -> (X - mean_c) / std_c. As a split step it is fitted on the training
    trials only and applied to the training, validation and test trials.

    ddof: delta degrees of freedom of the standard deviation (1: the unbiased estimate).
    A channel constant over the fitted trials (std 0) is only centred.
    The statistics are computed in float64; the output keeps the input's dtype.
    """

    def __init__(self, ddof: int = 1):
        if isinstance(ddof, bool) or not isinstance(ddof, int) or ddof < 0:
            raise ValueError(f'ddof must be a non-negative integer, got {ddof!r}.')
        self.ddof = ddof
        self._mean: Optional[np.ndarray] = None
        self._std:  Optional[np.ndarray] = None

    def fit(self, X: np.ndarray) -> 'ChannelStandardization':
        n = X.shape[0] * X.shape[2]
        if n <= self.ddof:
            raise ValueError(f'ChannelStandardization: {n} values per channel are too few for ddof={self.ddof}.')
        total = np.zeros(X.shape[1])
        for start in range(0, len(X), _CHUNK):
            total += X[start:start + _CHUNK].sum(axis=(0, 2), dtype=np.float64)
        mean = total / n
        squares = np.zeros(X.shape[1])
        for start in range(0, len(X), _CHUNK):
            deviation = X[start:start + _CHUNK].astype(np.float64) - mean[None, :, None]
            squares += np.einsum('nct,nct->c', deviation, deviation)
        std = np.sqrt(squares / (n - self.ddof))
        self._mean, self._std = mean, np.where(std > 0, std, 1.0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self._mean is None:
            raise RuntimeError('ChannelStandardization is not fitted yet, call fit() first.')
        mean = self._mean.astype(X.dtype)[None, :, None]
        std  = self._std.astype(X.dtype)[None, :, None]
        return (X - mean) / std

    def __repr__(self) -> str:
        return f'ChannelStandardization(ddof={self.ddof})'


class MinMaxNormalizer(BasePreprocessor):
    """Min-max normalization per trial."""

    def fit(self, X: np.ndarray) -> 'MinMaxNormalizer':
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        min_val = X.min(axis=-1, keepdims=True)
        max_val = X.max(axis=-1, keepdims=True)
        return (X - min_val) / (max_val - min_val + 1e-8)
    
    def __repr__(self) -> str:
        return 'MinMaxNormalizer()'
    
class ClipNormalizer(BasePreprocessor):
    """
    Clips EEG signal values to [min, max].
    Useful after ZScoreNormalizer to remove extreme outliers.

    Args:
        min_value: lower bound (default -5.0)
        max_value: upper bound (default 5.0)

    Example:
        preprocessing:
          - ZScoreNormalizer
          - ClipNormalizer:
              min: -5.0
              max: 5.0
    """

    def __init__(self, min: float = -5.0, max: float = 5.0) -> None:
        if min >= max:
            raise ValueError(f'min must be less than max, got {min} and {max}.')
        self.min = min
        self.max = max

    def fit(self, X: np.ndarray) -> 'ClipNormalizer':
        return self  # stateless

    def transform(self, X: np.ndarray) -> np.ndarray:
        return np.clip(X, self.min, self.max)

    def __repr__(self) -> str:
        return f'ClipNormalizer(min={self.min}, max={self.max})'
    
def per_subject_scaler(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val:   Optional[np.ndarray],
    y_val:   Optional[np.ndarray],
    X_test:  np.ndarray,
    y_test:  np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray], np.ndarray, np.ndarray]:
    """
    Fit a StandardScaler on X_train and apply to X_val/X_test.
    Intended for use as a split_preprocessor in evaluators.

    Operates per-channel on shape (trials, channels, times).
    """
    n_train, n_ch, n_times = X_train.shape
    n_test                 = X_test.shape[0]

    scaler     = StandardScaler()
    X_train_2d = X_train.transpose(0, 2, 1).reshape(-1, n_ch)
    X_test_2d  = X_test.transpose(0, 2, 1).reshape(-1, n_ch)

    X_train = (
        scaler.fit_transform(X_train_2d)
        .reshape(n_train, n_times, n_ch)
        .transpose(0, 2, 1)
    )
    X_test = (
        scaler.transform(X_test_2d)
        .reshape(n_test, n_times, n_ch)
        .transpose(0, 2, 1)
    )
    if X_val is not None:
        n_val      = X_val.shape[0]
        X_val_2d   = X_val.transpose(0, 2, 1).reshape(-1, n_ch)
        X_val = (
            scaler.transform(X_val_2d)
            .reshape(n_val, n_times, n_ch)
            .transpose(0, 2, 1)
        )
    return X_train, y_train, X_val, y_val, X_test, y_test