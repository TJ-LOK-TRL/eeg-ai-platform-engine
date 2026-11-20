# src/preprocessing/transforms/moving_standardize.py
import numpy as np
import pandas as pd

from src.preprocessing.base_preprocessor import BasePreprocessor


class ExponentialMovingStandardize(BasePreprocessor):
    """
    Per channel, subtract an exponential moving mean and divide by the exponential moving standard
    deviation of the result (pandas ewm, alpha = factor_new), so each sample is standardised by
    the signal before it. The first init_block_size samples are standardised by the mean and std
    of that block instead. Divisions are floored at eps. Computed in float64; the output keeps
    the input's dtype.

        x'(t) = (x(t) - m(t)) / max(eps, sqrt(v(t)))
        m(t)  = ewm_alpha(x)(t),   v(t) = ewm_alpha((x - m)^2)(t)
    """

    def __init__(self, factor_new: float = 1e-3, init_block_size: int = 1000, eps: float = 1e-4):
        if not 0 < factor_new <= 1:
            raise ValueError(f'factor_new must be in (0, 1], got {factor_new}.')
        self.factor_new, self.init_block_size, self.eps = factor_new, init_block_size, eps

    def fit(self, X: np.ndarray) -> 'ExponentialMovingStandardize':
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return np.stack([self._standardize(x.astype(np.float64, copy=False)) for x in X]).astype(X.dtype, copy=False)

    def _standardize(self, x: np.ndarray) -> np.ndarray:
        df = pd.DataFrame(x.T)                                   # (n_times, n_channels)
        meaned = df.ewm(alpha=self.factor_new).mean()
        demeaned = df - meaned
        square_ewmed = (demeaned * demeaned).ewm(alpha=self.factor_new).mean()
        out = np.array(demeaned) / np.maximum(self.eps, np.sqrt(np.array(square_ewmed)))
        if self.init_block_size:
            block = x.T[:self.init_block_size]
            out[:self.init_block_size] = (block - block.mean(axis=0, keepdims=True)) / np.maximum(
                self.eps, block.std(axis=0, keepdims=True))
        return out.T

    def __repr__(self) -> str:
        return (f'ExponentialMovingStandardize(factor_new={self.factor_new}, '
                f'init_block_size={self.init_block_size}, eps={self.eps})')
