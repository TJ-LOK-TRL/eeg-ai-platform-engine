# src/preprocessing/transforms/filter_bank.py
from dataclasses import replace
from typing import List

import numpy as np

from src.data.data_specs import DataSpecs
from src.preprocessing.base_preprocessor import BasePreprocessor


class FilterBank(BasePreprocessor):
    """
    Several filters side by side on the same trials, their outputs stacked along the channels,
    filter-major: (n, C, T) -> (n, len(filters) * C, T), the C channels of the first filter, then
    those of the second, and so on. Each filter is fitted and applied to the same input. The
    filters must keep the number of channels, of samples and the sampling rate.

    It changes the channels, so it runs on trials (a split step), not on recordings. Applied to
    whole trials before a random crop, a causal filter starts from zero at the start of each
    trial, not of each crop.
    """

    def __init__(self, filters: List[BasePreprocessor]):
        if not filters:
            raise ValueError('FilterBank needs at least one filter.')
        self.filters = list(filters)

    def fit(self, X: np.ndarray) -> 'FilterBank':
        for f in self.filters:
            f.fit(X)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        bands = [f.transform(X) for f in self.filters]
        if any(band.shape != X.shape for band in bands):
            raise ValueError(f'{self!r}: every filter must keep the shape {X.shape}, got {[b.shape for b in bands]}.')
        return np.concatenate(bands, axis=1)

    def output_specs(self, specs: DataSpecs) -> DataSpecs:
        outputs = [f.output_specs(specs) for f in self.filters]
        if any(o != specs for o in outputs):
            raise ValueError(f'{self!r}: every filter must keep the channels, samples and sampling rate.')
        return replace(specs, n_channels=len(self.filters) * specs.n_channels)

    def __repr__(self) -> str:
        return f'FilterBank(filters={self.filters!r})'
