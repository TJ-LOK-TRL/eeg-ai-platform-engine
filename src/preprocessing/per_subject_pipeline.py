# src/preprocessing/per_subject_pipeline.py
"""
SplitPipeline — chains BaseSplitStep instances applied separately
per subject's train/test split to avoid data leakage.

Both BasePreprocessor (preprocessing) and BaseAugmentation (augmentation)
implement BaseSplitStep and can be mixed freely inside a pipeline.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from src.data.data_specs import DataSpecs
from src.preprocessing.base_split_step import BaseSplitStep, SplitGroups, SplitSpecs


class SplitPipeline(BaseSplitStep):
    """
    Sequence of BaseSplitStep instances applied in order per subject; itself a split step.

    A step that leaves the splits with trials of different shapes (e.g. one that cuts only the
    test trials) must be the last: a step after it would treat the splits differently
    (a filter's edges, a per-trial statistic over another span). A step that acts on each sample
    alone gives the same result before it, so it goes there.

    Likewise a step that declares a network input other than the trials it leaves (e.g. a window
    cut from whole trials during training and evaluation) must be the last, so its declaration
    is in the samples the network receives and no later step converts it.
    """

    def __init__(self, steps: List[BaseSplitStep]):
        self.steps = steps

    def __call__(
        self,
        X_train: np.ndarray, y_train: np.ndarray,
        X_val:   Optional[np.ndarray], y_val: Optional[np.ndarray],
        X_test:  np.ndarray, y_test:  np.ndarray,
        groups:  Optional[SplitGroups] = None,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray], np.ndarray, np.ndarray]:
        for i, step in enumerate(self.steps):
            X_train, y_train, X_val, y_val, X_test, y_test = step(
                X_train, y_train, X_val, y_val, X_test, y_test, groups=groups
            )
            shapes = {X.shape[1:] for X in (X_train, X_val, X_test) if X is not None}
            if len(shapes) > 1 and i + 1 < len(self.steps):
                raise ValueError(f'{step!r} leaves the splits with trials of shapes {sorted(shapes)}, so the steps after '
                                 f'it {self.steps[i + 1:]!r} would treat them differently; it must be the last step.')
        return X_train, y_train, X_val, y_val, X_test, y_test

    def output_specs(self, specs: DataSpecs) -> DataSpecs:
        for i, step in enumerate(self.steps):
            network = step.output_specs(specs)
            left = step.output_split_specs(SplitSpecs(specs, specs, specs))
            if i + 1 < len(self.steps) and any(s != network for s in left):
                raise ValueError(f'{step!r} declares a network input of {network.n_times} samples over trials of '
                                 f'{left.train.n_times}, and the steps after it {self.steps[i + 1:]!r} would convert '
                                 'that declaration; it must be the last step.')
            specs = network
        return specs

    def output_split_specs(self, specs: SplitSpecs) -> SplitSpecs:
        for step in self.steps:
            specs = step.output_split_specs(specs)
        return specs


