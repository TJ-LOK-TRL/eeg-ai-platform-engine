# tests/preprocessing/test_split_pipeline.py
"""SplitPipeline: a step that leaves the splits with different shapes, or declares a network input other than its trials, must be the last."""
import numpy as np
import pytest

from src.preprocessing.base_split_step import BaseSplitStep
from src.preprocessing.per_subject_pipeline import SplitPipeline
from src.preprocessing.transforms.normalization import ZScoreNormalizer


class _CutTest(BaseSplitStep):
    """Cuts only the test trials."""

    def __call__(self, X_train, y_train, X_val, y_val, X_test, y_test, groups=None):
        return X_train, y_train, X_val, y_val, X_test[:, :, :40], y_test


def test_a_step_that_leaves_different_shapes_must_be_the_last():
    rng = np.random.default_rng(0)
    X, y = rng.standard_normal((12, 3, 100)).astype(np.float32), np.array([0, 1] * 6)
    with pytest.raises(ValueError, match='must be the last step'):
        SplitPipeline([_CutTest(), ZScoreNormalizer()])(X, y, X.copy(), y, X.copy(), y)
    with pytest.raises(ValueError, match='must be the last step'):
        SplitPipeline([SplitPipeline([_CutTest()]), ZScoreNormalizer()])(X, y, None, None, X.copy(), y)
    *_, X_test, _ = SplitPipeline([ZScoreNormalizer(), _CutTest()])(X, y, X.copy(), y, X.copy(), y)
    assert X_test.shape[2] == 40


def test_a_step_that_declares_a_network_input_other_than_its_trials_must_be_the_last():
    from src.augmentation.random_crop import RandomCropAugmentation
    from src.data.data_specs import DataSpecs
    specs = DataSpecs(n_channels=3, n_classes=2, n_times=100, sfreq=100.0)
    with pytest.raises(ValueError, match='must be the last step'):
        SplitPipeline([RandomCropAugmentation(40), ZScoreNormalizer()]).output_specs(specs)
    with pytest.raises(ValueError, match='must be the last step'):
        SplitPipeline([SplitPipeline([RandomCropAugmentation(40)]), ZScoreNormalizer()]).output_specs(specs)
    assert SplitPipeline([ZScoreNormalizer(), RandomCropAugmentation(40)]).output_specs(specs).n_times == 40
