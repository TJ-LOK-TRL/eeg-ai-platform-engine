# tests/preprocessing/test_covariance.py
"""
Tests for fast_oas_covariances (src/preprocessing/transforms/covariance.py):
a fast drop-in replacement for pyriemann.estimation.Covariances('oas').

Fast (pure numpy) - correctness is checked against pyriemann itself, since
this is meant to be a bit-for-bit equivalent, not an approximation.
"""

import numpy as np
from pyriemann.estimation import Covariances

from src.preprocessing.transforms.covariance import fast_oas, fast_oas_covariances

_rng = np.random.default_rng(0)


class TestFastOAS:
    def test_matches_pyriemann_oas_synthetic(self):
        X = _rng.standard_normal((30, 8, 200)).astype(np.float64)
        expected = Covariances('oas').fit_transform(X)
        actual   = fast_oas_covariances(X)
        np.testing.assert_array_equal(expected, actual)

    def test_matches_pyriemann_oas_more_channels_than_typical(self):
        """The scale where pyriemann's per-trial sklearn.covariance.OAS
        overhead is worst - see git history for the benchmark."""
        X = _rng.standard_normal((10, 64, 500)).astype(np.float64)
        expected = Covariances('oas').fit_transform(X)
        actual   = fast_oas_covariances(X)
        np.testing.assert_array_equal(expected, actual)

    def test_output_shape(self):
        X = _rng.standard_normal((5, 12, 100)).astype(np.float64)
        out = fast_oas_covariances(X)
        assert out.shape == (5, 12, 12)

    def test_output_is_symmetric_per_trial(self):
        X = _rng.standard_normal((5, 12, 100)).astype(np.float64)
        out = fast_oas_covariances(X)
        for cov in out:
            np.testing.assert_array_almost_equal(cov, cov.T)

    def test_single_trial_matches_sklearn_convention(self):
        """fast_oas() takes (n_times, n_channels) - sklearn's convention -
        for one trial at a time."""
        trial = _rng.standard_normal((200, 8)).astype(np.float64)
        cov = fast_oas(trial)
        assert cov.shape == (8, 8)

    def test_reusable_across_different_subsets(self):
        """Same property every encoder's trial_features() relies on: a
        trial's covariance must not depend on which other trials share
        the batch."""
        X = _rng.standard_normal((20, 8, 200)).astype(np.float64)
        full   = fast_oas_covariances(X)
        subset = fast_oas_covariances(X[:5])
        np.testing.assert_array_equal(full[:5], subset)
