# tests/test_euclidean_alignment.py
"""EuclideanAlignment: one reference per group, the validation and test references, and its checks."""
import numpy as np
import pytest

from src.preprocessing.base_split_step import SplitGroups
from src.preprocessing.transforms.alignment import EuclideanAlignment
from src.preprocessing.yaml.loader import PreprocessingYamlLoader
from src.registry.auto_discovery_registry import AutoDiscoveryRegistry
from src.registry.object_checker import IssueCollector

AutoDiscoveryRegistry.discover()


def _trials(n, scale, seed, n_channels=4, n_times=200):
    rng = np.random.default_rng(seed)
    mixing = rng.standard_normal((n_channels, n_channels)) * scale
    return np.einsum('cd,ndt->nct', mixing, rng.standard_normal((n, n_channels, n_times))).astype(np.float32)


def _mean_cov(X):
    return np.einsum('nct,ndt->cd', X, X, dtype=np.float64) / (X.shape[0] * X.shape[2])


def _reference(X):
    w, v = np.linalg.eigh(_mean_cov(X))
    return (v / np.sqrt(w)) @ v.T


def _labels(n, value):
    return np.full(n, value)


class TestGroups:
    def test_each_training_group_is_aligned_by_its_own_reference(self):
        a, b = _trials(30, 1.0, 0), _trials(30, 5.0, 1)
        X_train = np.concatenate([a, b])
        groups = SplitGroups(np.r_[_labels(30, '1/s0'), _labels(30, '1/s1')], None, _labels(5, '1/s0'))
        X_out, *_ = EuclideanAlignment()(X_train, None, None, None, a[:5], None, groups=groups)
        assert X_out.dtype == np.float32
        for part in (X_out[:30], X_out[30:]):
            assert np.allclose(_mean_cov(part), np.eye(4), atol=1e-4)

    def test_validation_and_test_references(self):
        a, b, new = _trials(30, 1.0, 0), _trials(30, 5.0, 1), _trials(20, 9.0, 2)
        X_train = np.concatenate([a[:20], b[:20]])
        g_train = np.r_[_labels(20, '1/s0'), _labels(20, '1/s1')]
        X_val, g_val = a[20:], _labels(10, '1/s0')
        X_test = np.concatenate([b[20:], new])
        g_test = np.r_[_labels(10, '1/s1'), _labels(20, '1/s2')]          # one group the training has, one it lacks
        groups = SplitGroups(g_train, g_val, g_test)

        _, _, V, _, T, _ = EuclideanAlignment('train')(X_train, None, X_val, None, X_test, None, groups=groups)
        assert np.allclose(V, np.einsum('cd,ndt->nct', _reference(a[:20]), X_val), atol=1e-4)
        assert np.allclose(T[:10], np.einsum('cd,ndt->nct', _reference(b[:20]), b[20:]), atol=1e-4)
        assert np.allclose(T[10:], np.einsum('cd,ndt->nct', _reference(X_train), new), atol=1e-4)   # all training trials

        _, _, V, _, T, _ = EuclideanAlignment('test')(X_train, None, X_val, None, X_test, None, groups=groups)
        assert np.allclose(V, np.einsum('cd,ndt->nct', _reference(a[:20]), X_val), atol=1e-4)
        assert np.allclose(_mean_cov(T[:10]), np.eye(4), atol=1e-4) and np.allclose(_mean_cov(T[10:]), np.eye(4), atol=1e-4)

    def test_without_groups_each_split_is_one_group(self):
        X_train, X_test = _trials(30, 1.0, 0), _trials(10, 3.0, 1)
        X_out, _, _, _, T, _ = EuclideanAlignment()(X_train, None, None, None, X_test, None)
        assert np.allclose(_mean_cov(X_out), np.eye(4), atol=1e-4)
        assert np.allclose(T, np.einsum('cd,ndt->nct', _reference(X_train), X_test), atol=1e-4)
        assert np.allclose(EuclideanAlignment().fit_transform(X_train), X_out)

    def test_groups_that_no_longer_match_the_trials_are_reported(self):
        X = _trials(10, 1.0, 0)
        with pytest.raises(ValueError, match='before the split steps that add or remove trials'):
            EuclideanAlignment()(np.concatenate([X, X]), None, None, None, X, None,
                                 groups=SplitGroups(_labels(10, 'a'), None, _labels(10, 'a')))


def test_a_rank_deficient_reference_leaves_the_lost_direction_at_zero():
    X = _trials(40, 1.0, 0)
    X = X - X.mean(axis=1, keepdims=True)                                    # common average reference: rank 3
    out = EuclideanAlignment().fit_transform(X)
    assert np.isfinite(out).all() and np.abs(out).max() < 100
    projector = np.eye(4) - np.full((4, 4), 0.25)
    assert np.allclose(_mean_cov(out), projector, atol=1e-3)


def test_with_test_references_shorter_test_trials_are_reported():
    X = _trials(10, 1.0, 0)
    with pytest.raises(ValueError, match='not as long as the training'):
        EuclideanAlignment('test')(X, None, None, None, X[:, :, :100], None)


def test_the_parameters_and_the_yaml():
    with pytest.raises(ValueError, match='test_reference'):
        EuclideanAlignment('session')
    assert 'test' in EuclideanAlignment('test').fingerprint()
    issues = IssueCollector()
    PreprocessingYamlLoader.interpret_split([{'EuclideanAlignment': {'test_reference': 'test'}}], issues, 'split')
    assert not issues.issues
