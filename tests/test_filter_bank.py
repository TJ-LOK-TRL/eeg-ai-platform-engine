# tests/test_filter_bank.py
"""FilterBank: the filters' outputs stacked along the channels, as a split step and in a pipeline."""
import numpy as np
import pytest

from src.data.data_specs import DataSpecs
from src.preprocessing.per_subject_pipeline import SplitPipeline
from src.preprocessing.transforms.causal_filtering import CausalBandpassFilter
from src.preprocessing.transforms.filter_bank import FilterBank
from src.preprocessing.yaml.loader import PreprocessingYamlLoader
from src.registry.auto_discovery_registry import AutoDiscoveryRegistry
from src.registry.object_checker import IssueCollector

AutoDiscoveryRegistry.discover()


def _bank():
    return FilterBank([CausalBandpassFilter(100.0, 4, 16, order=5), CausalBandpassFilter(100.0, 16, 40, order=5)])


def test_filter_major_stacking_on_every_split():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((6, 3, 200)).astype(np.float32)
    first, second = (f.transform(X) for f in _bank().filters)
    X_tr, _, X_v, _, X_te, _ = _bank()(X, None, X[:2], None, X[2:], None)
    assert X_tr.dtype == np.float32 and X_tr.shape == (6, 6, 200)
    assert np.array_equal(X_tr[:, :3], first) and np.array_equal(X_tr[:, 3:], second)
    assert np.array_equal(X_v, X_tr[:2]) and np.array_equal(X_te, X_tr[2:])       # each trial on its own
    specs = SplitPipeline([_bank()]).output_specs(DataSpecs(n_channels=3, n_classes=2, n_times=200, sfreq=100.0))
    assert (specs.n_channels, specs.n_times, specs.sfreq) == (6, 200, 100.0)


def test_checks_and_yaml():
    with pytest.raises(ValueError, match='at least one'):
        FilterBank([])
    other = FilterBank([CausalBandpassFilter(100.0, 4, 16, order=4), CausalBandpassFilter(100.0, 16, 40, order=5)])
    assert _bank().fingerprint() == _bank().fingerprint() != other.fingerprint()
    issues = IssueCollector()
    PreprocessingYamlLoader.interpret_split([{'FilterBank': {'filters': [
        {'CausalBandpassFilter': {'sfreq': 250, 'l_freq': 4, 'h_freq': 16, 'order': 5}},
        {'CausalBandpassFilter': {'sfreq': 250, 'l_freq': 16, 'h_freq': 40, 'order': 5}}]}}], issues, 'split')
    assert not issues.issues
