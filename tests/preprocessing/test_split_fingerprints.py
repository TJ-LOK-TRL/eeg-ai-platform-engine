# tests/preprocessing/test_split_fingerprints.py
"""Split steps identify themselves by class and parameters, and that identity reaches the cache key."""
import inspect
from typing import Any, Dict

import numpy as np
import pytest

from src.evaluation.evaluators import IntraSubjectFixedEvaluator
from src.preprocessing.per_subject_pipeline import SplitPipeline
from src.preprocessing.transforms.causal_filtering import CausalBandpassFilter
from src.preprocessing.transforms.normalization import ClipNormalizer, ZScoreNormalizer
from src.registry.auto_discovery_registry import AutoDiscoveryRegistry, Category

AutoDiscoveryRegistry.discover()

# A value for each required constructor parameter of the registered split steps.
SAMPLE: Dict[str, Any] = {
    'sfreq': 250.0, 'l_freq': 8.0, 'h_freq': 30.0, 'sfreq_in': 250.0, 'sfreq_out': 128.0, 'window_size': 500,
    'artifact_channel_indices': [22, 23, 24], 'artifact_indices': [22, 23], 'channel_names': ['Cz', 'C3'], 'n_classes': 4,
    'filters': [CausalBandpassFilter(250.0, 8.0, 30.0)],
}
SPLIT_STEPS = [(name, category) for category in (Category.PREPROCESSOR, Category.AUGMENTATION)
               for name in AutoDiscoveryRegistry().list(category)]


@pytest.mark.parametrize('name, category', SPLIT_STEPS)
def test_every_split_step_keeps_its_parameters(name: str, category: Category) -> None:
    cls = AutoDiscoveryRegistry().get(name, category)
    required = {p: SAMPLE[p] for p, param in inspect.signature(cls.__init__).parameters.items()
                if p != 'self' and param.default is param.empty
                and param.kind not in (param.VAR_POSITIONAL, param.VAR_KEYWORD)}
    assert cls(**required).fingerprint() == cls(**required).fingerprint()


def test_parameters_and_nested_steps_change_the_fingerprint() -> None:
    assert ClipNormalizer(min=-5, max=5).fingerprint() != ClipNormalizer(min=-3, max=5).fingerprint()
    one = SplitPipeline([ZScoreNormalizer(), ClipNormalizer(min=-5, max=5)])
    other = SplitPipeline([ZScoreNormalizer(), ClipNormalizer(min=-3, max=5)])
    assert one.fingerprint() != other.fingerprint()


def test_the_split_steps_are_part_of_the_evaluator_key() -> None:
    X, y, subjects = np.zeros((8, 2, 16)), np.array([0, 1] * 4), np.ones(8)

    def key(split):
        return IntraSubjectFixedEvaluator(model=None, X=X, y=y, subject_ids=subjects, split_preprocessor=split).fingerprint()

    assert key(None) != key(ZScoreNormalizer())
    assert key(ClipNormalizer(min=-5, max=5)) != key(ClipNormalizer(min=-3, max=5))
    assert key(ClipNormalizer(min=-5, max=5)) == key(ClipNormalizer(min=-5, max=5))
