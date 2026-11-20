# tests/benchmark/_helpers.py
"""Small benchmark pieces shared by the benchmark tests."""
from __future__ import annotations

from typing import Any

from src.benchmark.config import DatasetEntry
from src.datasets.dummy_dataset import DummySyntheticDataset
from src.evaluation.evaluators import IntraSubjectFixedEvaluator
from src.evaluation.yaml.loader import EvaluationConfig
from src.preprocessing.epoching import EventEpoching
from src.preprocessing.pipelines import TrialPipeline
from src.preprocessing.yaml.loader import PreprocessingConfig


def dummy_entry(name: str = 'Dummy', **dataset_kwargs: Any) -> DatasetEntry:
    """A synthetic dataset whose trials are cut as the source marks them."""
    kwargs = {'subjects': [1, 2], 'n_trials_per_subject': 20, 'n_times': 32, 'sfreq': 64.0, **dataset_kwargs}
    return DatasetEntry(
        name=name,
        dataset=DummySyntheticDataset(**kwargs),
        preprocessing=PreprocessingConfig(trials=TrialPipeline(epoching=EventEpoching())),
    )


def fixed_split(**params: Any) -> EvaluationConfig:
    return EvaluationConfig(cls=IntraSubjectFixedEvaluator, params=params)
