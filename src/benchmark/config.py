# src/benchmark/config.py
"""
BenchmarkConfig — every dataset against every model, under one evaluation, for each seed.

Python usage:
    config = BenchmarkConfig(
        name='mi_benchmark',
        datasets=[DatasetEntry(
            name='BCICompIV2a',
            dataset=BCICompIV2a(subjects=[1, 2]),
            preprocessing=PreprocessingConfig(trials=TrialPipeline(
                on_recordings=RecordingPipeline([SelectChannels(types=['eeg']),
                                                 BandpassFilter(sfreq=250, l_freq=8, h_freq=32), ToMicrovolts()]),
                epoching=EventEpoching(),
            )),
        )],
        models=[ModelEntry(
            name='CSP+SVM',
            model=lambda specs: EncoderClassifierWrapper(CSPEncoder(specs, CSPHParams()),
                                                         PipelineClassifier(classifier=SVMClassifier())),
        )],
        evaluation=EvaluationConfig(cls=IntraSubjectKFoldEvaluator, params={'n_splits': 5}),
        seeds=[42, 43],
    )

YAML usage: BenchmarkYamlLoader.load('configs/benchmark/smoke_test.yaml').
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional

from src.benchmark.callbacks import BenchmarkCallback
from src.benchmark.parallel_config import ParallelConfig, ResourceKind
from src.data.data_specs import DataSpecs
from src.datasets.core.base_dataset import BaseDataset
from src.evaluation.yaml.loader import EvaluationConfig
from src.models.core.i_model import IModel
from src.preprocessing.base_split_step import BaseSplitStep
from src.preprocessing.yaml.loader import PreprocessingConfig


@dataclass
class DatasetEntry:
    """One dataset of a benchmark: the dataset, and how its trials are made and split."""
    name:          str                    # reports and cache
    dataset:       BaseDataset
    preprocessing: PreprocessingConfig


@dataclass
class ModelEntry:
    """
    One model of a benchmark. model builds a fresh model from the specs it receives. resource
    places it in the CPU or the GPU pool when the benchmark runs in parallel; a neural model left
    in the CPU pool trains on the device NNWrapper picks, without a GPU of its own. split runs
    after each dataset's split steps; datasets restricts the model to the datasets named.
    """
    name:     str
    model:    Callable[[DataSpecs], IModel]
    resource: ResourceKind                  = ResourceKind.CPU
    split:    Optional[BaseSplitStep]       = None
    datasets: Optional[List[str]]           = None


@dataclass
class BenchmarkConfig:
    """
    Attributes
    ----------
    name        : prefix of the output files
    datasets    : the datasets, each with its preprocessing
    models      : the models
    evaluation  : the protocol every (dataset, model) pair is evaluated with
    seeds       : one run per seed, each passed to set_global_seed() and to the cache key
    parallel    : None runs one combination at a time; otherwise a GPU and a CPU pool run
                  each dataset's combinations concurrently (see parallel_config.py)
    output_dir  : reports and the result cache
    skip_errors : a failing combination is recorded and the benchmark goes on
    verbose     : 0 silent, 1 normal, 2 detailed
    callbacks   : observers of the benchmark, dataset and combination events
    """

    name:        str
    datasets:    List[DatasetEntry]
    models:      List[ModelEntry]
    evaluation:  EvaluationConfig
    seeds:       List[int]                 = field(default_factory=lambda: [42])
    parallel:    Optional[ParallelConfig]  = None
    output_dir:  str                       = 'reports/benchmark'
    skip_errors: bool                      = True
    verbose:     int                       = 1
    callbacks:   List[BenchmarkCallback]   = field(default_factory=list)

    def __post_init__(self) -> None:
        for what, items in (('datasets', self.datasets), ('models', self.models), ('seeds', self.seeds)):
            if not items:
                raise ValueError(f'BenchmarkConfig: {what} must not be empty.')
        for what, items in (('dataset', self.datasets), ('model', self.models)):
            names = [item.name for item in items]
            repeated = sorted({n for n in names if names.count(n) > 1})
            if repeated:
                raise ValueError(f'BenchmarkConfig: {what} names must be unique, repeated: {repeated}.')

    def models_for(self, dataset_name: str) -> List[ModelEntry]:
        """The models that run on this dataset: those without a restriction, and those naming it."""
        return [m for m in self.models if m.datasets is None or dataset_name in m.datasets]

    def n_combinations(self) -> int:
        """(dataset, model) pairs per seed."""
        return sum(len(self.models_for(d.name)) for d in self.datasets)

    def n_total_runs(self) -> int:
        return self.n_combinations() * len(self.seeds)

    def summary(self) -> str:
        seeds = str(self.seeds[0]) if len(self.seeds) == 1 else f'{self.seeds} ({len(self.seeds)} seeds)'
        lines = [
            f'Benchmark : {self.name}',
            f'Datasets  : {len(self.datasets)} - {[d.name for d in self.datasets]}',
            f'Models    : {len(self.models)} - {[m.name for m in self.models]}',
            f'Eval      : {self.evaluation.describe()}',
            f'Output    : {self.output_dir}',
            f'Seeds     : {seeds}',
            f'Total     : {self.n_total_runs()} runs ({self.n_combinations()} combinations x {len(self.seeds)} seeds)',
        ]
        restricted = [m for m in self.models if m.datasets is not None]
        if restricted:
            lines.append('Dataset-restricted models:')
            lines += [f'  {m.name}: only {m.datasets}' for m in restricted]
        return '\n'.join(lines)
