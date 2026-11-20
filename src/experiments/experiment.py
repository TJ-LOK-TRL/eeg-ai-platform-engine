# src/experiments/experiment.py
"""
Experiment: unified runtime container for a single experiment run.

Constructed from YAML via ExperimentYamlLoader or directly in Python.

Python usage:
    exp = Experiment(
        dataset=BCICompIV2a(subjects=[1, 2]),
        model_factory=lambda specs: NNWrapper(EEGNetModel(specs=specs), training=SingleRun(TrainerConfig())),
        evaluations=[EvaluationConfig(cls=IntraSubjectFixedEvaluator, params={'test_ratio': 0.2})],
        preprocessing=PreprocessingConfig(
            trials=TrialPipeline(
                on_recordings=RecordingPipeline([SelectChannels(types=['eeg']),
                                                 BandpassFilter(sfreq=250, l_freq=8, h_freq=32), ToMicrovolts()]),
                epoching=EventEpoching(),
            ),
            split=ZScoreNormalizer(),
        ),
    )
    results = exp.run()

YAML usage:
    exp = ExperimentYamlLoader.load('configs/experiments/bci2a_conv1d.yaml')
    results = exp.run()
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List

from src.datasets.core.base_dataset import BaseDataset
from src.data.data_specs import DataSpecs
from src.evaluation.results import EvaluationResult
from src.evaluation.yaml.loader import EvaluationConfig
from src.models.core.i_model import IModel
from src.preprocessing.yaml.loader import PreprocessingConfig
from src.utils.setup_seed import set_global_seed


def model_input_specs(dataset: BaseDataset, preprocessing: PreprocessingConfig) -> DataSpecs:
    """
    DataSpecs the model receives, known without reading data: the trials' specs, chained through
    the split steps' output_specs (e.g. artefact removal dropping EOG channels). Shared with the
    YAML validation so both size the model the same way.
    """
    specs = preprocessing.trials.specs(dataset)
    if preprocessing.split is not None:
        specs = preprocessing.split.output_specs(specs)
    return specs


@dataclass
class Experiment:
    """
    Runtime container for a single experiment.

    Fields
    ------
    dataset       : the dataset whose recordings are read
    model_factory : callable (DataSpecs) -> IModel; receives post-preprocessing specs
    evaluations   : list of EvaluationConfig (cls + static params); built with runtime
                    data inside run()
    preprocessing : how the trials are made (trials) and the steps run on each split (split)
    seed          : global reproducibility seed
    """

    dataset:       BaseDataset
    model_factory: Callable[[DataSpecs], IModel]
    evaluations:   List[EvaluationConfig]
    preprocessing: PreprocessingConfig
    seed:          int = 42

    def run(self) -> List[EvaluationResult]:
        """Load the trials, build the model, run all evaluations."""
        set_global_seed(self.seed)
        trials = self.preprocessing.trials.load(self.dataset)
        model = self.model_factory(model_input_specs(self.dataset, self.preprocessing))
        return [
            cfg.build(
                model=              model,
                X=                  trials.X,
                y=                  trials.y,
                subject_ids=        trials.subjects,
                session_ids=        trials.sessions,
                split_preprocessor= self.preprocessing.split,
            ).run()
            for cfg in self.evaluations
        ]
