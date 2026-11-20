# src/experiments/yaml/loader.py
"""
ExperimentYamlLoader: routes each section of an experiment YAML to the
correct sub-loader and returns an Experiment.

YAML format (dataset, preprocessing and model are required, evaluation optional):

    dataset:
      BCICompIV2a:
        subjects: [1, 2, 3, 4, 5, 6, 7, 8, 9]

    preprocessing:
      trials:
        on_recordings:
          - SelectChannels: {types: [eeg, eog]}
          - ToMicrovolts: {}
        epoching:
          EventEpoching: {tmin: -0.5, tmax: 4.0}
        on_trials:
          - ZScoreNormalizer: {}
      split:
        - RegressionRemover: {artifact_channel_indices: [22, 23, 24], artifact_type: eog}

    evaluation:
      IntraSubjectFixedEvaluator:
        test_ratio: 0.2
        validation_ratio: 0.2

    model:
      NNWrapper:
        nn_model:
          FragmentModel:
            specs:   $specs
            hparams: {FragmentHParams: {}}
            blocks:
              - LayerBlock: {layer_cls: <Conv1d>, out_channels: 32, kernel_size: 3}
              - Reduce: {dim: -1, mode: mean}
              - LayerBlock: {layer_cls: <Linear>, out_features: $n_classes}
        training:
          SingleRun:
            config:
              TrainerConfig:
                lr: 1.0e-3
                n_epochs: 150
                label_smoothing: 0.1
                callbacks: [{LoggerCallback: {}}, {EarlyStoppingCallback: {patience: 30}}]

    The model is an ObjectBuilder spec of any IModel (see ModelYamlLoader).

Routing:
    dataset:       -> DatasetYamlLoader       -> BaseDataset
    preprocessing: -> PreprocessingYamlLoader -> PreprocessingConfig
    evaluation:    -> EvaluationYamlLoader    -> List[EvaluationConfig]
    model:         -> ModelYamlLoader         -> Callable[[DataSpecs], IModel]

The model needs n_classes, n_channels, etc. from DataSpecs, so model
construction is deferred: Experiment.run() calls model_factory(specs) after
loading and preprocessing the data.

The optional top-level 'seed' (an integer, default 42) is the run's global
seed: the networks' initial weights and everything else drawn from the global
random generators. The evaluator's random_state chooses the splits only.

The experiment reads the dataset's recordings (get_raw), so the dataset
parameters that only shape get_data() (fmin, fmax, tmin, tmax, resample,
channel_types, channels) are errors: their work belongs to preprocessing.trials.

Validation: interpret() asks every sub-loader to check its own section, then
checks that the architecture fits the data: the DataSpecs come from the
dataset and the preprocessing without reading data (model_input_specs); the
blocks of every FragmentModel are traced on a dummy CPU input and the model is
built for those specs on CPU, without fitting. Nothing loads EEG data or uses
the GPU. validate_experiment_config() exposes this as a ValidationReport;
load() raises with every error at once.

Usage:
    exp = ExperimentYamlLoader.load('configs/experiments/bci2a_conv1d.yaml')
    results = exp.run()

    report = validate_experiment_config(raw_dict)
    report.ok, report.to_dict()
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, List, Optional, Union

from src.datasets.core.base_dataset import BaseDataset
from src.data.data_specs import DataSpecs
from src.datasets.yaml.loader import DatasetPlan, DatasetYamlLoader
from src.evaluation.yaml.loader import EvaluationConfig, EvaluationYamlLoader
from src.experiments.experiment import Experiment, model_input_specs
from src.experiments.yaml.model_loader import ModelPlan, ModelYamlLoader
from src.models.core.i_model import IModel
from src.preprocessing.yaml.loader import PreprocessingPlan, PreprocessingYamlLoader
from src.registry.auto_discovery_registry import AutoDiscoveryRegistry
from src.registry.object_checker import (
    IssueCollector,
    ValidationReport,
    did_you_mean,
    is_class_spec,
    join_path,
    yaml_type_name,
)
from src.utils.io import load_yaml

SECTIONS = ('dataset', 'preprocessing', 'evaluation', 'model', 'seed')

DEFAULT_SEED = 42

# Dataset parameters that only shape get_data(), and where their work goes when the recordings are read.
TRIAL_PARAMS = {
    'fmin':          'a BandpassFilter in preprocessing.trials.on_recordings',
    'fmax':          'a BandpassFilter in preprocessing.trials.on_recordings',
    'tmin':          'the EventEpoching window in preprocessing.trials.epoching',
    'tmax':          'the EventEpoching window in preprocessing.trials.epoching',
    'resample':      'a Resample in preprocessing.trials',
    'channel_types': 'a SelectChannels in preprocessing.trials.on_recordings',
    'channels':      'a SelectChannels in preprocessing.trials.on_recordings',
}


@dataclass
class ExperimentPlan:
    """What an experiment YAML describes, before anything is built."""
    dataset:       Optional[DatasetPlan]         = None
    preprocessing: Optional[PreprocessingPlan]   = None    # None: section absent
    evaluations:   List[EvaluationConfig]        = field(default_factory=list)
    model:         Optional[ModelPlan]           = None    # None: section absent or invalid
    seed:          int                           = DEFAULT_SEED   # the run's global seed: initial weights, shuffles


def reject_get_data_params(section: Any, issues: IssueCollector, path: str = 'dataset') -> None:
    """
    A dataset section ({DatasetClass: {params}}) of a config that reads the recordings: the params
    that only shape get_data() would be ignored there, so each one is an error.
    """
    if not is_class_spec(section) or not isinstance(next(iter(section.values())), dict):
        return
    class_name, args = next(iter(section.items()))
    for key in args:
        if key in TRIAL_PARAMS:
            issues.error(join_path(join_path(path, class_name), key), 'unknown_param',
                         f'The recordings are read without {key!r}, so it would be ignored: use {TRIAL_PARAMS[key]}.')


def validate_experiment_config(raw: Any) -> ValidationReport:
    """
    Check an experiment config (already-loaded YAML dict) without loading
    data or using the GPU. Never raises for problems in the config: every
    issue is in the returned report.
    """
    issues = IssueCollector()
    ExperimentYamlLoader.interpret(raw, issues)
    return issues.report()


class ExperimentYamlLoader:

    @classmethod
    def load(
        cls,
        path_or_dict: Union[str, Path, dict],
    ) -> Experiment:
        """Raises ConfigValidationError listing every problem if the YAML is invalid."""
        AutoDiscoveryRegistry.discover()
        raw    = load_yaml(path_or_dict, 'Experiment YAML')
        issues = IssueCollector()
        plan   = cls.interpret(raw, issues)
        issues.report().raise_if_errors('Invalid experiment YAML')
        return cls.from_plan(plan)

    @classmethod
    def interpret(cls, raw: Any, issues: IssueCollector) -> ExperimentPlan:
        """Check every section and the data/arch shapes; collect every issue."""
        AutoDiscoveryRegistry.discover()
        plan = ExperimentPlan()
        if not isinstance(raw, dict):
            issues.error('', 'invalid_type', f'An experiment config must be a mapping of sections, got {yaml_type_name(raw)}.')
            return plan

        for key in raw:
            if key not in SECTIONS:
                issues.error(str(key), 'unknown_section',
                             f'Unknown section {key!r}. Expected: {", ".join(SECTIONS)}.{did_you_mean(str(key), SECTIONS)}')
        for key in ('dataset', 'preprocessing', 'model'):
            if key not in raw:
                issues.error(key, 'missing_section', f'Missing required section {key!r}.')
        if 'evaluation' not in raw:
            issues.warning('evaluation', 'missing_section', "No 'evaluation' section: the experiment will not evaluate anything.")

        if 'dataset' in raw:
            plan.dataset = cls._interpret_dataset(raw['dataset'], issues)
        if 'preprocessing' in raw:
            # The experiment gives preprocessing no '$' variables.
            plan.preprocessing = PreprocessingYamlLoader.interpret(raw['preprocessing'], issues)
        if 'evaluation' in raw:
            plan.evaluations = EvaluationYamlLoader.interpret(raw['evaluation'], issues)
        if 'model' in raw:
            plan.model = ModelYamlLoader.interpret(raw['model'], issues)
        if 'seed' in raw:
            plan.seed = cls._interpret_seed(raw['seed'], issues)
        if plan.model is not None and plan.evaluations:
            ModelYamlLoader.check_validation(plan.model, all(e.holds_out_validation() for e in plan.evaluations), issues)

        if not issues.has_errors:
            cls._check_shapes(plan, issues)
        return plan

    @classmethod
    def from_plan(cls, plan: ExperimentPlan) -> Experiment:
        """Build the Experiment of an interpreted (error-free) plan."""
        dataset = plan.dataset.dataset if plan.dataset is not None else None
        preprocessing = PreprocessingYamlLoader.from_plan(plan.preprocessing)
        model_factory: Optional[Callable[[DataSpecs], IModel]] = None
        if plan.model is not None:
            model_factory = ModelYamlLoader.factory(plan.model)

        return Experiment(
            dataset=       dataset,
            model_factory= model_factory,
            evaluations=   plan.evaluations,
            preprocessing= preprocessing,
            seed=          plan.seed,
        )

    # ── internals ────────────────────────────────────────────────────────────

    @staticmethod
    def _interpret_seed(value: Any, issues: IssueCollector) -> int:
        """The global seed of the run: an integer the random generators accept, 0 to 2**32 - 1."""
        if isinstance(value, bool) or not isinstance(value, int):
            issues.error('seed', 'invalid_type', f'seed must be an integer, got {yaml_type_name(value)}.')
            return DEFAULT_SEED
        if not 0 <= value < 2 ** 32:
            issues.error('seed', 'invalid_value', f'seed must be between 0 and 2**32 - 1, got {value}.')
            return DEFAULT_SEED
        return value

    @staticmethod
    def _interpret_dataset(section: Any, issues: IssueCollector) -> Optional[DatasetPlan]:
        if isinstance(section, list):
            issues.error('dataset', 'invalid_type',
                         f'An experiment runs on a single dataset, got a list of {len(section)}.')
            DatasetYamlLoader.interpret(section, issues)
            return None
        plans = DatasetYamlLoader.interpret(section, issues)
        reject_get_data_params(section, issues)
        return plans[0] if plans else None

    @classmethod
    def _check_shapes(cls, plan: ExperimentPlan, issues: IssueCollector) -> None:
        """Model input specs (no data read) -> fragment blocks traced, then the model built (CPU)."""
        if plan.dataset is None or plan.model is None or plan.preprocessing is None:
            return
        specs = cls._model_input_specs(plan, plan.dataset.dataset, issues)
        if specs is None:
            return
        ModelYamlLoader.trace_shapes(plan.model, specs, issues)
        if not issues.has_errors:
            ModelYamlLoader.check_construction(plan.model, specs, issues)

    @staticmethod
    def _model_input_specs(plan: ExperimentPlan, dataset: BaseDataset, issues: IssueCollector) -> Optional[DataSpecs]:
        """The specs the model receives; None (and an error) when the preprocessing cannot be applied."""
        preprocessing = PreprocessingYamlLoader.from_plan(plan.preprocessing, issues=issues)
        if preprocessing is None:
            return None
        try:
            specs = model_input_specs(dataset, preprocessing)
        except Exception as e:  # noqa: BLE001
            issues.error('preprocessing', 'shape_mismatch',
                         f'The preprocessing cannot be applied to the recordings of {dataset.name} '
                         f'({dataset.recording_specs.sfreq} Hz, {len(dataset.recording_specs.channel_names)} channels): {e}')
            return None
        if specs.n_channels <= 0:
            issues.error('preprocessing', 'shape_mismatch',
                         f'The preprocessing leaves {specs.n_channels} channels (dataset has fewer channels than the steps remove).')
            return None
        return specs

