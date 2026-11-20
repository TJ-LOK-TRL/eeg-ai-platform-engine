# tests/benchmark/test_yaml_loader.py
"""Tests for src/benchmark/yaml_loader.py: validate_benchmark_config() and BenchmarkYamlLoader.load()."""

import copy
import glob
from typing import Any, Dict, Set, Tuple

import pytest
import yaml

from src.benchmark.parallel_config import ResourceKind
from src.benchmark.yaml_loader import BenchmarkYamlLoader, validate_benchmark_config
from src.preprocessing.per_subject_pipeline import SplitPipeline
from src.registry.auto_discovery_registry import AutoDiscoveryRegistry
from src.registry.object_checker import ConfigValidationError, ValidationReport

AutoDiscoveryRegistry.discover()

DUMMY = {'DummySyntheticDataset': {'subjects': [1, 2], 'n_trials_per_subject': 20, 'n_channels': 4, 'n_times': 64,
                                   'sfreq': 128.0}}
TRIALS = {'trials': {'epoching': {'EventEpoching': {}}}}
SVM = {'EncoderClassifierWrapper': {
    'encoder': {'HjorthEncoder': {'specs': '$specs', 'hparams': {'HjorthHParams': {}}}},
    'classifier': {'PipelineClassifier': {'classifier': {'SVMClassifier': {}}, 'param_grid': {'clf__C': [0.1, 1.0]}}},
}}
CNN = {'NNWrapper': {
    'nn_model': {'CNN1DModel': {'specs': '$specs', 'hparams': {'CNN1DHParams': {}}}},
    'training': {'SingleRun': {'config': {'TrainerConfig': {'n_epochs': 2, 'callbacks': [{'LoggerCallback': {}}]}}}},
}}


@pytest.fixture
def raw() -> Dict[str, Any]:
    return copy.deepcopy({
        'name': 'test_benchmark',
        'seeds': [42, 43],
        'evaluation': {'IntraSubjectFixedEvaluator': {'test_ratio': 0.3, 'validation_ratio': 0.0}},
        'datasets': [{'name': 'DummyA', 'dataset': DUMMY, 'preprocessing': TRIALS},
                     {'name': 'DummyB', 'dataset': DUMMY, 'preprocessing': {
                         **TRIALS, 'split': [{'ZScoreNormalizer': {}}]}}],
        'models': [{'name': 'Hjorth+SVM', 'model': SVM},
                   {'name': 'CNN1D', 'resource': 'gpu', 'model': CNN, 'datasets': ['DummyB'],
                    'split': [{'GaussianNoiseAugmentation': {'noise_std': 0.1}}]}],
    })


def _issues(report: ValidationReport) -> Set[Tuple[str, str, str]]:
    return {(i.severity, i.code, i.path) for i in report.issues}


class TestValid:
    def test_config_is_ok_and_loads(self, raw) -> None:
        assert validate_benchmark_config(raw).issues == []
        config = BenchmarkYamlLoader.load(raw)
        assert [d.name for d in config.datasets] == ['DummyA', 'DummyB'] and config.seeds == [42, 43]
        cnn = config.models[1]
        assert (cnn.resource, cnn.datasets) == (ResourceKind.GPU, ['DummyB'])
        assert isinstance(cnn.split, SplitPipeline) and config.models[0].split is None
        assert config.n_combinations() == 3 and config.evaluation.cls.__name__ == 'IntraSubjectFixedEvaluator'


@pytest.mark.parametrize('path', sorted(glob.glob('configs/benchmark/*.yaml')))
def test_every_benchmark_config_is_valid(path: str) -> None:
    with open(path) as f:
        assert validate_benchmark_config(yaml.safe_load(f)).issues == [], path


class TestProblems:
    def test_missing_and_unknown_sections(self, raw) -> None:
        del raw['evaluation']
        raw['evalution'] = {}
        issues = _issues(validate_benchmark_config(raw))
        assert ('error', 'missing_section', 'evaluation') in issues and ('error', 'unknown_section', 'evalution') in issues

    def test_one_evaluation_for_the_whole_benchmark(self, raw) -> None:
        raw['evaluation'] = [raw['evaluation'], {'IntraSubjectKFoldEvaluator': {}}]
        assert ('error', 'invalid_type', 'evaluation') in _issues(validate_benchmark_config(raw))

    def test_dataset_params_the_recordings_ignore(self, raw) -> None:
        raw['datasets'][0]['dataset'] = {'BCICompIV2a': {'subjects': [1], 'tmin': -0.5}}
        report = validate_benchmark_config(raw)
        assert ('error', 'unknown_param', 'datasets[0].dataset.BCICompIV2a.tmin') in _issues(report)

    def test_each_dataset_needs_its_preprocessing(self, raw) -> None:
        del raw['datasets'][1]['preprocessing']
        assert ('error', 'missing_section', 'datasets[1].preprocessing') in _issues(validate_benchmark_config(raw))

    def test_names_are_required_and_unique(self, raw) -> None:
        raw['datasets'][1]['name'] = 'DummyA'
        del raw['models'][0]['name']
        issues = _issues(validate_benchmark_config(raw))
        assert ('error', 'invalid_value', 'datasets[1].name') in issues and ('error', 'missing_param', 'models[0].name') in issues

    def test_model_settings(self, raw) -> None:
        raw['models'][1]['resource'] = 'tpu'
        raw['models'][1]['datasets'] = ['DummyC']
        raw['models'][1]['split'] = [{'GaussianNoiseAugmentation': {'noise_sd': 0.1}}]
        issues = _issues(validate_benchmark_config(raw))
        assert {('error', 'invalid_value', 'models[1].resource'), ('error', 'invalid_value', 'models[1].datasets'),
                ('error', 'unknown_param', 'models[1].split[0].GaussianNoiseAugmentation.noise_sd')} <= issues

    def test_a_model_that_does_not_fit_a_dataset_names_it(self, raw) -> None:
        raw['models'][1]['model'] = {'NNWrapper': {'nn_model': {'EEGNetModel': {
            'specs': '$specs', 'hparams': {'EEGNetHParams': {}}}}}}
        raw['datasets'][1]['dataset']['DummySyntheticDataset']['n_times'] = 4    # too short for EEGNet's pooling
        report = validate_benchmark_config(raw)
        assert report.errors and all(e.path.startswith('models[1].model') for e in report.errors)
        assert 'On DummyB' in report.errors[0].message

    def test_retraining_on_validation_needs_validation_trials(self, raw) -> None:
        training = raw['models'][1]['model']['NNWrapper']['training']
        training['RetrainOnValidation'] = training.pop('SingleRun')
        training['RetrainOnValidation']['config']['TrainerConfig']['callbacks'].append({'EarlyStoppingCallback': {}})
        path = 'models[1].model.NNWrapper.training.RetrainOnValidation'
        assert ('error', 'invalid_value', path) in _issues(validate_benchmark_config(raw))
        raw['evaluation']['IntraSubjectFixedEvaluator']['validation_ratio'] = 0.2
        assert validate_benchmark_config(raw).issues == []

    def test_load_raises_with_every_error(self, raw) -> None:
        raw['seeds'] = []
        raw['parallel'] = {'cpu_workers': 0}
        with pytest.raises(ConfigValidationError) as exc:
            BenchmarkYamlLoader.load(raw)
        assert {i.path for i in exc.value.report.errors} == {'seeds', 'parallel.cpu_workers'}
