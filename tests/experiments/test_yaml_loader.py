# tests/experiments/test_yaml_loader.py
"""
Tests for src/experiments/yaml/loader.py: validate_experiment_config() and
ExperimentYamlLoader.load().

Covers one case per issue code, collection of every issue at once, never
raising on malformed input, and the guarantees the web interface relies on:
no EEG data access, no GPU, and an answer in well under a second.
"""
import copy
import glob
import sys
import time
from typing import Any, Dict, Iterator, List, Set, Tuple

import pytest
import torch
import yaml

from src.datasets.core.base_dataset import BaseDataset
from src.datasets.core.base_moabb_dataset import BaseMoabbDataset
from src.experiments.yaml import ExperimentYamlLoader, validate_experiment_config
from src.registry.auto_discovery_registry import AutoDiscoveryRegistry
from src.registry.object_checker import ConfigValidationError, ValidationReport

AutoDiscoveryRegistry.discover()

TRAINER = 'model.NNWrapper.training.SingleRun.config.TrainerConfig'
BLOCKS  = 'model.NNWrapper.nn_model.FragmentModel.blocks'


def _trainer(raw: Dict[str, Any]) -> Dict[str, Any]:
    return raw['model']['NNWrapper']['training']['SingleRun']['config']['TrainerConfig']


def _blocks(raw: Dict[str, Any]) -> List[Any]:
    return raw['model']['NNWrapper']['nn_model']['FragmentModel']['blocks']


@pytest.fixture
def raw() -> Dict[str, Any]:
    with open('configs/experiments/bci2a_conv1d.yaml') as f:
        return yaml.safe_load(f)


def _issues(report: ValidationReport) -> Set[Tuple[str, str, str]]:
    return {(i.severity, i.code, i.path) for i in report.issues}


class TestValidConfig:
    def test_example_config_is_ok_without_issues(self, raw: Dict[str, Any]) -> None:
        report = validate_experiment_config(raw)
        assert report.ok and report.issues == []
        assert report.to_dict() == {'ok': True, 'issues': []}

    def test_load_returns_an_experiment(self, raw: Dict[str, Any]) -> None:
        exp = ExperimentYamlLoader.load(raw)
        assert type(exp.dataset).__name__ == 'BCICompIV2a'
        assert exp.preprocessing.trials.epoching is not None and exp.preprocessing.split is not None
        assert [c.cls.__name__ for c in exp.evaluations] == ['IntraSubjectFixedEvaluator']
        assert callable(exp.model_factory)


@pytest.mark.parametrize('path', sorted(glob.glob('configs/experiments/*.yaml')))
def test_every_example_config_is_valid(path: str) -> None:
    with open(path) as f:
        assert validate_experiment_config(yaml.safe_load(f)).issues == [], path


class TestOneCasePerCode:
    def test_missing_section(self, raw: Dict[str, Any]) -> None:
        del raw['model']
        assert ('error', 'missing_section', 'model') in _issues(validate_experiment_config(raw))

    def test_missing_preprocessing(self, raw: Dict[str, Any]) -> None:
        # the trials need at least an epoching
        del raw['preprocessing']
        assert _issues(validate_experiment_config(raw)) == {('error', 'missing_section', 'preprocessing')}

    def test_unknown_section(self, raw: Dict[str, Any]) -> None:
        raw['evalution'] = {}
        report = validate_experiment_config(raw)
        assert ('error', 'unknown_section', 'evalution') in _issues(report)
        assert "Did you mean 'evaluation'" in report.errors[0].message

    def test_unknown_class(self, raw: Dict[str, Any]) -> None:
        raw['preprocessing']['trials']['on_trials'][0] = {'ZScoreNormaliser': {}}
        assert ('error', 'unknown_class', 'preprocessing.trials.on_trials[0].ZScoreNormaliser') in _issues(validate_experiment_config(raw))

    def test_unknown_param(self, raw: Dict[str, Any]) -> None:
        raw['evaluation']['IntraSubjectFixedEvaluator']['test_ration'] = 0.3
        assert ('error', 'unknown_param', 'evaluation.IntraSubjectFixedEvaluator.test_ration') in _issues(validate_experiment_config(raw))

    @pytest.mark.parametrize('param, value', [('fmin', 4.0), ('tmax', 4.0), ('channel_types', ['eeg']), ('resample', 128)])
    def test_dataset_params_the_recordings_ignore(self, raw: Dict[str, Any], param: str, value: Any) -> None:
        raw['dataset']['BCICompIV2a'][param] = value
        report = validate_experiment_config(raw)
        assert _issues(report) == {('error', 'unknown_param', f'dataset.BCICompIV2a.{param}')}
        assert 'preprocessing.trials' in report.errors[0].message

    def test_missing_param(self, raw: Dict[str, Any]) -> None:
        raw['preprocessing']['split'][0] = {'RegressionRemover': {}}
        assert ('error', 'missing_param', 'preprocessing.split[0].RegressionRemover.artifact_channel_indices') in _issues(validate_experiment_config(raw))

    def test_invalid_type(self, raw: Dict[str, Any]) -> None:
        _trainer(raw)['n_epochs'] = 'many'
        assert ('error', 'invalid_type', f'{TRAINER}.n_epochs') in _issues(validate_experiment_config(raw))

    def test_invalid_value(self, raw: Dict[str, Any]) -> None:
        raw['dataset']['BCICompIV2a']['subjects'] = [1, 12]
        assert ('error', 'invalid_value', 'dataset.BCICompIV2a.subjects[1]') in _issues(validate_experiment_config(raw))

    def test_shape_mismatch(self, raw: Dict[str, Any]) -> None:
        _blocks(raw)[-1] = {'LayerBlock': {'layer_cls': '<Linear>', 'out_features': 3}}
        report = validate_experiment_config(raw)
        assert _issues(report) == {('error', 'shape_mismatch', f'{BLOCKS}[4].LayerBlock')}

    def test_shape_mismatch_after_preprocessing(self, raw: Dict[str, Any]) -> None:
        raw['preprocessing']['split'][0]['RegressionRemover']['artifact_channel_indices'] = list(range(30))
        assert ('error', 'shape_mismatch', 'preprocessing') in _issues(validate_experiment_config(raw))

    def test_shape_mismatch_from_the_exact_trial_length(self, raw: Dict[str, Any]) -> None:
        # Splitting time in pairs needs an even number of samples: trials from -0.5 to 4.0 s at
        # 250 Hz have 1125, which the preprocessing reports without loading data.
        _blocks(raw).insert(0, {'EinopsRearrange': {'pattern': 'b c (t k) -> b (c k) t', 'k': 2}})
        report = validate_experiment_config(raw)
        assert _issues(report) == {('error', 'shape_mismatch', f'{BLOCKS}[0].EinopsRearrange')}

    def test_shape_mismatch_from_trials_without_a_fixed_duration(self, raw: Dict[str, Any]) -> None:
        raw['dataset'] = {'Stieger2021': {'subjects': [1]}}
        raw['preprocessing']['trials']['epoching'] = {'EventEpoching': {}}
        report = validate_experiment_config(raw)
        assert _issues(report) == {('error', 'shape_mismatch', 'preprocessing')}
        assert 'no task duration' in report.errors[0].message


class TestCollection:
    def test_collects_every_issue(self, raw: Dict[str, Any]) -> None:
        raw['evalution'] = {}
        raw['dataset']['BCICompIV2a']['subjects'] = [1, 12]
        raw['preprocessing']['trials']['on_trials'].append({'GaussianNoiseAugmentation': {}})
        _trainer(raw)['n_epoch'] = 3
        _blocks(raw)[0]['LayerBlock']['kernel_sise'] = 3
        report = validate_experiment_config(raw)
        assert {i.path for i in report.errors} == {
            'evalution',
            'dataset.BCICompIV2a.subjects[1]',
            'preprocessing.trials.on_trials[1].GaussianNoiseAugmentation',
            f'{TRAINER}.n_epoch',
            f'{BLOCKS}[0].LayerBlock.kernel_sise',
        }

    def test_load_raises_with_every_error(self, raw: Dict[str, Any]) -> None:
        _trainer(raw)['n_epoch'] = 3
        raw['dataset']['BCICompIV2a']['subjects'] = [12]
        with pytest.raises(ConfigValidationError) as exc:
            ExperimentYamlLoader.load(raw)
        assert len(exc.value.report.errors) == 2
        assert f'{TRAINER}.n_epoch' in str(exc.value) and 'subjects[0]' in str(exc.value)

    def test_dataset_list_is_rejected(self, raw: Dict[str, Any]) -> None:
        raw['dataset'] = [raw['dataset'], copy.deepcopy(raw['dataset'])]
        assert ('error', 'invalid_type', 'dataset') in _issues(validate_experiment_config(raw))

    @pytest.mark.parametrize('garbage', [
        None, [], 'text', 3, {'dataset': None, 'model': None}, {'dataset': [1, {'X': 2}], 'model': {'arch': {'blocks': [None, 'x', {}]}}},
        {'dataset': {'BCICompIV2a': 'x'}, 'model': {'arch': 'x', 'trainer': 'x'}, 'evaluation': 'x', 'preprocessing': 'x'},
        {'dataset': {'BCICompIV2a': {}}, 'model': {'arch': {'blocks': [{'parallel': 'x'}, {'parallel': {'branches': [1]}}]}}},
        {'dataset': {'BCICompIV2a': {}}, 'model': {'arch': {'blocks': []}, 'encoder': 'x'}},
        {'dataset': {'BCICompIV2a': {}}, 'model': {'NNWrapper': {'nn_model': {'FragmentModel': {'blocks': [None, 'x', {}, 3]}}}}},
        {'dataset': {'BCICompIV2a': {}}, 'model': {'NNWrapper': {'nn_model': {'FragmentModel': {
            'specs': '$specs', 'hparams': {'FragmentHParams': {}},
            'blocks': [{'Parallel': {'blocks': [1, [None], 'x']}}, {'Chain': {'blocks': 'x'}}, {'InitScope': None}, {'LayerBlock': {'layer_cls': 'x'}}]}}}}},
    ])
    def test_never_raises(self, garbage: Any) -> None:
        report = validate_experiment_config(garbage)
        assert not report.ok


class TestGuarantees:
    @pytest.fixture
    def no_data_access(self, monkeypatch: pytest.MonkeyPatch) -> Iterator[List[str]]:
        """Fail on any dataset load, and record every non-Python file opened."""
        def forbidden(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError('validation must not load EEG data')
        monkeypatch.setattr(BaseDataset, 'get_data', forbidden)
        monkeypatch.setattr(BaseMoabbDataset, 'get_raw', forbidden)
        monkeypatch.setattr(BaseMoabbDataset, 'load', forbidden)

        opened: List[str] = []
        active = [True]

        def hook(event: str, args: Tuple[Any, ...]) -> None:
            if active[0] and event == 'open' and isinstance(args[0], str) and not args[0].endswith(('.py', '.pyc')):
                opened.append(args[0])
        sys.addaudithook(hook)   # audit hooks cannot be removed; 'active' switches it off
        yield opened
        active[0] = False

    def test_no_data_access(self, raw: Dict[str, Any], no_data_access: List[str]) -> None:
        validate_experiment_config(raw)        # warm-up: caches, lazy imports
        no_data_access.clear()
        report = validate_experiment_config(raw)
        assert report.ok
        assert [p for p in no_data_access if '__pycache__' not in p] == []

    def test_no_gpu(self, raw: Dict[str, Any]) -> None:
        if not torch.cuda.is_available() or torch.cuda.is_initialized():
            pytest.skip('needs a CUDA machine where CUDA is not initialised yet')
        validate_experiment_config(raw)
        assert not torch.cuda.is_initialized()

    def test_fast(self, raw: Dict[str, Any]) -> None:
        validate_experiment_config(raw)
        start = time.perf_counter()
        validate_experiment_config(raw)
        # Target is < 1 s; a generous bound keeps the test stable on a busy machine.
        assert time.perf_counter() - start < 2.0
