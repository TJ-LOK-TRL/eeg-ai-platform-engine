# tests/experiments/test_model_loader.py
"""
Tests for the 'model' section of an experiment YAML (src/experiments/yaml/model_loader.py):
an ObjectBuilder spec of an IModel, checked node by node, with the blocks of every
FragmentModel traced and the optimizer options of every TrainerConfig checked; the built
model (no data is loaded: models are fitted on random arrays); validation staying on CPU
when a GPU is reported (availability is faked, no GPU is used).
"""
import copy
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import pytest
import torch
import yaml

from src.data.data_specs import DataSpecs
from src.experiments.yaml import ExperimentYamlLoader, validate_experiment_config
from src.experiments.yaml.model_loader import ModelYamlLoader
from src.models.classifiers.pipeline_classifier import PipelineClassifier
from src.models.fragment.fragment_model import FragmentModel
from src.models.selectors.kbest_selector import KBestSelector
from src.models.selectors.mrmr_selector import MRMRSelector
from src.models.wrappers.encoder_classifier_wrapper import EncoderClassifierWrapper
from src.models.wrappers.nn_wrapper import NNWrapper
from src.registry.auto_discovery_registry import AutoDiscoveryRegistry
from src.registry.object_checker import IssueCollector, ValidationReport
from src.utils.torch_utils import cpu_only

AutoDiscoveryRegistry.discover()

RAW: Dict[str, Any] = {'EncoderClassifierWrapper': {
    'encoder':    {'CSPEncoder': {'specs': '$specs', 'hparams': {'CSPHParams': {'n_components': 4}}}},
    'classifier': {'PipelineClassifier': {
        'classifier': {'SVMClassifier': {'C': 0.5}},
        'steps':      [{'StandardScaling': {}}, {'KBestSelector': {'k': 3}}],
    }},
}}
NN_RAW: Dict[str, Any] = {'NNWrapper': {
    'nn_model': {'EEGNetModel': {'specs': '$specs', 'hparams': {'EEGNetHParams': {'F1': 4}}}},
    'training': {'SingleRun': {'config': {'TrainerConfig': {
        'lr': 1e-3, 'n_epochs': 2, 'callbacks': [{'EarlyStoppingCallback': {'patience': 5}}]}}}},
}}
SPECS = DataSpecs(n_channels=8, n_classes=2, n_times=128, sfreq=128.0)
PIPELINE = ('EncoderClassifierWrapper', 'classifier', 'PipelineClassifier')


@pytest.fixture
def raw() -> Dict[str, Any]:
    with open('configs/experiments/bci2a_conv1d.yaml') as f:
        config = yaml.safe_load(f)
    config['model'] = copy.deepcopy(RAW)
    return config


def _example_model() -> Dict[str, Any]:
    with open('configs/experiments/bci2a_conv1d.yaml') as f:
        return yaml.safe_load(f)['model']


def _fragment(model: Dict[str, Any]) -> Dict[str, Any]:
    return model['NNWrapper']['nn_model']['FragmentModel']


def _at(spec: Dict[str, Any], keys: Tuple[str, ...]) -> Dict[str, Any]:
    for key in keys:
        spec = spec[key]
    return spec


def _issues(report: ValidationReport) -> Set[Tuple[str, str, str]]:
    return {(i.severity, i.code, i.path) for i in report.issues}


def _plan(section: Any):
    issues = IssueCollector()
    plan   = ModelYamlLoader.interpret(copy.deepcopy(section), issues)
    assert not issues.has_errors, issues.report().format()
    return plan


def _data(seed: int = 0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((40, 8, 128)), np.array(['a', 'b'] * 20)


class TestValid:
    def test_raw_config_is_ok_without_issues(self, raw: Dict[str, Any]) -> None:
        assert validate_experiment_config(raw).issues == []

    def test_load_gives_a_model_factory(self, raw: Dict[str, Any]) -> None:
        model = ExperimentYamlLoader.load(raw).model_factory(SPECS)
        assert isinstance(model, EncoderClassifierWrapper)
        assert isinstance(model.classifier, PipelineClassifier) and model.classifier.param_grid is None
        assert isinstance(model.classifier.steps[1], KBestSelector) and model.classifier.steps[1].k == 3

    def test_built_model_fits_and_predicts(self) -> None:
        model = ModelYamlLoader.factory(_plan(RAW))(SPECS)
        X, y = _data()
        model.clone().fit(X, y)
        model.fit(X, y)
        assert set(model.predict(X)) <= {'a', 'b'}

    def test_any_steps_including_none(self) -> None:
        for steps, kinds in (([{'MRMRSelector': {'k': 2}}], [MRMRSelector]), ([], [])):
            section = copy.deepcopy(RAW)
            _at(section, PIPELINE)['steps'] = steps
            model = ModelYamlLoader.factory(_plan(section))(SPECS)
            assert [type(s) for s in model.classifier.steps] == kinds

    def test_grid_search_and_its_choice(self) -> None:
        section = copy.deepcopy(RAW)
        _at(section, PIPELINE).update(param_grid={'clf__C': [0.01, 10.0], 'kbestselector__k': [1, 3]},
                                      cv={'StratifiedHoldout': {'test_size': 0.25, 'seed': 0}}, refit=False, n_jobs=1)
        model = ModelYamlLoader.factory(_plan(section))(SPECS)
        model.fit(*_data())
        assert set(model.fit_info()['chosen']) == {'clf__C', 'kbestselector__k'}


class TestRawIssues:
    def test_unknown_param_in_raw(self, raw: Dict[str, Any]) -> None:
        raw['model']['EncoderClassifierWrapper']['encoder']['CSPEncoder']['hparams']['CSPHParams']['n_componets'] = 1
        assert ('error', 'unknown_param',
                'model.EncoderClassifierWrapper.encoder.CSPEncoder.hparams.CSPHParams.n_componets') \
            in _issues(validate_experiment_config(raw))

    def test_root_must_be_a_model(self, raw: Dict[str, Any]) -> None:
        raw['model'] = {'CSPEncoder': {'specs': '$specs', 'hparams': {'CSPHParams': {}}}}
        assert _issues(validate_experiment_config(raw)) == {('error', 'unknown_class', 'model.CSPEncoder')}

    def test_wrong_class_inside_the_spec(self, raw: Dict[str, Any]) -> None:
        raw['model'] = {'EncoderClassifierWrapper': {'encoder': {'SVMClassifier': {}}, 'classifier': {'SVMClassifier': {}}}}
        assert _issues(validate_experiment_config(raw)) == {
            ('error', 'unknown_class', 'model.EncoderClassifierWrapper.encoder.SVMClassifier')}

    def test_unknown_variable(self, raw: Dict[str, Any]) -> None:
        raw['model']['EncoderClassifierWrapper']['encoder']['CSPEncoder']['specs'] = '$spec'
        assert ('error', 'invalid_value', 'model.EncoderClassifierWrapper.encoder.CSPEncoder.specs') \
            in _issues(validate_experiment_config(raw))

    def test_raw_fusion_is_accepted(self, raw: Dict[str, Any]) -> None:
        raw['model'] = {'FeatureLevelFusion': {
            'encoders':   [{'CSPEncoder': {'specs': '$specs', 'hparams': {'CSPHParams': {}}}}],
            'classifier': {'SVMClassifier': {}},
        }}
        assert validate_experiment_config(raw).issues == []

    def test_benchmark_fusion_form_is_not_supported_yet(self, raw: Dict[str, Any]) -> None:
        raw['model'] = {'FeatureLevelFusion': {
            'encoders':   [{'encoder': {'CSPEncoder': {}}}],
            'classifier': {'SVMClassifier': {}},
        }}
        assert _issues(validate_experiment_config(raw)) == {('error', 'invalid_type', 'model.FeatureLevelFusion.encoders[0]')}

    @pytest.mark.parametrize('section', [[1], 'CSPEncoder', {'a': 1, 'b': 2}, None])
    def test_wrong_shape(self, raw: Dict[str, Any], section: Any) -> None:
        raw['model'] = section
        assert ('error', 'invalid_type', 'model') in _issues(validate_experiment_config(raw))

    def test_constructor_rejection_is_reported(self, raw: Dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
        from src.models.encoders.csp_encoder import CSPEncoder

        def reject(self: Any, *args: Any, **kwargs: Any) -> None:
            raise ValueError('too many components')
        monkeypatch.setattr(CSPEncoder, '__init__', reject)
        [issue] = validate_experiment_config(raw).errors
        assert (issue.code, issue.path) == ('invalid_value', 'model') and 'too many components' in issue.message


class TestNetwork:
    # Models are built inside cpu_only(): the tests never touch a GPU.
    def test_named_architecture(self, raw: Dict[str, Any]) -> None:
        raw['model'] = copy.deepcopy(NN_RAW)
        assert validate_experiment_config(raw).issues == []
        with cpu_only():
            model = ModelYamlLoader.factory(_plan(NN_RAW))(SPECS)
        assert isinstance(model, NNWrapper) and model.training.config.n_epochs == 2
        assert [c.name for c in model.training.config.callbacks] == ['early_stopping']

    def test_fragment_network_from_the_example(self) -> None:
        with cpu_only():
            model = ModelYamlLoader.factory(_plan(_example_model()))(SPECS)
        assert isinstance(model.model, FragmentModel)
        assert [type(m) for m in model.model.modules() if isinstance(m, torch.nn.Conv1d)] == [torch.nn.Conv1d]

    def test_optimizer_options_are_checked(self, raw: Dict[str, Any]) -> None:
        raw['model'] = copy.deepcopy(NN_RAW)
        raw['model']['NNWrapper']['training']['SingleRun']['config']['TrainerConfig']['optimizer_kwargs'] = {'momentm': 0.9}
        assert ('error', 'unknown_param', 'model.NNWrapper.training.SingleRun.config.TrainerConfig.optimizer_kwargs.momentm') \
            in _issues(validate_experiment_config(raw))

    @pytest.mark.parametrize('change, expected', [
        ({'nn_model': {'EEGNetModel': {'specs': '$specs', 'hparams': {'EEGNetHParams': {'F11': 4}}}}},
         ('error', 'unknown_param', 'model.NNWrapper.nn_model.EEGNetModel.hparams.EEGNetHParams.F11')),
        ({'nn_model': {'EEGNetModell': {}}}, ('error', 'unknown_class', 'model.NNWrapper.nn_model.EEGNetModell')),
        ({'training': {'SingleRun': {'config': {'TrainerConfig': {'n_epoch': 3}}}}},
         ('error', 'unknown_param', 'model.NNWrapper.training.SingleRun.config.TrainerConfig.n_epoch')),
    ])
    def test_issue_at_its_path(self, raw: Dict[str, Any], change: Dict[str, Any], expected: Any) -> None:
        raw['model'] = copy.deepcopy(NN_RAW)
        raw['model']['NNWrapper'].update(change)
        assert expected in _issues(validate_experiment_config(raw))


BLOCKS = 'model.NNWrapper.nn_model.FragmentModel.blocks'


class TestShapeTrace:
    def _check(self, raw: Dict[str, Any], blocks: List[Any]) -> Set[Tuple[str, str, str]]:
        model = _example_model()
        _fragment(model)['blocks'] = blocks
        raw['model'] = model
        return _issues(validate_experiment_config(raw))

    def test_the_last_block_must_output_the_classes(self, raw: Dict[str, Any]) -> None:
        blocks = _fragment(_example_model())['blocks']
        blocks[-1]['LayerBlock']['out_features'] = 7
        assert self._check(raw, blocks) == {('error', 'shape_mismatch', f'{BLOCKS}[4].LayerBlock')}

    def test_the_block_that_does_not_fit(self, raw: Dict[str, Any]) -> None:
        blocks = _fragment(_example_model())['blocks']
        blocks[0]['LayerBlock']['layer_cls'] = '<Conv2d>'
        assert self._check(raw, blocks) == {('error', 'shape_mismatch', f'{BLOCKS}[0].LayerBlock')}

    def test_inside_a_parallel_branch(self, raw: Dict[str, Any]) -> None:
        conv = {'LayerBlock': {'layer_cls': '<Conv1d>', 'out_channels': 4, 'kernel_size': 3, 'padding': 1}}
        bad  = {'LayerBlock': {'layer_cls': '<Conv2d>', 'out_channels': 4, 'kernel_size': 3}}
        tail = [{'Reduce': {'dim': -1, 'mode': 'mean'}}, {'LayerBlock': {'layer_cls': '<Linear>', 'out_features': '$n_classes'}}]
        ok = [{'Parallel': {'fuse': 'add', 'blocks': [conv, {'Chain': {'blocks': [copy.deepcopy(conv)]}}]}}] + tail
        assert self._check(raw, ok) == set()
        broken = [{'Parallel': {'fuse': 'add', 'blocks': [conv, {'Chain': {'blocks': [bad]}}]}}] + tail
        assert self._check(raw, broken) == {('error', 'shape_mismatch', f'{BLOCKS}[0].Parallel.blocks[1].Chain.blocks[0].LayerBlock')}

    def test_layer_options_are_checked_at_their_path(self, raw: Dict[str, Any]) -> None:
        blocks = _fragment(_example_model())['blocks']
        blocks[0]['LayerBlock']['regularizer'] = {'l3': 0.1}
        assert self._check(raw, blocks) == {('error', 'unknown_param', f'{BLOCKS}[0].LayerBlock.regularizer.l3')}


class TestExpressions:
    def test_architecture_param_from_the_sampling_rate(self, raw: Dict[str, Any]) -> None:
        raw['model'] = copy.deepcopy(NN_RAW)
        raw['model']['NNWrapper']['nn_model']['EEGNetModel']['hparams']['EEGNetHParams']['kern_length'] = '=floor($sfreq * 0.25)'
        assert validate_experiment_config(raw).issues == []
        with cpu_only():
            model = ModelYamlLoader.factory(_plan(raw['model']))(SPECS)
        assert model.model.hparams.kern_length == 32    # SPECS: 128 Hz

    def test_unknown_variable(self, raw: Dict[str, Any]) -> None:
        raw['model'] = copy.deepcopy(NN_RAW)
        raw['model']['NNWrapper']['nn_model']['EEGNetModel']['hparams']['EEGNetHParams']['kern_length'] = '=floor($sfrq * 0.25)'
        assert ('error', 'invalid_value', 'model.NNWrapper.nn_model.EEGNetModel.hparams.EEGNetHParams.kern_length') \
            in _issues(validate_experiment_config(raw))

    def test_not_allowed_in_the_dataset(self, raw: Dict[str, Any]) -> None:
        raw['dataset']['BCICompIV2a']['tmax'] = '=3 + 0.996'
        assert ('error', 'invalid_value', 'dataset.BCICompIV2a.tmax') in _issues(validate_experiment_config(raw))


class TestInit:
    def _built(self, raw: Dict[str, Any], model: Dict[str, Any]) -> torch.nn.Module:
        raw['model'] = model
        assert validate_experiment_config(raw).issues == []
        with cpu_only():
            return ModelYamlLoader.factory(_plan(model))(SPECS).model

    @pytest.mark.parametrize('init, value', [
        ({'constant': {'val': 0.5}}, 0.5),
        ({'constant': {'val': '=1 / $n_channels'}}, 1 / SPECS.n_channels),
        ({'constant': {'val': '$n_classes'}}, SPECS.n_classes),
    ])
    def test_network_wide_init(self, raw: Dict[str, Any], init: Any, value: float) -> None:
        model = _example_model()
        _fragment(model)['init'] = init
        conv = [m for m in self._built(raw, model).modules() if isinstance(m, torch.nn.Conv1d)][0]
        assert torch.all(conv.weight == value)

    def test_init_scope_wins_over_the_network_init(self, raw: Dict[str, Any]) -> None:
        model = _example_model()
        blocks = _fragment(model)['blocks']
        blocks[0] = {'InitScope': {'block': blocks[0], 'init': {'constant': {'val': '=1 / $n_channels'}}}}
        _fragment(model)['init'] = 'zeros'
        conv = [m for m in self._built(raw, model).modules() if isinstance(m, torch.nn.Conv1d)][0]
        assert torch.all(conv.weight == 1 / SPECS.n_channels)

    def test_unknown_init(self, raw: Dict[str, Any]) -> None:
        model = _example_model()
        _fragment(model)['init'] = 'glorot'
        raw['model'] = model
        [issue] = validate_experiment_config(raw).errors
        assert (issue.code, issue.path) == ('invalid_value', 'model.NNWrapper.nn_model.FragmentModel.init') and 'glorot' in issue.message


class TestCpuValidation:
    @pytest.fixture
    def devices(self, monkeypatch: pytest.MonkeyPatch) -> List[str]:
        """Report a GPU and record every Module.to() device, without moving anything."""
        import torch
        seen: List[str] = []
        monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)

        def record(self: Any, *args: Any, **kwargs: Any) -> Any:
            target = args[0] if args else kwargs.get('device')
            seen.append(str(target))
            return self
        monkeypatch.setattr(torch.nn.Module, 'to', record)
        return seen

    @pytest.mark.parametrize('model', [
        NN_RAW,
        {'NNWrapper': {'nn_model': {'EEGNetModel': {'specs': '$specs', 'hparams': {'EEGNetHParams': {}}}}, 'device': 'cuda'}},
    ])
    def test_validation_builds_on_cpu(self, raw: Dict[str, Any], devices: List[str], model: Dict[str, Any]) -> None:
        raw['model'] = copy.deepcopy(model)
        assert validate_experiment_config(raw).issues == []
        assert devices and set(devices) == {'cpu'}

    def test_the_run_still_uses_the_gpu(self, devices: List[str]) -> None:
        ModelYamlLoader.factory(_plan(NN_RAW))(SPECS)
        assert devices == ['cuda']


class TestSections:
    @pytest.mark.parametrize('section', ['arch', 'trainer'])
    def test_top_level_arch_and_trainer_are_unknown(self, raw: Dict[str, Any], section: str) -> None:
        raw[section] = {}
        assert ('error', 'unknown_section', section) in _issues(validate_experiment_config(raw))

    def test_no_model(self, raw: Dict[str, Any]) -> None:
        del raw['model']
        assert ('error', 'missing_section', 'model') in _issues(validate_experiment_config(raw))
