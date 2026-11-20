# tests/training/test_param_groups.py
"""param_group_overrides: parameters chosen by name, number of dimensions or holding layer."""
import re

import pytest
import torch
import torch.nn as nn

from src.data.data_specs import DataSpecs
from src.models.ifnet_model import IFNetHParams, IFNetModel
from src.registry.object_checker import IssueCollector
from src.training.optimizer_options_check import check_optimizer_options
from src.training.procedures import RetrainOnValidation
from src.training.trainer import Trainer
from src.training.trainer_config import TrainerConfig

CPU = torch.device('cpu')


def _model():
    torch.manual_seed(0)
    return IFNetModel(DataSpecs(n_channels=8, n_classes=2, n_times=250, sfreq=250.0), IFNetHParams(n_features=4))


def _groups(*overrides):
    model = _model()
    groups = Trainer(model, CPU, TrainerConfig(param_group_overrides=list(overrides), callbacks=[]))._get_optimizer_params()
    names = {id(p): n for n, p in model.named_parameters()}
    return [{**{k: v for k, v in g.items() if k != 'params'}, 'names': [names[id(p)] for p in g['params']]} for g in groups]


def test_no_weight_decay_on_one_dimensional_parameters():
    # the IFNet authors' rule: no decay on biases and on 1-D parameters (the BatchNorms here)
    no_decay, rest = _groups({'ndim': 1, 'weight_decay': 0.0})
    params = dict(_model().named_parameters())
    assert no_decay['weight_decay'] == 0.0 and no_decay['names'] and all(params[n].dim() == 1 for n in no_decay['names'])
    assert 'weight_decay' not in rest and all(params[n].dim() > 1 for n in rest['names'])
    assert set(no_decay['names']) == {n for n, p in params.items() if p.dim() == 1}


def test_by_holding_layer_and_its_base_classes_and_with_several_selectors():
    norms, = [g for g in _groups({'module': '_BatchNorm', 'lr': 1e-4}) if 'lr' in g]
    model = _model()
    expected = [f'{m}.{p}' for m, mod in model.named_modules() if isinstance(mod, nn.BatchNorm1d)
                for p, _ in mod.named_parameters(recurse=False)]
    assert norms['names'] == expected
    weights_of_linear, = [g for g in _groups({'module': ['Linear', 'Conv2d'], 'match': 'weight$', 'lr': 1.0}) if 'lr' in g]
    assert weights_of_linear['names'] == ['_arch.classifier.weight']


def test_a_name_only_override_gives_the_groups_it_gave_before():
    model = _model()
    names = [n for n, _ in model.named_parameters()]
    first, rest = _groups({'match': 'temporal', 'lr': 0.5})
    assert first['names'] == [n for n in names if re.search('temporal', n)]
    assert rest['names'] == [n for n in names if not re.search('temporal', n)]


def test_the_first_group_a_parameter_meets_takes_it():
    first, second, rest = _groups({'ndim': 1, 'lr': 0.1}, {'match': 'bn', 'lr': 0.2})
    assert not set(first['names']) & set(second['names']) and all('bn' in n for n in second['names'])
    assert all(n not in first['names'] for n in second['names'])


def test_checks():
    with pytest.raises(ValueError, match='at least one of'):
        TrainerConfig(param_group_overrides=[{'lr': 0.1}])
    with pytest.raises(ValueError, match='selecting the same parameters'):
        RetrainOnValidation(TrainerConfig(param_group_overrides=[{'ndim': 1, 'weight_decay': 0}]),
                            retrain_config=TrainerConfig(param_group_overrides=[{'ndim': 2, 'weight_decay': 0}]))
    issues = IssueCollector()
    check_optimizer_options({'optimizer': 'adamw', 'param_group_overrides': [
        {'ndim': 1, 'weight_decay': 0.0}, {'module': ['BatchNorm1d', 'LayerNorm'], 'lr': 1e-4}]}, 'trainer', issues)
    assert not issues.issues
    issues = IssueCollector()
    check_optimizer_options({'optimizer': 'adamw', 'param_group_overrides': [
        {'weight_decay': 0.0}, {'ndim': 'one'}, {'module': 3}]}, 'trainer', issues)
    assert [i.code for i in issues.issues] == ['missing_param', 'invalid_type', 'invalid_type']
