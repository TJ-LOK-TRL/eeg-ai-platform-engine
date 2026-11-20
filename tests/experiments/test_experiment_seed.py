# tests/experiments/test_experiment_seed.py
"""The experiment spec's top-level seed: the run's global seed, 42 by default, which sets the networks' initial weights."""
import copy

import numpy as np
import pytest
import torch

from src.experiments.yaml import ExperimentYamlLoader, validate_experiment_config
from src.models.wrappers.nn_wrapper import NNWrapper
from src.registry.auto_discovery_registry import AutoDiscoveryRegistry
from src.registry.object_checker import ConfigValidationError
from src.utils.torch_utils import cpu_only

AutoDiscoveryRegistry.discover()

SPEC = {
    'dataset': {'DummySyntheticDataset': {'subjects': [1, 2], 'n_trials_per_subject': 20, 'n_channels': 4,
                                          'n_times': 64, 'sfreq': 128.0}},
    'preprocessing': {'trials': {'epoching': {'EventEpoching': {}}}},
    'evaluation': {'IntraSubjectFixedEvaluator': {'test_ratio': 0.25, 'validation_ratio': 0.0}},
    'model': {'NNWrapper': {
        'nn_model': {'EEGNetModel': {'specs': '$specs', 'hparams': {'EEGNetHParams': {'F1': 4}}}},
        'training': {'SingleRun': {'config': {'TrainerConfig': {'n_epochs': 2, 'batch_size': 8, 'callbacks': []}}}},
    }},
}


def _spec(**top):
    spec = copy.deepcopy(SPEC)
    spec.update(top)
    return spec


def _run(spec, monkeypatch):
    """(the initial weights of every network trained, the per-subject results) of the spec's run."""
    weights = []
    fit = NNWrapper.fit

    def recording_fit(self, X, y, *args, **kwargs):
        weights.append(torch.cat([p.detach().flatten().clone() for p in self.model.parameters()]))
        return fit(self, X, y, *args, **kwargs)

    monkeypatch.setattr(NNWrapper, 'fit', recording_fit)
    with cpu_only():
        result, = ExperimentYamlLoader.load(spec).run()
    monkeypatch.setattr(NNWrapper, 'fit', fit)
    return weights, {s: (r.y_pred, r.accuracy) for s, r in result.per_subject_results.items()}


def test_no_seed_is_seed_42_and_another_seed_changes_the_initial_weights(monkeypatch):
    assert ExperimentYamlLoader.load(_spec()).seed == 42
    assert ExperimentYamlLoader.load(_spec(seed=46)).seed == 46
    weights, results = _run(_spec(), monkeypatch)
    weights_42, results_42 = _run(_spec(seed=42), monkeypatch)
    weights_43, _ = _run(_spec(seed=43), monkeypatch)
    assert len(weights) == 2 and results == results_42
    assert all(torch.equal(a, b) for a, b in zip(weights, weights_42))
    assert not any(torch.equal(a, b) for a, b in zip(weights, weights_43))


@pytest.mark.parametrize('seed, code', [(True, 'invalid_type'), (4.0, 'invalid_type'), ('43', 'invalid_type'),
                                        (-1, 'invalid_value'), (2 ** 32, 'invalid_value')])
def test_a_seed_must_be_an_integer_the_generators_accept(seed, code):
    issues = validate_experiment_config(_spec(seed=seed)).issues
    assert [(i.severity, i.code, i.path) for i in issues] == [('error', code, 'seed')]
    with pytest.raises(ConfigValidationError, match='seed'):
        ExperimentYamlLoader.load(_spec(seed=seed))


def test_a_valid_seed_has_no_issues():
    assert validate_experiment_config(_spec(seed=0)).issues == []
    assert validate_experiment_config(_spec(seed=2 ** 32 - 1)).issues == []
