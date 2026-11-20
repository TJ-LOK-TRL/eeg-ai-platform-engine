# tests/evaluation/test_yaml_loader.py
"""Tests for src/evaluation/yaml/loader.py: interpret(), build()."""
from typing import Any, List

import numpy as np
import pytest

from src.evaluation.yaml.loader import EvaluationYamlLoader
from src.registry.auto_discovery_registry import AutoDiscoveryRegistry
from src.registry.object_checker import ConfigValidationError, IssueCollector

AutoDiscoveryRegistry.discover()


def _codes(section: Any) -> List[str]:
    issues = IssueCollector()
    EvaluationYamlLoader.interpret(section, issues)
    return [i.code for i in issues.issues]


class TestInterpret:
    def test_valid_single_and_list(self) -> None:
        assert _codes({'IntraSubjectFixedEvaluator': {'test_ratio': 0.2}}) == []
        assert _codes([{'IntraSubjectKFoldEvaluator': {'n_splits': 5}}, {'CrossSubjectEvaluator': None}]) == []

    def test_unknown_evaluator(self) -> None:
        assert _codes({'IntraSubjectFixedEvaluatr': {}}) == ['unknown_class']

    def test_unknown_and_runtime_params(self) -> None:
        assert _codes({'IntraSubjectFixedEvaluator': {'test_ration': 0.2}}) == ['unknown_param']
        assert _codes({'IntraSubjectFixedEvaluator': {'X': 1}}) == ['unknown_param']
        assert _codes({'SessionSplitEvaluator': {'session_ids': [0]}}) == ['unknown_param']

    def test_entry_shape(self) -> None:
        assert _codes({'A': {}, 'B': {}}) == ['invalid_type']
        assert _codes({'IntraSubjectFixedEvaluator': [1]}) == ['invalid_type']


class TestBuild:
    def test_config_files(self) -> None:
        assert [c.cls.__name__ for c in EvaluationYamlLoader.build('configs/evaluation/multi_protocol.yaml')] == [
            'IntraSubjectKFoldEvaluator', 'SessionSplitEvaluator']
        configs = EvaluationYamlLoader.build('configs/evaluation/intra_kfold.yaml')
        assert configs[0].params == {'n_splits': 5, 'validation_ratio': 0.2, 'random_state': 42}

    def test_raises(self) -> None:
        with pytest.raises(ConfigValidationError):
            EvaluationYamlLoader.build({'evaluation': {'Nope': {}}})


class TestRuntimeData:
    """Experiment.run offers the same runtime data to every evaluator; each gets what it declares."""

    RUNTIME = dict(model=None, X=np.zeros((4, 2, 3)), y=np.array([0, 1, 0, 1]), subject_ids=np.array([1, 1, 2, 2]))

    def test_session_ids_reach_every_evaluator(self) -> None:
        configs = EvaluationYamlLoader.build({'evaluation': [
            {'IntraSubjectFixedEvaluator': {'test_ratio': 0.5}},
            {'SessionSplitEvaluator': {'train_sessions': ['0train'], 'test_sessions': ['1test']}},
        ]})
        session_ids = np.array(['0train', '1test', '0train', '1test'])
        fixed, session = (c.build(**self.RUNTIME, session_ids=session_ids) for c in configs)
        assert fixed.session_ids is session_ids and session.session_ids is session_ids   # the split steps' groups
