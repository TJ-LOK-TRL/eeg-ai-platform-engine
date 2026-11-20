# src/evaluation/yaml/loader.py
"""
EvaluationYamlLoader: builds EvaluationConfig instances from a YAML config.

Single evaluator:
    evaluation:
      IntraSubjectKFoldEvaluator:
        n_splits: 5
        validation_ratio: 0.2
        random_state: 42

Multiple evaluators (returns a list, one config per entry):
    evaluation:
      - IntraSubjectKFoldEvaluator: {n_splits: 5, validation_ratio: 0.2}
      - SessionSplitEvaluator: {train_sessions: [0train], test_sessions: [1test]}

Runtime fields (model, X, y, subject_ids, split_preprocessor) are not in the
YAML. They are passed to EvaluationConfig.build() at runtime.

Two steps:
    interpret(): checks the section, collects every issue, returns the
                 EvaluationConfigs (class + params, nothing instantiated).
    build():     interpret(), raise if there are errors.

Usage:
    configs = EvaluationYamlLoader.build('configs/evaluation/kfold.yaml')
    for config in configs:
        evaluator = config.build(
            model=model, X=X, y=y, subject_ids=subject_ids
        )
        result = evaluator.run()
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Tuple, Type, Union

import numpy as np

from src.evaluation.evaluators.base import BaseEvaluator
from src.models.core.i_model import IModel
from src.registry.auto_discovery_registry import AutoDiscoveryRegistry, Category
from src.registry.object_builder import ObjectBuilder
from src.registry.object_checker import (
    IssueCollector,
    ObjectChecker,
    did_you_mean,
    join_path,
    yaml_type_name,
)
from src.utils.io import load_yaml

# Evaluator arguments supplied at runtime (Experiment.run), never from YAML.
RUNTIME_PARAMS: FrozenSet[str] = frozenset({'model', 'X', 'y', 'subject_ids', 'session_ids', 'split_preprocessor'})


@dataclass
class EvaluationConfig:
    """Protocol choice and its YAML-configurable params."""

    cls:    Type[BaseEvaluator]
    params: Dict[str, Any]

    def build(
        self,
        model:       IModel,
        X:           np.ndarray,
        y:           np.ndarray,
        subject_ids: np.ndarray,
        **runtime_kwargs: Any,
    ) -> BaseEvaluator:
        """
        Instantiate the evaluator with runtime data; a {ClassName: {params}} param is built.

        runtime_kwargs covers the other runtime fields, e.g. session_ids=
        (every evaluator's, for the split steps' groups). Only the fields the evaluator
        declares are passed, so callers can offer the same runtime data to
        every evaluator.
        """
        declared = {f.name for f in fields(self.cls)}
        builder = ObjectBuilder()
        return self.cls(
            model=model,
            X=X,
            y=y,
            subject_ids=subject_ids,
            **{k: builder.build(v) for k, v in self.params.items()},
            **{k: v for k, v in runtime_kwargs.items() if k in declared},
        )

    def holds_out_validation(self) -> bool:
        """Whether the evaluator gives the model validation trials (validation_ratio > 0)."""
        default = {f.name: f.default for f in fields(self.cls)}.get('validation_ratio', 0.0)
        return self.params.get('validation_ratio', default) > 0

    def describe(self) -> str:
        """The protocol and its params, for logs and reports."""
        return f'{self.cls.__name__}({", ".join(f"{k}={v}" for k, v in self.params.items())})'


class EvaluationYamlLoader:

    @classmethod
    def build(
        cls,
        path_or_dict: Union[str, Path, dict],
    ) -> List[EvaluationConfig]:
        """
        Build a list of EvaluationConfig from a YAML file or dict.

        Always returns a list. Single-entry format becomes a 1-element list.
        Raises ConfigValidationError listing every problem if the YAML is invalid.
        """
        AutoDiscoveryRegistry.discover()
        raw    = load_yaml(path_or_dict, 'Evaluation YAML')
        issues = IssueCollector()
        if not isinstance(raw, dict) or 'evaluation' not in raw:
            issues.error('evaluation', 'missing_section', "Missing 'evaluation' section.")
            configs: List[EvaluationConfig] = []
        else:
            configs = cls.interpret(raw['evaluation'], issues)
        issues.report().raise_if_errors('Invalid evaluation YAML')
        return configs

    @classmethod
    def interpret(
        cls,
        section: Any,
        issues:  IssueCollector,
        path:    str = 'evaluation',
    ) -> List[EvaluationConfig]:
        """
        Check the 'evaluation' section value; return one EvaluationConfig per
        valid entry. Problems are appended to issues.
        """
        AutoDiscoveryRegistry.discover()
        registry = AutoDiscoveryRegistry()
        checker  = ObjectChecker(issues)

        entries: List[Tuple[str, Any]] = (
            [(join_path(path, i), entry) for i, entry in enumerate(section)]
            if isinstance(section, list) else [(path, section)]
        )
        if isinstance(section, list) and not section:
            issues.warning(path, 'invalid_value', 'The evaluation list is empty: nothing will be evaluated.')

        configs: List[EvaluationConfig] = []
        for entry_path, entry in entries:
            if not isinstance(entry, dict) or len(entry) != 1:
                got = f'keys {list(entry.keys())}' if isinstance(entry, dict) else yaml_type_name(entry)
                issues.error(entry_path, 'invalid_type',
                             f'An evaluation entry must be a single-key mapping {{EvaluatorClass: {{params}}}}, got {got}.')
                continue
            cls_name, params = next(iter(entry.items()))
            cls_path = join_path(entry_path, str(cls_name))
            try:
                evaluator_cls = registry.get(str(cls_name), Category.EVALUATOR)
            except KeyError:
                issues.error(cls_path, 'unknown_class',
                             f'Unknown evaluator {cls_name!r}.{did_you_mean(str(cls_name), registry.list(Category.EVALUATOR))}')
                continue
            if params is None:
                params = {}
            if not isinstance(params, dict):
                issues.error(cls_path, 'invalid_type', f'Parameters of {cls_name} must be a mapping, got {yaml_type_name(params)}.')
                continue
            checker.check_params(evaluator_cls, params, cls_path, runtime_params=RUNTIME_PARAMS)
            configs.append(EvaluationConfig(cls=evaluator_cls, params=params))
        return configs
