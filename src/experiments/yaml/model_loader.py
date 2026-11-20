# src/experiments/yaml/model_loader.py
"""
ModelYamlLoader: the 'model' section of an experiment YAML, an ObjectBuilder
spec of an IModel. Its '$' variables are $specs (the data specs after the
preprocessing) and their fields $n_classes, $n_channels, $n_times, $sfreq.

    model:
      EncoderClassifierWrapper:
        encoder:
          CSPEncoder: {specs: $specs, hparams: {CSPHParams: {n_components: 6}}}
        classifier:
          PipelineClassifier:
            classifier: {SVMClassifier: {C: 1.0}}
            steps:      [{StandardScaling: {}}, {MRMRSelector: {k: 55}}]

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
              TrainerConfig: {lr: 1.0e-3, n_epochs: 150}

Validation: every node is checked against its constructor, and every
TrainerConfig's optimizer and scheduler options against the optimizer and
scheduler it chooses; the blocks of every FragmentModel are traced on a
dummy CPU input (the first block that does not fit is reported at its path);
then the model is built on CPU for the data specs, without fitting.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, FrozenSet, Iterator, Optional, Tuple

from src.data.data_specs import DataSpecs
from src.models.core.i_model import IModel
from src.models.fragment.shape_trace import CONTEXT_KEYS, arch_context, block_plans, trace_blocks
from src.registry.object_builder import ObjectBuilder
from src.registry.object_checker import IssueCollector, ObjectChecker, is_class_spec, join_path, spec_shape
from src.training.optimizer_options_check import check_optimizer_options
from src.training.procedures import training_procedures
from src.utils.torch_utils import cpu_only

# '$' variables of a model spec: the data specs, and their scalar fields for '=...' expressions.
MODEL_CONTEXT_KEYS: Tuple[str, ...] = ('specs',) + CONTEXT_KEYS
FRAGMENT_MODEL = 'FragmentModel'
TRAINER_CONFIG = 'TrainerConfig'
# Fusion classes and the list holding their sub-models. Items written as 'encoder:' /
# 'arch:' mappings (the benchmark's fusion form) are reported, not walked.
FUSION_ITEMS: Dict[str, str] = {'FeatureLevelFusion': 'encoders', 'DecisionLevelFusion': 'models'}
FUSION_SUGAR_KEYS: FrozenSet[str] = frozenset({'encoder', 'arch'})


@dataclass
class ModelPlan:
    """The model spec ObjectBuilder builds, with $specs still unresolved."""
    spec: Dict[str, Any]


class ModelYamlLoader:

    @classmethod
    def interpret(cls, section: Any, issues: IssueCollector, path: str = 'model') -> Optional[ModelPlan]:
        """Check the section; None when it has errors."""
        if not is_class_spec(section):
            issues.error(path, 'invalid_type', f"'model' must be {{ModelClass: {{params}}}}, got {spec_shape(section)}.")
            return None
        n_before = len(issues.issues)
        _check_spec(section, path, issues)
        return None if _has_errors_since(issues, n_before) else ModelPlan(spec=section)

    @staticmethod
    def trace_shapes(plan: ModelPlan, specs: DataSpecs, issues: IssueCollector, path: str = 'model') -> None:
        """The blocks of every FragmentModel in the spec: check they fit together for the data shape."""
        context = {'specs': specs, **arch_context(specs)}
        for blocks_path, blocks in _fragment_blocks(plan.spec, path):
            trace_blocks(block_plans(blocks, blocks_path), context, (specs.n_channels, specs.n_times),
                         specs.n_classes, issues, blocks_path)

    @staticmethod
    def check_validation(plan: ModelPlan, has_validation: bool, issues: IssueCollector, path: str = 'model') -> None:
        """Training procedures that train on the validation trials need an evaluation that gives some."""
        if has_validation:
            return
        for name, cls in training_procedures().items():
            if cls.NEEDS_VALIDATION:
                for node, _ in _class_nodes(plan.spec, path, name):
                    issues.error(node, 'invalid_value',
                                 f'{name} trains on the validation trials: the evaluation needs validation_ratio > 0.')

    @staticmethod
    def check_construction(plan: ModelPlan, specs: DataSpecs, issues: IssueCollector, path: str = 'model') -> None:
        """Build the model for these specs on CPU (nothing is fitted); report what the constructors reject."""
        try:
            with cpu_only():
                _build(plan, specs)
        except Exception as e:  # noqa: BLE001 - any constructor failure is a config problem to report
            issues.error(path, 'invalid_value', f'The model cannot be built for data {specs}: {e}')

    @staticmethod
    def factory(plan: ModelPlan) -> Callable[[DataSpecs], IModel]:
        """model_factory for Experiment: builds a fresh model from the post-preprocessing specs."""
        def model_factory(specs: DataSpecs) -> IModel:
            return _build(plan, specs)
        return model_factory


# ── raw spec ──────────────────────────────────────────────────────────────────

def _build(plan: ModelPlan, specs: DataSpecs) -> IModel:
    return ObjectBuilder(context={'specs': specs, **arch_context(specs)}).build(plan.spec)


def _class_nodes(spec: Any, path: str, class_name: str) -> Iterator[Tuple[str, Dict[str, Any]]]:
    """(path, arguments) of every {class_name: {...}} node in spec (short or qualified name)."""
    if isinstance(spec, list):
        for i, item in enumerate(spec):
            yield from _class_nodes(item, join_path(path, i), class_name)
    elif isinstance(spec, dict):
        if is_class_spec(spec):
            key  = str(next(iter(spec)))
            args = spec[key] or {}
            node = join_path(path, key)
            if key.rsplit('.', 1)[-1] == class_name:
                yield node, args
            for name, value in args.items():
                yield from _class_nodes(value, join_path(node, str(name)), class_name)
        else:
            for name, value in spec.items():
                yield from _class_nodes(value, join_path(path, str(name)), class_name)


def _fragment_blocks(spec: Any, path: str) -> Iterator[Tuple[str, list]]:
    """(path of the list, the list) for the 'blocks' of every FragmentModel in spec."""
    for node, args in _class_nodes(spec, path, FRAGMENT_MODEL):
        if isinstance(args.get('blocks'), list):
            yield join_path(node, 'blocks'), args['blocks']


def _check_spec(spec: Any, path: str, issues: IssueCollector) -> None:
    """The spec must build an IModel; every node is checked like any other spec."""
    class_name, args = next(iter(spec.items()))
    root_path = join_path(path, class_name)
    checker   = ObjectChecker(issues, context_keys=MODEL_CONTEXT_KEYS, expressions=True)
    checker.check_value(spec, IModel, path)
    if class_name in FUSION_ITEMS and isinstance(args, dict) and isinstance(args.get(FUSION_ITEMS[class_name]), list):
        spec = _without_fusion_sugar(class_name, args, join_path(root_path, FUSION_ITEMS[class_name]), issues)
    checker.check(spec, path)
    for node, trainer_args in _class_nodes(spec, path, TRAINER_CONFIG):
        check_optimizer_options(trainer_args, node, issues)


def _without_fusion_sugar(class_name: str, args: Dict[str, Any], path: str, issues: IssueCollector) -> Dict[str, Any]:
    """Report the sub-models written in the benchmark fusion form; the spec without them, for the walk."""
    key  = FUSION_ITEMS[class_name]
    kept = []
    for i, item in enumerate(args[key]):
        if isinstance(item, dict) and FUSION_SUGAR_KEYS & set(item):
            issues.error(join_path(path, i), 'invalid_type',
                         "The benchmark fusion form ('encoder:' / 'arch:' items) is not supported in experiments yet: "
                         'write each item as {Class: {params}}.')
        else:
            kept.append(item)
    return {class_name: {**args, key: kept}}


def _has_errors_since(issues: IssueCollector, n_before: int) -> bool:
    return any(i.severity == 'error' for i in issues.issues[n_before:])
