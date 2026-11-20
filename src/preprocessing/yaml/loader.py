# src/preprocessing/yaml/loader.py
"""
PreprocessingYamlLoader: builds the preprocessing of an experiment from a YAML config.

YAML format:

    preprocessing:

      trials:
        on_recordings:
          - SelectChannels: {types: [eeg]}
          - BandpassFilter: {sfreq: $sfreq, l_freq: 4.0, h_freq: 38.0}
        epoching:
          EventEpoching: {}
        on_trials:
          - ZScoreNormalizer: {}

      split:
        - ZScoreNormalizer: {}
        - SomeAugmentation: {param: value}

'trials' describes how the trials are made from the dataset (a TrialPipeline):
'on_recordings' lists recording steps (any preprocessor, or a step such as
SelectChannels), 'epoching' is the one required step that cuts the recordings
into trials, and 'on_trials' lists preprocessors fitted once on the trials of
every subject. 'split' lists the steps run on each train/test split: any
BaseSplitStep, which includes both BasePreprocessor and BaseAugmentation.

Context vars (e.g. $sfreq) are injected from the caller.

Two steps:
    interpret(): checks the section without instantiating anything,
                 collects every issue, returns a PreprocessingPlan.
    build():     interpret(), raise if there are errors, then from_plan().

Usage:
    config = PreprocessingYamlLoader.build(
        'configs/preprocessing/standard.yaml',
        context={'sfreq': 250.0},
    )
    trials = config.trials.load(dataset)
    evaluator = IntraSubjectKFoldEvaluator(
        ..., X=trials.X, y=trials.y, subject_ids=trials.subjects,
        split_preprocessor=config.split,
    )
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Union

from src.preprocessing.base_split_step import BaseSplitStep
from src.preprocessing.per_subject_pipeline import SplitPipeline
from src.preprocessing.pipelines import PreprocessingPipeline, RecordingPipeline, TrialPipeline
from src.registry.auto_discovery_registry import AutoDiscoveryRegistry, Category
from src.registry.object_builder import ObjectBuilder, resolve_class
from src.registry.object_checker import (
    IssueCollector,
    ObjectChecker,
    did_you_mean,
    is_class_spec,
    join_path,
    spec_shape,
    yaml_type_name,
)
from src.utils.io import load_yaml

# 'split' is the current key; 'per_subject' is the legacy alias.
_KNOWN_KEYS = ('trials', 'split', 'per_subject')
_TRIAL_KEYS = ('on_recordings', 'epoching', 'on_trials')


@dataclass
class PreprocessingConfig:
    """How the trials are made from the dataset, and the steps run on each train/test split."""
    trials: TrialPipeline
    split:  Optional[BaseSplitStep] = None


@dataclass(frozen=True)
class PreprocessingPlan:
    """What a preprocessing section describes, before anything is built."""
    recording_specs: List[Any] = field(default_factory=list)
    epoching_spec:   Any       = None
    trial_specs:     List[Any] = field(default_factory=list)
    split_specs:     List[Any] = field(default_factory=list)


class PreprocessingYamlLoader:

    @classmethod
    def build(
        cls,
        path_or_dict: Union[str, Path, dict],
        context: Optional[Dict[str, Any]] = None,
    ) -> PreprocessingConfig:
        """
        Build the preprocessing from a YAML file or dict.

        Parameters
        ----------
        path_or_dict : path to a YAML file or an already-loaded dict
        context      : values injected for $-variables (e.g. sfreq)

        Raises ConfigValidationError listing every problem if the YAML is invalid.
        """
        AutoDiscoveryRegistry.discover()
        raw     = load_yaml(path_or_dict, 'Preprocessing YAML')
        context = context or {}
        issues  = IssueCollector()
        if not isinstance(raw, dict):
            issues.error('', 'invalid_type', f'A preprocessing YAML must be a mapping, got {yaml_type_name(raw)}.')
            plan = PreprocessingPlan()
        else:
            plan = cls.interpret(raw.get('preprocessing'), issues, context_keys=context.keys())
        issues.report().raise_if_errors('Invalid preprocessing YAML')
        return cls.from_plan(plan, context)

    @classmethod
    def interpret(
        cls,
        section:      Any,
        issues:       IssueCollector,
        path:         str           = 'preprocessing',
        context_keys: Iterable[str] = (),
    ) -> PreprocessingPlan:
        """
        Check the 'preprocessing' section value and return its step specs.
        Never instantiates a step. Problems are appended to issues.
        """
        AutoDiscoveryRegistry.discover()
        if not isinstance(section, dict):
            issues.error(path, 'invalid_type',
                         f"'preprocessing' must be a mapping with 'trials' and optionally 'split', got {yaml_type_name(section)}.")
            return PreprocessingPlan()

        for key in section:
            if key not in _KNOWN_KEYS:
                issues.error(join_path(path, str(key)), 'unknown_section',
                             f"Unknown preprocessing key {key!r}. Expected 'trials' or 'split'."
                             f"{did_you_mean(str(key), _KNOWN_KEYS[:2])}")
        if section.get('split') and section.get('per_subject'):
            issues.warning(join_path(path, 'per_subject'), 'unknown_section',
                           "'per_subject' is ignored because 'split' is also set ('per_subject' is its legacy name).")

        checker   = ObjectChecker(issues, context_keys=context_keys, expressions=True)
        split_key = 'split' if section.get('split') or not section.get('per_subject') else 'per_subject'
        trials    = cls._check_trials(section.get('trials'), join_path(path, 'trials'), checker, issues)
        return PreprocessingPlan(
            recording_specs= trials.get('on_recordings', []),
            epoching_spec=   trials.get('epoching'),
            trial_specs=     trials.get('on_trials', []),
            split_specs=     cls.interpret_split(section.get(split_key), issues, join_path(path, split_key), context_keys),
        )

    @classmethod
    def interpret_split(
        cls,
        steps:        Any,
        issues:       IssueCollector,
        path:         str,
        context_keys: Iterable[str] = (),
    ) -> List[Any]:
        """Check a list of split steps (preprocessors or augmentations); return their specs."""
        checker = ObjectChecker(issues, context_keys=context_keys, expressions=True)
        specs = cls._check_steps(steps, path, checker, issues, [Category.PREPROCESSOR, Category.AUGMENTATION])
        for i, step in enumerate(specs):
            if is_class_spec(step):
                name = str(next(iter(step)))
                try:
                    online_only = getattr(resolve_class(name), 'ONLINE_ONLY', False)
                except TypeError:
                    continue                 # an unknown class, already reported
                if online_only:
                    issues.error(join_path(join_path(path, i), name), 'invalid_value',
                                 f'{name} only works on training batches: put it in an AugmentationCallback, '
                                 'not in the split steps.')
        return specs

    @staticmethod
    def build_split(specs: List[Any], context: Optional[Dict[str, Any]] = None) -> Optional[SplitPipeline]:
        """The SplitPipeline of interpreted (error-free) split step specs; None when there are none."""
        ob = ObjectBuilder(context=context or {})
        return SplitPipeline([ob.build(spec) for spec in specs]) if specs else None

    @staticmethod
    def from_plan(
        plan:    PreprocessingPlan,
        context: Optional[Dict[str, Any]] = None,
        issues:  Optional[IssueCollector] = None,
        path:    str = 'preprocessing',
    ) -> Optional[PreprocessingConfig]:
        """
        Instantiate the steps of an interpreted (error-free) plan.

        Without issues a failing step constructor raises. With issues it is
        reported at the step's YAML path and None is returned (validation).
        """
        ob = ObjectBuilder(context=context or {})
        groups = (
            ('trials.on_recordings', plan.recording_specs),
            ('trials.epoching',      [plan.epoching_spec]),
            ('trials.on_trials',     plan.trial_specs),
            ('split',                plan.split_specs),
        )
        built: Dict[str, List[Any]] = {}
        for key, specs in groups:
            built[key] = []
            for i, spec in enumerate(specs):
                try:
                    built[key].append(ob.build(spec))
                except Exception as e:  # noqa: BLE001 - reported or re-raised
                    if issues is None:
                        raise
                    step_path = join_path(path, key) if key == 'trials.epoching' else join_path(join_path(path, key), i)
                    issues.error(step_path, 'invalid_value', f'This step cannot be created: {e}')
                    return None
        on_recordings, on_trials, split = built['trials.on_recordings'], built['trials.on_trials'], built['split']
        return PreprocessingConfig(
            trials=TrialPipeline(
                on_recordings= RecordingPipeline(on_recordings) if on_recordings else None,
                epoching=      built['trials.epoching'][0],
                on_trials=     PreprocessingPipeline(on_trials) if on_trials else None,
            ),
            split= SplitPipeline(split) if split else None,
        )

    @classmethod
    def _check_trials(
        cls,
        section: Any,
        path:    str,
        checker: ObjectChecker,
        issues:  IssueCollector,
    ) -> Dict[str, Any]:
        """The step specs of the 'trials' mapping, by key ('epoching' is a single spec)."""
        if section is None:
            issues.error(path, 'missing_section', "Missing 'trials': at least an 'epoching' that cuts the trials.")
            return {}
        if not isinstance(section, dict):
            issues.error(path, 'invalid_type',
                         f"'trials' must be a mapping with 'on_recordings', 'epoching' and 'on_trials', got {yaml_type_name(section)}.")
            return {}
        for key in section:
            if key not in _TRIAL_KEYS:
                issues.error(join_path(path, str(key)), 'unknown_section',
                             f"Unknown key {key!r} in 'trials'. Expected: {', '.join(_TRIAL_KEYS)}."
                             f"{did_you_mean(str(key), _TRIAL_KEYS)}")
        epoching = section.get('epoching')
        epoching_path = join_path(path, 'epoching')
        if epoching is None:
            issues.error(epoching_path, 'missing_section', "Missing 'epoching': the step that cuts the recordings into trials.")
        elif not is_class_spec(epoching):
            issues.error(epoching_path, 'invalid_type',
                         f'The epoching must be a mapping {{EpochingClass: {{params}}}}, got {spec_shape(epoching)}.')
        else:
            class_name, args = next(iter(epoching.items()))
            checker.check_instance(class_name, args, join_path(epoching_path, class_name), categories=[Category.EPOCHING])
        return {
            'on_recordings': cls._check_steps(section.get('on_recordings'), join_path(path, 'on_recordings'),
                                              checker, issues, [Category.PREPROCESSOR, Category.RECORDING_STEP]),
            'epoching':      epoching,
            'on_trials':     cls._check_steps(section.get('on_trials'), join_path(path, 'on_trials'),
                                              checker, issues, [Category.PREPROCESSOR]),
        }

    @staticmethod
    def _check_steps(
        steps:      Any,
        path:       str,
        checker:    ObjectChecker,
        issues:     IssueCollector,
        categories: Sequence[Category],
    ) -> List[Any]:
        if steps is None:
            return []
        if not isinstance(steps, list):
            issues.error(path, 'invalid_type', f'Expected a list of steps, got {yaml_type_name(steps)}.')
            return []
        for i, step in enumerate(steps):
            step_path = join_path(path, i)
            if not is_class_spec(step):
                issues.error(step_path, 'invalid_type',
                             f'A step must be a mapping {{StepClass: {{params}}}}, got {spec_shape(step)}.')
                continue
            class_name, args = next(iter(step.items()))
            checker.check_instance(class_name, args, join_path(step_path, class_name), categories=categories)
        return list(steps)
