# tests/preprocessing/test_yaml_loader.py
"""Tests for src/preprocessing/yaml/loader.py: interpret(), from_plan(), build()."""
from typing import Any, Iterable, List

import pytest

from src.preprocessing.epoching import EventEpoching
from src.preprocessing.pipelines import PreprocessingPipeline, RecordingPipeline
from src.preprocessing.yaml.loader import PreprocessingYamlLoader
from src.registry.auto_discovery_registry import AutoDiscoveryRegistry
from src.registry.object_checker import ConfigValidationError, IssueCollector

AutoDiscoveryRegistry.discover()

EPOCHING = {'epoching': {'EventEpoching': {}}}


def _issues(section: Any, context_keys: Iterable[str] = ()) -> IssueCollector:
    issues = IssueCollector()
    PreprocessingYamlLoader.interpret(section, issues, context_keys=context_keys)
    return issues


def _codes(issues: IssueCollector) -> List[str]:
    return [i.code for i in issues.issues]


class TestInterpret:
    def test_valid(self) -> None:
        section = {
            'trials': {
                'on_recordings': [{'SelectChannels': {'types': ['eeg']}}, {'ZScoreNormalizer': {}}],
                'epoching': {'EventEpoching': {'tmin': -0.5, 'tmax': 4.0}},
                'on_trials': [{'ZScoreNormalizer': {}}],
            },
            'split': [{'GaussianNoiseAugmentation': {'noise_std': 0.1}}],
        }
        assert _issues(section).issues == []

    def test_trials_and_their_epoching_are_required(self) -> None:
        issues = _issues({'split': [{'ZScoreNormalizer': {}}]})
        assert [(i.code, i.path) for i in issues.issues] == [('missing_section', 'preprocessing.trials')]
        issues = _issues({'trials': {'on_trials': [{'ZScoreNormalizer': {}}]}})
        assert [(i.code, i.path) for i in issues.issues] == [('missing_section', 'preprocessing.trials.epoching')]

    def test_each_stage_takes_its_own_kind_of_step(self) -> None:
        issues = _issues({'trials': {**EPOCHING, 'on_trials': [{'SelectChannels': {'types': ['eeg']}}]}})
        assert [(i.code, i.path) for i in issues.issues] == [
            ('unknown_class', 'preprocessing.trials.on_trials[0].SelectChannels')]
        issues = _issues({'trials': {'epoching': {'ZScoreNormalizer': {}}}})
        assert [(i.code, i.path) for i in issues.issues] == [
            ('unknown_class', 'preprocessing.trials.epoching.ZScoreNormalizer')]
        issues = _issues({'trials': {**EPOCHING, 'on_recordings': [{'GaussianNoiseAugmentation': {}}]}})
        assert _codes(issues) == ['unknown_class']

    def test_variables_need_context(self) -> None:
        section = {'trials': {**EPOCHING, 'on_recordings': [{'BandpassFilter': {'sfreq': '$sfreq', 'l_freq': 4.0, 'h_freq': 38.0}}]}}
        assert _codes(_issues(section)) == ['invalid_value']
        assert _issues(section, context_keys={'sfreq'}).issues == []

    def test_unknown_keys_are_errors(self) -> None:
        # 'global' is not ignored silently: its steps would never run
        issues = _issues({'global': [{'ZScoreNormalizer': {}}], 'trials': EPOCHING})
        assert [(i.severity, i.code) for i in issues.issues] == [('error', 'unknown_section')]
        issues = _issues({'trials': {**EPOCHING, 'on_recording': []}})
        assert [(i.severity, i.code, i.path) for i in issues.issues] == [
            ('error', 'unknown_section', 'preprocessing.trials.on_recording')]

    def test_legacy_per_subject_alias(self) -> None:
        plan_issues = IssueCollector()
        plan = PreprocessingYamlLoader.interpret({'trials': EPOCHING, 'per_subject': [{'ZScoreNormalizer': {}}]}, plan_issues)
        assert plan_issues.issues == [] and plan.split_specs == [{'ZScoreNormalizer': {}}]

    def test_shapes(self) -> None:
        assert _codes(_issues(['ZScoreNormalizer'])) == ['invalid_type']
        assert _codes(_issues({'trials': ['EventEpoching']})) == ['invalid_type']
        assert _codes(_issues({'trials': {'epoching': ['EventEpoching']}})) == ['invalid_type']
        assert _codes(_issues({'trials': {**EPOCHING, 'on_trials': {'ZScoreNormalizer': {}}}})) == ['invalid_type']


class TestBuild:
    def test_standard_config_with_context(self) -> None:
        config = PreprocessingYamlLoader.build('configs/preprocessing/standard.yaml', context={'sfreq': 250.0})
        assert isinstance(config.trials.on_recordings, RecordingPipeline)
        assert isinstance(config.trials.epoching, EventEpoching) and config.trials.on_trials is None
        assert config.split is not None

    def test_stages_without_steps_stay_empty(self) -> None:
        config = PreprocessingYamlLoader.build({'preprocessing': {'trials': {**EPOCHING, 'on_trials': [{'ZScoreNormalizer': {}}]}}})
        assert config.trials.on_recordings is None and config.split is None
        assert isinstance(config.trials.on_trials, PreprocessingPipeline)

    def test_raises(self) -> None:
        with pytest.raises(ConfigValidationError):
            PreprocessingYamlLoader.build('configs/preprocessing/standard.yaml')   # $sfreq without context
        with pytest.raises(ConfigValidationError):
            PreprocessingYamlLoader.build({'preprocessing': {}})


class TestMessages:
    def test_step_shape_is_described(self) -> None:
        # A mapping that is not {StepClass: {params}} says what it is, not just "got mapping".
        message = _issues({'trials': {**EPOCHING, 'on_trials': [{1: {}}]}}).issues[0].message
        assert 'a mapping with keys [1]' in message
        message = _issues({'trials': {**EPOCHING, 'on_trials': [{'ZScoreNormalizer': [1]}]}}).issues[0].message
        assert 'ZScoreNormalizer with parameters given as list' in message
