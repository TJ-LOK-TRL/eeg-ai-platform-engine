# tests/datasets/test_yaml_loader.py
"""
Tests for src/datasets/yaml/loader.py: interpret() (with the DatasetPlan it returns), build().

No test loads EEG data: build() only instantiates dataset objects.
"""
from typing import List

import pytest

from src.data.data_specs import DataSpecs
from src.datasets.yaml.loader import DatasetYamlLoader, available_subjects
from src.registry.auto_discovery_registry import AutoDiscoveryRegistry
from src.registry.object_checker import ConfigValidationError, IssueCollector

AutoDiscoveryRegistry.discover()


def _issues(section: object) -> IssueCollector:
    issues = IssueCollector()
    DatasetYamlLoader.interpret(section, issues)
    return issues


def _codes(issues: IssueCollector) -> List[str]:
    return [i.code for i in issues.issues]


class TestInterpret:
    def test_valid_single_and_list(self) -> None:
        assert _issues({'BCICompIV2a': {'subjects': [1, 2]}}).issues == []
        assert _issues([{'BCICompIV2a': {}}, {'BNCI2014004': None}]).issues == []

    def test_entry_must_be_a_class_mapping(self) -> None:
        issues = _issues('motor_imagery')
        assert _codes(issues) == ['invalid_type'] and issues.issues[0].path == 'dataset'

    def test_not_a_dataset(self) -> None:
        issues = _issues({'ZScoreNormalizer': {}})
        assert _codes(issues) == ['unknown_class']

    def test_subject_out_of_range(self) -> None:
        issues = _issues({'BCICompIV2a': {'subjects': [1, 10]}})
        assert _codes(issues) == ['invalid_value']
        assert issues.issues[0].path == 'dataset.BCICompIV2a.subjects[1]'
        assert '1-9' in issues.issues[0].message

    def test_subjects_come_from_the_subjects_constant(self) -> None:
        # BNCIHorizon2014002 declares all 14 released recordings in SUBJECTS.
        assert available_subjects(AutoDiscoveryRegistry().get_dataset_class('BNCIHorizon2014002')) == frozenset(range(1, 15))
        assert _issues({'BNCIHorizon2014002': {'subjects': [14]}}).issues == []
        assert _codes(_issues({'BNCIHorizon2014002': {'subjects': [15]}})) == ['invalid_value']

    def test_bad_channel_type_points_at_the_element(self) -> None:
        issues = _issues({'BCICompIV2a': {'channel_types': ['eeg', 'nope']}})
        assert [(i.path, i.code) for i in issues.issues] == [('dataset.BCICompIV2a.channel_types[1]', 'invalid_value')]

    def test_constructor_checks_are_reported(self) -> None:
        # The dataset's own __init__ rejects channels together with the default channel_types.
        issues = _issues({'BCICompIV2a': {'channels': ['C3', 'C4']}})
        assert _codes(issues) == ['invalid_value'] and issues.issues[0].path == 'dataset.BCICompIV2a'
        assert 'channel_types to None' in issues.issues[0].message
        assert _issues({'BCICompIV2a': {'channels': ['C3', 'C4'], 'channel_types': None}}).issues == []

    def test_dataset_specific_constructor_checks_are_reported(self) -> None:
        issues = _issues({'Stieger2021': {'subjects': [1, 3], 'sessions': ['8']}})
        assert _codes(issues) == ['invalid_value'] and 'only have sessions 1-7' in issues.issues[0].message

    def test_constructor_not_run_when_params_are_invalid(self) -> None:
        # One problem, one issue: the bad type is not reported again by the constructor.
        assert _codes(_issues({'BCICompIV2a': {'tmax': 'x'}})) == ['invalid_type']

    def test_empty_list(self) -> None:
        assert _codes(_issues([])) == ['invalid_value']


class TestInterpretedSpecs:
    @pytest.mark.parametrize('spec, expected', [
        # Checked against real data (one subject each): BCICompIV2a X=(288, 22, 1001) / (288, 25, 1001),
        # BNCI2014004 (400, 3, 1126), BNCI2015001 (400, 13, 2561), BNCIHorizon2014002 (resampled
        # 512 -> 250 Hz) 1250 samples.
        ({'BCICompIV2a': {}},                               (22, 4, 1001, 250.0)),
        ({'BCICompIV2a': {'channel_types': ['eeg', 'eog']}}, (25, 4, 1001, 250.0)),
        ({'BNCI2014004': {}},                               (3, 2, 1126, 250.0)),
        ({'BNCI2015001': {}},                               (13, 2, 2561, 512.0)),
        ({'BNCIHorizon2014002': {}},                        (15, 2, 1250, 250.0)),
        ({'BCICompIV2a': {'channel_types': None, 'channels': ['C3', 'Cz', 'C4'], 'classes': ['left_hand', 'right_hand'],
                          'tmin': -0.5, 'tmax': 3.996}},   (3, 2, 1125, 250.0)),
        # Imagined speech, checked against real data (one subject each).
        ({'Chisco':                 {'data_path': '/nonexistent'}}, (122, 39, 1651, 500.0)),
        ({'FEIS':                   {'data_path': '/nonexistent'}}, (14, 16, 1280, 256.0)),
        ({'InnerSpeech':            {'data_path': '/nonexistent'}}, (128, 4, 641, 256.0)),
        ({'KaraOne':                {'data_path': '/nonexistent'}}, (60, 11, 4900, 1000.0)),
        ({'KumarImagedSpeechDigit': {'data_path': '/nonexistent'}}, (14, 10, 1280, 128.0)),
        ({'RekrutRobot':            {'data_path': '/nonexistent'}}, (64, 5, 1101, 500.0)),
        ({'DummySyntheticDataset':  {'n_channels': 6}},             (6, 2, 64, 128.0)),
    ])
    def test_specs_of_the_interpreted_dataset(self, spec: dict, expected: tuple) -> None:
        issues = IssueCollector()
        plan, = DatasetYamlLoader.interpret(spec, issues)
        assert issues.issues == [] and plan.dataset.specs == DataSpecs(*expected)

    def test_build_returns_the_instance_interpret_built(self) -> None:
        issues = IssueCollector()
        plan, = DatasetYamlLoader.interpret({'BCICompIV2a': {'subjects': [1]}}, issues)
        assert plan.dataset is not None and plan.dataset.X is None
        assert DatasetYamlLoader.interpret({'BCICompIV2a': {'subjects': [10]}}, issues)[0].dataset is None


class TestBuild:
    def test_builds_without_data(self) -> None:
        ds = DatasetYamlLoader.build({'dataset': {'BCICompIV2a': {'subjects': [1, 2]}}})
        assert type(ds).__name__ == 'BCICompIV2a' and list(ds.subjects) == [1, 2] and ds.X is None

    def test_list_format(self) -> None:
        result = DatasetYamlLoader.build({'dataset': [{'BCICompIV2a': {}}, {'BNCI2014004': {}}]})
        assert [type(d).__name__ for d in result] == ['BCICompIV2a', 'BNCI2014004']

    def test_raises_with_every_error(self) -> None:
        with pytest.raises(ConfigValidationError) as exc:
            DatasetYamlLoader.build({'dataset': {'BCICompIV2a': {'subjects': [10], 'tmax': 'x'}}})
        assert {i.path for i in exc.value.report.errors} == {'dataset.BCICompIV2a.subjects[0]', 'dataset.BCICompIV2a.tmax'}

    def test_missing_section(self) -> None:
        with pytest.raises(ConfigValidationError):
            DatasetYamlLoader.build({})
