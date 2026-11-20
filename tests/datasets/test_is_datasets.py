# tests/datasets/test_is_datasets.py
"""
Tests for Imagined Speech datasets (manual file-based loading).

Key difference from MI: IS datasets compute channel_names from
CHANNELS directly — no raw MNE file needed. This means
n_channels, channel_names, sfreq, tmin, n_classes are all testable
without loading any data.

Fast tests (no data loading):
  - Static class constants: CHANNELS, CLASSES
  - Construction properties: sfreq, tmin/tmax, n_classes, n_channels, paradigm
  - Pre-load errors: n_times, subjects_per_trial before get_data()
  - Dataset-specific: class subsets, task variants, phase/condition params

Slow tests (@pytest.mark.slow — require data on disk):
  - Full data contract via assert_dataset_contract
"""

import numpy as np
import pytest

from src.datasets.core.paradigm import Paradigm

from src.datasets.imagined_speech.feis import FEIS
from src.datasets.imagined_speech.inner_speech import InnerSpeech
from src.datasets.imagined_speech.karaone import KaraOne
from src.datasets.imagined_speech.kumar_imagined_speech import (
    KumarImagedSpeechCharacter, KumarImagedSpeechDigit, KumarImagedSpeechImage,
)
from src.datasets.imagined_speech.rekrut_robot import RekrutRobot


# ── parametrize fixtures ──────────────────────────────────────────────────────

_IS_PARAMS = [
    pytest.param(
        FEIS,
        {'data_path': '/nonexistent', 'subjects': [1]},
        {'sfreq': 256.0, 'tmin': 0.0, 'n_classes': 16, 'n_channels': 14},
        id='FEIS',
    ),
    pytest.param(
        InnerSpeech,
        {'data_path': '/nonexistent', 'subjects': [1]},
        {'sfreq': 256.0, 'tmin': 0.5, 'n_classes': 4, 'n_channels': 128},
        id='InnerSpeech',
    ),
    pytest.param(
        KaraOne,
        {'data_path': '/nonexistent', 'subjects': [14]},
        {'sfreq': 1000.0, 'n_classes': 11, 'n_channels': 60},
        id='KaraOne',
    ),
    pytest.param(
        KumarImagedSpeechDigit,
        {'data_path': '/nonexistent', 'subjects': [1]},
        {'sfreq': 128.0, 'tmin': 0.0, 'n_classes': 10, 'n_channels': 14},
        id='KumarImagedSpeechDigit',
    ),
    pytest.param(
        RekrutRobot,
        {'data_path': '/nonexistent', 'subjects': [1]},
        {'sfreq': 500.0, 'n_classes': 5, 'n_channels': 64},
        id='RekrutRobot',
    ),
]

_IS_CLASSES = [
    FEIS, InnerSpeech, KaraOne, KumarImagedSpeechDigit, KumarImagedSpeechCharacter, KumarImagedSpeechImage,
    RekrutRobot,
]


# ── static class methods (no instantiation required) ─────────────────────────

class TestIsStaticProperties:
    @pytest.mark.parametrize('cls', _IS_CLASSES)
    def test_channels_has_eeg(self, cls):
        sc = cls.CHANNELS
        assert 'eeg' in sc
        assert len(sc['eeg']) > 0

    @pytest.mark.parametrize('cls', _IS_CLASSES)
    def test_classes_nonempty(self, cls):
        sc = cls.CLASSES
        assert isinstance(sc, tuple) and len(sc) > 0
        assert all(isinstance(c, str) for c in sc)

    @pytest.mark.parametrize('cls', _IS_CLASSES)
    def test_channel_types_have_string_names(self, cls):
        sc = cls.CHANNELS['eeg']
        assert all(isinstance(c, str) for c in sc)


# ── construction properties (no data loading) ─────────────────────────────────
# IS datasets derive channel_names from CHANNELS — no raw file needed.

class TestIsConstruction:
    @pytest.mark.parametrize('cls,kwargs,expected', _IS_PARAMS)
    def test_sfreq(self, cls, kwargs, expected):
        ds = cls(**kwargs)
        assert ds.sfreq == pytest.approx(expected['sfreq'])

    @pytest.mark.parametrize('cls,kwargs,expected', _IS_PARAMS)
    def test_tmin_lt_tmax(self, cls, kwargs, expected):
        ds = cls(**kwargs)
        assert ds.tmin < ds.tmax

    @pytest.mark.parametrize('cls,kwargs,expected', _IS_PARAMS)
    def test_n_classes_and_class_names_consistent(self, cls, kwargs, expected):
        ds = cls(**kwargs)
        assert ds.n_classes == expected['n_classes']
        assert len(ds.class_names) == ds.n_classes

    @pytest.mark.parametrize('cls,kwargs,expected', _IS_PARAMS)
    def test_n_channels_and_channel_names_consistent(self, cls, kwargs, expected):
        # IS datasets: channel_names uses CHANNELS, no I/O needed
        ds = cls(**kwargs)
        assert ds.n_channels == expected['n_channels']
        assert len(ds.channel_names) == ds.n_channels

    @pytest.mark.parametrize('cls,kwargs,expected', _IS_PARAMS)
    def test_paradigm_is_imagined_speech(self, cls, kwargs, expected):
        ds = cls(**kwargs)
        assert ds.paradigm is Paradigm.IS

    @pytest.mark.parametrize('cls,kwargs,expected', _IS_PARAMS)
    def test_not_loaded_on_construction(self, cls, kwargs, expected):
        ds = cls(**kwargs)
        assert ds._is_loaded is False
        assert ds.X is None
        assert ds.y is None

    @pytest.mark.parametrize('cls,kwargs,expected', _IS_PARAMS)
    def test_subjects_preserved(self, cls, kwargs, expected):
        ds = cls(**kwargs)
        assert ds.subjects == list(kwargs['subjects'])

    @pytest.mark.parametrize('cls,kwargs,expected', _IS_PARAMS)
    def test_name_is_class_name(self, cls, kwargs, expected):
        ds = cls(**kwargs)
        assert ds.name == cls.__name__


# ── errors before data is loaded ─────────────────────────────────────────────

class TestIsPreLoadErrors:
    @pytest.mark.parametrize('cls,kwargs,_', _IS_PARAMS)
    def test_n_times_known_before_load(self, cls, kwargs, _):
        ds = cls(**kwargs)
        assert ds.n_times > 0 and ds.X is None

    @pytest.mark.parametrize('cls,kwargs,_', _IS_PARAMS)
    def test_subjects_per_trial_raises_before_load(self, cls, kwargs, _):
        ds = cls(**kwargs)
        with pytest.raises(RuntimeError):
            _ = ds.subjects_per_trial

    @pytest.mark.parametrize('cls,kwargs,_', _IS_PARAMS)
    def test_specs_known_before_load(self, cls, kwargs, _):
        ds = cls(**kwargs)
        assert (ds.specs.n_channels, ds.specs.n_times) == (ds.n_channels, ds.n_times) and ds.X is None


# ── channel type / channel mutual exclusion ───────────────────────────────────

class TestIsChannelExclusion:
    def test_feis_both_raises(self):
        with pytest.raises(ValueError):
            FEIS(
                data_path='/nonexistent',
                subjects=[1],
                channel_types=('eeg',),
                channels=['F3', 'F4'],
            )

    def test_feis_neither_raises(self):
        with pytest.raises(ValueError):
            FEIS(
                data_path='/nonexistent',
                subjects=[1],
                channel_types=None,
                channels=None,
            )

    def test_loaders_select_channels_by_name_in_channel_names_order(self):
        ds = FEIS(data_path='/nonexistent', subjects=[1], channel_types=None, channels=['O1', 'F3'])
        file_names = list(FEIS.CHANNELS['eeg'])
        data = np.arange(len(file_names) * 2).reshape(1, len(file_names), 2)   # row i holds file channel i
        picked = ds._select_channels(data, file_names)
        assert picked[0, :, 0].tolist() == [2 * file_names.index('O1'), 2 * file_names.index('F3')]

    def test_explicit_channel_list_accepted(self):
        ds = FEIS(
            data_path='/nonexistent',
            subjects=[1],
            channel_types=None,
            channels=['F3', 'F4', 'O1'],
        )
        assert ds.n_channels == 3
        assert ds.channel_names == ['F3', 'F4', 'O1']


# ── FEIS-specific ─────────────────────────────────────────────────────────────

class TestFEIS:
    def test_default_16_classes(self):
        ds = FEIS(data_path='/nonexistent', subjects=[1])
        assert ds.n_classes == 16

    def test_class_subset_reduces_n_classes(self):
        ds = FEIS(data_path='/nonexistent', subjects=[1], classes=['m', 'n', 's'])
        assert ds.n_classes == 3
        assert set(ds.class_names) == {'m', 'n', 's'}

    def test_class_subset_must_be_subset_of_supported(self):
        supported = set(FEIS.CLASSES)
        ds = FEIS(data_path='/nonexistent', subjects=[1], classes=['m', 'sh'])
        assert set(ds.class_names).issubset(supported)

    def test_14_eeg_channels(self):
        ds = FEIS(data_path='/nonexistent', subjects=[1])
        assert ds.n_channels == 14

    def test_phase_stored(self):
        for phase in ('thinking', 'speaking', 'stimuli'):
            ds = FEIS(data_path='/nonexistent', subjects=[1], phase=phase)
            assert ds.phase == phase

    def test_default_phase_is_thinking(self):
        ds = FEIS(data_path='/nonexistent', subjects=[1])
        assert ds.phase == 'thinking'


# ── InnerSpeech-specific ──────────────────────────────────────────────────────

class TestInnerSpeech:
    def test_four_default_classes(self):
        ds = InnerSpeech(data_path='/nonexistent', subjects=[1])
        assert set(ds.class_names) == {'up', 'down', 'right', 'left'}

    def test_class_subset_two_classes(self):
        ds = InnerSpeech(
            data_path='/nonexistent',
            subjects=[1],
            classes=['up', 'down'],
        )
        assert ds.n_classes == 2

    def test_128_channels(self):
        ds = InnerSpeech(data_path='/nonexistent', subjects=[1])
        assert ds.n_channels == 128

    def test_default_tmin_tmax(self):
        ds = InnerSpeech(data_path='/nonexistent', subjects=[1])
        assert ds.tmin == pytest.approx(0.5)
        assert ds.tmax == pytest.approx(3.0)   # the action interval, relative to the cue onset

    def test_custom_tmin_tmax(self):
        ds = InnerSpeech(data_path='/nonexistent', subjects=[1], tmin=1.0, tmax=3.0)
        assert ds.tmin == pytest.approx(1.0)
        assert ds.tmax == pytest.approx(3.0)

    def test_condition_stored(self):
        for cond in (0, 1, 2):
            ds = InnerSpeech(data_path='/nonexistent', subjects=[1], condition=cond)
            assert ds.condition == cond


# ── Kumar-specific ────────────────────────────────────────────────────────────

_KUMAR = [KumarImagedSpeechDigit, KumarImagedSpeechCharacter, KumarImagedSpeechImage]


class TestKumarImagedSpeech:
    @pytest.mark.parametrize('cls', _KUMAR)
    def test_each_task_has_10_classes_and_14_channels(self, cls):
        ds = cls(data_path='/nonexistent', subjects=[1])
        assert ds.n_classes == 10 and ds.n_channels == 14

    def test_digit_class_names(self):
        ds = KumarImagedSpeechDigit(data_path='/nonexistent', subjects=[1])
        assert set(ds.class_names) == {'0', '1', '2', '3', '4', '5', '6', '7', '8', '9'}

    @pytest.mark.parametrize('cls, absent', [
        (KumarImagedSpeechDigit, {3, 19}),
        (KumarImagedSpeechCharacter, {24, 25}),
        (KumarImagedSpeechImage, {24, 25}),
    ])
    def test_subjects_without_recordings_are_not_declared(self, cls, absent):
        assert set(cls.SUBJECTS) == set(range(1, 26)) - absent

    def test_tasks_do_not_share_classes(self):
        assert not set.intersection(*(set(cls.CLASSES) for cls in _KUMAR))


# ── slow: full data contract ─────────────────────────────────────────────────

@pytest.mark.slow
class TestIsDataContract:
    """Full contract tests — require real data on disk."""

    def test_feis_contract(self):
        from tests.datasets._contract import assert_dataset_contract
        ds = FEIS(subjects=[1, 2], classes=['m', 'n', 's', 'f'])
        assert_dataset_contract(ds, n_subjects_expected=2)

    def test_feis_trials_per_subject(self):
        ds = FEIS(subjects=[1, 2], classes=['m', 'n', 's', 'f'])
        X, y = ds.get_data()
        per_trial = ds.subjects_per_trial
        for subj in [1, 2]:
            n = (per_trial == subj).sum()
            assert n == 40, f'Subject {subj}: expected 40 trials, got {n}'

    def test_feis_all_16_classes_contract(self):
        from tests.datasets._contract import assert_dataset_contract
        ds = FEIS(subjects=[1])
        assert_dataset_contract(ds)
        assert ds.n_classes == 16

    def test_kumar_digit_contract(self):
        from tests.datasets._contract import assert_dataset_contract
        ds = KumarImagedSpeechDigit(subjects=[1, 2])
        assert_dataset_contract(ds, n_subjects_expected=2)

    def test_get_data_idempotent(self):
        ds = FEIS(subjects=[1], classes=['m', 'n'])
        X1, y1 = ds.get_data()
        X2, y2 = ds.get_data()
        assert X1 is X2

    def test_is_loaded_true_after_get_data(self):
        ds = FEIS(subjects=[1], classes=['m', 'n'])
        ds.get_data()
        assert ds._is_loaded is True
