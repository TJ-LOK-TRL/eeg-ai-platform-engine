# tests/datasets/test_mi_datasets.py
"""
Tests for Motor Imagery datasets (MOABB-based).

Fast tests (no data loading):
  - Static class constants: CHANNELS, CLASSES
  - Construction properties: sfreq, tmin/tmax, n_classes, paradigm
  - Pre-load errors: n_times, subjects_per_trial before get_data()
  - BCICompIV2a-specific channel/class configuration

Slow tests (@pytest.mark.slow — require data on disk):
  - Full data contract: shape, dtype, subject consistency, specs
"""

import pytest

from src.data.data_specs import DataSpecs

from src.datasets.core.paradigm import Paradigm
from src.datasets.motor_imagery.bci_comp_iv_2a import BCICompIV2a
from src.datasets.motor_imagery.bnci2014_004 import BNCI2014004
from src.datasets.motor_imagery.cho2017 import Cho2017
from src.datasets.motor_imagery.physionet import PhysionetMI


# ── parametrize fixtures ──────────────────────────────────────────────────────

_MI_PARAMS = [
    pytest.param(
        BCICompIV2a, {'subjects': [1]},
        {'sfreq': 250, 'tmin': 0, 'tmax': 4, 'n_classes': 4, 'n_subjects': 1},
        id='BCICompIV2a',
    ),
    pytest.param(
        Cho2017, {'subjects': [1]},
        {'sfreq': 512.0, 'tmin': 0.0, 'tmax': 3.0, 'n_classes': 2, 'n_subjects': 1},
        id='Cho2017',
    ),
    pytest.param(
        BNCI2014004, {'subjects': [1]},
        {'sfreq': 250.0, 'tmin': 0.0, 'tmax': 4.5, 'n_classes': 2, 'n_subjects': 1},
        id='BNCI2014004',
    ),
    pytest.param(
        PhysionetMI, {'subjects': [1]},
        {'sfreq': 160.0, 'tmin': 0.0, 'tmax': 3.0, 'n_classes': 5, 'n_subjects': 1},
        id='PhysionetMI',
    ),
]

_MI_CLASSES = [BCICompIV2a, Cho2017, BNCI2014004, PhysionetMI]


# ── static class methods (no instantiation required) ─────────────────────────

class TestMiStaticProperties:
    @pytest.mark.parametrize('cls', _MI_CLASSES)
    def test_channels_has_eeg_key(self, cls):
        sc = cls.CHANNELS
        assert 'eeg' in sc, f'{cls.__name__}.CHANNELS missing "eeg" key'

    @pytest.mark.parametrize('cls', _MI_CLASSES)
    def test_channels_eeg_nonempty(self, cls):
        channels = cls.CHANNELS['eeg']
        assert len(channels) > 0
        assert all(isinstance(c, str) for c in channels)

    @pytest.mark.parametrize('cls', _MI_CLASSES)
    def test_classes_nonempty(self, cls):
        sc = cls.CLASSES
        assert isinstance(sc, tuple) and len(sc) > 0
        assert all(isinstance(c, str) for c in sc)


# ── construction properties (no data loading) ─────────────────────────────────

class TestMiConstruction:
    @pytest.mark.parametrize('cls,kwargs,expected', _MI_PARAMS)
    def test_sfreq(self, cls, kwargs, expected):
        ds = cls(**kwargs)
        assert ds.sfreq == pytest.approx(expected['sfreq'])

    @pytest.mark.parametrize('cls,kwargs,expected', _MI_PARAMS)
    def test_tmin_tmax(self, cls, kwargs, expected):
        ds = cls(**kwargs)
        assert ds.tmin == pytest.approx(expected['tmin'])
        assert ds.tmax == pytest.approx(expected['tmax'])
        assert ds.tmin < ds.tmax

    @pytest.mark.parametrize('cls,kwargs,expected', _MI_PARAMS)
    def test_n_classes_matches_class_names(self, cls, kwargs, expected):
        ds = cls(**kwargs)
        assert ds.n_classes == expected['n_classes']
        assert len(ds.class_names) == ds.n_classes

    @pytest.mark.parametrize('cls,kwargs,expected', _MI_PARAMS)
    def test_paradigm_is_mi(self, cls, kwargs, expected):
        ds = cls(**kwargs)
        assert ds.paradigm == Paradigm.MI

    @pytest.mark.parametrize('cls,kwargs,expected', _MI_PARAMS)
    def test_not_loaded_on_construction(self, cls, kwargs, expected):
        ds = cls(**kwargs)
        assert ds._is_loaded is False
        assert ds.X is None
        assert ds.y is None

    @pytest.mark.parametrize('cls,kwargs,expected', _MI_PARAMS)
    def test_subjects_preserved(self, cls, kwargs, expected):
        ds = cls(**kwargs)
        assert ds.subjects == kwargs['subjects']
        assert ds.n_subjects == expected['n_subjects']

    def test_class_subset_reduces_n_classes(self):
        ds = BCICompIV2a(subjects=[1], classes=['left_hand', 'right_hand'])
        assert ds.n_classes == 2
        assert set(ds.class_names) == {'left_hand', 'right_hand'}

    def test_custom_tmin_tmax(self):
        ds = BCICompIV2a(subjects=[1], tmin=0.5, tmax=3.5)
        assert ds.tmin == pytest.approx(0.5)
        assert ds.tmax == pytest.approx(3.5)

    def test_default_subjects_nonempty(self):
        ds = BCICompIV2a()
        assert ds.n_subjects == 9


# ── errors before data is loaded ─────────────────────────────────────────────

class TestMiPreLoadErrors:
    def test_n_times_known_before_load(self):
        ds = BCICompIV2a(subjects=[1])
        assert ds.n_times > 0 and ds.X is None

    def test_subjects_per_trial_raises_before_load(self):
        ds = BCICompIV2a(subjects=[1])
        with pytest.raises(RuntimeError):
            _ = ds.subjects_per_trial

    def test_sessions_per_trial_raises_before_load(self):
        ds = BCICompIV2a(subjects=[1])
        with pytest.raises(RuntimeError):
            _ = ds.sessions_per_trial

    def test_specs_known_before_load(self):
        ds = BCICompIV2a(subjects=[1])
        assert ds.specs == DataSpecs(n_channels=22, n_classes=4, n_times=1001, sfreq=250.0) and ds.X is None


# ── BCICompIV2a-specific ──────────────────────────────────────────────────────

class TestBCICompIV2aConfig:
    def test_eeg_channel_count(self):
        channels = BCICompIV2a.CHANNELS['eeg']
        assert len(channels) == 22

    def test_eog_channels_available(self):
        channels = BCICompIV2a.CHANNELS
        assert 'eog' in channels
        assert len(channels['eog']) == 3

    def test_four_default_classes(self):
        ds = BCICompIV2a(subjects=[1])
        assert ds.n_classes == 4
        assert set(ds.class_names) == {'left_hand', 'right_hand', 'tongue', 'feet'}

    def test_neither_channel_types_nor_channels_raises(self):
        with pytest.raises(ValueError, match="Specify either 'channel_types' or 'channels'"):
            BCICompIV2a(subjects=[1], channel_types=None)

    def test_channel_types_and_channels_mutually_exclusive(self):
        with pytest.raises(ValueError):
            BCICompIV2a(
                subjects=[1],
                channel_types=('eeg',),
                channels=['C3', 'Cz', 'C4'],
            )

    def test_name_is_class_name(self):
        ds = BCICompIV2a(subjects=[1])
        assert ds.name == 'BCICompIV2a'

    def test_repr_contains_class_name(self):
        ds = BCICompIV2a(subjects=[1])
        assert 'BCICompIV2a' in repr(ds)


# ── BNCI2014004-specific ──────────────────────────────────────────────────────

class TestBNCI2014004Config:
    def test_three_eeg_channels(self):
        channels = BNCI2014004.CHANNELS['eeg']
        assert channels == ('C3', 'Cz', 'C4')

    def test_two_default_classes(self):
        ds = BNCI2014004(subjects=[1])
        assert set(ds.class_names) == {'left_hand', 'right_hand'}


# ── Stieger2021-specific ──────────────────────────────────────────────────────

class TestStieger2021Sessions:
    def test_seven_session_subjects_are_declared_subjects(self):
        from src.datasets.motor_imagery.stieger2021 import Stieger2021
        assert len(Stieger2021.SEVEN_SESSION_SUBJECTS) == 21
        assert set(Stieger2021.SEVEN_SESSION_SUBJECTS) <= set(Stieger2021.SUBJECTS)

    def test_late_sessions_accept_eleven_session_subjects(self):
        from src.datasets.motor_imagery.stieger2021 import Stieger2021
        Stieger2021(subjects=[1, 2], sessions=['8'])
        Stieger2021(sessions=['7', '8'])   # every subject has session 7

    def test_late_sessions_reject_seven_session_subjects(self):
        from src.datasets.motor_imagery.stieger2021 import Stieger2021
        with pytest.raises(ValueError, match=r'subjects \[3\] only have sessions 1-7'):
            Stieger2021(subjects=[1, 3], sessions=['8', '9'])


# ── slow: full data contract ─────────────────────────────────────────────────

@pytest.mark.slow
class TestMiDataContract:
    """Full contract tests — require real data on disk."""

    def test_bcicomp_contract_two_subjects(self):
        from tests.datasets._contract import assert_dataset_contract
        ds = BCICompIV2a(subjects=[1, 2], tmin=0.5, tmax=3.5)
        assert_dataset_contract(ds, n_subjects_expected=2)

    def test_bcicomp_eog_channels(self):
        ds = BCICompIV2a(subjects=[1], tmin=0.5, tmax=3.5, channel_types=('eeg', 'eog'))
        X, _ = ds.get_data()
        assert X.shape[1] == 25  # 22 EEG + 3 EOG

    def test_bcicomp_two_class_subset(self):
        from tests.datasets._contract import assert_dataset_contract
        ds = BCICompIV2a(
            subjects=[1],
            classes=['left_hand', 'right_hand'],
            tmin=0.5, tmax=3.5,
        )
        assert_dataset_contract(ds)
        assert ds.n_classes == 2

    def test_bnci2014004_contract(self):
        from tests.datasets._contract import assert_dataset_contract
        ds = BNCI2014004(subjects=[1, 2])
        assert_dataset_contract(ds, n_subjects_expected=2)

    def test_cho2017_contract(self):
        from tests.datasets._contract import assert_dataset_contract
        ds = Cho2017(subjects=[1, 2])
        assert_dataset_contract(ds, n_subjects_expected=2)

    def test_get_data_idempotent(self):
        """Calling get_data() twice returns same arrays."""
        ds = BCICompIV2a(subjects=[1], tmin=0.5, tmax=3.5)
        X1, y1 = ds.get_data()
        X2, y2 = ds.get_data()
        assert X1 is X2  # same object, not reloaded

    def test_is_loaded_true_after_get_data(self):
        ds = BCICompIV2a(subjects=[1], tmin=0.5, tmax=3.5)
        ds.get_data()
        assert ds._is_loaded is True
