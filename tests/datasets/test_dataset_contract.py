# tests/datasets/test_dataset_contract.py
"""
Tests for the static facts contract of BaseDataset (checked in __init_subclass__).

Concrete datasets must implement every abstract member and declare SUBJECTS,
SESSIONS, NATIVE_SFREQ, CHANNELS, CLASSES and TASK_DURATION with valid values;
the check runs when the class is defined, so nothing has to be instantiated to
find a gap.
"""
import inspect
import re
import sys
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Tuple

import pytest

from src.datasets.core.base_dataset import BaseDataset
from src.datasets.core.base_moabb_dataset import BaseMoabbDataset, BaseMoabbMiDataset
from src.datasets.core.paradigm import Paradigm
from src.registry.auto_discovery_registry import AutoDiscoveryRegistry, Category

AutoDiscoveryRegistry.discover()

_MISSING = object()   # marks a fact to leave out of the probe class

FACTS: Dict[str, Any] = {
    'SUBJECTS':     (1, 2),
    'SESSIONS':     ('0',),
    'NATIVE_SFREQ': 250.0,
    'CHANNELS':     {'eeg': ('C3', 'C4')},
    'CLASSES':      ('left_hand', 'right_hand'),
    'TASK_DURATION': 4.0,
}


def _define(base: type = BaseMoabbMiDataset, **overrides: Any) -> type:
    attrs = {**FACTS, **overrides}
    attrs = {k: v for k, v in attrs.items() if v is not _MISSING}
    return type('Probe', (base,), attrs)


# Opened files and network use while _AUDIT['active'] (audit hooks cannot be removed).
_AUDIT: Dict[str, Any] = {'active': False, 'events': []}


def _audit(event: str, args: Tuple[Any, ...]) -> None:
    if not _AUDIT['active']:
        return
    if event == 'open' and isinstance(args[0], str) and not args[0].endswith(('.py', '.pyc', '.so')):
        _AUDIT['events'].append(args[0])
    elif event.startswith(('socket.', 'urllib.')):
        _AUDIT['events'].append(event)


sys.addaudithook(_audit)


class TestRegisteredDatasets:
    @pytest.mark.parametrize('name', AutoDiscoveryRegistry().list(Category.DATASET))
    def test_every_dataset_declares_its_facts(self, name: str) -> None:
        cls = AutoDiscoveryRegistry().get(name, Category.DATASET)
        for fact in FACTS:
            assert fact in {n for klass in cls.__mro__ for n in vars(klass)}, f'{name} lacks {fact}'

    @pytest.mark.parametrize('name', AutoDiscoveryRegistry().list(Category.DATASET))
    def test_every_dataset_has_a_paradigm(self, name: str) -> None:
        cls = AutoDiscoveryRegistry().get(name, Category.DATASET)
        assert isinstance(cls.PARADIGM, Paradigm)
        family = {'imagined_speech': Paradigm.IS, 'motor_imagery': Paradigm.MI}
        expected = next((p for part, p in family.items() if f'.{part}.' in cls.__module__), Paradigm.MI)
        assert cls.PARADIGM is expected, f'{name}: {cls.PARADIGM}'

    @pytest.mark.parametrize('name', AutoDiscoveryRegistry().list(Category.DATASET))
    def test_construction_and_specs_read_nothing(self, name: str) -> None:
        # The YAML validator instantiates datasets and reads their specs to check shapes.
        cls = AutoDiscoveryRegistry().get(name, Category.DATASET)
        kwargs = {'data_path': '/nonexistent'} if 'data_path' in inspect.signature(cls).parameters else {}
        events: List[str] = _AUDIT['events']
        events.clear()
        _AUDIT['active'] = True
        try:
            ds = cls(**kwargs)
            specs = ds.specs
            names = ds.channel_names
            recording_specs = ds.recording_specs
        finally:
            _AUDIT['active'] = False
        assert events == [], f'{name} read {events[:3]}'
        assert specs.n_channels == len(names) > 0 and specs.n_times > 0
        assert len(recording_specs.channel_names) == len(recording_specs.channel_types) >= len(names)

    @pytest.mark.parametrize('name', AutoDiscoveryRegistry().list(Category.DATASET))
    def test_sessions_are_declared_in_recording_order(self, name: str) -> None:
        # every label starts with its index in time ('0train', '2imagery', '11', 3)
        indices = [int(re.match(r'\d+', str(s)).group()) for s in AutoDiscoveryRegistry().get(name, Category.DATASET).SESSIONS]
        assert indices == sorted(indices) and len(set(indices)) == len(indices), name

    @pytest.mark.parametrize('name', AutoDiscoveryRegistry().list(Category.DATASET))
    def test_moabb_task_duration_is_the_task_interval(self, name: str) -> None:
        cls = AutoDiscoveryRegistry().get(name, Category.DATASET)
        if not issubclass(cls, BaseMoabbDataset) or cls.TASK_DURATION is None:
            return
        start, stop = cls()._moabb_dataset.interval
        assert cls.TASK_DURATION == stop - start

    def test_get_data_rejects_trials_that_contradict_the_specs(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from src.datasets.dummy_dataset import DummySyntheticDataset
        ds = DummySyntheticDataset(n_times=64)
        monkeypatch.setattr(DummySyntheticDataset, 'n_times', property(lambda self: 63))
        with pytest.raises(RuntimeError, match=r'\(4, 64\), but its specs say \(4, 63\)'):
            ds.get_data()


class TestContract:
    def test_complete_class_is_accepted(self) -> None:
        assert _define().CHANNELS == {'eeg': ('C3', 'C4')}

    @pytest.mark.parametrize('fact', list(FACTS))
    def test_missing_fact_fails_at_definition(self, fact: str) -> None:
        with pytest.raises(TypeError, match=f'{fact} is not declared'):
            _define(**{fact: _MISSING})

    @pytest.mark.parametrize('fact, value', [
        ('SUBJECTS', ()), ('SUBJECTS', (1, 1)), ('SUBJECTS', [1, 2]), ('SUBJECTS', (0,)),
        ('SESSIONS', ['0']), ('NATIVE_SFREQ', 0), ('NATIVE_SFREQ', '250'),
        ('CHANNELS', {}), ('CHANNELS', {'eeg': ['C3']}), ('CHANNELS', {'eeg': ()}),
        ('CLASSES', ()), ('CLASSES', ('a', 'a')),
        ('TASK_DURATION', 0), ('TASK_DURATION', '4'), ('TASK_DURATION', True),
    ])
    def test_invalid_value_fails_at_definition(self, fact: str, value: Any) -> None:
        with pytest.raises(TypeError, match=f'{fact} must be'):
            _define(**{fact: value})

    def test_paradigm_is_checked_and_may_come_from_an_abstract_base(self) -> None:
        assert _define().PARADIGM is Paradigm.MI   # inherited from BaseMoabbMiDataset
        with pytest.raises(TypeError, match='PARADIGM must be a Paradigm'):
            _define(PARADIGM='MotorImagery')

    def test_synthetic_none_values(self) -> None:
        assert _define(SUBJECTS=None, NATIVE_SFREQ=None, TASK_DURATION=None).SUBJECTS is None

    def test_missing_abstract_member_fails_at_definition(self) -> None:
        class Base(BaseDataset, ABC):
            @abstractmethod
            def extra(self) -> None: ...
        with pytest.raises(TypeError, match='does not implement: .*extra'):
            _define(base=Base)

    def test_abstract_base_is_exempt_but_cannot_hold_facts(self) -> None:
        class Base(BaseMoabbMiDataset, ABC):
            pass
        with pytest.raises(TypeError, match='abstract base and must not define SUBJECTS'):
            class Leaky(BaseMoabbMiDataset, ABC):
                SUBJECTS = (1,)
        assert Base is not None

    def test_abstract_base_cannot_be_instantiated(self) -> None:
        # BaseMoabbMiDataset has no abstract member left: only the marker stops it.
        with pytest.raises(TypeError, match="Can't instantiate BaseMoabbMiDataset"):
            BaseMoabbMiDataset(moabb_dataset=None, subjects=[1], sessions=['0'], class_names=['a'],
                               resample=250, tmin=0, tmax=1, fmin=8, fmax=32)

    def test_unmarked_intermediate_base_is_treated_as_concrete(self) -> None:
        with pytest.raises(TypeError):
            class Unmarked(BaseMoabbMiDataset):
                pass

    def test_subclass_of_a_concrete_dataset_inherits_its_facts(self) -> None:
        from src.datasets.motor_imagery.bci_comp_iv_2a import BCICompIV2a

        class My2a(BCICompIV2a):
            pass
        assert My2a.SUBJECTS == BCICompIV2a.SUBJECTS

    def test_facts_are_readable_without_instantiating(self) -> None:
        from src.datasets.motor_imagery.bci_comp_iv_2a import BCICompIV2a
        assert BCICompIV2a.has_channel_type('eog') and not BCICompIV2a.has_channel_type('emg')
