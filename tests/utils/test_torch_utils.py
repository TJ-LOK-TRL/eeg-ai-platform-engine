# tests/utils/test_torch_utils.py
"""
Tests for resolve_device / cpu_only (src/utils/torch_utils.py): the device
each class resolves, and that every class taking a device stays on CPU inside
cpu_only() even when a GPU is reported (no GPU is used: availability is faked).
"""
import threading
from typing import List

import pytest
import torch

from src.registry.auto_discovery_registry import AutoDiscoveryRegistry
from src.registry.object_checker import signature_info
from src.utils.torch_utils import cpu_only, resolve_device


@pytest.fixture
def gpu_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)


class TestResolveDevice:
    def test_default_follows_availability(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
        assert resolve_device() == 'cpu'
        monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
        assert resolve_device() == 'cuda'

    def test_explicit_device_wins_outside_cpu_only(self, gpu_reported: None) -> None:
        assert resolve_device('cpu') == 'cpu'
        assert resolve_device('cuda:1') == 'cuda:1'

    def test_cpu_only_overrides_everything(self, gpu_reported: None) -> None:
        with cpu_only():
            assert resolve_device() == 'cpu'
            assert resolve_device('cuda') == 'cpu'
        assert resolve_device() == 'cuda'

    def test_cpu_only_is_restored_after_an_error(self, gpu_reported: None) -> None:
        with pytest.raises(RuntimeError):
            with cpu_only():
                raise RuntimeError('boom')
        assert resolve_device() == 'cuda'

    def test_cpu_only_does_not_leak_into_other_threads(self, gpu_reported: None) -> None:
        seen: List[str] = []
        with cpu_only():
            thread = threading.Thread(target=lambda: seen.append(resolve_device()))
            thread.start()
            thread.join()
        assert seen == ['cuda']


def test_every_class_with_a_device_parameter_resolves_it() -> None:
    """A class that picks its own device must take it through resolve_device, so cpu_only() reaches it."""
    import inspect
    AutoDiscoveryRegistry.discover()
    for name, (cls, _) in AutoDiscoveryRegistry._classes.items():
        info = signature_info(cls)
        if not cls.__module__.startswith('src.') or info is None or 'device' not in info.params:
            continue
        source = inspect.getsource(cls.__init__)
        assert 'resolve_device(device)' in source, f'{name}.__init__ does not resolve its device with resolve_device'
