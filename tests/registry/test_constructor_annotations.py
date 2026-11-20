# tests/registry/test_constructor_annotations.py
"""
Every constructor parameter a YAML config can set has a type annotation that
is not Any: an unannotated parameter accepts any value in validation.

Covers the framework classes (src.* modules) of every registry category a
config can name, plus the HParams fields of encoders and nn models.
Evaluators are left out: their unannotated parameters are runtime data the
framework passes itself.
"""
import dataclasses
import inspect
import typing
from typing import Any, List

from src.registry.auto_discovery_registry import AutoDiscoveryRegistry, Category
from src.registry.object_checker import signature_info

AutoDiscoveryRegistry.discover()

CONFIGURABLE = (
    Category.DATASET, Category.ENCODER, Category.CLASSIFIER, Category.SELECTOR, Category.WRAPPER,
    Category.FUSION, Category.PREPROCESSOR, Category.AUGMENTATION, Category.FRAGMENT,
    Category.NN, Category.NN_ARCH,
)


def _untyped(hint: Any) -> bool:
    return hint is inspect.Parameter.empty or hint is Any


def test_constructor_params_are_typed() -> None:
    registry = AutoDiscoveryRegistry()
    missing: List[str] = []
    for category in CONFIGURABLE:
        for name in registry.list(category):
            cls = registry.get(name, category)
            if not cls.__module__.startswith('src.'):
                continue    # a third-party class imported by a framework module
            info = signature_info(cls)
            assert info is not None, f'{name}: constructor signature cannot be inspected'
            missing += [f'{category.value}: {name}.{p.name}' for p in info.params.values() if _untyped(p.hint)]
    assert missing == [], 'Untyped constructor parameters:\n' + '\n'.join(missing)


def test_hparams_fields_are_typed() -> None:
    registry = AutoDiscoveryRegistry()
    missing: List[str] = []
    for category in (Category.ENCODER, Category.NN):
        for name in registry.list(category):
            hparams = registry.get_hparams(name)
            if hparams is None:
                continue
            hints = typing.get_type_hints(hparams)
            missing += [f'{hparams.__name__}.{f.name}' for f in dataclasses.fields(hparams)
                        if f.init and _untyped(hints.get(f.name, inspect.Parameter.empty))]
    assert missing == [], 'Untyped HParams fields:\n' + '\n'.join(sorted(set(missing)))
