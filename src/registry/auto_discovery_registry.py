# src/registry/auto_discovery_registry.py
"""
AutoDiscoveryRegistry - resolves string names to real Python classes via auto-discovery.

Philosophy:
  - No manual registration maps to maintain.
  - Auto-discovery scans the src/ directory tree on first use,
    inspects each module, and registers any class that inherits from
    the known base classes of the framework.
  - Names are case-insensitive and underscore/hyphen-insensitive for convenience.
  - Manual register() is available for classes outside scanned paths.

Adding a new category requires ONE entry in _DISCOVERY_TARGETS inside discover().

Usage:
    registry = AutoDiscoveryRegistry()

    # generic — searches all categories
    cls = registry.get('CSPEncoder')

    # filtered by category
    cls = registry.get('CSPEncoder', Category.ENCODER)

    # list all encoders
    registry.list(Category.ENCODER)

    # inspect everything
    registry.print_all()
"""

from __future__ import annotations

from abc import ABC
import importlib
import importlib.util
import inspect
import sys
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Type
from torch import nn

from src.models.core.base_hparams import BaseHParams
from src.models.fragment.core import AutoBlock
from src.utils.generics import get_generic_arg

from src.datasets.core.base_dataset import BaseDataset
from src.models.core import BaseEncoder, BaseEncoderWrapper, BaseNN, IClassifier, IModel, IEncoder
from src.preprocessing.base_preprocessor import BasePreprocessor
from src.preprocessing.base_recording_step import BaseRecordingStep
from src.preprocessing.epoching import BaseEpoching
from src.augmentation.base import BaseAugmentation
from src.models.selectors.base_selector import BaseSelector
from src.models.feature_steps.base_feature_step import BaseFeatureStep
from src.models.search_splits.search_split import SearchSplit
from src.evaluation.evaluators.base import BaseEvaluator


# ---------------------------------------------------------------------------
# Category enum
# ---------------------------------------------------------------------------

class Category(str, Enum):
    DATASET        = 'datasets'
    ENCODER        = 'encoders'
    CLASSIFIER     = 'classifiers'
    NN             = 'nn'
    NN_ARCH        = 'nn_archs'
    PREPROCESSOR   = 'preprocessors'
    RECORDING_STEP = 'recording_steps'
    EPOCHING       = 'epochings'
    AUGMENTATION   = 'augmentations'
    WRAPPER        = 'wrappers'
    FUSION         = 'fusion'
    SELECTOR       = 'selectors'
    FEATURE_STEP   = 'feature_steps'
    SEARCH_SPLIT   = 'search_splits'
    FRAGMENT       = 'fragment'
    EVALUATOR      = 'evaluators'


# ---------------------------------------------------------------------------
# Normalisation helper
# ---------------------------------------------------------------------------

def _norm(name: str) -> str:
    """Lowercase, strip underscores and hyphens — for fuzzy lookup."""
    return name.lower().replace('_', '').replace('-', '')


# ---------------------------------------------------------------------------
# Module scanner
# ---------------------------------------------------------------------------

def _import_module_from_path(path: Path, project_root: Path) -> Optional[object]:
    try:
        relative    = path.relative_to(project_root)
        module_name = '.'.join(relative.with_suffix('').parts)
        if module_name in sys.modules:
            return sys.modules[module_name]
        spec = importlib.util.spec_from_file_location(module_name, path)
        if spec is None or spec.loader is None:
            return None
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)  # type: ignore[union-attr]
        return module
    except Exception as e:
        sys.modules.pop(module.__name__, None)
        if isinstance(e, ModuleNotFoundError):
            print(f'[registry] SKIP optional module {path}: {e}')
            return None
        raise Exception(f'[registry] FAILED to import {path}: {e}')


def _scan_directory(
    directory:    Path,
    project_root: Path,
    recursive:    bool = True,
    exclude_dirs: Optional[List[str]] = None,
) -> List[object]:
    exclude = set(exclude_dirs or ['__pycache__', 'quick_tests', 'tests'])

    # Pre-import the package normally (standard import machinery) so its
    # __init__.py, if any, runs to completion first. Without this, the
    # path-based exec below can insert a half-executed module into
    # sys.modules under its dotted name, and if THAT module's own imports
    # trigger the package's __init__.py (e.g. because a sibling module it
    # imports hasn't been scanned yet), __init__.py's relative import of
    # the still-executing module finds a name that doesn't exist yet -
    # ImportError, order-dependent on directory scan order vs __init__.py's
    # own import order. A clean upfront import avoids the whole class of bug.
    try:
        package_name = '.'.join(directory.relative_to(project_root).parts)
        importlib.import_module(package_name)
    except Exception:
        pass

    modules: List[object] = []
    pattern = '**/*.py' if recursive else '*.py'
    for path in sorted(directory.glob(pattern)):
        if path.name.startswith('_'):
            continue
        if any(part in exclude for part in path.parts):
            continue
        module = _import_module_from_path(path, project_root)
        if module is None:
            continue
        if module is not None:
            modules.append(module)
    return modules


def _collect_classes(
    modules:    List[object],
    base_class: type,
    exclude:    Optional[List[type]] = None,
) -> Dict[str, type]:
    exclude_set = set(exclude or [])
    exclude_set.add(base_class)
    found: Dict[str, type] = {}
    for module in modules:
        for name, obj in inspect.getmembers(module, inspect.isclass):
            if obj in exclude_set:
                continue
            if not issubclass(obj, base_class):
                continue
            # A library class a scanned module imports (e.g. torchaudio's Resample) is not a framework class.
            if not obj.__module__.startswith('src.'):
                continue
            # ABC listed directly in the bases marks an abstract base, even one with
            # no abstract member left (see BaseDataset): never a registrable class.
            if inspect.isabstract(obj) or ABC in obj.__bases__:
                continue
            found[name] = obj
    return found


# ---------------------------------------------------------------------------
# HParams resolution
# ---------------------------------------------------------------------------

def find_hparams_for_class(cls: type) -> type:
    """
    Extract the HParams class from the generic declaration.
    e.g. BaseEncoder[CSPHParams] or BaseNN[EEGEncoderHParams].
    Raises TypeError if the pattern is not followed.
    """
    try:
        hp = get_generic_arg(cls, 0)
    except TypeError:
        raise TypeError(
            f'{cls.__name__} does not follow the required pattern: '
            f'class {cls.__name__}(SomeBase[YourHParams]). '
            f'Declare the HParams as a generic argument.'
        )
    if not inspect.isclass(hp) or not issubclass(hp, BaseHParams):
        raise TypeError(
            f'{cls.__name__}: generic argument {hp!r} is not a subclass of BaseHParams.'
        )
    return hp


def _try_find_hparams(cls: type) -> Optional[type]:
    """find_hparams_for_class but returns None instead of raising."""
    try:
        return find_hparams_for_class(cls)
    except TypeError:
        return None


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

# Internal entry: (class, category)
_Entry = Tuple[type, Category]


class AutoDiscoveryRegistry:
    """
    Auto-discovering registry that maps string names to real Python classes.

    A single _classes dict stores every discovered class alongside its Category.
    Use get(name) to search all categories, or get(name, category) to filter.
    Use list(category) to list all classes in a category.

    Adding a new category: one entry in _DISCOVERY_TARGETS inside discover().
    Adding a new typed convenience method: not needed — use get/list with Category.
    """

    _classes:    Dict[str, _Entry]            = {}   # name -> (class, Category)
    _hparams:    Dict[str, Optional[type]]    = {}   # name -> HParams class
    _discovered: bool                         = False

    # ── discovery ────────────────────────────────────────────────────────────

    @classmethod
    def discover(cls, project_root: Optional[Path] = None) -> None:
        """
        Scan src/ and register all framework classes.

        To add a new category: append ONE tuple to _DISCOVERY_TARGETS.
        Format: (path_relative_to_src, base_class, recursive, Category)
        """
        root = cls._find_project_root(project_root)
        src  = root / 'src'

        # ── DISCOVERY TARGETS ────────────────────────────────────────────────
        # To add a new category: append ONE tuple. Nothing else changes.
        # (path, base_class, recursive, Category)
        _DISCOVERY_TARGETS: List[Tuple[str, type, bool, Category]] = [
            ('datasets',                  BaseDataset,        True,  Category.DATASET),
            ('models/encoders',           BaseEncoder,        False, Category.ENCODER),
            ('models/classifiers',        IClassifier,        False, Category.CLASSIFIER),
            ('preprocessing',             BaseRecordingStep,  False, Category.RECORDING_STEP),
            ('preprocessing',             BaseEpoching,       False, Category.EPOCHING),
            ('preprocessing/transforms',  BasePreprocessor,   False, Category.PREPROCESSOR),
            ('augmentation',              BaseAugmentation,   False, Category.AUGMENTATION),
            ('models/nn/architectures',   nn.Module,          False, Category.NN_ARCH),
            ('models',                    BaseNN,             False, Category.NN),
            ('models/fragment',           BaseNN,             False, Category.NN),
            ('models/wrappers',           IEncoder,           False, Category.WRAPPER),
            ('models/fusion',             IModel,             False, Category.FUSION),
            ('models/selectors',          BaseSelector,       False, Category.SELECTOR),
            ('models/feature_steps',      BaseFeatureStep,    False, Category.FEATURE_STEP),
            ('models/search_splits',      SearchSplit,        False, Category.SEARCH_SPLIT),
            ('models/fragment/blocks',    AutoBlock,          True,  Category.FRAGMENT),
            ('evaluation/evaluators',     BaseEvaluator,      False, Category.EVALUATOR),
        ]
        # ─────────────────────────────────────────────────────────────────────

        for rel_path, base_cls, recursive, category in _DISCOVERY_TARGETS:
            directory = src / rel_path
            if not directory.exists():
                continue

            exclude = [BaseNN] if base_cls is nn.Module else None
            modules = _scan_directory(directory, root, recursive=recursive)
            found   = _collect_classes(modules, base_cls, exclude=exclude)

            for name, klass in found.items():
                cls._classes[name] = (klass, category)

            # resolve HParams for encoders and nn models
            if base_cls in (BaseEncoder, BaseNN):
                for name, klass in found.items():
                    cls._hparams[name] = _try_find_hparams(klass)

        cls._discovered = True

    @classmethod
    def _ensure_discovered(cls) -> None:
        if not cls._discovered:
            cls.discover()

    @classmethod
    def _find_project_root(cls, hint: Optional[Path]) -> Path:
        if hint is not None:
            return hint
        for parent in Path(__file__).resolve().parents:
            if (parent / 'src').is_dir():
                return parent
        return Path.cwd()

    # ── lookup ────────────────────────────────────────────────────────────────

    def get(self, name: str, category: Optional[Category] = None) -> type:
        """
        Find a class by name, optionally filtered by category.
        Raises KeyError with available names if not found.
        """
        self._ensure_discovered()
        # exact match
        if name in self._classes:
            klass, cat = self._classes[name]
            if category is None or cat == category:
                return klass
        # normalised match
        norm = _norm(name)
        for k, (klass, cat) in self._classes.items():
            if _norm(k) == norm and (category is None or cat == category):
                return klass
        # build helpful error
        if category is not None:
            available = self.list(category)
            raise KeyError(
                f'{category.value.rstrip("s").capitalize()} {name!r} not found.\n'
                f'Available ({len(available)}): {available}'
            )
        available = sorted(self._classes.keys())
        raise KeyError(
            f'Class {name!r} not found in registry.\n'
            f'Available ({len(available)}): {available}'
        )

    def list(self, category: Optional[Category] = None) -> List[str]:
        """List all class names, optionally filtered by category."""
        self._ensure_discovered()
        if category is None:
            return sorted(self._classes.keys())
        return sorted(name for name, (_, cat) in self._classes.items() if cat == category)

    def get_hparams(self, name: str) -> Optional[Type[BaseHParams]]:
        """Returns the HParams class for any encoder or nn model. None if not found."""
        self._ensure_discovered()
        if name in self._hparams:
            return self._hparams[name]
        norm = _norm(name)
        for k, v in self._hparams.items():
            if _norm(k) == norm:
                return v
        return None

    # ── type detection ────────────────────────────────────────────────────────

    def is_category(self, name: str, category: Category) -> bool:
        self._ensure_discovered()
        norm = _norm(name)
        return any(
            _norm(k) == norm and cat == category
            for k, (_, cat) in self._classes.items()
        )

    def is_nn(self, name: str) -> bool:
        return self.is_category(name, Category.NN)

    def is_nn_arch(self, name: str) -> bool:
        return self.is_category(name, Category.NN_ARCH)

    def is_encoder(self, name: str) -> bool:
        return self.is_category(name, Category.ENCODER)

    # ── backwards compatibility aliases ───────────────────────────────────────
    # These exist so existing call sites (yaml_loader, benchmark scripts, etc.)
    # don't need to be updated. New code should use get(name, Category.X) directly.

    def get_dataset_class(self, name: str) -> type[BaseDataset]:
        return self.get(name, Category.DATASET)

    def get_encoder_class(self, name: str) -> type[BaseEncoder]:
        return self.get(name, Category.ENCODER)

    def get_classifier_class(self, name: str) -> type[IClassifier]:
        return self.get(name, Category.CLASSIFIER)

    def get_nn_arch_class(self, name: str) -> type:
        return self.get(name, Category.NN_ARCH)

    def get_nn_class(self, name: str) -> type:
        return self.get(name, Category.NN)

    def get_preprocessor_class(self, name: str) -> type:
        return self.get(name, Category.PREPROCESSOR)

    def get_augmentation_class(self, name: str) -> type:
        return self.get(name, Category.AUGMENTATION)

    def get_wrapper_class(self, name: str) -> type:
        return self.get(name, Category.WRAPPER)

    def get_fusion_class(self, name: str) -> type:
        return self.get(name, Category.FUSION)

    def get_selector_class(self, name: str) -> type:
        return self.get(name, Category.SELECTOR)

    def get_hparams_class(self, name: str) -> Optional[Type[BaseHParams]]:
        return self.get_hparams(name)

    def get_nn_hparams_class(self, name: str) -> Optional[Type[BaseHParams]]:
        return self.get_hparams(name)

    def list_datasets(self) -> List[str]:      return self.list(Category.DATASET)
    def list_encoders(self) -> List[str]:      return self.list(Category.ENCODER)
    def list_classifiers(self) -> List[str]:   return self.list(Category.CLASSIFIER)
    def list_nn(self) -> List[str]:            return self.list(Category.NN)
    def list_nn_archs(self) -> List[str]:      return self.list(Category.NN_ARCH)
    def list_preprocessors(self) -> List[str]:  return self.list(Category.PREPROCESSOR)
    def list_augmentations(self) -> List[str]:  return self.list(Category.AUGMENTATION)
    def list_wrappers(self) -> List[str]:        return self.list(Category.WRAPPER)
    def list_fusion(self) -> List[str]:        return self.list(Category.FUSION)
    def list_selectors(self) -> List[str]:     return self.list(Category.SELECTOR)

    # ── manual registration ───────────────────────────────────────────────────

    @classmethod
    def register(cls, name: str, klass: type, category: Category) -> None:
        """Register any class manually (for classes outside scanned paths)."""
        cls._classes[name] = (klass, category)
        if category in (Category.ENCODER, Category.NN):
            cls._hparams[name] = _try_find_hparams(klass)

    # Typed aliases for manual registration — kept for convenience
    @classmethod
    def register_dataset(cls, name: str, klass: type) -> None:
        cls.register(name, klass, Category.DATASET)

    @classmethod
    def register_encoder(cls, name: str, klass: type) -> None:
        cls.register(name, klass, Category.ENCODER)

    @classmethod
    def register_classifier(cls, name: str, klass: type) -> None:
        cls.register(name, klass, Category.CLASSIFIER)

    @classmethod
    def register_nn(cls, name: str, klass: type) -> None:
        cls.register(name, klass, Category.NN)

    @classmethod
    def register_nn_arch(
        cls,
        name:          str,
        arch_class:    type,
        hparams_class: Optional[type] = None,
    ) -> None:
        cls.register(name, arch_class, Category.NN_ARCH)
        cls._hparams[name] = hparams_class or _try_find_hparams(arch_class)

    @classmethod
    def register_preprocessor(cls, name: str, klass: type) -> None:
        cls.register(name, klass, Category.PREPROCESSOR)

    @classmethod
    def register_augmentation(cls, name: str, klass: type) -> None:
        cls.register(name, klass, Category.AUGMENTATION)

    @classmethod
    def register_wrapper(cls, name: str, klass: type) -> None:
        cls.register(name, klass, Category.WRAPPER)

    @classmethod
    def register_fusion(cls, name: str, klass: type) -> None:
        cls.register(name, klass, Category.FUSION)

    @classmethod
    def register_selector(cls, name: str, klass: type) -> None:
        cls.register(name, klass, Category.SELECTOR)

    # ── debug ─────────────────────────────────────────────────────────────────

    def print_all(self) -> None:
        self._ensure_discovered()
        print('=== Registry (auto-discovered) ===')
        for category in Category:
            names = self.list(category)
            print(f'\n{category.value.capitalize()} ({len(names)}):')
            for name in names:
                klass, _ = self._classes[name]
                module   = getattr(klass, '__module__', '?')
                print(f'  {name:<50} [{module}]')

        print(f'\nHParams ({len(self._hparams)}):')
        for name, hp_cls in sorted(self._hparams.items()):
            hp_name = hp_cls.__name__ if hp_cls else 'None'
            print(f'  {name:<50} -> {hp_name}')


if __name__ == '__main__':
    from pathlib import Path

    registry = AutoDiscoveryRegistry()
    registry.discover(Path.cwd())

    print('\n========== DETAILED PRINT ==========\n')
    registry.print_all()