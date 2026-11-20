# src/registry/object_builder.py
"""
ObjectBuilder — constructs arbitrary Python objects from nested dicts.

Philosophy:
  - No manual builders per class. Ever.
  - A dict describes what to build; the builder resolves class names and
    constructs recursively.
  - Runtime values (e.g. DataSpecs) are injected via a context dict and
    referenced in the input dict with the '$key' syntax, or computed from
    numeric ones with an '=...' expression ('=floor($sfreq * 0.1)').
  - Adding a new wrapper, encoder, or any class requires zero changes here.

Input format (the "spec dict"):
    {
        "ClassName": {           # top-level key = class name to instantiate
            "arg1": value,
            "arg2": "$specs",    # '$specs' -> resolved from context at build time
            "arg3": {
                "AnotherClass": {  # nested class — built recursively
                    "param": 1
                }
            }
        }
    }

Context:
    A flat dict of runtime values, e.g. {'specs': <DataSpecs instance>}.
    Any value starting with '$' in the spec is resolved from this dict.
    If the key is missing from context, raises immediately — no silent bugs.

Class resolution:
    A short class name is found by scanning sys.modules for any loaded module
    under 'src.' that defines it. This relies on the AutoDiscoveryRegistry
    having already imported the relevant modules (which it does during
    discover()). A qualified name ('torch.nn.Conv1d') is imported directly, from
    QUALIFIED_MODULES only.

References:
    '<Name>' or '<package.module.Name>' is the class or function itself, not
    an instance: LayerBlock(layer_cls='<Conv1d>') gets nn.Conv1d. A short name
    is looked up in the project ('src.*') and in SHORT_NAME_MODULES; it must
    be found in exactly one place.

Usage:
    builder = ObjectBuilder(context={'specs': specs})
    obj = builder.build(spec_dict)

    # e.g.
    spec = {
        'EncoderClassifierWrapper': {
            'encoder': {
                'CSPEncoder': {
                    'specs': '$specs',
                    'hparams': {
                        'CSPHParams': {
                            'n_components': 3
                        }
                    }
                }
            },
            'classifier': {
                'SVMClassifier': {}
            }
        }
    }
    wrapper = ObjectBuilder(context={'specs': specs}).build(spec)
"""

from __future__ import annotations

import importlib
import inspect
import re
import sys
from typing import Any, Dict, List, Optional, Tuple

from src.registry.expressions import evaluate, is_expression

# Modules searched for a short '<Name>' reference, after the project.
SHORT_NAME_MODULES: Tuple[str, ...] = ('torch.nn', 'torch.nn.init')

# The only modules a qualified name may come from, with their submodules, so a spec cannot
# reach anything else (subprocess, os, ...). Scripts under quick_tests run when imported and
# are left out too.
QUALIFIED_MODULES: Tuple[str, ...] = ('torch.nn', 'src')

_REFERENCE_RE = re.compile(r'<([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)>')


def is_object_reference(value: Any) -> bool:
    """True for '<Name>' / '<package.module.Name>': a class or function passed as itself."""
    return isinstance(value, str) and _REFERENCE_RE.fullmatch(value) is not None


def reference_name(value: str) -> str:
    """'<torch.nn.Conv1d>' -> 'torch.nn.Conv1d'."""
    return value[1:-1]


def is_class_name(name: Any) -> bool:
    """A class name as a spec key: 'Conv1d' or 'torch.nn.Conv1d' (last part capitalised)."""
    return isinstance(name, str) and name.rsplit('.', 1)[-1][:1].isupper()


def _in_qualified_modules(module_name: Any) -> bool:
    """True for a module in QUALIFIED_MODULES or below it, outside any quick_tests package."""
    return isinstance(module_name, str) and 'quick_tests' not in module_name.split('.') \
        and any(module_name == m or module_name.startswith(m + '.') for m in QUALIFIED_MODULES)


def _import_qualified(name: str) -> Any:
    """
    package.module.Attr -> the attribute: the longest module prefix is imported and the rest
    are its attributes. TypeError unless the name lies in QUALIFIED_MODULES, no attribute on
    the way is a module (one the module imported, like its os) and the result is defined in
    QUALIFIED_MODULES; nothing outside them is ever imported.
    """
    allowed = ', '.join(QUALIFIED_MODULES)
    if not _in_qualified_modules(name):
        raise TypeError(f'{name!r} is not allowed: a qualified name must lie in {allowed}, outside quick_tests.')
    parts = name.split('.')
    for i in range(len(parts), 0, -1):
        module_name = '.'.join(parts[:i])
        if not _in_qualified_modules(module_name):
            break
        try:
            obj: Any = importlib.import_module(module_name)
        except ModuleNotFoundError as e:
            if e.name and (module_name == e.name or module_name.startswith(e.name + '.')):
                continue    # no such module: the name may be an attribute of a shorter prefix
            raise TypeError(f'{name!r}: importing {module_name} failed: {e}') from e
        except Exception as e:  # noqa: BLE001 - any failure while the module imports
            raise TypeError(f'{name!r}: importing {module_name} failed: {e}') from e
        try:
            for attr in parts[i:]:
                obj = getattr(obj, attr)
                if inspect.ismodule(obj):
                    raise TypeError(f'{name!r} is not allowed: {attr} is a module {module_name} imports, '
                                    f'not one of its submodules.')
        except AttributeError:
            break
        if not inspect.ismodule(obj) and not _in_qualified_modules(getattr(obj, '__module__', None)):
            raise TypeError(f'{name!r} is not allowed: it is defined in {getattr(obj, "__module__", None)}, '
                            f'outside {allowed}.')
        return obj
    raise TypeError(f'{name!r} not found: no importable module defines it.')


_INDEX: Dict[str, Tuple[int, Dict[str, List[Tuple[str, Any]]]]] = {}


def _project_definitions(name: str, module_prefix: str) -> List[Tuple[str, Any]]:
    """(module, object) for every class or function named name defined (not re-exported) under module_prefix."""
    from src.registry.auto_discovery_registry import AutoDiscoveryRegistry
    AutoDiscoveryRegistry._ensure_discovered()
    n_modules = len(sys.modules)
    cached = _INDEX.get(module_prefix)
    if cached is None or cached[0] != n_modules:
        index: Dict[str, List[Tuple[str, Any]]] = {}
        for module_name, module in list(sys.modules.items()):
            if module is None or not module_name.startswith(module_prefix):
                continue
            for attr, obj in list(vars(module).items()):
                if (inspect.isclass(obj) or inspect.isfunction(obj)) and getattr(obj, '__module__', None) == module_name \
                        and getattr(obj, '__name__', None) == attr:
                    index.setdefault(attr, []).append((module_name, obj))
        cached = _INDEX[module_prefix] = (n_modules, index)
    return list(cached[1].get(name, []))


def _short_module_definitions(name: str) -> List[Tuple[str, Any]]:
    """(module, object) for name in SHORT_NAME_MODULES, defined there or below (not re-exported from elsewhere)."""
    found: List[Tuple[str, Any]] = []
    for module_name in SHORT_NAME_MODULES:
        obj = getattr(importlib.import_module(module_name), name, None)
        if obj is not None and callable(obj) and not inspect.ismodule(obj) \
                and str(getattr(obj, '__module__', '')).startswith(module_name):
            found.append((module_name, obj))
    return found


def resolve_reference(name: str, module_prefix: str = 'src.') -> Any:
    """
    The class or function a '<name>' reference stands for. A qualified name is
    imported; a short one must be defined in exactly one place among the project
    and SHORT_NAME_MODULES. TypeError otherwise.
    """
    if '.' in name:
        obj = _import_qualified(name)
        if not callable(obj) or inspect.ismodule(obj):
            raise TypeError(f'{name!r} is not a class or function.')
        return obj
    found: List[Tuple[str, Any]] = []
    for module_name, obj in _project_definitions(name, module_prefix) + _short_module_definitions(name):
        if all(obj is not other for _, other in found):
            found.append((module_name, obj))
    if not found:
        raise TypeError(f'{name!r} not found in the project or in {list(SHORT_NAME_MODULES)}.')
    if len(found) > 1:
        raise TypeError(f'Ambiguous name {name!r}: write one of ' + ', '.join(f'<{m}.{name}>' for m, _ in found) + '.')
    return found[0][1]


# ---------------------------------------------------------------------------
# Class resolver
# ---------------------------------------------------------------------------

def resolve_class(name: str, module_prefix: str = 'src.') -> type:
    """
    Find a class by name, searching only modules whose name starts with
    module_prefix.  Only counts modules that DEFINE the class (not re-exports).

    Raises TypeError if the name is not found or is ambiguous (defined in
    more than one module under the given prefix). A qualified name
    ('torch.nn.Conv1d') is imported directly instead.
    """
    if '.' in name:
        cls = _import_qualified(name)
        if not inspect.isclass(cls):
            raise TypeError(f'{name!r} is not a class.')
        return cls
    # Joblib/loky workers start in fresh Python interpreters: _project_definitions
    # imports all src.* framework modules before scanning sys.modules.
    matches = [(m, obj) for m, obj in _project_definitions(name, module_prefix) if inspect.isclass(obj)]

    if not matches:
        raise TypeError(
            f'Class {name!r} not found in any {module_prefix}* module.\n'
            f'Ensure AutoDiscoveryRegistry.discover() has been called, or that '
            f'the module containing {name!r} has been imported.'
        )
    if len(matches) > 1:
        locations = ', '.join(f'{m}.{name}' for m, _ in matches)
        raise TypeError(f'Ambiguous class name {name!r}: write its full name, one of {locations}.')
    return matches[0][1]


# ---------------------------------------------------------------------------
# Context resolution
# ---------------------------------------------------------------------------

def _resolve_value(value: Any, context: Dict[str, Any]) -> Any:
    """
    If value is a '$key' string, look it up in context.
    Raises immediately if the key is missing — no silent None returns.
    """
    if isinstance(value, str) and value.startswith('$'):
        key = value[1:]
        if key not in context:
            raise ValueError(
                f'${key} referenced in spec but not found in context.\n'
                f'Available context keys: {sorted(context.keys())}'
            )
        return context[key]
    return value


# ---------------------------------------------------------------------------
# Core builder
# ---------------------------------------------------------------------------

class ObjectBuilder:
    """
    Builds arbitrary Python objects from nested spec dicts.

    Parameters
    ----------
    context : dict
        Runtime values injectable via '$key' syntax in the spec.
        Example: {'specs': <DataSpecs instance>}
    module_prefix : str
        Only classes defined in modules whose name starts with this prefix
        are considered by the resolver.  Use a narrower prefix (e.g.
        'src.models.fragment.') when building from a scoped namespace to
        avoid ambiguity between classes that share a name across packages.
    """

    def __init__(
        self,
        context:       Optional[Dict[str, Any]] = None,
        module_prefix: str                       = 'src.',
    ) -> None:
        self.context:       Dict[str, Any] = context or {}
        self.module_prefix: str            = module_prefix

    def with_context(self, **kwargs: Any) -> 'ObjectBuilder':
        """Return a new builder with additional context values."""
        return ObjectBuilder(context={**self.context, **kwargs}, module_prefix=self.module_prefix)

    def build(self, spec: Any) -> Any:
        """
        Recursively build an object from a spec.

        Spec can be:
          - {'ClassName': {arg: value, ...}}  -> instantiate ClassName(**resolved_args)
          - '$key'                             -> resolve from context
          - '=expression'                      -> computed from the context ('=floor($sfreq * 0.1)')
          - '<Name>'                           -> the class or function itself (resolve_reference)
          - list                               -> build each element
          - scalar (int, float, str, bool, None) -> return as-is
        """
        # context reference
        if isinstance(spec, str) and spec.startswith('$'):
            return _resolve_value(spec, self.context)

        # expression over context variables
        if is_expression(spec):
            return evaluate(spec, self.context)

        # a class or function passed as itself
        if is_object_reference(spec):
            return resolve_reference(reference_name(spec), module_prefix=self.module_prefix)

        # class instantiation dict: exactly one key = class name
        if isinstance(spec, dict):
            if len(spec) == 1:
                class_name, raw_args = next(iter(spec.items()))
                # only treat as class instantiation if the key looks like a
                # class name (see is_class_name) and value is a dict or None
                if is_class_name(class_name) and (raw_args is None or isinstance(raw_args, dict)):
                    return self._build_instance(class_name, raw_args or {})

            # plain dict — resolve values recursively (not a class instantiation)
            return {k: self.build(v) for k, v in spec.items()}

        # list — build each element
        if isinstance(list, type) and isinstance(spec, list):
            return [self.build(item) for item in spec]

        # scalar — return as-is
        return spec

    def _build_instance(self, class_name: str, raw_args: Dict[str, Any]) -> Any:
        """Resolve class, resolve args recursively, instantiate."""
        cls = resolve_class(class_name, module_prefix=self.module_prefix)

        resolved: Dict[str, Any] = {}
        for key, value in raw_args.items():
            resolved[key] = self.build(value)

        try:
            return cls(**resolved)
        except TypeError as e:
            sig = inspect.signature(cls.__init__)
            raise TypeError(
                f'Failed to instantiate {class_name} with args {list(resolved.keys())}.\n'
                f'Expected signature: {sig}\n'
                f'Original error: {e}'
            ) from e
        
# ---------------------------------------------------------------------------
# Quick smoke test
# ---------------------------------------------------------------------------
 
if __name__ == '__main__':
    import sys
    from pathlib import Path
 
    # ensure project root is on sys.path
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
 
    # discover imports all src.* modules into sys.modules — required before build()
    from src.registry.auto_discovery_registry import AutoDiscoveryRegistry
    AutoDiscoveryRegistry.discover(project_root)
 
    from src.data.data_specs import DataSpecs
 
    specs = DataSpecs(n_channels=12, n_classes=5, n_times=100, sfreq=1000)
 
    spec = {
        'EncoderClassifierWrapper': {
            'encoder': {
                'CSPEncoder': {
                    'specs': '$specs',
                    'hparams': {
                        'CSPHParams': {
                            'n_components': 3,
                        }
                    }
                }
            },
            'classifier': {
                'SVMClassifier': {}
            }
        }
    }
 
    wrapper = ObjectBuilder(context={'specs': specs}).build(spec)
 
    print(f'Built:      {type(wrapper).__name__}')
    print(f'Encoder:    {type(wrapper.encoder).__name__}')
    print(f'Classifier: {type(wrapper.classifier).__name__}')
    print(f'HParams:    {wrapper.encoder.hparams}')