# src/registry/object_checker.py
"""
ObjectChecker: the static counterpart of ObjectBuilder.

ObjectBuilder turns a spec dict into objects and raises on the first problem.
ObjectChecker walks the same spec dicts with the same rules (a single-key dict
whose key is a class name is a class instantiation, a '$key' string is a
context reference, '<Name>' is a class or function passed as itself) but
never instantiates anything. Instead of
raising, it collects every problem it finds, each tagged with the path of the
YAML key it came from.

Checks:
  - the class exists, resolved with ObjectBuilder's own resolver, so the
    checker and the builder can never disagree on what a valid name is
  - optionally, the class belongs to one of the allowed registry categories
  - every argument is accepted by the constructor          (unknown_param)
  - every required argument is present                     (missing_param)
  - basic types match the constructor annotations          (invalid_type)
  - Literal values and '$key' references are valid         (invalid_value)
  - '<Name>' references resolve                            (unknown_class)
    and fit the parameter (Type[X]: a subclass of X; Callable: callable;
    a plain class annotation wants an instance, not the class)

Type checking is deliberately lenient: only plain annotations (bool, int,
float, str, None, Optional/Union, Literal, sequences, dicts) are checked.
Anything else (numpy arrays, callables, framework classes) is accepted
as-is, so the checker never reports a false error for a YAML that builds.

Paths use the YAML's own keys joined with '.', list indices as [i]:
    'preprocessing.global[0].BandpassFilter.l_freq'

Usage:
    issues  = IssueCollector()
    checker = ObjectChecker(issues, context_keys={'specs'})
    checker.check(spec, path='models[0]')
    report  = issues.report()
    report.ok, report.to_dict()
"""
from __future__ import annotations

import collections.abc
import difflib
import importlib
import inspect
import sys
import types
import typing
from dataclasses import dataclass, field
from typing import (
    Any,
    Callable,
    Dict,
    FrozenSet,
    Iterable,
    List,
    Literal,
    Optional,
    Sequence,
    Tuple,
    Union,
)

from src.registry.auto_discovery_registry import AutoDiscoveryRegistry, Category
from src.registry.expressions import expression_problem, is_expression
from src.registry.spec_check import SpecCheck
from src.registry.object_builder import (
    SHORT_NAME_MODULES,
    is_class_name,
    is_object_reference,
    reference_name,
    resolve_class,
    resolve_reference,
)

Severity = Literal['error', 'warning']

# Stable ids the web interface depends on. Add new codes, never rename.
IssueCode = Literal[
    'missing_section',   # a required top-level section is absent
    'unknown_section',   # a top-level key the loader does not know
    'unknown_class',     # class name not found, ambiguous, or wrong kind here
    'unknown_param',     # argument the constructor does not accept
    'missing_param',     # required constructor argument absent
    'invalid_type',      # value of the wrong basic type / wrong YAML shape
    'invalid_value',     # right type, invalid value (Literal, range, $var)
    'shape_mismatch',    # architecture does not fit the data shapes
]


# ---------------------------------------------------------------------------
# Issues and reports
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ValidationIssue:
    """One problem found in a config, located by its YAML path."""

    path:     str
    message:  str
    severity: Severity
    code:     IssueCode

    def to_dict(self) -> Dict[str, str]:
        return {
            'path':     self.path,
            'message':  self.message,
            'severity': self.severity,
            'code':     self.code,
        }


@dataclass(frozen=True)
class ValidationReport:
    """Every issue found in a config. ok is True when none is an error."""

    issues: List[ValidationIssue] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    @property
    def errors(self) -> List[ValidationIssue]:
        return [i for i in self.issues if i.severity == 'error']

    @property
    def warnings(self) -> List[ValidationIssue]:
        return [i for i in self.issues if i.severity == 'warning']

    def to_dict(self) -> Dict[str, Any]:
        return {'ok': self.ok, 'issues': [i.to_dict() for i in self.issues]}

    def format(self, severity: Optional[Severity] = None) -> str:
        """One line per issue: '  * path: message [code]'."""
        selected = [i for i in self.issues if severity is None or i.severity == severity]
        return '\n'.join(f'  * {i.path or "<root>"}: {i.message} [{i.code}]' for i in selected)

    def raise_if_errors(self, title: str) -> None:
        """Raise ConfigValidationError listing every error, if there is any."""
        if not self.ok:
            raise ConfigValidationError(title, self)


class ConfigValidationError(ValueError):
    """Raised by the YAML loaders when a config has errors. Carries the full report."""

    def __init__(self, title: str, report: ValidationReport) -> None:
        self.report: ValidationReport = report
        super().__init__(f'{title}:\n{report.format("error")}')


class IssueCollector:
    """Mutable accumulator the checkers append to; report() freezes it."""

    def __init__(self) -> None:
        self.issues: List[ValidationIssue] = []

    def error(self, path: str, code: IssueCode, message: str) -> None:
        self.issues.append(ValidationIssue(path=path, message=message, severity='error', code=code))

    def warning(self, path: str, code: IssueCode, message: str) -> None:
        self.issues.append(ValidationIssue(path=path, message=message, severity='warning', code=code))

    @property
    def has_errors(self) -> bool:
        return any(i.severity == 'error' for i in self.issues)

    def report(self) -> ValidationReport:
        return ValidationReport(issues=list(self.issues))


# ---------------------------------------------------------------------------
# Small helpers shared by the YAML loaders
# ---------------------------------------------------------------------------

def join_path(base: str, key: Union[str, int]) -> str:
    """join_path('a', 'b') -> 'a.b'; join_path('a', 2) -> 'a[2]'; join_path('', 'b') -> 'b'."""
    if isinstance(key, int):
        return f'{base}[{key}]'
    return f'{base}.{key}' if base else str(key)


def is_reference(value: Any) -> bool:
    """True for a '$key' context reference, resolved by ObjectBuilder at build time."""
    return isinstance(value, str) and value.startswith('$')


def is_class_spec(value: Any) -> bool:
    """True when ObjectBuilder.build() would treat value as a class instantiation."""
    if not isinstance(value, dict) or len(value) != 1:
        return False
    key, args = next(iter(value.items()))
    return is_class_name(key) and (args is None or isinstance(args, dict))


def spec_shape(value: Any) -> str:
    """How a value that should be {ClassName: {params}} actually looks, for error messages."""
    if isinstance(value, dict):
        if len(value) == 1:
            key, args = next(iter(value.items()))
            if is_class_name(key):
                return f'{key} with parameters given as {yaml_type_name(args)}'
        return f'a mapping with keys {list(value)}'
    return yaml_type_name(value)


def did_you_mean(name: str, candidates: Iterable[str]) -> str:
    """' Did you mean 'x'?' for the closest candidate, or '' when nothing is close."""
    matches = difflib.get_close_matches(str(name), list(candidates), n=1, cutoff=0.6)
    return f' Did you mean {matches[0]!r}?' if matches else ''


def yaml_type_name(value: Any) -> str:
    if value is None:
        return 'null'
    if isinstance(value, bool):
        return 'boolean'
    if isinstance(value, int):
        return 'integer'
    if isinstance(value, float):
        return 'number'
    if isinstance(value, str):
        return 'string'
    if isinstance(value, (list, tuple)):
        return 'list'
    if isinstance(value, dict):
        return 'mapping'
    return type(value).__name__


def short_repr(value: Any, limit: int = 60) -> str:
    text = repr(value)
    return text if len(text) <= limit else text[:limit - 3] + '...'


# ---------------------------------------------------------------------------
# Constructor signatures
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ParamInfo:
    name:     str
    required: bool
    hint:     Any         # resolved annotation, or inspect.Parameter.empty


@dataclass(frozen=True)
class SignatureInfo:
    params:             Dict[str, ParamInfo]
    accepts_var_kwargs: bool


def _resolve_hints(func: Callable[..., Any]) -> Dict[str, Any]:
    """Type hints of func, resolving string annotations where possible."""
    try:
        return typing.get_type_hints(func, include_extras=True)
    except Exception:
        pass
    # Some annotations only exist under TYPE_CHECKING: resolve one by one and
    # leave the unresolvable ones out (they are simply not type-checked).
    module   = sys.modules.get(getattr(func, '__module__', ''), None)
    globalns = dict(vars(typing))
    globalns.update(vars(module) if module else {})
    hints: Dict[str, Any] = {}
    for name, ann in getattr(func, '__annotations__', {}).items():
        if isinstance(ann, str):
            try:
                ann = eval(ann, globalns)  # noqa: S307 - annotation strings from framework code
            except Exception:
                continue
        hints[name] = ann
    return hints


def signature_info(target: Union[type, Callable[..., Any]]) -> Optional[SignatureInfo]:
    """
    Parameters accepted by a class constructor (or a plain callable).

    Returns None when the signature cannot be inspected; callers then skip
    parameter checks for that target.
    """
    if inspect.isclass(target):
        if target.__init__ is object.__init__ and target.__new__ is object.__new__:
            return SignatureInfo(params={}, accepts_var_kwargs=False)
        func: Callable[..., Any] = target.__init__
    else:
        func = target
    try:
        sig = inspect.signature(target)
    except (TypeError, ValueError):
        return None

    hints   = _resolve_hints(func)
    if inspect.isclass(target):
        # a dataclass __init__ resolves its annotations in the subclass's module, where an inherited
        # field's type may not be imported; the class's own hints resolve each in its declaring module
        try:
            hints = {**typing.get_type_hints(target, include_extras=True), **hints}
        except Exception:
            pass
    params: Dict[str, ParamInfo] = {}
    var_kw  = False
    for p in sig.parameters.values():
        if p.kind is inspect.Parameter.VAR_KEYWORD:
            var_kw = True
            continue
        if p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.POSITIONAL_ONLY):
            continue
        params[p.name] = ParamInfo(
            name=     p.name,
            required= p.default is inspect.Parameter.empty,
            hint=     hints.get(p.name, inspect.Parameter.empty),
        )
    return SignatureInfo(params=params, accepts_var_kwargs=var_kw)


# ---------------------------------------------------------------------------
# Lenient type checking
# ---------------------------------------------------------------------------

_SEQUENCE_ORIGINS: Tuple[Any, ...] = (
    list, tuple, set, frozenset,
    collections.abc.Sequence, collections.abc.MutableSequence,
    collections.abc.Collection, collections.abc.Iterable,
)
_MAPPING_ORIGINS: Tuple[Any, ...] = (dict, collections.abc.Mapping, collections.abc.MutableMapping)

# (path suffix, code, expected description, offending value)
TypeProblem = Tuple[str, IssueCode, str, Any]
# Class name -> the class it resolves to, or None when it does not resolve.
ClassResolver = Callable[[str], Optional[type]]


def _hint_name(hint: Any) -> str:
    if hint is type(None):
        return 'null'
    if isinstance(hint, type):
        return {'bool': 'boolean', 'int': 'integer', 'float': 'number', 'str': 'string'}.get(hint.__name__, hint.__name__)
    return str(hint).replace('typing.', '')


def type_problem(value: Any, hint: Any, resolve: Optional[ClassResolver] = None) -> Optional[TypeProblem]:
    """
    Check value against an annotation. Returns None when the value fits or
    when the annotation is too complex to judge; otherwise a
    (path suffix, code, expected, offending value) tuple,
    e.g. ('[2]', 'invalid_type', 'integer', 'abc').

    A {ClassName: {params}} value is judged by the class it builds, found
    with resolve; without resolve, or when the name does not resolve, it
    is not judged here.
    """
    if typing.get_origin(hint) is typing.Annotated:
        return type_problem(value, typing.get_args(hint)[0], resolve)
    if hint is inspect.Parameter.empty or hint is Any or isinstance(hint, (str, typing.TypeVar)):
        return None
    if is_reference(value) or is_expression(value):
        return None    # resolved from the context at build time
    if is_class_spec(value):
        return _class_problem(value, hint, resolve)
    if is_object_reference(value):
        return _reference_problem(value, hint)

    origin = typing.get_origin(hint)
    args   = typing.get_args(hint)

    if hint is type or origin is type:
        return ('', 'invalid_type', 'a class reference <Name>', value)
    if origin is collections.abc.Callable or hint is collections.abc.Callable:
        return ('', 'invalid_type', 'a function reference <name>', value)

    if hint is type(None):
        return None if value is None else ('', 'invalid_type', 'null', value)

    if origin is Union or (hasattr(types, 'UnionType') and isinstance(hint, types.UnionType)):
        problems = [type_problem(value, a, resolve) for a in args]
        if any(p is None for p in problems):
            return None
        # A member that accepted the value's shape and failed inside it (e.g. a list
        # for Optional[Sequence[Literal[...]]]) says more than the top-level mismatch.
        interior = [p for p in problems if p[0]]
        if interior:
            return interior[0]
        literal_values = [v for a in args if typing.get_origin(a) is Literal for v in typing.get_args(a)]
        if literal_values and not isinstance(value, (list, tuple, dict)):
            return ('', 'invalid_value', f'one of {literal_values}', value)
        return ('', 'invalid_type', ' or '.join(_hint_name(a) for a in args), value)

    if origin is Literal:
        return None if value in args else ('', 'invalid_value', f'one of {list(args)}', value)

    if hint is bool:
        return None if isinstance(value, bool) else ('', 'invalid_type', 'boolean', value)
    if hint is int:
        return None if isinstance(value, int) and not isinstance(value, bool) else ('', 'invalid_type', 'integer', value)
    if hint is float:
        return None if isinstance(value, (int, float)) and not isinstance(value, bool) else ('', 'invalid_type', 'number', value)
    if hint is str:
        return None if isinstance(value, str) else ('', 'invalid_type', 'string', value)

    if origin in _SEQUENCE_ORIGINS or hint in (list, tuple, set, frozenset):
        if not isinstance(value, (list, tuple)):
            return ('', 'invalid_type', 'list', value)
        if origin is tuple and args and not (len(args) == 2 and args[1] is Ellipsis):
            if len(value) != len(args):
                return ('', 'invalid_type', f'list of {len(args)} items', value)
            element_hints: List[Any] = list(args)
        elif args:
            element_hints = [args[0]] * len(value)
        else:
            return None
        for i, (item, item_hint) in enumerate(zip(value, element_hints)):
            problem = type_problem(item, item_hint, resolve)
            if problem is not None:
                return (f'[{i}]{problem[0]}', problem[1], problem[2], problem[3])
        return None

    if origin in _MAPPING_ORIGINS or hint is dict:
        return None if isinstance(value, dict) else ('', 'invalid_type', 'mapping', value)

    return None


def _spec_checks(value: Any, hint: Any) -> List[SpecCheck]:
    """The SpecChecks of hint that apply to value: Annotated at the top, or a Union member (not for None)."""
    if typing.get_origin(hint) is typing.Annotated:
        return [m for m in typing.get_args(hint)[1:] if isinstance(m, SpecCheck)]
    origin = typing.get_origin(hint)
    if value is not None and (origin is Union or (hasattr(types, 'UnionType') and isinstance(hint, types.UnionType))):
        return [c for member in typing.get_args(hint) for c in _spec_checks(value, member)]
    return []


def _reference_problem(value: str, hint: Any) -> Optional[TypeProblem]:
    """Problem when the class or function a '<Name>' value stands for does not fit hint."""
    try:
        obj = resolve_reference(reference_name(value))
    except TypeError:
        return None    # reported where the walk meets it
    return _referenced_problem(obj, value, hint)


def _referenced_problem(obj: Any, value: str, hint: Any) -> Optional[TypeProblem]:
    if typing.get_origin(hint) is typing.Annotated:
        return _referenced_problem(obj, value, typing.get_args(hint)[0])
    origin = typing.get_origin(hint)
    if origin is Union or (hasattr(types, 'UnionType') and isinstance(hint, types.UnionType)):
        members = typing.get_args(hint)
        if any(_referenced_problem(obj, value, a) is None for a in members):
            return None
        return ('', 'invalid_type', ' or '.join(_hint_name(a) for a in members), value)
    if hint is type or origin is type:
        bases = typing.get_args(hint)
        if not inspect.isclass(obj):
            return ('', 'invalid_type', 'a class', value)
        base = bases[0] if bases else object
        try:
            return None if not inspect.isclass(base) or issubclass(obj, base) else ('', 'invalid_type', f'a subclass of {base.__name__}', value)
        except TypeError:
            return None
    if origin is collections.abc.Callable or hint is collections.abc.Callable:
        return None if callable(obj) else ('', 'invalid_type', 'a callable', value)
    if origin is Literal or hint in (bool, int, float, str, type(None)) or origin in _SEQUENCE_ORIGINS + _MAPPING_ORIGINS:
        return ('', 'invalid_type', _hint_name(hint), value)
    target = hint if origin is None else origin
    if inspect.isclass(target) and target is not object:
        write = f' (an instance: write {{{reference_name(value)}: {{...}}}})' if inspect.isclass(obj) else ' (an instance)'
        return ('', 'invalid_type', f'{_hint_name(target)}{write}', value)
    return None


def _class_problem(value: Dict[str, Any], hint: Any, resolve: Optional[ClassResolver]) -> Optional[TypeProblem]:
    """Problem when the instance a {ClassName: {params}} value builds does not fit hint."""
    if typing.get_origin(hint) is typing.Annotated:
        return _class_problem(value, typing.get_args(hint)[0], resolve)
    if resolve is None or hint is inspect.Parameter.empty or hint is Any or isinstance(hint, (str, typing.TypeVar)):
        return None
    cls = resolve(next(iter(value)))
    if cls is None:
        return None
    origin = typing.get_origin(hint)
    if origin is Union or (hasattr(types, 'UnionType') and isinstance(hint, types.UnionType)):
        members = typing.get_args(hint)
        if any(_class_problem(value, a, resolve) is None for a in members):
            return None
        return ('', 'unknown_class', ' or '.join(_hint_name(a) for a in members if a is not type(None)), value)
    if origin is Literal:
        return ('', 'unknown_class', f'one of {list(typing.get_args(hint))}', value)
    target = hint if origin is None else origin
    if target is type or not inspect.isclass(target):
        return None    # a class object itself (Type[X]) or a form that cannot be judged
    try:
        fits = issubclass(cls, target)
    except TypeError:
        return None    # e.g. a Protocol without runtime support
    return None if fits else ('', 'unknown_class', _hint_name(target), value)


# ---------------------------------------------------------------------------
# ObjectChecker
# ---------------------------------------------------------------------------

class ObjectChecker:
    """
    Static counterpart of ObjectBuilder: walks a spec, reports issues.

    Parameters
    ----------
    issues        : collector every problem is appended to
    context_keys  : names allowed in '$key' references (and '=...' expressions) at this place
    module_prefix : same meaning as in ObjectBuilder (class search scope)
    expressions   : True where ObjectBuilder builds the spec, so '=...' expressions are evaluated;
                    elsewhere an expression is reported as unusable
    """

    def __init__(
        self,
        issues:        IssueCollector,
        context_keys:  Iterable[str] = (),
        module_prefix: str           = 'src.',
        expressions:   bool          = False,
    ) -> None:
        self.issues:        IssueCollector = issues
        self.context_keys:  FrozenSet[str] = frozenset(context_keys)
        self.module_prefix: str            = module_prefix
        self.expressions:   bool           = expressions
        self._registry:     AutoDiscoveryRegistry = AutoDiscoveryRegistry()

    # ── generic walk (mirror of ObjectBuilder.build) ─────────────────────────

    def check(self, spec: Any, path: str) -> None:
        """Walk spec exactly the way ObjectBuilder.build() would."""
        if is_reference(spec):
            self.check_reference(spec, path)
            return
        if is_object_reference(spec):
            self.check_object_reference(spec, path)
            return
        if is_expression(spec):
            if self.expressions:
                self.check_expression(spec, path)
            return    # elsewhere reported by check_value, where the value meets its parameter
        if isinstance(spec, dict):
            if is_class_spec(spec):
                class_name, raw_args = next(iter(spec.items()))
                self.check_instance(class_name, raw_args or {}, join_path(path, class_name))
                return
            for key, value in spec.items():
                self.check(value, join_path(path, str(key)))
            return
        if isinstance(spec, list):
            for i, item in enumerate(spec):
                self.check(item, join_path(path, i))

    def check_reference(self, value: str, path: str) -> None:
        key = value[1:]
        if key in self.context_keys:
            return
        if self.context_keys:
            refs      = sorted(f'${k}' for k in self.context_keys)
            available = ', '.join(refs)
            self.issues.error(path, 'invalid_value', f'Unknown variable {value!r}. Available here: {available}.{did_you_mean(value, refs)}')
        else:
            self.issues.error(path, 'invalid_value', f'Variable {value!r} cannot be used here: no variables are available in this section.')

    def check_object_reference(self, value: str, path: str) -> None:
        """A '<Name>' reference must resolve, exactly as ObjectBuilder resolves it."""
        name = reference_name(value)
        try:
            resolve_reference(name, module_prefix=self.module_prefix)
        except TypeError as e:
            hint = '' if '.' in name or 'Ambiguous' in str(e) else did_you_mean(name, self._reference_names())
            self.issues.error(path, 'unknown_class', f'{e}{hint}')

    def check_expression(self, expr: str, path: str) -> None:
        problem = expression_problem(expr, self.context_keys)
        if problem is not None:
            self.issues.error(path, 'invalid_value', f'Invalid expression {expr!r}: {problem}.')

    # ── classes ──────────────────────────────────────────────────────────────

    def resolve(
        self,
        class_name:  str,
        path:        str,
        categories:  Optional[Sequence[Category]] = None,
        suggestions: Optional[Sequence[str]]      = None,
    ) -> Optional[type]:
        """
        Resolve class_name like ObjectBuilder does. Reports unknown_class and
        returns None when it does not resolve, or when categories is given
        and the class is not registered under any of them.

        suggestions : names offered in 'Did you mean' (default: the registry
                      names of the given categories, or all of them)
        """
        try:
            cls = resolve_class(class_name, module_prefix=self.module_prefix)
        except TypeError as e:
            if 'Ambiguous' in str(e) or '.' in class_name:
                self.issues.error(path, 'unknown_class', str(e))
            else:
                pool = suggestions if suggestions is not None else self._candidate_names(categories)
                self.issues.error(path, 'unknown_class', f'Unknown class {class_name!r}.{did_you_mean(class_name, pool)}')
            return None

        registry_name = cls.__name__ if self._registered(cls) else class_name
        if categories and not any(self._registry.is_category(registry_name, c) for c in categories):
            expected = ' or '.join(_category_label(c) for c in categories)
            actual   = self._category_of(registry_name)
            found    = f' it is {_article(actual)} {actual}' if actual else ' it is not a registered framework class'
            self.issues.error(path, 'unknown_class', f'{class_name!r} cannot be used here: expected {_article(expected)} {expected}, but{found}.')
            return None
        return cls

    def check_instance(
        self,
        class_name:     str,
        raw_args:       Any,
        path:           str,
        categories:     Optional[Sequence[Category]] = None,
        runtime_params: Iterable[str]                = (),
        suggestions:    Optional[Sequence[str]]      = None,
    ) -> Optional[type]:
        """Check one {ClassName: args} node: class, arguments, nested specs."""
        cls = self.resolve(class_name, path, categories, suggestions)
        if raw_args is None:
            raw_args = {}
        if not isinstance(raw_args, dict):
            self.issues.error(path, 'invalid_type', f'Parameters of {class_name} must be a mapping, got {yaml_type_name(raw_args)}.')
            return cls
        if cls is not None:
            self.check_params(cls, raw_args, path, runtime_params=runtime_params)
        for key, value in raw_args.items():
            self.check(value, join_path(path, str(key)))
        return cls

    def check_params(
        self,
        target:         Union[type, Callable[..., Any]],
        params:         Dict[str, Any],
        path:           str,
        runtime_params: Iterable[str] = (),
        owner_name:     Optional[str] = None,
        ignore_missing: Iterable[str] = (),
    ) -> None:
        """
        Check params against target's constructor signature.

        runtime_params : arguments the framework passes itself (never from YAML)
        ignore_missing : required arguments that are injected some other way
        """
        info = signature_info(target)
        if info is None:
            return
        name     = owner_name or getattr(target, '__name__', str(target))
        runtime  = frozenset(runtime_params)
        for key, value in params.items():
            key_path = join_path(path, str(key))
            if key in runtime:
                self.issues.error(key_path, 'unknown_param', f'{key!r} is set by the framework at runtime and cannot be configured in YAML.')
                continue
            p = info.params.get(key)
            if p is None:
                if not info.accepts_var_kwargs:
                    candidates = [k for k in info.params if k not in runtime]
                    self.issues.error(key_path, 'unknown_param', f'{name} has no parameter {key!r}.{did_you_mean(key, candidates)}')
                continue
            self.check_value(value, p.hint, key_path)

        skip = runtime | frozenset(ignore_missing)
        for p in info.params.values():
            if p.required and p.name not in params and p.name not in skip:
                self.issues.error(join_path(path, p.name), 'missing_param', f'{name} requires parameter {p.name!r}.')

        if info.accepts_var_kwargs and hasattr(target, 'kwargs_target'):
            self._check_forwarded_kwargs(target, info, params, path)

    def _check_forwarded_kwargs(self, target: Any, info: SignatureInfo, params: Dict[str, Any], path: str) -> None:
        """
        A class whose **kwargs go to another callable names it with
        kwargs_target(args) -> (callable, parameters filled elsewhere) or None;
        the extra params are then checked against that callable.
        """
        named = {}
        for key, value in params.items():
            if key in info.params:
                try:
                    named[key] = resolve_reference(reference_name(value), self.module_prefix) if is_object_reference(value) else value
                except TypeError:
                    return    # reported where the walk meets the reference
        forwarded = target.kwargs_target(named)
        if forwarded is None:
            return
        callee, filled = forwarded
        extra = {key: value for key, value in params.items() if key not in info.params}
        self.check_params(callee, extra, path, owner_name=getattr(callee, '__name__', str(callee)), ignore_missing=filled)

    def check_value(self, value: Any, hint: Any, path: str) -> None:
        """Check value against hint; a {ClassName: {params}} value by the class it builds."""
        if not self.expressions:
            for expr_path, expr in _expressions_in(value, path):
                self.issues.error(expr_path, 'invalid_value',
                                  f'Expression {expr!r} cannot be used here: values in this section are used as written.')
        problem = type_problem(value, hint, self._resolve_quietly)
        if problem is None:
            if not (is_reference(value) or is_expression(value) or is_object_reference(value)):
                for spec_check in _spec_checks(value, hint):
                    spec_check.check(value, path, self)
            return
        suffix, code, expected, offending = problem
        if is_class_spec(offending):
            class_name = next(iter(offending))
            category   = self._category_of(class_name)
            found      = f' ({class_name} is {_article(category)} {category})' if category else ''
            self.issues.error(join_path(path + suffix, class_name), code,
                              f'{class_name!r} cannot be used here: expected {expected}{found}.')
            return
        got = f'the reference {offending}' if is_object_reference(offending) else f'{yaml_type_name(offending)} {short_repr(offending)}'
        self.issues.error(path + suffix, code, f'Expected {expected}, got {got}.')

    # ── internals ────────────────────────────────────────────────────────────

    def _resolve_quietly(self, class_name: str) -> Optional[type]:
        """The class, or None when it does not resolve (the walk reports that)."""
        try:
            return resolve_class(class_name, module_prefix=self.module_prefix)
        except TypeError:
            return None

    def _registered(self, cls: type) -> bool:
        """True when the registry knows cls under its own name."""
        try:
            return self._registry.get(cls.__name__) is cls
        except KeyError:
            return False

    def _reference_names(self) -> List[str]:
        """Short names a '<Name>' can take: registered classes and the public names of SHORT_NAME_MODULES."""
        names = list(self._registry.list())
        for module_name in SHORT_NAME_MODULES:
            names += [n for n in dir(importlib.import_module(module_name)) if not n.startswith('_')]
        return names

    def _candidate_names(self, categories: Optional[Sequence[Category]]) -> List[str]:
        if categories:
            return [n for c in categories for n in self._registry.list(c)]
        return self._registry.list()

    def _category_of(self, class_name: str) -> Optional[str]:
        for c in Category:
            if self._registry.is_category(class_name, c):
                return _category_label(c)
        return None


def _expressions_in(value: Any, path: str) -> Iterable[Tuple[str, str]]:
    """(path, expression) of every '=...' value inside value, not descending into class specs."""
    if is_expression(value):
        yield path, value
    elif isinstance(value, list):
        for i, item in enumerate(value):
            yield from _expressions_in(item, join_path(path, i))
    elif isinstance(value, dict) and not is_class_spec(value):
        for key, item in value.items():
            yield from _expressions_in(item, join_path(path, str(key)))


_CATEGORY_LABELS: Dict[Category, str] = {
    Category.DATASET:      'dataset',
    Category.ENCODER:      'encoder',
    Category.CLASSIFIER:   'classifier',
    Category.NN:           'neural network model',
    Category.NN_ARCH:      'neural network architecture',
    Category.PREPROCESSOR: 'preprocessor',
    Category.RECORDING_STEP: 'recording step',
    Category.EPOCHING:     'epoching',
    Category.AUGMENTATION: 'augmentation',
    Category.WRAPPER:      'wrapper',
    Category.FUSION:       'fusion model',
    Category.SELECTOR:     'feature selector',
    Category.FRAGMENT:     'fragment block',
    Category.EVALUATOR:    'evaluator',
}


def _category_label(category: Category) -> str:
    return _CATEGORY_LABELS.get(category, category.value)


def _article(noun: str) -> str:
    return 'an' if noun[:1].lower() in 'aeiou' else 'a'
