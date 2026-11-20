# src/registry/spec_check.py
"""
SpecCheck: typing.Annotated metadata that lets a type carry a static check of
its values, for what the plain annotation cannot express (a name from a fixed
table, a positive number, the keys of a mapping).

    InitSpec = Annotated[Union[str, Dict[str, Dict[str, Any]]], SpecCheck(check_init_spec)]

ObjectChecker calls check(value, path, checker) for every value given to a
parameter of that type, after the plain type check; '$name' and '=...' values
are known only at build time and are not passed to it. check reports through
checker.issues and may use the checker's own methods (check_value,
check_params). The constructor still validates at runtime.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class SpecCheck:
    check: Callable[[Any, str, Any], None]
