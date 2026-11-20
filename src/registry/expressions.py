# src/registry/expressions.py
"""
Expressions: a spec value computed from the build context.

A string starting with '=' is an expression; context variables inside it are
written like a plain context reference, $name:

    kernel_size: [1, '=floor($sfreq * 0.1)']

Evaluated with simpleeval: numbers, arithmetic and comparison operators, the
public functions of math plus round/min/max/abs/int/float, and the numeric
context variables the expression names. Imports, underscore attributes,
builtins, lambdas and comprehensions are not available.

Usage:
    is_expression('=floor($sfreq * 0.1)')                    -> True
    evaluate('=floor($sfreq * 0.1)', {'sfreq': 250.0})       -> 25
    expression_problem('=floor($sfrq * 0.1)', ['sfreq'])     -> "unknown variable $sfrq ..."
"""
from __future__ import annotations

import math
import re
from typing import Any, Callable, Dict, FrozenSet, Iterable, Optional

from simpleeval import InvalidExpression, SimpleEval

EXPRESSION_PREFIX = '='

FUNCTIONS: Dict[str, Callable[..., Any]] = {
    name: getattr(math, name) for name in dir(math) if not name.startswith('_') and callable(getattr(math, name))
}
FUNCTIONS.update({'round': round, 'min': min, 'max': max, 'abs': abs, 'int': int, 'float': float})

_VARIABLE = re.compile(r'\$([A-Za-z_]\w*)')


def is_expression(value: Any) -> bool:
    """True for a string ObjectBuilder evaluates as an expression ('=...')."""
    return isinstance(value, str) and value.startswith(EXPRESSION_PREFIX)


def variables_in(expr: str) -> FrozenSet[str]:
    """Names of the $variables an expression uses."""
    return frozenset(_VARIABLE.findall(expr))


def _run(expr: str, names: Dict[str, Any]) -> Any:
    body = _VARIABLE.sub(r'\1', expr[len(EXPRESSION_PREFIX):])
    return SimpleEval(functions=FUNCTIONS, names=names).eval(body)


def evaluate(expr: str, context: Dict[str, Any]) -> Any:
    """Value of expr with its $variables taken from context; ValueError when it cannot be computed."""
    names: Dict[str, Any] = {}
    for name in variables_in(expr):
        if name not in context:
            raise ValueError(f'Expression {expr!r}: ${name} is not in the context {sorted(context)}.')
        value = context[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f'Expression {expr!r}: ${name} is {type(value).__name__}, not a number.')
        names[name] = value
    try:
        return _run(expr, names)
    except Exception as e:  # noqa: BLE001 - every evaluation failure becomes one clear error
        raise ValueError(f'Expression {expr!r} cannot be evaluated with {names}: {e}') from e


def expression_problem(expr: str, variables: Iterable[str]) -> Optional[str]:
    """
    Why expr is not a valid expression where these variables exist, or None.
    Checked by evaluating it with 1 for every variable, so failures that depend
    on the real values (a division by zero, a math domain error) are not reported.
    """
    available = sorted(variables)
    unknown   = sorted(variables_in(expr) - set(available))
    if unknown:
        listed = ', '.join(f'${name}' for name in unknown)
        hint   = f'available: {", ".join("$" + name for name in available)}' if available else 'no variables are available here'
        return f'unknown variable {listed} ({hint})'
    try:
        _run(expr, {name: 1 for name in variables_in(expr)})
    except SyntaxError as e:
        return f'invalid syntax ({e.msg})'
    except InvalidExpression as e:
        message = str(e)
        if 'is not defined' in message and 'Function' not in type(e).__name__:
            message += ' (variables are written with $, e.g. $sfreq)'
        return message
    except (ArithmeticError, ValueError):
        return None
    except Exception as e:  # noqa: BLE001 - e.g. a function called with the wrong number of arguments
        return str(e)
    return None
