# src/models/fragment/blocks/ops/math.py
"""
Element-wise math AutoBlocks — change tensor values, never shape, no learned parameters.

    Square()                  — x → x²
    SafeLog(min_val, mode)    — x → log(clamp(x, min_val)) or log(x + min_val)
    Abs()                     — x → |x|
    Clamp(min, max)           — x → clamp(x, min, max)
    Scale(factor)             — x → x * factor
    Power(exponent)           — x → x ** exponent
    Exp()                     — x → e^x
    TensorMathExpr(expr)      — x → eval(expr) via simpleeval; only torch.* allowed

nn.* already covers all standard activations (ReLU, ELU, GELU, Sigmoid, Tanh, SiLU, …)
and normalization layers, so only ops absent from nn.* live here.

TensorMathExpr security model (simpleeval):
    - All public torch.* names available as top-level callables (no torch. prefix):
      ``clamp(x, min=0)``, ``log(x)``, ``sigmoid(x)``, ``abs(x)``, …
    - Module attribute access blocked → class introspection attack impossible
    - Builtins blocked → __import__, open, eval all raise FunctionNotDefined
    - safe_power overridden with operator.pow to handle tensor ** expressions

For the visual block system: each class here = one palette node in the "Math" group.
"""
from __future__ import annotations

import ast
import operator as _op
from typing import Literal

import torch
import torch.nn as nn
from simpleeval import simple_eval, DEFAULT_OPERATORS

from src.models.fragment.core import AutoBlockBase, InShape

# All public torch.* names — the only callables TensorMathExpr expressions can use.
_ALLOWED_FUNCS: dict = {
    name: getattr(torch, name)
    for name in dir(torch)
    if not name.startswith('_')
}

# simpleeval's default safe_power does abs(a) > MAX_POWER which crashes on tensors.
# Override ** with standard operator.pow so tensor exponentiation works normally.
_TENSOR_OPS: dict = {**DEFAULT_OPERATORS, ast.Pow: _op.pow}


class Square(AutoBlockBase):
    """
    Element-wise squaring: x → x²

    Used in ShallowConvNet (Schirrmeister et al. 2017) as a non-linear
    activation that emphasises large activations without a hard boundary.
    Shape-preserving, no parameters.
    """

    def out_shape(self, in_shape: InShape) -> InShape:
        return in_shape

    def build(self, in_shape: InShape) -> nn.Module:
        class _M(nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x ** 2
        _M.__name__ = _M.__qualname__ = 'Square'
        return _M()


class SafeLog(AutoBlockBase):
    """
    Element-wise log kept away from log(0):
        mode='clamp' (default): x → log(max(x, min_val))   (ShallowConvNet)
        mode='add':             x → log(x + min_val)        (SCCNet)

    Used after average pooling of squared activations.
    Shape-preserving, no parameters.

    Parameters
    ----------
    min_val : float
        Lower bound of the clamp, or the offset added, before log (default 1e-6).
    mode : 'clamp' or 'add'
    """

    def __init__(self, min_val: float = 1e-6, mode: Literal['clamp', 'add'] = 'clamp') -> None:
        if mode not in ('clamp', 'add'):
            raise ValueError(f"SafeLog mode must be 'clamp' or 'add', got {mode!r}.")
        self._min_val = min_val
        self._mode    = mode

    def out_shape(self, in_shape: InShape) -> InShape:
        return in_shape

    def build(self, in_shape: InShape) -> nn.Module:
        min_val = self._min_val

        if self._mode == 'add':
            class _M(nn.Module):
                def forward(self, x: torch.Tensor) -> torch.Tensor:
                    return torch.log(x + min_val)
        else:
            class _M(nn.Module):
                def forward(self, x: torch.Tensor) -> torch.Tensor:
                    return torch.log(torch.clamp(x, min=min_val))

        _M.__name__ = _M.__qualname__ = 'SafeLog'
        return _M()


class Abs(AutoBlockBase):
    """Element-wise absolute value: x → |x|. Shape-preserving, no parameters."""

    def out_shape(self, in_shape: InShape) -> InShape:
        return in_shape

    def build(self, in_shape: InShape) -> nn.Module:
        class _M(nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x.abs()
        _M.__name__ = _M.__qualname__ = 'Abs'
        return _M()


class Clamp(AutoBlockBase):
    """
    Element-wise clamp: x → clamp(x, min, max). Shape-preserving, no parameters.

    Parameters
    ----------
    min : float or None  — lower bound (default None = no lower clamp)
    max : float or None  — upper bound (default None = no upper clamp)
    """

    def __init__(self, min: float = None, max: float = None) -> None:  # type: ignore[assignment]
        self._min = min
        self._max = max

    def out_shape(self, in_shape: InShape) -> InShape:
        return in_shape

    def build(self, in_shape: InShape) -> nn.Module:
        lo, hi = self._min, self._max

        class _M(nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return torch.clamp(x, min=lo, max=hi)
        _M.__name__ = _M.__qualname__ = 'Clamp'
        return _M()


class Scale(AutoBlockBase):
    """
    Element-wise scalar multiply: x → x * factor. Shape-preserving, no parameters.

    Parameters
    ----------
    factor : float — multiplier applied to every element
    """

    def __init__(self, factor: float) -> None:
        self._factor = factor

    def out_shape(self, in_shape: InShape) -> InShape:
        return in_shape

    def build(self, in_shape: InShape) -> nn.Module:
        factor = self._factor

        class _M(nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x * factor
        _M.__name__ = _M.__qualname__ = 'Scale'
        return _M()


class Power(AutoBlockBase):
    """
    Element-wise power: x → x ** exponent. Shape-preserving, no parameters.

    Parameters
    ----------
    exponent : float — exponent applied to every element
    """

    def __init__(self, exponent: float) -> None:
        self._exponent = exponent

    def out_shape(self, in_shape: InShape) -> InShape:
        return in_shape

    def build(self, in_shape: InShape) -> nn.Module:
        exp = self._exponent

        class _M(nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x ** exp
        _M.__name__ = _M.__qualname__ = 'Power'
        return _M()


class Exp(AutoBlockBase):
    """Element-wise natural exponential: x → e^x. Shape-preserving, no parameters."""

    def out_shape(self, in_shape: InShape) -> InShape:
        return in_shape

    def build(self, in_shape: InShape) -> nn.Module:
        class _M(nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return torch.exp(x)
        _M.__name__ = _M.__qualname__ = 'Exp'
        return _M()


class TensorMathExpr(AutoBlockBase):
    """
    Arbitrary element-wise expression over x, evaluated via simpleeval.

    The expression is a string containing only:
    - the variable ``x`` (the input tensor)
    - arithmetic operators (+, -, *, /, **, %)
    - any public torch function by name directly (no ``torch.`` prefix):
      ``clamp``, ``log``, ``abs``, ``sigmoid``, ``relu``, …

    simpleeval blocks: module attribute access, all builtins, imports, class
    introspection.  Safe to use with expressions from untrusted YAML/JSON configs.

    TensorMathExpr is shape-preserving by contract — use only for element-wise
    operations that do not change shape.

    Parameters
    ----------
    expr : str
        Expression string, e.g. ``"x ** 2"``, ``"clamp(x, min=0)"``,
        ``"log(clamp(x, min=1e-6))"``, ``"x * 0.5 + sigmoid(x)"``.

    Example
    -------
    >>> TensorMathExpr("x ** 2").build((1, 22, 1125))
    TensorMathExpr(...)
    """

    def __init__(self, expr: str) -> None:
        self._expr = expr

    def out_shape(self, in_shape: InShape) -> InShape:
        return in_shape

    def build(self, in_shape: InShape) -> nn.Module:
        expr = self._expr

        class _M(nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return simple_eval(
                    expr,
                    names={'x': x},
                    functions=_ALLOWED_FUNCS,
                    operators=_TENSOR_OPS,
                )
        _M.__name__ = _M.__qualname__ = 'TensorMathExpr'
        return _M()
