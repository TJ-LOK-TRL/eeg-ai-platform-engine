# tests/registry/test_expressions.py
"""
Tests for src/registry/expressions.py: '=...' values computed from the build
context. Covers the values computed, the problems reported for invalid or
unsafe expressions, and failures that depend on the real values (not reported
by the static check).
"""
from typing import Any, Dict

import pytest

from src.registry.expressions import evaluate, expression_problem, is_expression, variables_in

CONTEXT: Dict[str, Any] = {'sfreq': 250.0, 'n_channels': 22, 'n_times': 1001, 'n_classes': 4}


class TestEvaluate:
    @pytest.mark.parametrize('expr, expected', [
        ('=floor($sfreq * 0.1)', 25),
        ('=ceil($sfreq * 0.5)', 125),
        ('=round($sfreq / 2)', 125),
        ('=max(1, $n_times // 32)', 31),
        ('=$n_channels * 2 + 1', 45),
        ('=2 ** 3', 8),
        ('=int(log2($n_classes))', 2),
    ])
    def test_values(self, expr: str, expected: Any) -> None:
        assert evaluate(expr, CONTEXT) == expected

    @pytest.mark.parametrize('sfreq, kernel', [(250.0, 25), (160.0, 16), (512.0, 51), (128.0, 12)])
    def test_a_kernel_in_seconds_follows_the_sampling_rate(self, sfreq: float, kernel: int) -> None:
        assert evaluate('=floor($sfreq * 0.1)', {'sfreq': sfreq}) == kernel

    def test_missing_variable(self) -> None:
        with pytest.raises(ValueError, match=r'\$sfreq is not in the context'):
            evaluate('=$sfreq * 2', {'n_times': 10})

    def test_non_numeric_variable(self) -> None:
        with pytest.raises(ValueError, match='not a number'):
            evaluate('=$specs * 2', {'specs': object()})

    def test_value_dependent_failure(self) -> None:
        with pytest.raises(ValueError, match='cannot be evaluated'):
            evaluate('=1 / ($n_classes - 4)', CONTEXT)


class TestExpressionProblem:
    @pytest.mark.parametrize('expr', ['=floor($sfreq * 0.1)', '=2 * 3', '=1 / ($n_classes - 1)', '=log(0)'])
    def test_valid_or_value_dependent(self, expr: str) -> None:
        assert expression_problem(expr, CONTEXT) is None

    @pytest.mark.parametrize('expr, fragment', [
        ('=floor($sfrq * 0.1)', 'unknown variable $sfrq'),
        ('=floor(sfreq * 0.1)', 'variables are written with $'),
        ('=floor($sfreq * 0.1', 'invalid syntax'),
        ('=floor(1, 2)', 'argument'),
        ('=', 'empty'),
    ])
    def test_invalid(self, expr: str, fragment: str) -> None:
        problem = expression_problem(expr, CONTEXT)
        assert problem is not None and fragment in problem

    @pytest.mark.parametrize('expr', [
        "=__import__('os').system('true')", '=open("x")', '=(1).__class__', '=[x for x in (1, 2)]',
        '=lambda: 1', '=9 ** 9 ** 9', '=eval("1")',
    ])
    def test_unsafe_is_rejected(self, expr: str) -> None:
        assert expression_problem(expr, CONTEXT) is not None

    def test_no_variables_available(self) -> None:
        assert 'no variables are available here' in expression_problem('=$sfreq', [])


def test_is_expression_and_variables() -> None:
    assert is_expression('=1') and not is_expression('$sfreq') and not is_expression(3)
    assert variables_in('=floor($sfreq * $n_times)') == {'sfreq', 'n_times'}
