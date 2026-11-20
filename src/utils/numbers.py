# src/utils/numbers.py

from typing import Union

# Type alias for flexible numeric ranges
RangeValue = Union[int, float, str]

def multiply_range(value: RangeValue, factor: RangeValue) -> str:
    """
    Multiply a range expression by a factor.

    Supported input formats:
        '200-400'   -> interval
        '>3'        -> greater than
        '<10'       -> less than
        '>=5'       -> greater than or equal
        '<=10'      -> less than or equal
        5           -> exact int/float (treated as exact)
        '5'         -> exact numeric string

    Examples:
        multiply_range('200-400', 10)   -> '2000-4000'
        multiply_range('>3', 4)         -> '>12'
        multiply_range('<=10', 3)       -> '<=30'
        multiply_range(5, 4)            -> '20'
        multiply_range('200-400', '>2') -> raises ValueError
    """
    if not isinstance(factor, (int, float)):
        raise ValueError(f'factor must be a plain int or float, got: {factor!r}')

    def _fmt(n: float) -> str:
        return str(int(n)) if n == int(n) else str(n)

    s = str(value).strip()

    # Interval: '200-400' (handle negatives: only split on '-' not at start)
    if '-' in s.lstrip('-'):
        idx = s.lstrip('-').index('-') + len(s) - len(s.lstrip('-'))
        lo, hi = float(s[:idx]), float(s[idx + 1:])
        return f'{_fmt(lo * factor)}-{_fmt(hi * factor)}'

    # Comparison operators: >=, <=, >, 
    for op in ('>=', '<=', '>', '<'):
        if s.startswith(op):
            n = float(s[len(op):])
            return f'{op}{_fmt(n * factor)}'

    # Exact numeric
    return _fmt(float(s) * factor)