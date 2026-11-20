import dataclasses
from typing import Any, Dict, Tuple, Type, get_type_hints

import optuna

def _suggest_for_cls(
    trial: optuna.Trial,
    cls: Type,
    params: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Suggest values for all fields of a dataclass that appear in params.
    Fields not present in params use the dataclass default — not part of search space.
    Unknown keys in params are silently ignored.

    Args:
        trial:  Optuna trial
        cls:    Dataclass class (TrainerConfig, EEGEncoderHParams, etc.)
        params: Dict of param name → scalar or [min, max] or [choices]

    Returns:
        Dict of field_name → suggested or fixed value
    """
    if cls is None or not dataclasses.is_dataclass(cls):
        return {}

    hints  = get_type_hints(cls)
    result = {}

    for field in dataclasses.fields(cls):
        if field.name not in params:
            continue  # not in search space - use dataclass default
        result[field.name] = _suggest_value(
            trial, field.name, params[field.name], hints.get(field.name)
        )

    return result

def _suggest_value(
    trial: optuna.Trial,
    name: str,
    val: Any,
    typ: type,
) -> Any:
    """
    Resolve a single config value into an Optuna suggestion or fixed value.

    Conventions:
        200              → fixed scalar
        [200]            → fixed single-element list
        [50, 50]         → fixed (min == max)
        ['none','cosine'] → suggest_categorical (strings always categorical)
        [1e-5, 2e-3]     float range → suggest_float (log scale if ratio > 100)
        [1, 5]           int range   → suggest_int
        [32, 64, 128]    3+ values   → suggest_categorical
    """
    if not isinstance(val, list):
        return val  # fixed scalar

    if len(val) == 1:
        return val[0]  # fixed single-element list

    if len(val) >= 3:
        return trial.suggest_categorical(name, val)

    lo, hi = val[0], val[1]

    # strings are always categorical regardless of list length
    if isinstance(lo, str) or isinstance(hi, str):
        return trial.suggest_categorical(name, val)

    if lo == hi:
        return lo  # fixed range — e.g. patience: [50, 50]

    is_float = (
        typ in (float, 'float')
        or isinstance(lo, float)
        or isinstance(hi, float)
    )

    if is_float:
        lo, hi    = float(lo), float(hi)
        log_scale = lo > 0 and (hi / lo) > 100
        return trial.suggest_float(name, lo, hi, log=log_scale)

    return trial.suggest_int(name, int(lo), int(hi))