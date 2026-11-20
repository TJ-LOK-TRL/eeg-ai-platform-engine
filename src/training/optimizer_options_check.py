# src/training/optimizer_options_check.py
"""
check_optimizer_options: static check of a trainer configuration's optimizer
and scheduler options against the optimizer and scheduler it chooses.
"""
from __future__ import annotations

import inspect
import re
import typing
from typing import Any, Dict

from src.registry.object_checker import (
    IssueCollector,
    ObjectChecker,
    Severity,
    did_you_mean,
    join_path,
    yaml_type_name,
)
from src.training.optimizers import OPTIMIZER_FIXED_ARGS, get_optimizer_class, param_group_options
from src.training.schedulers import scheduler_signatures
from src.training.trainer_config import PARAM_GROUP_SELECTORS, OptimizerName


def check_optimizer_options(raw: Dict[str, Any], path: str, issues: IssueCollector, ignored: Severity = 'error') -> None:
    """
    Check optimizer_kwargs, scheduler_kwargs and param_group_overrides of a
    trainer section against the optimizer and scheduler it chooses.

    ignored: severity for keys the trainer would silently ignore (a
    scheduler_kwargs key the scheduler does not read, a parameter-group
    option the optimizer does not have); kwargs the optimizer constructor
    rejects are always errors.
    """
    checker        = ObjectChecker(issues)
    report_ignored = issues.error if ignored == 'error' else issues.warning
    optimizer      = raw.get('optimizer', 'adam')
    known          = optimizer in typing.get_args(OptimizerName)

    kwargs = raw.get('optimizer_kwargs')
    if known and isinstance(kwargs, dict):
        kw_path = join_path(path, 'optimizer_kwargs')
        for key in sorted(OPTIMIZER_FIXED_ARGS & set(kwargs)):
            where = 'the trainer passes the model parameters' if key == 'params' else f"set it with the trainer's {key!r} field"
            issues.error(join_path(kw_path, key), 'unknown_param', f'{key!r} cannot go in optimizer_kwargs: {where}.')
        checker.check_params(
            get_optimizer_class(optimizer), {k: v for k, v in kwargs.items() if k not in OPTIMIZER_FIXED_ARGS},
            kw_path, owner_name=f'optimizer {optimizer!r}', ignore_missing=OPTIMIZER_FIXED_ARGS,
        )

    scheduler  = raw.get('scheduler', 'none')
    signatures = scheduler_signatures()
    sched_kwargs = raw.get('scheduler_kwargs')
    if scheduler in signatures and isinstance(sched_kwargs, dict):
        options = {o.name: o for o in signatures[scheduler]}
        for key, value in sched_kwargs.items():
            key_path = join_path(join_path(path, 'scheduler_kwargs'), str(key))
            if key in options:
                checker.check_value(value, options[key].annotation, key_path)
            else:
                read = f'reads only {sorted(options)}' if options else 'has no options'
                report_ignored(key_path, 'unknown_param',
                               f'Scheduler {scheduler!r} {read}: {key!r} is ignored.{did_you_mean(str(key), options)}')

    overrides = raw.get('param_group_overrides')
    if overrides is None:
        return
    ov_path = join_path(path, 'param_group_overrides')
    if not isinstance(overrides, list):
        issues.error(ov_path, 'invalid_type', f'param_group_overrides must be a list of {{selector: value, option: value}}, got {yaml_type_name(overrides)}.')
        return
    group_options = param_group_options(optimizer) if known else None
    hints = ({p.name: p.annotation for p in inspect.signature(get_optimizer_class(optimizer)).parameters.values()}
             if known else {})
    for i, group in enumerate(overrides):
        group_path = join_path(ov_path, i)
        if not isinstance(group, dict):
            issues.error(group_path, 'invalid_type', f'A parameter group must be a mapping {{selector: value, option: value}}, got {yaml_type_name(group)}.')
            continue
        if not any(key in group for key in PARAM_GROUP_SELECTORS):
            issues.error(group_path, 'missing_param',
                         f'A parameter group needs at least one of {list(PARAM_GROUP_SELECTORS)} to choose its parameters '
                         '(match: a regex on parameter names, ndim: their number of dimensions, module: the class of '
                         'the layer that holds them).')
        match = group.get('match')
        if 'match' in group and not isinstance(match, str):
            issues.error(join_path(group_path, 'match'), 'invalid_type', f'Expected a regex string, got {yaml_type_name(match)}.')
        elif 'match' in group:
            try:
                re.compile(match)
            except re.error as e:
                issues.error(join_path(group_path, 'match'), 'invalid_value', f'Invalid regex {match!r}: {e}.')
        for key, kind, valid in (('ndim', 'a number of dimensions (>= 0)', lambda v: type(v) is int and v >= 0),
                                 ('module', 'a layer class name', lambda v: isinstance(v, str) and v != '')):
            values = group.get(key)
            if key in group and not (valid(values) or (isinstance(values, list) and values and all(map(valid, values)))):
                issues.error(join_path(group_path, key), 'invalid_type', f'Expected {kind} or a list of them, got {values!r}.')
        for key, value in group.items():
            if key in PARAM_GROUP_SELECTORS:
                continue
            key_path = join_path(group_path, str(key))
            if group_options is not None and key not in group_options:
                report_ignored(key_path, 'unknown_param',
                               f'Optimizer {optimizer!r} has no option {key!r}: the parameter group ignores it.'
                               f'{did_you_mean(str(key), group_options)}')
            elif key in hints:
                checker.check_value(value, hints[key], key_path)
