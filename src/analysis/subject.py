# src/analysis/subject.py
from __future__ import annotations

from typing import Any, Callable

import numpy as np


def per_subject(
    fn: Callable[..., Any],
    X: np.ndarray,
    subject_ids: np.ndarray,
    *args: Any,
    y: np.ndarray | None = None,
    **kwargs: Any,
) -> dict[int, Any]:
    """Apply fn to each subject's data independently.

    If y is None:   calls fn(X_sub, *args, **kwargs)
    If y provided:  calls fn(X_sub, y_sub, *args, **kwargs)

    subject_ids: (n_trials,) array of integer subject identifiers.
    Returns {subject_id: fn_result}.

    Examples:
        per_subject(band_power, X, subject_ids, sfreq)
        per_subject(hjorth, X, subject_ids)
        per_subject(check_quality, X, subject_ids, y=y)
        per_subject(class_spectral_asymmetry, X, subject_ids, sfreq, y=y)
    """
    results: dict[int, Any] = {}
    for sid in np.unique(subject_ids):
        mask  = subject_ids == sid
        X_sub = X[mask]
        call_args = (X_sub,) + ((y[mask],) if y is not None else ()) + args
        results[int(sid)] = fn(*call_args, **kwargs)
    return results
