# tests/test_sliding_window.py
"""
SlidingWindowAugmentation: trials shorter than window_size pass through unchanged (train, val,
test and specs), and trials at least window_size long are windowed / center-cropped as before.
"""

import numpy as np

from src.augmentation.sliding_window import SlidingWindowAugmentation
from src.data.data_specs import DataSpecs


def _data(n_times, n=6, seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, 4, n_times)).astype(np.float32), rng.integers(0, 2, n)


def test_short_trials_pass_through():
    aug = SlidingWindowAugmentation(window_size=500, window_stride=10)
    X, y = _data(481)
    Xv, yv = _data(481, seed=1)
    Xt, yt = _data(481, seed=2)
    out = aug(X, y, Xv, yv, Xt, yt)
    for a, b in zip(out, (X, y, Xv, yv, Xt, yt)):
        assert np.array_equal(a, b)
    specs = DataSpecs(n_channels=4, n_classes=2, n_times=481, sfreq=160.0)
    assert aug.output_specs(specs) == specs


def test_long_trials_windowed_and_cropped():
    aug = SlidingWindowAugmentation(window_size=500, window_stride=10)
    X, y = _data(751)
    Xv, yv = _data(751, seed=1)
    Xt, yt = _data(751, seed=2)
    X_tr, y_tr, X_v, _, X_te, _ = aug(X, y, Xv, yv, Xt, yt)
    n_windows = (751 - 500) // 10 + 1
    assert X_tr.shape == (6 * n_windows, 4, 500) and len(y_tr) == 6 * n_windows
    assert np.array_equal(X_tr[1], X[0, :, 10:510]) and y_tr[n_windows] == y[1]
    assert np.array_equal(X_v, Xv[:, :, 375 - 250:375 + 250]) and X_te.shape == (6, 4, 500)
    specs = DataSpecs(n_channels=4, n_classes=2, n_times=751, sfreq=250.0)
    assert aug.output_specs(specs).n_times == 500


def test_trial_equal_to_window_is_one_window():
    aug = SlidingWindowAugmentation(window_size=500, window_stride=10)
    X, y = _data(500)
    X_tr, y_tr = aug.transform(X, y)
    assert np.array_equal(X_tr, X) and np.array_equal(y_tr, y)


def test_odd_window_eval_crop_has_the_window_size():
    aug = SlidingWindowAugmentation(window_size=251, window_stride=50)
    X, y = _data(1000)
    X_tr, _, X_v, _, X_te, _ = aug(X, y, X.copy(), y, X.copy(), y)
    assert X_tr.shape[2] == X_v.shape[2] == X_te.shape[2] == 251
    assert np.array_equal(X_te, X[:, :, 374:625])


def test_eval_start_places_the_val_and_test_window():
    import pytest
    aug = SlidingWindowAugmentation(window_size=250, window_stride=25, eval_start=250)   # [2.5, 3.5] s of a [1.5, 3.5] s trial at 250 Hz
    X, y = _data(500)
    _, _, X_v, _, X_te, _ = aug(X, y, X.copy(), y, X.copy(), y)
    assert np.array_equal(X_v, X[:, :, 250:500]) and np.array_equal(X_te, X[:, :, 250:500])
    with pytest.raises(ValueError, match='exceeds'):
        SlidingWindowAugmentation(window_size=250, eval_start=300)(X, y, None, None, X, y)
    with pytest.raises(ValueError, match='>= 0'):
        SlidingWindowAugmentation(window_size=250, eval_start=-1)


def test_eval_start_without_val_data_and_in_the_specs():
    import pytest
    aug = SlidingWindowAugmentation(window_size=250, window_stride=50, eval_start=100)
    X, y = _data(500)
    _, _, X_v, y_v, X_te, _ = aug(X, y, None, None, X.copy(), y)
    assert X_v is None and y_v is None and np.array_equal(X_te, X[:, :, 100:350])
    with pytest.raises(ValueError, match='exceeds'):
        SlidingWindowAugmentation(window_size=250, eval_start=300).output_specs(
            DataSpecs(n_channels=4, n_classes=2, n_times=500, sfreq=250.0))
