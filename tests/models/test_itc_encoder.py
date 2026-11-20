# tests/models/test_itc_encoder.py
"""
ITCEncoder against a literal copy of the leak-free ITC replication's feature code (its ITC from
tfr / |tfr|, the encoder's from exp(i * phase): equal up to the last bits, the same references here),
with both of its phase errors, and against the formulas on the CWT phases.
"""
import warnings

import mne
import numpy as np
import pytest

from src.data.data_specs import DataSpecs
from src.models.encoders.itc_encoder import ITCEncoder, ITCHParams

SFREQ, N_CH, N_TIMES = 64.0, 3, 96
HP = dict(fmin=2.0, fmax=20.0, n_freqs=6, cycles_ratio=0.5, crop_start=0.25, n_top=4, n_jobs=1)


def _data(n=24, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, N_CH, N_TIMES))
    y = np.repeat(np.arange(4), n // 4)
    rng.shuffle(y)
    return X, y


def _phase_error(phase, ref_phase, error):
    if error == 'circular':
        return 1.0 - np.cos(phase - ref_phase)
    with np.errstate(divide='ignore', invalid='ignore'):
        relative = np.abs((phase - ref_phase) / ref_phase)
    return np.nan_to_num(relative, nan=0.0, posinf=np.finfo(np.float32).max)


def _reference(X_train, y_train, X, time_origin, error='circular'):
    """The replication script's computation, with its constants made parameters."""
    freqs  = np.logspace(np.log10(HP['fmin']), np.log10(HP['fmax']), HP['n_freqs'])
    offset = int(round(HP['crop_start'] * SFREQ))
    n_top  = HP['n_top']
    cwt = lambda batch: mne.time_frequency.tfr_array_morlet(
        batch.astype(np.float64), sfreq=SFREQ, freqs=freqs, n_cycles=freqs / 2.0,
        output='complex', n_jobs=1, verbose=False)[..., offset:]
    ref_f = np.zeros((N_CH, 4, n_top), dtype=np.int64)
    ref_t = np.zeros((N_CH, 4, n_top), dtype=np.int64)
    ref_p = np.zeros((N_CH, 4, n_top))
    for word in range(4):
        tfr = cwt(X_train[y_train == word])
        n_times_r = tfr.shape[-1]
        itc = np.abs(np.mean(tfr / np.abs(tfr), axis=0))
        phase_word = np.angle(np.mean(np.exp(1j * np.angle(tfr)), axis=0))
        top = np.argsort(itc.reshape(N_CH, -1), axis=1)[:, ::-1][:, :n_top]
        ref_f[:, word, :], ref_t[:, word, :] = np.unravel_index(top, (len(freqs), n_times_r))
        ref_p[:, word, :] = np.take_along_axis(phase_word.reshape(N_CH, -1), top, axis=1)
    ref_f, ref_t, ref_p = ref_f.reshape(N_CH, -1), ref_t.reshape(N_CH, -1), ref_p.reshape(N_CH, -1)
    out = np.zeros((len(X), N_CH, n_top, 3), dtype=np.float32)
    phase = np.angle(cwt(X))
    for ch in range(N_CH):
        err  = _phase_error(phase[:, ch, ref_f[ch], ref_t[ch]], ref_p[ch][None, :], error)
        best = np.argsort(err, axis=1)[:, :n_top]
        out[:, ch, :, 0] = freqs[ref_f[ch][best]]
        out[:, ch, :, 1] = time_origin + (ref_t[ch][best] + offset) / SFREQ
        out[:, ch, :, 2] = np.take_along_axis(err, best, axis=1)
    return out.reshape(len(X), -1)


def _encoder(**kwargs):
    return ITCEncoder(DataSpecs(n_channels=N_CH, n_classes=4, n_times=N_TIMES, sfreq=SFREQ), ITCHParams(**{**HP, **kwargs}))


@pytest.mark.parametrize('error', ['circular', 'relative'])
def test_same_features_as_the_replication_script(error):
    X, y = _data()
    X_test, _ = _data(seed=1)
    encoder = _encoder(time_origin=1.0, batch_size=100, phase_error=error)
    encoder.fit(X, y)
    np.testing.assert_array_equal(encoder.extract_features(X_test),
                                  _reference(X, y, X_test, time_origin=1.0, error=error))


def test_the_phase_error_is_circular_by_default():
    X, y = _data()
    default, circular = _encoder(), _encoder(phase_error='circular')
    default.fit(X, y)
    circular.fit(X, y)
    assert ITCHParams().phase_error == 'circular'
    np.testing.assert_array_equal(default.extract_features(X), circular.extract_features(X))


def test_relative_error_at_a_reference_phase_of_zero():
    """0/0 gives 0 and x/0 the float32 maximum, without warnings. With n_top references, all are kept."""
    n_top, n_trials = HP['n_top'], 5
    ref_phase = np.array([0.0, 0.0, 1.0, -2.5])
    encoder = _encoder(phase_error='relative')
    encoder._ref_freq  = np.tile(np.arange(n_top), (N_CH, 1))
    encoder._ref_time  = np.tile(np.arange(n_top) * 3, (N_CH, 1))
    encoder._ref_phase = np.tile(ref_phase, (N_CH, 1))
    phase = np.random.default_rng(0).uniform(-np.pi, np.pi, (n_trials, N_CH, HP['n_freqs'], N_TIMES - 16))
    phase[:, :, 0, 0] = 0.0        # at the first reference of phase 0: 0/0
    phase[:, :, 1, 3] = 0.7        # at the second: x/0
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        features = encoder.transform_from_trial_features(phase).reshape(n_trials, N_CH, n_top, 3)
    middle = np.sort(np.abs((phase[:, :, [2, 3], [6, 9]] - ref_phase[2:]) / ref_phase[2:]), axis=-1)
    np.testing.assert_array_equal(features[..., 2], np.concatenate(
        [np.zeros((n_trials, N_CH, 1)), middle, np.full((n_trials, N_CH, 1), np.finfo(np.float32).max)],
        axis=-1).astype(np.float32))
    np.testing.assert_array_equal(features[..., 0, 0], np.float32(encoder.freqs[0]))     # the 0/0 reference first
    np.testing.assert_array_equal(features[..., -1, 0], np.float32(encoder.freqs[1]))    # the x/0 reference last


def test_trial_features_are_each_trials_cwt_phase():
    X, _ = _data()
    encoder = _encoder(batch_size=7)
    phase = encoder.trial_features(X)
    assert phase.dtype == np.float64 and phase.shape == (len(X), N_CH, HP['n_freqs'], N_TIMES - 16)
    np.testing.assert_array_equal(phase, np.angle(encoder._cwt(X)))
    np.testing.assert_array_equal(encoder.trial_features(X[5:9]), phase[5:9])     # no other trial matters


def test_references_from_the_mean_unit_phasor():
    """Per class: ITC = |m| and mean phase = angle(m), m = mean of exp(i * phase); the n_top highest ITC."""
    X, y = _data()
    encoder, n_top = _encoder(), HP['n_top']
    phase = encoder.trial_features(X)
    encoder.fit_from_trial_features(phase, y)
    ref_f, ref_t, ref_p = (r.reshape(N_CH, 4, n_top) for r in (encoder._ref_freq, encoder._ref_time, encoder._ref_phase))
    for c, word in enumerate(np.unique(y)):
        m = np.exp(1j * phase[y == word]).mean(axis=0)
        top = np.argsort(np.abs(m).reshape(N_CH, -1), axis=1)[:, ::-1][:, :n_top]
        freq, time = np.unravel_index(top, m.shape[1:])
        assert np.array_equal(ref_f[:, c], freq) and np.array_equal(ref_t[:, c], time)
        np.testing.assert_allclose(ref_p[:, c], np.take_along_axis(np.angle(m).reshape(N_CH, -1), top, axis=1),
                                   rtol=0, atol=1e-12)


def test_fit_transform_runs_the_cwt_once_per_trial(monkeypatch):
    X, y = _data()
    expected = _encoder()
    expected.fit(X, y)
    expected = expected.extract_features(X)
    trials, cwt = [], ITCEncoder._cwt
    monkeypatch.setattr(ITCEncoder, '_cwt', lambda self, batch: trials.append(len(batch)) or cwt(self, batch))
    features = _encoder(batch_size=5).fit_transform(X, y)
    assert sum(trials) == len(X)
    np.testing.assert_array_equal(features, expected)


def test_batching_changes_nothing_but_rounding():
    X, y = _data()
    one, many = _encoder(batch_size=100), _encoder(batch_size=5)
    one.fit(X, y)
    many.fit(X, y)
    np.testing.assert_allclose(one.extract_features(X), many.extract_features(X), atol=1e-6)


def test_references_come_from_the_training_trials_only():
    X, y = _data()
    X_test, _ = _data(n=8, seed=1)
    encoder = _encoder()
    encoder.fit(X, y)
    features = encoder.extract_features(X_test)
    assert features.shape == (8, N_CH * HP['n_top'] * 3)
    changed = X_test.copy()
    changed[0] = _data(seed=2)[0][0]            # another test trial: the other trials' features stay
    np.testing.assert_array_equal(encoder.extract_features(changed)[1:], features[1:])
    refit = _encoder()
    refit.fit(_data(seed=3)[0], y)              # other training trials: other references
    assert not np.array_equal(refit.extract_features(X_test), features)


def test_must_be_fitted():
    with pytest.raises(RuntimeError, match='fitted'):
        _encoder().extract_features(_data()[0])


def test_two_classes_with_string_labels():
    X, _ = _data()
    y = np.array(['yes', 'no'] * 12)
    encoder = ITCEncoder(DataSpecs(n_channels=N_CH, n_classes=2, n_times=N_TIMES, sfreq=SFREQ), ITCHParams(**HP))
    encoder.fit(X, y)
    features = encoder.extract_features(X[:3])
    assert features.shape == (3, N_CH * HP['n_top'] * 3) and np.all(np.isfinite(features))


@pytest.mark.parametrize('change, message', [
    ({'crop_start': -0.5}, 'crop_start must be >= 0'),
    ({'crop_start': 2.0}, 'leaves no samples'),
    ({'n_top': 10_000}, 'n_top must be between'),
    ({'batch_size': 0}, 'batch_size must be >= 1'),
    ({'fmin': 30.0}, 'fmin < fmax'),
    ({'phase_error': 'absolute'}, "phase_error must be 'circular' or 'relative'"),
])
def test_invalid_hparams(change, message):
    with pytest.raises(ValueError, match=message):
        _encoder(**change)
