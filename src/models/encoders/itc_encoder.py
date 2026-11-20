# src/models/encoders/itc_encoder.py
"""
Inter-trial phase coherence (ITC) features (Lopez-Bernal et al. 2024).

trial_features(X), per trial (split-independent, no labels):
    the phase angle(tfr) of its complex Morlet CWT (freqs log-spaced, n_cycles = freq *
    cycles_ratio), dropping the first crop_start seconds of the window; float64,
    (n_trials, n_channels, n_freqs, n_times - crop), computed batch_size trials at a time.
fit, on the training trials' phases only, per class and channel:
    1. the unit phasors' mean m = mean over trials of exp(i * phase);
    2. ITC = |m| and the class's mean phase angle(m);
    3. the n_top (freq, time) instances with the highest ITC become the class's
       references: their indices and mean phases.
transform, for every trial and channel:
    the phase error at each of the n_classes * n_top references; the n_top references
    with the lowest error give 3 features each: their frequency (Hz), their time (s,
    from time_origin) and the error. The phase error (phase_error):
      - 'circular' (default): 1 - cos(phase - reference phase);
      - 'relative': |(phase - reference phase) / reference phase|, the paper's eq. (2).
        It is not circular: phases close on the circle but on either side of +-pi get
        a large error. At a reference phase of 0 it is undefined: 0/0 gives 0 and x/0
        the float32 maximum.
Output: (n_trials, n_channels * n_top * 3).

The phases take n_channels * n_freqs * (n_times - crop) * 8 bytes per trial (157 MB at
128 channels, 300 freqs, 512 samples), and fit and transform hold those of all their trials.
"""
from dataclasses import dataclass
from typing import Literal, Optional

import mne
import numpy as np

from src.data.data_specs import DataSpecs
from src.models.core.base_encoder import BaseEncoder
from src.models.core.base_hparams import BaseHParams


def _phase_error(phase: np.ndarray, ref_phase: np.ndarray, kind: str) -> np.ndarray:
    if kind == 'circular':
        return 1.0 - np.cos(phase - ref_phase)
    with np.errstate(divide='ignore', invalid='ignore'):
        err = np.abs((phase - ref_phase) / ref_phase)
    return np.nan_to_num(err, nan=0.0, posinf=np.finfo(np.float32).max)


@dataclass
class ITCHParams(BaseHParams):
    fmin:         float = 0.5     # Hz, lowest CWT frequency
    fmax:         float = 100.0   # Hz, highest CWT frequency
    n_freqs:      int   = 300     # log-spaced between fmin and fmax
    cycles_ratio: float = 0.5     # n_cycles = freq * cycles_ratio
    crop_start:   float = 0.5     # s dropped from the start of the window after the CWT
    n_top:        int   = 15      # reference instances per class and channel, and kept per trial
    time_origin:  float = 0.0     # s added to the time feature (the window's start time)
    batch_size:   int   = 20      # trials per CWT call and per phasor sum: bounds the complex temporaries
    n_jobs:       int   = -1      # CWT workers
    phase_error:  Literal['circular', 'relative'] = 'circular'   # see the module docstring


class ITCEncoder(BaseEncoder[ITCHParams]):
    """
    Supervised ITC phase features; see the module docstring. fit() requires y:
    the references come from the training trials of each class only.
    """

    def __init__(self, specs: DataSpecs, hparams: ITCHParams):
        super().__init__(specs=specs, hparams=hparams)
        hp = hparams
        self._offset = int(round(hp.crop_start * specs.sfreq))
        n_times_r    = specs.n_times - self._offset
        problems = [message for failed, message in [
            (not 0 < hp.fmin < hp.fmax, f'need 0 < fmin < fmax, got fmin={hp.fmin}, fmax={hp.fmax}'),
            (hp.n_freqs < 1, f'n_freqs must be >= 1, got {hp.n_freqs}'),
            (hp.cycles_ratio <= 0, f'cycles_ratio must be > 0, got {hp.cycles_ratio}'),
            (hp.crop_start < 0, f'crop_start must be >= 0, got {hp.crop_start}'),
            (n_times_r < 1, f'crop_start {hp.crop_start} s leaves no samples of the {specs.n_times}-sample window'),
            (not 1 <= hp.n_top <= hp.n_freqs * max(n_times_r, 0),
             f'n_top must be between 1 and n_freqs * the cropped window ({hp.n_freqs * max(n_times_r, 0)}), got {hp.n_top}'),
            (hp.batch_size < 1, f'batch_size must be >= 1, got {hp.batch_size}'),
            (hp.phase_error not in ('circular', 'relative'),
             f"phase_error must be 'circular' or 'relative', got {hp.phase_error!r}"),
        ] if failed]
        if problems:
            raise ValueError('ITCEncoder: ' + '; '.join(problems) + '.')
        self.freqs = np.logspace(np.log10(hp.fmin), np.log10(hp.fmax), hp.n_freqs)
        self._ref_freq: Optional[np.ndarray] = None    # (n_channels, n_classes * n_top) frequency indices
        self._ref_time: Optional[np.ndarray] = None    # (n_channels, n_classes * n_top) time indices
        self._ref_phase: Optional[np.ndarray] = None   # (n_channels, n_classes * n_top) mean phases

    def _cwt(self, X: np.ndarray) -> np.ndarray:
        """(n, n_channels, n_times) -> complex (n, n_channels, n_freqs, n_times - offset)."""
        return mne.time_frequency.tfr_array_morlet(
            X.astype(np.float64), sfreq=self.specs.sfreq, freqs=self.freqs,
            n_cycles=self.freqs * self.hparams.cycles_ratio,
            output='complex', n_jobs=self.hparams.n_jobs, verbose=False,
        )[..., self._offset:]

    def trial_features(self, X: np.ndarray) -> np.ndarray:
        phase = np.empty((len(X), X.shape[1], len(self.freqs), X.shape[-1] - self._offset))
        for start in range(0, len(X), self.hparams.batch_size):
            tfr = self._cwt(X[start:start + self.hparams.batch_size])
            np.arctan2(tfr.imag, tfr.real, out=phase[start:start + len(tfr)])     # np.angle(tfr), in place
            del tfr
        return phase

    def fit_from_trial_features(self, features_train: np.ndarray, y_train: np.ndarray) -> None:
        n_top      = self.hparams.n_top
        n_channels = features_train.shape[1]
        n_times_r  = features_train.shape[-1]
        classes    = np.unique(y_train)
        ref_freq   = np.zeros((n_channels, len(classes), n_top), dtype=np.int64)
        ref_time   = np.zeros((n_channels, len(classes), n_top), dtype=np.int64)
        ref_phase  = np.zeros((n_channels, len(classes), n_top), dtype=np.float64)
        for c, label in enumerate(classes):
            in_class   = np.flatnonzero(y_train == label)
            phasor_sum = None
            for start in range(0, len(in_class), self.hparams.batch_size):
                phasor = 1j * features_train[in_class[start:start + self.hparams.batch_size]]
                np.exp(phasor, out=phasor)
                part       = np.sum(phasor, axis=0)
                phasor_sum = part if phasor_sum is None else phasor_sum + part
                del phasor
            mean       = phasor_sum / len(in_class)
            itc        = np.abs(mean)
            mean_phase = np.angle(mean)
            top = np.argsort(itc.reshape(n_channels, -1), axis=1)[:, ::-1][:, :n_top]
            ref_freq[:, c], ref_time[:, c] = np.unravel_index(top, (len(self.freqs), n_times_r))
            ref_phase[:, c] = np.take_along_axis(mean_phase.reshape(n_channels, -1), top, axis=1)
        self._ref_freq  = ref_freq.reshape(n_channels, -1)
        self._ref_time  = ref_time.reshape(n_channels, -1)
        self._ref_phase = ref_phase.reshape(n_channels, -1)

    def transform_from_trial_features(self, features: np.ndarray) -> np.ndarray:
        hp = self.hparams
        n_trials, n_channels = features.shape[:2]
        out = np.zeros((n_trials, n_channels, hp.n_top, 3), dtype=np.float32)
        for ch in range(n_channels):
            at_ref = features[:, ch, self._ref_freq[ch], self._ref_time[ch]]
            err    = _phase_error(at_ref, self._ref_phase[ch][None, :], hp.phase_error)
            best   = np.argsort(err, axis=1)[:, :hp.n_top]
            out[:, ch, :, 0] = self.freqs[self._ref_freq[ch][best]]
            out[:, ch, :, 1] = hp.time_origin + (self._ref_time[ch][best] + self._offset) / self.specs.sfreq
            out[:, ch, :, 2] = np.take_along_axis(err, best, axis=1)
        return out.reshape(n_trials, -1)
