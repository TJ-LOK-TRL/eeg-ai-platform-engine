# src/models/encoders/fbcsp_encoder.py
"""
Filter Bank CSP (FBCSP) feature extractor — self-contained version.

The encoder applies bandpass filtering internally, so it accepts the
standard EEG input shape (n_trials, n_channels, n_times) like every
other encoder in the framework.

Reference:
    Ang et al. (2008). Filter bank common spatial pattern (FBCSP) in
    brain-computer interface. IJCNN.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from sklearn.preprocessing import LabelEncoder
from mne.decoding import CSP
from threadpoolctl import threadpool_limits

from src.data.data_specs import DataSpecs
from src.models.core.base_hparams import BaseHParams
from src.models.core.base_encoder import BaseEncoder
from src.models.encoders.csp_encoder import csp_rank


# Default frequency bands used in the original FBCSP paper (Hz)
_DEFAULT_BANDS: List[Tuple[float, float]] = [
    (4,  8),   # theta
    (8,  12),  # alpha
    (12, 16),
    (16, 20),
    (20, 24),
    (24, 28),
    (28, 32),
    (32, 36),
    (36, 40),
]


@dataclass
class FBCSPHParams(BaseHParams):
    n_components: int                       = 4
    bands:        List[Tuple[float, float]] = field(default_factory=lambda: _DEFAULT_BANDS)
    reg:          Optional[str]             = None
    log:          bool                      = True


class FBCSPEncoder(BaseEncoder[FBCSPHParams]):
    """
    Filter Bank CSP feature extractor.

    Applies bandpass filtering per frequency band internally, then fits
    one CSP per band and concatenates the resulting features.

    Input:  (n_trials, n_channels, n_times)   <- standard framework shape
    Output: (n_trials, n_bands * n_components)

    Args:
        specs:   dataset properties — sfreq is read from here.
        hparams: n_components, bands, reg, log.
    """

    def __init__(self, specs: DataSpecs, hparams: FBCSPHParams) -> None:
        super().__init__(specs=specs, hparams=hparams)
        self.n_components = hparams.n_components
        self.bands        = hparams.bands
        self.reg          = hparams.reg
        self.log          = hparams.log
        self.sfreq        = specs.sfreq
        self._csp_list:     List[CSP] = []
        self._label_encoder = LabelEncoder()

    def _bandpass(self, X: np.ndarray, fmin: float, fmax: float) -> np.ndarray:
        """
        Apply a zero-phase FIR bandpass filter to X.
        X: (n_trials, n_channels, n_times)
        Returns same shape.
        """
        from mne.filter import filter_data
        return filter_data(
            X.astype(np.float64),
            sfreq=self.sfreq,
            l_freq=fmin,
            h_freq=fmax,
            method='fir',
            fir_window='hamming',
            verbose=False,
        ).astype(np.float32)

    def _apply_filterbank(self, X: np.ndarray) -> np.ndarray:
        """
        Filter X into each band.
        Returns (n_trials, n_bands, n_channels, n_times).
        """
        bands_data = [self._bandpass(X, fmin, fmax) for fmin, fmax in self.bands]
        return np.stack(bands_data, axis=1)

    def trial_features(self, X: np.ndarray) -> np.ndarray:
        """
        Filterbank output - the split-independent part of fit()/extract_features().
        Returns (n_trials, n_bands, n_channels, n_times).
        """
        return self._apply_filterbank(X)

    def fit_from_trial_features(self, features_train: np.ndarray, y_train: np.ndarray) -> None:
        """
        Fit one CSP per band from already-filtered trials.
        features_train: (n_trials, n_bands, n_channels, n_times), as returned by trial_features().
        """
        n_bands = features_train.shape[1]
        y_enc   = self._label_encoder.fit_transform(y_train)
        self._csp_list = []

        # threadpool_limits(1): see CSPEncoder.fit_from_trial_features - here
        # it's paid once per band (up to 9x), so the win compounds.
        with threadpool_limits(limits=1):
            for i in range(n_bands):
                X_band = features_train[:, i, :, :]
                # csp_rank: skips mne's SVD rank estimate when the band is clearly
                # full rank (bit-identical filters), see csp_encoder.py.
                csp    = CSP(n_components=self.n_components, reg=self.reg, log=self.log,
                             rank=csp_rank(X_band))
                csp.fit(X_band, y_enc)
                self._csp_list.append(csp)

    def transform_from_trial_features(self, features: np.ndarray) -> np.ndarray:
        """
        Extract CSP features per band from already-filtered trials, concatenate.
        features: (n_trials, n_bands, n_channels, n_times), as returned by trial_features().
        Returns: (n_trials, n_bands * n_components)
        """
        band_features: List[np.ndarray] = []
        for i, csp in enumerate(self._csp_list):
            X_band = features[:, i, :, :]
            band_features.append(csp.transform(X_band))

        return np.concatenate(band_features, axis=1)