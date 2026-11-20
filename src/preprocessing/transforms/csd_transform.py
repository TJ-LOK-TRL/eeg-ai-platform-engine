# src/preprocessing/transforms/csd_transform.py
import numpy as np
import mne
from typing import Sequence

from src.preprocessing.base_preprocessor import BasePreprocessor


class CSDTransform(BasePreprocessor):
    """
    Current Source Density (CSD) / Surface Laplacian - Perrin et al.
    (1989) spherical spline implementation, via
    mne.preprocessing.compute_current_source_density.

    Applies the second spatial derivative of the scalp topography to each
    trial, computed as a fixed (n_channels, n_channels) spatial filter
    from the montage geometry alone - not fit from the data, deterministic,
    identical behaviour on train/val/test, no leakage risk. Cancels volume
    conduction: each channel's smeared potential is replaced by an estimate
    of the underlying current source directly beneath it, sharpening the
    spatial discrimination between neighbouring channels before any
    per-channel or covariance-based encoder consumes the signal.

    Not an encoder - a preprocessing step, meant to run in the same
    pipeline position as ZScoreNormalizer, upstream of encoders such as
    HjorthEncoder, SpectralEncoder or SlidingRiemannianEncoder (41).

    Input/Output: (n_trials, n_channels, n_times), same shape (CSD changes
    neither channel count nor trial length).
    """

    def __init__(self, channel_names: Sequence[str], sfreq: float, montage_name: str = 'biosemi128') -> None:
        self.channel_names = list(channel_names)
        self.sfreq = sfreq
        self.montage_name = montage_name
        self._montage = mne.channels.make_standard_montage(montage_name)

    def fit(self, X: np.ndarray) -> 'CSDTransform':
        return self  # stateless - CSD depends only on montage geometry, not on X

    def transform(self, X: np.ndarray) -> np.ndarray:
        info = mne.create_info(ch_names=self.channel_names, sfreq=self.sfreq, ch_types='eeg')
        epochs = mne.EpochsArray(X.astype(np.float64), info, verbose=False)
        epochs.set_montage(self._montage, verbose=False)
        epochs_csd = mne.preprocessing.compute_current_source_density(epochs, verbose=False)
        return epochs_csd.get_data().astype(np.float32)

    def __repr__(self) -> str:
        return f'CSDTransform(montage={self.montage_name!r})'
