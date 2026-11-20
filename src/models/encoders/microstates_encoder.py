# src/models/encoders/microstates_encoder.py
import numpy as np
from dataclasses import dataclass
from typing import Optional

from src.data.data_specs import DataSpecs
from src.models.core.base_hparams import BaseHParams
from src.models.core.base_encoder import BaseEncoder


@dataclass
class MicrostatesHParams(BaseHParams):
    n_states: int = 4   # canonical EEG microstate count (A/B/C/D)
    n_init:   int = 5   # ModKMeans restarts (pycrostates default 100 is far too slow here)


class MicrostatesEncoder(BaseEncoder[MicrostatesHParams]):
    """
    EEG microstates feature extractor (Modified K-Means, via pycrostates).

    The only spatio-temporal-GLOBAL encoder in this study_1 - every other
    encoder here is per-channel (Hjorth, PSD, ...) or per-channel-pair
    (PLV, Coherence). Microstates instead cluster the full-scalp
    topography (the instantaneous voltage vector across all channels) at
    each timepoint into a small number of quasi-stable spatial patterns,
    then describes each trial by how it moves through those patterns
    over time - a genuinely different signal property (large-scale
    spatial configuration, not per-channel amplitude/frequency/phase).

    fit() clusters GFP-peak topographies from the training trials into
    n_states clusters (ModKMeans). extract_features() backfits every
    timepoint of each trial to its nearest cluster, then computes 3
    summary statistics per state: coverage (fraction of trial time),
    mean duration (samples per contiguous run), occurrence (run onsets
    per second). No real electrode montage is needed - ModKMeans
    clusters on the raw per-channel amplitude vectors (spatial
    correlation), not on geometric channel positions.

    Input:  (n_trials, n_channels, n_times)
    Output: (n_trials, n_states * 3)
    """

    def __init__(self, specs: DataSpecs, hparams: MicrostatesHParams) -> None:
        super().__init__(specs=specs, hparams=hparams)
        self.sfreq     = specs.sfreq
        self.n_states  = hparams.n_states
        self.n_init    = hparams.n_init
        self._info     = None
        self._km       = None

    def _make_info(self, n_channels: int):
        import mne
        ch_names = [f'ch{i}' for i in range(n_channels)]
        return mne.create_info(ch_names, self.sfreq, 'eeg')

    def _to_epochs(self, X: np.ndarray):
        import mne
        return mne.EpochsArray(X.astype(np.float64), self._info, verbose=False)

    def trial_features(self, X: np.ndarray) -> np.ndarray:
        # No split-independent precompute worth caching - ModKMeans clustering
        # is itself the (split-dependent, unsupervised) step, see below.
        return X

    def fit_from_trial_features(self, features_train: np.ndarray, y_train: np.ndarray) -> None:
        import mne
        from pycrostates.cluster import ModKMeans

        mne.set_log_level('ERROR')
        self._info = self._make_info(features_train.shape[1])
        epochs = self._to_epochs(features_train)

        self._km = ModKMeans(n_clusters=self.n_states, n_init=self.n_init, random_state=42)
        self._km.fit(epochs, n_jobs=-1, verbose=False)  # n_jobs=1 measured ~310s for 80 trials, -1 ~14s

    def transform_from_trial_features(self, features: np.ndarray) -> np.ndarray:
        epochs = self._to_epochs(features)
        seg    = self._km.predict(epochs, verbose=False)
        labels = seg.labels  # (n_trials, n_times), values in {-1, 0..n_states-1}

        n_trials = labels.shape[0]
        out = np.zeros((n_trials, self.n_states, 3), dtype=np.float32)

        for t in range(n_trials):
            seq = labels[t]
            n_times = len(seq)
            change  = np.where(np.diff(seq) != 0)[0] + 1
            starts  = np.concatenate([[0], change])
            ends    = np.concatenate([change, [n_times]])

            for state in range(self.n_states):
                coverage = float(np.sum(seq == state)) / n_times
                run_mask = seq[starts] == state
                durations = (ends - starts)[run_mask]
                mean_duration = float(durations.mean()) if len(durations) else 0.0
                occurrence    = float(len(durations)) / (n_times / self.sfreq)
                out[t, state] = [coverage, mean_duration, occurrence]

        return out.reshape(n_trials, -1)

    def clone(self) -> 'MicrostatesEncoder':
        return MicrostatesEncoder(specs=self.specs, hparams=self.hparams)
