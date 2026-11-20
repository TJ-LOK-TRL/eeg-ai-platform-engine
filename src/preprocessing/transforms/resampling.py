# src/preprocessing/transforms/resampling.py
import numpy as np

from src.data.data_specs import DataSpecs
from src.preprocessing.base_preprocessor import BasePreprocessor


class Resample(BasePreprocessor):
    """
    Resample along time from sfreq_in to sfreq_out with MNE's FFT method and the arguments
    mne.Epochs.resample uses (npad='auto', window='auto', pad='edge'): n samples become
    round(n * sfreq_out / sfreq_in). Equal rates leave the data unchanged. Computed in float64;
    the output keeps the input's dtype.
    """

    def __init__(self, sfreq_in: float, sfreq_out: float):
        if sfreq_in <= 0 or sfreq_out <= 0:
            raise ValueError(f'sampling rates must be positive, got {sfreq_in} and {sfreq_out}.')
        self.sfreq_in, self.sfreq_out = float(sfreq_in), float(sfreq_out)

    def fit(self, X: np.ndarray) -> 'Resample':
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.sfreq_in == self.sfreq_out:
            return X
        from mne.filter import resample
        return resample(np.asarray(X, dtype=np.float64), up=self.sfreq_out, down=self.sfreq_in, npad='auto',
                        window='auto', pad='edge', method='fft', verbose=False).astype(X.dtype, copy=False)

    def output_specs(self, specs: DataSpecs) -> DataSpecs:
        return DataSpecs(n_channels=specs.n_channels, n_classes=specs.n_classes,
                         n_times=int(round(specs.n_times * self.sfreq_out / self.sfreq_in)), sfreq=self.sfreq_out)

    def __repr__(self) -> str:
        return f'Resample(sfreq_in={self.sfreq_in}, sfreq_out={self.sfreq_out})'
