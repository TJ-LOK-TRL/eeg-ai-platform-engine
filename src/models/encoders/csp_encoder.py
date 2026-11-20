# src/models/encoders/csp_encoder.py
import numpy as np
from typing import Optional
from dataclasses import dataclass
from sklearn.preprocessing import LabelEncoder
from mne.decoding import CSP
from threadpoolctl import threadpool_limits

from src.data.data_specs import DataSpecs
from src.models.core.base_hparams import BaseHParams
from src.models.core.base_encoder import BaseEncoder


# mne's CSP with rank=None estimates the data rank from an SVD of all trials
# concatenated (np.hstack(X)), which made CSP.fit() 2.5x-3x slower at 22 and
# 128 channels (measured). It declares full rank when the smallest singular value
# exceeds n_channels * float64 eps * the largest (~1e-14 relative) and then
# runs exactly the code rank='full' runs. csp_rank() resolves singular value
# ratios down to ~1e-8 from the (n_channels, n_channels) Gram matrix, so a
# ratio above this margin means mne would find full rank as well: rank='full'
# then gives bit-identical filters without the SVD. Anything below it (a flat
# or duplicated channel, an average reference computed in float64, ...) keeps
# mne's own estimate, since rank='full' fails outright on such data.
_FULL_RANK_MARGIN = 1e-6


def csp_rank(X: np.ndarray) -> Optional[str]:
    """
    rank= argument for mne's CSP: 'full' when X (n_trials, n_channels, n_times)
    is clearly full rank, else None (mne estimates the rank itself).
    """
    n_channels = X.shape[1]
    gram = np.zeros((n_channels, n_channels))
    # Blocks of trials keep the float64 copy small (np.hstack(X) of a whole
    # 128-channel dataset is ~1 GB).
    for start in range(0, len(X), 64):
        block = np.hstack(X[start:start + 64]).astype(np.float64)
        gram += block @ block.T
    if not np.all(np.isfinite(gram)):
        return None
    eigvals = np.linalg.eigvalsh(gram)
    if eigvals[-1] <= 0:
        return None
    ratio = np.sqrt(max(eigvals[0], 0.0) / eigvals[-1])
    return 'full' if ratio > _FULL_RANK_MARGIN else None


@dataclass
class CSPHParams(BaseHParams):
    n_components: int           = 4
    reg:          Optional[str] = None
    log:          bool          = True


class CSPEncoder(BaseEncoder[CSPHParams]):
    """
    CSP spatial filter feature extractor.
    Pair with EncoderClassifierWrapper.
    fit() requires y — CSP needs class labels to learn spatial filters.
    """

    def __init__(self, specs: DataSpecs, hparams: CSPHParams):
        super().__init__(specs=specs, hparams=hparams)
        self.n_components = hparams.n_components
        self.reg          = hparams.reg
        self.log          = hparams.log
        self._csp           = CSP(n_components=hparams.n_components, reg=hparams.reg, log=hparams.log)
        self._label_encoder = LabelEncoder()

    def trial_features(self, X: np.ndarray) -> np.ndarray:
        # No split-independent precompute worth caching - CSP.fit() on raw X
        # is itself the (split-dependent) supervised step, see below.
        return X

    def fit_from_trial_features(self, features_train: np.ndarray, y_train: np.ndarray) -> None:
        # threadpool_limits(1): mne's CSP.fit() ends in a single generalized
        # eigendecomposition of a (n_channels, n_channels) matrix - measured
        # (median of 5 runs) 1.3x-3x faster and less variable unthreaded,
        # at every channel count from 15 to 128, than left to this
        # machine's default of spreading across all 32 cores for one small
        # matrix op (same root cause as RiemannianEncoder's TangentSpace).
        y_enc = self._label_encoder.fit_transform(y_train)
        with threadpool_limits(limits=1):
            # Built here, not in __init__: mne binds rank into the CSP's
            # covariance estimator at construction, so setting .rank later
            # has no effect.
            self._csp = CSP(n_components=self.n_components, reg=self.reg, log=self.log,
                            rank=csp_rank(features_train))
            self._csp.fit(features_train, y_enc)

    def transform_from_trial_features(self, features: np.ndarray) -> np.ndarray:
        return self._csp.transform(features)