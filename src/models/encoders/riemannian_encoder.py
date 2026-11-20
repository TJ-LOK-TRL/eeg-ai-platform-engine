# src/models/encoders/riemannian_encoder.py
import numpy as np
from dataclasses import dataclass
from typing import Optional
from pyriemann.tangentspace import TangentSpace
from threadpoolctl import threadpool_limits

from src.data.data_specs import DataSpecs
from src.models.core.base_hparams import BaseHParams
from src.models.core.base_encoder import BaseEncoder
from src.preprocessing.transforms.covariance import fast_oas_covariances


@dataclass
class RiemannianHParams(BaseHParams):
    pass  # no hyperparameters - for a band-decomposed version, see FilterBankEncoder


class RiemannianEncoder(BaseEncoder[RiemannianHParams]):
    """
    Covariance + Tangent Space feature extractor.
    Pair with EncoderClassifierWrapper.
    fit() required — TangentSpace must be fitted on training covariances.

    For a filter-bank version (fit one Riemannian encoder per frequency
    band, concatenate), wrap this in
    src.models.wrappers.filter_bank_encoder.FilterBankEncoder instead of
    adding band logic here — keeps this encoder single-responsibility.
    """

    def __init__(self, specs: DataSpecs, hparams: RiemannianHParams) -> None:
        super().__init__(specs=specs, hparams=hparams)
        self._ts: Optional[TangentSpace] = None

    def trial_features(self, X: np.ndarray) -> np.ndarray:
        """
        Per-trial covariance - the split-independent part of fit()/
        extract_features(). Confirmed empirically that OAS covariance is
        computed independently per trial, regardless of which other trials
        are in the batch (safe to cache per trial and reuse across
        different train/test splits of the same data).

        fast_oas_covariances() is a direct, bit-for-bit equivalent of
        pyriemann.estimation.Covariances('oas').fit_transform() - measured
        ~50x faster at 128 channels (pyriemann's 'oas' path delegates to
        sklearn.covariance.OAS per trial, whose per-call overhead dominates
        at EEG trial sizes) - see src/preprocessing/transforms/covariance.py.
        """
        with threadpool_limits(limits=1):
            return fast_oas_covariances(X.astype(np.float64))

    def fit_from_trial_features(self, features_train: np.ndarray, y_train: np.ndarray) -> None:
        """
        Fit the tangent-space reference from already-computed covariances.
        features_train: (n_trials, n_channels, n_channels), as returned by trial_features().

        threadpool_limits(1): TangentSpace's Frechet-mean solver calls
        np.linalg.eigh many times on small (n_channels, n_channels)
        matrices - an unthreaded BLAS finishes each call almost instantly,
        while a multi-threaded one (this machine defaults to using all
        cores per call) pays thread-coordination overhead far larger than
        the work itself. Measured ~50-100x faster at 128 channels with
        this scoped, not global (see git history for why global was
        rejected: it measurably slows down the classifier step that runs
        after this, e.g. SVM's own GridSearchCV benefits from full
        threading on a single, larger computation).
        """
        with threadpool_limits(limits=1):
            ts = TangentSpace()
            ts.fit(features_train)
            self._ts = ts

    def transform_from_trial_features(self, features: np.ndarray) -> np.ndarray:
        """
        Project already-computed covariances onto the fitted tangent space.
        features: (n_trials, n_channels, n_channels), as returned by trial_features().
        """
        with threadpool_limits(limits=1):
            return self._ts.transform(features)