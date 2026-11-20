# src/models/encoders/wavelet_scattering_encoder.py
from typing import Optional
from dataclasses import dataclass

import numpy as np
import torch
from kymatio.torch import Scattering1D as TORCH_Scattering1D

from src.data.data_specs import DataSpecs
from src.models.core.base_hparams import BaseHParams
from src.models.core.base_encoder import BaseEncoder
from src.utils.torch_utils import resolve_device


# ------------------------------------------------------------------
# HParams
# ------------------------------------------------------------------

@dataclass
class WaveletScatteringV1HParams(BaseHParams):
    J: int = 6
    Q: int = 8


@dataclass
class WaveletScatteringV2HParams(BaseHParams):
    J: int = 3
    Q: int = 1


@dataclass
class WaveletScatteringV3HParams(BaseHParams):
    J: int = 6
    Q: int = 2


# ------------------------------------------------------------------
# V1 — torch backend, mean over time
# ------------------------------------------------------------------

class WaveletScatteringEncoderV1(BaseEncoder[WaveletScatteringV1HParams]):
    """
    Wavelet Scattering Network feature extractor (Mallat 2012).
    Captures time-frequency structure stable to deformations.
    Uses kymatio — pip install kymatio.

    Backend: torch (GPU-accelerated when available, falls back to CPU).
    Aggregation: mean over time per coefficient.

    Previously used kymatio's numpy backend - switched to torch for the
    identical (J, Q) transform after measuring ~200x faster on an A100 at
    128 channels (this class's numpy-vs-torch overhead, not a GPU-vs-CPU
    algorithm change: same math, same aggregation, only the execution
    engine differs). Verified numerically equivalent to within float32's
    own precision (~1e-7, the same order as float32's machine epsilon,
    not bit-for-bit identical - see git history for the measurement).
    device is a constructor-only argument, never part of
    get_hyperparams(), so on-disk caches keyed by (class name, J, Q) are
    unaffected by this change.

    Input:  (n_trials, n_channels, n_times)
    Output: (n_trials, n_channels * n_scattering_coeffs)
    """

    _BATCH_SIZE: int = 512  # max signals per scattering call to bound peak RAM

    def __init__(
        self,
        specs:   DataSpecs,
        hparams: WaveletScatteringV1HParams,
        *,
        device:  Optional[str] = None,
    ):
        super().__init__(specs=specs, hparams=hparams)
        self.J      = hparams.J
        self.Q      = hparams.Q
        self.device = resolve_device(device)
        self._scattering = None

    def trial_features(self, X: np.ndarray) -> np.ndarray:
        """
        Scattering transform doesn't depend on y or the split - it's a
        fixed, unsupervised transform determined by (J, Q, n_times).
        Lazily builds the (somewhat expensive) Scattering1D object once,
        on first call, since n_times is fixed for a given dataset.
        """
        if self._scattering is None:
            n_times: int     = X.shape[2]
            self._scattering = TORCH_Scattering1D(J=self.J, shape=n_times, Q=self.Q).to(self.device)

        n_trials, n_channels, _ = X.shape
        x_flat = torch.from_numpy(X).float().reshape(n_trials * n_channels, -1)

        # Process in batches to avoid OOM on large datasets (e.g. n_trials*n_channels >> 10k)
        chunks = []
        for start in range(0, len(x_flat), self._BATCH_SIZE):
            batch = x_flat[start:start + self._BATCH_SIZE].to(self.device)
            sx    = self._scattering(batch)          # (B, coeffs, time_low_res)
            chunks.append(sx.mean(dim=-1).cpu())

        features = torch.cat(chunks, dim=0)          # (N*C, n_coeffs)
        return features.reshape(n_trials, -1).numpy().astype(np.float32)

    def clone(self) -> 'WaveletScatteringEncoderV1':
        return WaveletScatteringEncoderV1(
            specs=self.specs,
            hparams=WaveletScatteringV1HParams(J=self.J, Q=self.Q),
            device=self.device,
        )


# ------------------------------------------------------------------
# V2 — torch backend, mean + std per coefficient
# ------------------------------------------------------------------

class WaveletScatteringEncoderV2(BaseEncoder[WaveletScatteringV2HParams]):
    """
    Wavelet Scattering — torch backend, GPU-accelerated batch processing.
    Aggregation: mean + std over time per coefficient.

    Input:  (n_trials, n_channels, n_times)
    Output: (n_trials, n_channels * n_coeffs * 2)
    """

    _BATCH_SIZE: int = 512

    def __init__(
        self,
        specs:   DataSpecs,
        hparams: WaveletScatteringV2HParams,
        *,
        device:  Optional[str] = None,
    ):
        super().__init__(specs=specs, hparams=hparams)
        self.J      = hparams.J
        self.Q      = hparams.Q
        self.device = resolve_device(device)
        self._scattering = None

    def trial_features(self, X: np.ndarray) -> np.ndarray:
        """
        Scattering transform doesn't depend on y or the split - it's a
        fixed, unsupervised transform determined by (J, Q, n_times).
        Lazily builds the (somewhat expensive) Scattering1D object once,
        on first call, since n_times is fixed for a given dataset.
        """
        if self._scattering is None:
            n_times: int     = X.shape[2]
            self._scattering = TORCH_Scattering1D(J=self.J, shape=n_times, Q=self.Q).to(self.device)

        n_trials, n_channels, _ = X.shape
        x_flat = torch.from_numpy(X).float().reshape(n_trials * n_channels, -1)

        chunks = []
        for start in range(0, len(x_flat), self._BATCH_SIZE):
            batch = x_flat[start:start + self._BATCH_SIZE].to(self.device)
            sx    = self._scattering(batch)          # (B, coeffs, time_low_res)
            mu    = sx.mean(dim=-1)
            std   = sx.std(dim=-1)
            chunks.append(torch.cat([mu, std], dim=-1).cpu())

        features = torch.cat(chunks, dim=0)          # (N*C, coeffs*2)
        return features.reshape(n_trials, -1).numpy()

    def clone(self) -> 'WaveletScatteringEncoderV2':
        return WaveletScatteringEncoderV2(
            specs=self.specs,
            hparams=WaveletScatteringV2HParams(J=self.J, Q=self.Q),
            device=self.device,
        )


# ------------------------------------------------------------------
# V3 — torch backend, mean + std + max + skew per coefficient
# ------------------------------------------------------------------

class WaveletScatteringEncoderV3(BaseEncoder[WaveletScatteringV3HParams]):
    """
    Wavelet Scattering — torch backend, rich statistics aggregation.
    Aggregation: mean + std + max + skewness per coefficient.

    Input:  (n_trials, n_channels, n_times)
    Output: (n_trials, n_channels * n_coeffs * 4)
    """

    _BATCH_SIZE: int = 512

    def __init__(
        self,
        specs:   DataSpecs,
        hparams: WaveletScatteringV3HParams,
        *,
        device:  Optional[str] = None,
    ):
        super().__init__(specs=specs, hparams=hparams)
        self.J      = hparams.J
        self.Q      = hparams.Q
        self.device = resolve_device(device)
        self._scattering = None

    def trial_features(self, X: np.ndarray) -> np.ndarray:
        """
        Scattering transform doesn't depend on y or the split - it's a
        fixed, unsupervised transform determined by (J, Q, n_times).
        Lazily builds the (somewhat expensive) Scattering1D object once,
        on first call, since n_times is fixed for a given dataset.
        """
        if self._scattering is None:
            n_times: int     = X.shape[2]
            self._scattering = TORCH_Scattering1D(J=self.J, shape=n_times, Q=self.Q).to(self.device)

        n_trials, n_channels, _ = X.shape
        x_flat = torch.from_numpy(X).float().reshape(n_trials * n_channels, -1)

        chunks = []
        for start in range(0, len(x_flat), self._BATCH_SIZE):
            batch      = x_flat[start:start + self._BATCH_SIZE].to(self.device)
            sx         = self._scattering(batch)                           # (B, coeffs, time_res)
            mu         = sx.mean(dim=-1)
            std        = sx.std(dim=-1)
            max_val, _ = sx.max(dim=-1)
            skew       = ((sx - mu.unsqueeze(-1)) ** 3).mean(dim=-1) / (std ** 3 + 1e-6)
            chunks.append(torch.cat([mu, std, max_val, skew], dim=-1).cpu())

        features = torch.cat(chunks, dim=0)                                # (N*C, coeffs*4)
        return features.reshape(n_trials, -1).numpy()

    def clone(self) -> 'WaveletScatteringEncoderV3':
        return WaveletScatteringEncoderV3(
            specs=self.specs,
            hparams=WaveletScatteringV3HParams(J=self.J, Q=self.Q),
            device=self.device,
        )


# ------------------------------------------------------------------
# Alias — TODO: remove later
# ------------------------------------------------------------------

WaveletScatteringEncoder = WaveletScatteringEncoderV1