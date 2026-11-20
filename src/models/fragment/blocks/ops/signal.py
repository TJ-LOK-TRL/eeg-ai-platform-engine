# src/models/fragment/blocks/ops/signal.py
"""
Signal AutoBlocks — act on the time axis (last dimension), no learned parameters.

    SincResample(orig_freq, new_freq) — sinc-interpolation resampling (torchaudio)

For the visual block system: each class here = one palette node in the "Signal" group.
"""
from __future__ import annotations

import torch.nn as nn
from torchaudio.transforms import Resample as _TorchaudioResample

from src.models.fragment.core import AutoBlockBase, InShape


class SincResample(AutoBlockBase):
    """
    Resamples the last (time) axis from orig_freq to new_freq with
    torchaudio.transforms.Resample, both rates rounded to integers.
    Identity when round(orig_freq) <= new_freq: only downsampling happens.
    The output length follows from a dry-run, like every AutoBlockBase.

    Parameters
    ----------
    orig_freq : float
        Rate of the input, usually $sfreq.
    new_freq : int
        Target rate.
    """

    def __init__(self, orig_freq: float, new_freq: int) -> None:
        self._orig_freq = orig_freq
        self._new_freq  = new_freq

    def build(self, in_shape: InShape) -> nn.Module:
        if round(self._orig_freq) > self._new_freq:
            return _TorchaudioResample(orig_freq=round(self._orig_freq), new_freq=self._new_freq)
        return nn.Identity()
