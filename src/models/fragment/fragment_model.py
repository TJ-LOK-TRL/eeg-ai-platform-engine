# src/models/fragment/fragment_model.py
from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import List, Optional

import torch
import torch.nn as nn

from src.data.data_specs import DataSpecs
from src.input_adapters.cnn1d_adapter import CNN1DAdapter
from src.models.core.base_hparams import BaseHParams
from src.models.core.base_nn import BaseNN, ArchWithFeatures
from src.models.fragment.blocks.primitive import InitSpec, apply_default_init, resolve_init
from src.models.fragment.core import AutoBlock, Chain


class _ChainArch(nn.Module):
    """Thin ArchWithFeatures adapter around a built Chain."""

    def __init__(self, chain: nn.Module) -> None:
        super().__init__()
        self._chain = chain

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._chain(x)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        return self._chain(x)


@dataclass
class FragmentHParams(BaseHParams):
    """Marker HParams for FragmentModel — architecture is defined by the blocks list."""
    pass


class FragmentModel(BaseNN[FragmentHParams]):
    """
    Fragment-assembled neural network model.

    Follows the standard BaseNN pattern: (specs, hparams, *, blocks).
    The blocks list defines the full architecture as a sequential Chain.

    Parameters
    ----------
    specs  : DataSpecs
    hparams: FragmentHParams
    blocks : keyword-only — list of AutoBlock instances
    init   : keyword-only — default weight initialisation for the whole network: applied to
             every layer whose weight has 2 or more dimensions (convs, linear, embeddings; not
             normalisation layers), bias set to 0, except layers that already have an init.
             None keeps every layer's own initialisation.
    """

    def __init__(
        self,
        specs:   DataSpecs,
        hparams: FragmentHParams,
        *,
        blocks:  List[AutoBlock],
        init:    Optional[InitSpec] = None,
    ) -> None:
        if init is not None:
            resolve_init(init)
        chain = Chain(blocks, in_shape=(specs.n_channels, specs.n_times))
        super().__init__(
            specs=         specs,
            hparams=       hparams,
            arch=          _ChainArch(chain),
            input_adapter= CNN1DAdapter(),
        )
        self._blocks_orig = list(blocks)
        self._init        = init
        if init is not None:
            apply_default_init(self, init, mark=False)

    def clone(self) -> 'FragmentModel':
        return FragmentModel(
            specs=   copy.deepcopy(self.specs),
            hparams= copy.deepcopy(self.hparams),
            blocks=  copy.deepcopy(self._blocks_orig),
            init=    self._init,
        )
