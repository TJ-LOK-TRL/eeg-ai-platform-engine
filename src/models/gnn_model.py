# src/models/gnn_model.py
"""
GNNModel — spatial graph neural network over EEG electrodes.

Dataset-agnostic: channels are graph nodes, and the adjacency is a fixed
(non-learned) Gaussian k-NN graph built from electrode positions looked up
by name in an MNE standard montage. Which channel names / which montage to
use is caller-supplied config (GNNHParams.channel_names / montage_name),
not hardcoded here — this file has no knowledge of any specific dataset.
Works for any dataset whose channel names match a montage MNE ships
(biosemi128, standard_1020, etc.), as long as channel_names is given in
the exact order the dataset's channel axis uses.
"""

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Tuple

import numpy as np
import torch

from src.data.data_specs import DataSpecs
from src.input_adapters.cnn1d_adapter import CNN1DAdapter
from src.models.core.base_hparams import BaseHParams
from src.models.core.base_nn import BaseNN
from src.models.nn.architectures.gnn_architecture import GNNArchitecture


@lru_cache(maxsize=None)
def _montage_adjacency(channel_names: Tuple[str, ...], montage_name: str, knn_k: int) -> torch.Tensor:
    """
    Symmetric-normalized Gaussian k-NN adjacency (with self-loops) over the
    given channel names, positions looked up from an MNE standard montage,
    in the given channel order. Cached per (channel_names, montage_name,
    knn_k) — pure function of electrode geometry, never depends on data.
    """
    import mne
    montage = mne.channels.make_standard_montage(montage_name)
    ch_pos  = montage.get_positions()['ch_pos']

    missing = [ch for ch in channel_names if ch not in ch_pos]
    if missing:
        raise ValueError(
            f"channel(s) {missing} not found in montage '{montage_name}' "
            f'(has {len(ch_pos)} channels). Check GNNHParams.channel_names '
            f'matches the dataset and GNNHParams.montage_name is the right montage.'
        )
    coords = np.stack([ch_pos[name] for name in channel_names])  # (n_channels, 3)

    dist  = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    sigma = np.median(dist[dist > 0])
    weights = np.exp(-(dist ** 2) / (2 * sigma ** 2))

    n = len(channel_names)
    adjacency = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        neighbours = np.argsort(dist[i])[1:knn_k + 1]  # skip self (dist=0)
        adjacency[i, neighbours] = weights[i, neighbours]
    adjacency = np.maximum(adjacency, adjacency.T)  # symmetrize
    adjacency += np.eye(n, dtype=np.float32)         # self-loops

    # symmetric normalization: D^-1/2 A D^-1/2 (Kipf & Welling)
    degree     = adjacency.sum(axis=1)
    d_inv_sqrt = np.zeros_like(degree)
    nonzero    = degree > 0
    d_inv_sqrt[nonzero] = np.power(degree[nonzero], -0.5)
    adjacency_norm = d_inv_sqrt[:, None] * adjacency * d_inv_sqrt[None, :]

    return torch.tensor(adjacency_norm, dtype=torch.float32)


@dataclass
class GNNHParams(BaseHParams):
    # dataset-specific wiring — caller must set these to match the dataset
    # being used (e.g. InnerSpeech.CHANNELS['eeg'], 'biosemi128')
    channel_names: Tuple[str, ...] = field(default_factory=tuple)
    montage_name:  str             = 'biosemi128'

    temporal_filters: int   = 8
    temporal_kernel1: int   = 25
    pool1:            int   = 4
    temporal_kernel2: int   = 15
    pool2:            int   = 4
    gcn_hidden:       int   = 32
    gcn_layers:       int   = 2
    knn_k:            int   = 8
    dropout:          float = 0.5


class GNNModel(BaseNN[GNNHParams]):
    """Spatial GNN over an electrode montage (fixed graph, not learned)."""

    def __init__(self, specs: DataSpecs, hparams: GNNHParams):
        if not hparams.channel_names:
            raise ValueError(
                'GNNHParams.channel_names is required — set it to the channel '
                'name list in the exact order the dataset returns them '
                "(e.g. InnerSpeech.CHANNELS['eeg']), plus a "
                'matching GNNHParams.montage_name.'
            )
        if len(hparams.channel_names) != specs.n_channels:
            raise ValueError(
                f'GNNHParams.channel_names has {len(hparams.channel_names)} entries '
                f'but specs.n_channels={specs.n_channels}.'
            )

        adjacency = _montage_adjacency(
            tuple(hparams.channel_names), hparams.montage_name, hparams.knn_k
        )

        super().__init__(
            specs=specs,
            hparams=hparams,
            arch=GNNArchitecture(
                n_classes=specs.n_classes,
                n_channels=specs.n_channels,
                n_times=specs.n_times,
                adjacency=adjacency,
                temporal_filters=hparams.temporal_filters,
                temporal_kernel1=hparams.temporal_kernel1,
                pool1=hparams.pool1,
                temporal_kernel2=hparams.temporal_kernel2,
                pool2=hparams.pool2,
                gcn_hidden=hparams.gcn_hidden,
                gcn_layers=hparams.gcn_layers,
                dropout=hparams.dropout,
            ),
            input_adapter=CNN1DAdapter(),
        )
