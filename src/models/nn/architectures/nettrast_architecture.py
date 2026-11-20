# src/models/nn/architectures/nettrast_architecture.py
"""
NetTraST (Network Transformer Spatio-Temporal) - Gallo & Corchs, IJCNN 2024,
"Thinking is Like Processing a Sequence of Spatial and Temporal Words"
(papers/thinkoutloud/inner_speech/Thinking_is_Like_Processing_a_Sequence_of_
Spatial_and_Temporal_Words.txt). Reports 40.8% mean accuracy on Thinking Out
Loud (10 subjects, 4-class, Inner Speech), vs. 36.1% for the previous best
(Gasparini et al.'s BiLSTM).

Two Conv1D branches turn one raw trial (n_channels, n_times) into two token
sequences ("spatial words" and "temporal words"):
  - spatial branch: x1 = raw.transpose -> (n_times, n_channels). A Conv1d
    with in_channels=n_times slides across the n_channels axis, so each
    output position mixes the *entire* time window for one electrode ->
    n_channels tokens of dim n_kernels (T1, spatial long-range deps).
  - temporal branch: x2 = raw -> (n_channels, n_times). A Conv1d with
    in_channels=n_channels slides across the n_times axis, so each output
    position mixes *all* electrodes for one instant -> n_times tokens of
    dim n_kernels (T2, temporal long-range deps).
T2's output sequence is resized (nearest-neighbour, matching the paper's
"resize... using the nearest neighbour upsampling/downsampling algorithm")
to T1's sequence length (n_channels) and the two summed, then fed to a
third, larger transformer (T3) before a linear classification head.

Deviations from the paper (not specified in the text):
  - Positional encoding: the paper never mentions one, despite using a
    vanilla (Vaswani) transformer that is otherwise permutation-invariant.
    Added sinusoidal positional encoding to T1/T2/T3 here, matching this
    repo's other transformer usage (TransformerBlock, CNNTransformerModel
    both default to it) - dropping it would make electrode/time order
    invisible to attention, which cannot be what was intended.
  - dim_feedforward is expressed here as a multiple of n_kernels
    (ff_scale) rather than the paper's raw value, to reuse this repo's
    existing TransformerBlock. For the Thinking Out Loud config the paper
    reports (n_kernels=128, dim_feedforward=256), ff_scale=2 reproduces
    it exactly.

Input: (batch, n_channels, n_times) - via CNN1DAdapter.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.nn.blocks.transformers.transformer import TransformerBlock


class NetTraSTArchitecture(nn.Module):
    def __init__(
        self,
        n_channels:    int,
        n_times:       int,
        n_classes:     int,
        n_kernels:     int   = 128,
        kernel_size:   int   = 3,
        n_heads:       int   = 4,
        ff_scale:      int   = 2,
        branch_layers: int   = 3,
        fusion_layers: int   = 5,
        linear_dim:    int   = 128,
        dropout:       float = 0.1,
        positional_encoding: bool = True,
    ):
        super().__init__()
        self.n_channels = n_channels
        pad = kernel_size // 2

        # Conv1D block: raw signal -> spatial / temporal spatiotemporal embeddings (STE)
        self.bn_spatial   = nn.BatchNorm1d(n_times)
        self.conv_spatial = nn.Conv1d(n_times, n_kernels, kernel_size, padding=pad)

        self.bn_temporal   = nn.BatchNorm1d(n_channels)
        self.conv_temporal = nn.Conv1d(n_channels, n_kernels, kernel_size, padding=pad)

        # T1 (spatial, seq_len=n_channels) / T2 (temporal, seq_len=n_times)
        self.t1 = TransformerBlock(
            embed_dim=n_kernels, num_heads=n_heads, num_layers=branch_layers,
            dropout=dropout, dim_feedforward_scale=ff_scale, max_len=n_channels,
            positional_encoding=positional_encoding,
        )
        self.t2 = TransformerBlock(
            embed_dim=n_kernels, num_heads=n_heads, num_layers=branch_layers,
            dropout=dropout, dim_feedforward_scale=ff_scale, max_len=n_times,
            positional_encoding=positional_encoding,
        )
        # T3 (fused, seq_len=n_channels - T2's output is resized down to this)
        self.t3 = TransformerBlock(
            embed_dim=n_kernels, num_heads=n_heads, num_layers=fusion_layers,
            dropout=dropout, dim_feedforward_scale=ff_scale, max_len=n_channels,
            positional_encoding=positional_encoding,
        )

        self.bn_fused = nn.BatchNorm1d(n_kernels)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(n_kernels * n_channels, linear_dim),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(linear_dim, n_classes)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, n_channels, n_times)
        x1 = self.bn_spatial(x.permute(0, 2, 1))    # (batch, n_times, n_channels)
        y1 = self.conv_spatial(x1)                   # (batch, n_kernels, n_channels)

        x2 = self.bn_temporal(x)                      # (batch, n_channels, n_times)
        y2 = self.conv_temporal(x2)                   # (batch, n_kernels, n_times)

        y1_o = self.t1(y1.permute(0, 2, 1))           # (batch, n_channels, n_kernels)
        y2_o = self.t2(y2.permute(0, 2, 1))           # (batch, n_times, n_kernels)

        # resize T2's output sequence to T1's length (nearest-neighbour)
        y2_o_resized = F.interpolate(
            y2_o.permute(0, 2, 1), size=self.n_channels, mode='nearest',
        ).permute(0, 2, 1)                             # (batch, n_channels, n_kernels)

        fused = y1_o + y2_o_resized                    # (batch, n_channels, n_kernels)
        yt_o  = self.t3(fused)                          # (batch, n_channels, n_kernels)

        yt_o = self.bn_fused(yt_o.permute(0, 2, 1))     # (batch, n_kernels, n_channels)
        return self.head(yt_o)                          # (batch, linear_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.extract_features(x))
