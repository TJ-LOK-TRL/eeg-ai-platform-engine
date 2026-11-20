# src/models/nn/architectures/gnn_architecture.py
"""
Spatial GNN for EEG — electrodes as graph nodes.

Input layout: (batch, n_channels, n_times) — via CNN1DAdapter, no reshape.

Block structure:
    Two depthwise/grouped Conv1d+pool stages per channel (temporal_kernel1,
      pool1, then temporal_kernel2, pool2; groups=n_channels throughout, so
      time gets mixed within a node's own filters only — never across
      nodes here, that only happens in the GCN layers below) → gradual
      temporal reduction, then AdaptiveAvgPool1d(1) → per-node feature vector.
      (v1 of this file collapsed the full trial to 1 timestep in a single
      conv+global-pool step, which destroyed virtually all temporal
      structure before the GCN ever saw it — that's why it never learned
      past chance. This two-stage version reduces time gradually instead,
      the same principle EEGNet/DeepConvNet use.)
    K graph-conv layers over a fixed electrode adjacency (spectral mixing
      across neighbouring channels, weights shared across nodes)
    Global mean-pool over nodes → Linear(n_classes)

The adjacency (GraphConv.adjacency) is precomputed from electrode positions
and passed in fixed at construction time — see GNNModel. It is a buffer,
not a parameter: this graph is not learned.
"""

import torch
import torch.nn as nn


class GraphConv(nn.Module):
    """One GCN layer: H' = A_norm @ H @ W. A_norm is fixed, not learned."""

    def __init__(self, in_features: int, out_features: int, adjacency: torch.Tensor):
        super().__init__()
        self.register_buffer('adjacency', adjacency)  # (n_nodes, n_nodes)
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, n_nodes, in_features)
        x = torch.einsum('ij,bjf->bif', self.adjacency, x)  # mix neighbours
        return self.linear(x)


class GNNArchitecture(nn.Module):
    def __init__(
        self,
        n_classes:        int,
        n_channels:       int,
        n_times:          int,
        adjacency:        torch.Tensor,
        temporal_filters: int   = 8,
        temporal_kernel1: int   = 25,
        pool1:            int   = 4,
        temporal_kernel2: int   = 15,
        pool2:            int   = 4,
        gcn_hidden:       int   = 32,
        gcn_layers:       int   = 2,
        dropout:          float = 0.5,
    ):
        super().__init__()
        self.n_channels = n_channels
        n_node_features  = n_channels * temporal_filters

        self.temporal = nn.Sequential(
            # stage 1: per-channel temporal filters (groups=n_channels — each
            # node's temporal_filters outputs come only from that node's own
            # input channel, no cross-node mixing)
            nn.Conv1d(
                n_channels, n_node_features,
                kernel_size=temporal_kernel1, padding=temporal_kernel1 // 2,
                groups=n_channels, bias=False,
            ),
            nn.BatchNorm1d(n_node_features),
            nn.ELU(),
            nn.AvgPool1d(pool1),
            nn.Dropout(dropout),
            # stage 2: mix the temporal_filters channels within each node
            # (groups=n_channels keeps nodes isolated from each other still)
            nn.Conv1d(
                n_node_features, n_node_features,
                kernel_size=temporal_kernel2, padding=temporal_kernel2 // 2,
                groups=n_channels, bias=False,
            ),
            nn.BatchNorm1d(n_node_features),
            nn.ELU(),
            nn.AvgPool1d(pool2),
            nn.Dropout(dropout),
            nn.AdaptiveAvgPool1d(1),
        )

        gcn_dims = [temporal_filters] + [gcn_hidden] * gcn_layers
        self.gcn_layers = nn.ModuleList([
            GraphConv(gcn_dims[i], gcn_dims[i + 1], adjacency)
            for i in range(gcn_layers)
        ])
        self.gcn_act = nn.ELU()
        self.dropout = nn.Dropout(dropout)

        with torch.no_grad():
            dummy = torch.zeros(1, n_channels, n_times)
            feat_dim = self.extract_features(dummy).shape[1]

        self.feat_dim  = feat_dim
        self.classifier = nn.Linear(feat_dim, n_classes)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Backbone output before classifier.
        Shape: (batch, gcn_hidden)
        """
        batch = x.shape[0]
        h = self.temporal(x)                    # (batch, n_channels*F1, 1)
        h = h.view(batch, self.n_channels, -1)   # (batch, n_channels, F1)

        for layer in self.gcn_layers:
            h = self.dropout(self.gcn_act(layer(h)))

        return h.mean(dim=1)  # global mean-pool over nodes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.extract_features(x))
