# src/models/nn/architectures/dlssnet_architecture.py
"""
DLSSNet (Wang, Xu, Jiang, Ding, Liu, Ma & Li 2026, "Interpretable dual-layer state space net for
capturing fine-grained temporal features in EEG-based motor imagery BCIs", Biomedical Signal
Processing and Control 120, 109826), following the authors' implementation
(github.com/ReidWa/DLSSNet: Model/DLSSNet/model_zhengjiao.py, layers_zhengjiao.py, the BCI2a
configuration args_zjBCIsingletrain_val.py and the trainer's loss).

Input layout: (batch, n_channels, n_times)  - via CNN1DAdapter.

    Functional state space representation (PatchEmbedding)
        causal zero padding -> spatial Conv2d (n_channels, 1), L1 max-norm 1 -> ELU
        temporal Conv2d (1, window), stride, L2 max-norm 0.25 -> BatchNorm -> ELU -> Dropout(0.25)
        1x1 Conv2d                                   -> (batch, n_frames, d_model)
    + sinusoidal positional encoding
    Encoder layers, each
        Task-relevance evaluation (TRE): Linear(d_model, 2) -> scores (relevant, irrelevant);
            frames scaled by sigmoid(relevance logit); attention mask over frame pairs that are
            both task-irrelevant (p > low_p)
        masked multi-head self-attention -> position-wise FFN (no bias) + residual -> LayerNorm
    Attention-based embedding (ABE): state_classes orthogonally initialized summary tokens appended
        to the sequence, multi-head attention, the summary outputs -> MLP classifier
    Subspace decoding block (training only): reconstructs the task-relevant frames of the
        (detached) embedding from the summary tokens with a softmax-free attention + FFN

Training loss (the authors' trainer): cross-entropy + MSE(reconstruction, relevant frames)
+ ||S S^T - I||_F of the summary tokens S, all weighted 1. The two auxiliary terms are exposed
through aux_loss(), which the trainer adds to the training loss.

The reference preprocesses BCI2a to 128 Hz, where the BCI2a configuration uses a 16-sample window
(125 ms) with stride 1; window and stride are given at that rate and scaled by sfreq / 128 so that
the functional patterns span the same time at any sampling rate.
"""

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from torch.ao.nn.quantizable import MultiheadAttention

_REF_SFREQ = 128.0


class Conv2dWithConstraint(nn.Conv2d):
    def __init__(self, *args, p: float = 2, max_norm: float = 1, **kwargs):
        self.max_norm = max_norm
        self.p        = p
        super().__init__(*args, **kwargs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # in place (same values as reassigning .data): the weight keeps its storage, so the
        # training step stays CUDA-graph capturable
        with torch.no_grad():
            self.weight.copy_(torch.renorm(self.weight, p=self.p, dim=0, maxnorm=self.max_norm))
        return super().forward(x)


class PatchEmbedding(nn.Module):
    def __init__(self, len_window: int, num_channel: int, d_model: int, frame_stride: int):
        super().__init__()
        self.spatial_conv = nn.Sequential(
            nn.ZeroPad2d((len_window - 1, 0, 0, 0)),
            Conv2dWithConstraint(1, d_model, kernel_size=(num_channel, 1), p=1, max_norm=1),
            nn.ELU(),
        )
        self.temporal_conv = nn.Sequential(
            Conv2dWithConstraint(d_model, d_model, kernel_size=(1, len_window),
                                 stride=(1, frame_stride), p=2, max_norm=0.25),
            nn.BatchNorm2d(d_model),
            nn.ELU(),
            nn.Dropout(0.25),
        )
        self.project = nn.Conv2d(d_model, d_model, kernel_size=(1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.unsqueeze(1)                          # (B, 1, C, T)
        x = self.spatial_conv(x)                    # (B, d_model, 1, T + len_window - 1)
        x = self.temporal_conv(x)                   # (B, d_model, 1, n_frames)
        x = self.project(x).squeeze(2)              # (B, d_model, n_frames)
        return x.transpose(1, 2)                    # (B, n_frames, d_model)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int):
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, :x.shape[1]]


class Pool(nn.Module):
    """Task Relevance Evaluation (TRE): scales each frame by its relevance and masks the attention
    between frames that are both task-irrelevant."""

    def __init__(self, d_model: int, dropout: float, low_p: float):
        super().__init__()
        self.low_p = low_p
        self.proj  = nn.Linear(d_model, 2)
        self.drop  = nn.Dropout(dropout)
        nn.init.xavier_uniform_(self.proj.weight)       # the reference's Glorot initializer
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor):
        z       = self.drop(x)
        weights = self.proj(z)                                            # (B, T, 2)
        scores  = F.softmax(weights, dim=-1)
        scaler  = torch.sigmoid(weights[:, :, 0])                         # (B, T)
        z       = z * scaler.unsqueeze(-1)

        irrelevant = (scores[:, :, 1] > self.low_p).float().unsqueeze(-1)          # (B, T, 1)
        mask       = torch.bmm(irrelevant, irrelevant.transpose(-1, -2)).bool()    # (B, T, T)
        relevant   = 1.0 - irrelevant                                               # (B, T, 1)
        return z, mask, relevant


class MultiHeadAttention(nn.Module):
    """Scaled dot-product attention (scale sqrt(d_model), as the reference); softmax=False gives
    the subspace decoding block's softmax-free attention."""

    def __init__(self, d_model: int, num_heads: int, dropout: float, softmax: bool = True):
        super().__init__()
        self.num_heads = num_heads
        self.softmax   = softmax
        self.q = nn.Linear(d_model, d_model)
        self.k = nn.Linear(d_model, d_model)
        self.v = nn.Linear(d_model, d_model)
        self.proj     = nn.Linear(d_model, d_model)
        self.att_drop = nn.Dropout(dropout)
        self.scale    = d_model ** 0.5

    def forward(self, q, k, v, mask=None):
        Q = rearrange(self.q(q), 'b n (h d) -> b h n d', h=self.num_heads)
        K = rearrange(self.k(k), 'b n (h d) -> b h n d', h=self.num_heads)
        V = rearrange(self.v(v), 'b n (h d) -> b h n d', h=self.num_heads)
        e = torch.einsum('bhqd, bhkd -> bhqk', Q, K)
        if mask is not None:
            fill_value = -1e4 if e.dtype == torch.float16 else torch.finfo(e.dtype).min
            e = e.masked_fill(mask.unsqueeze(1), fill_value)
        a   = F.softmax(e / self.scale, dim=-1) if self.softmax else e / self.scale
        a   = self.att_drop(a)
        out = torch.einsum('bhal, bhlv -> bhav', a, V)
        return self.proj(rearrange(out, 'b h n d -> b n (h d)')), a


class FFN(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.fc   = nn.Sequential(
            nn.Linear(d_model, d_ff, bias=False), nn.GELU(), nn.Linear(d_ff, d_model, bias=False)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.fc(x) + x)


class EncoderLayer(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float, low_p: float):
        super().__init__()
        self.pool = Pool(d_model, dropout, low_p)
        self.attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.ffn  = FFN(d_model, d_ff)

    def forward(self, x: torch.Tensor):
        x, mask, relevant = self.pool(x)
        x, attn = self.attn(x, x, x, mask=mask)
        return self.ffn(x), attn, relevant


class DecoderLayer(nn.Module):
    """Subspace decoding block: reconstructs frames from the summary tokens (softmax-free)."""

    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.attn = MultiHeadAttention(d_model, num_heads, dropout, softmax=False)
        self.ffn  = FFN(d_model, d_ff)

    def forward(self, frames: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
        y, _ = self.attn(frames, basis, basis)
        return self.ffn(y)


class ClassificationTransHead(nn.Module):
    """Attention-Based Embedding (ABE) - learnable summary tokens per state."""

    def __init__(self, d_model: int, num_heads: int, dropout: float,
                 state_classes: int, n_classes: int):
        super().__init__()
        self.summary = nn.Parameter(torch.empty(1, state_classes, d_model))
        nn.init.orthogonal_(self.summary)
        self.attn = MultiheadAttention(
            embed_dim=d_model, num_heads=num_heads,
            dropout=dropout, batch_first=True,
        )
        self.fc = nn.Sequential(
            nn.Linear(state_classes * d_model, 256), nn.ELU(), nn.Dropout(0.5),
            nn.Linear(256, 32),                      nn.ELU(), nn.Dropout(0.3),
            nn.Linear(32, n_classes),
        )

    def forward(self, x: torch.Tensor):
        tokens = self.summary.expand(x.shape[0], -1, -1)
        x_cat  = torch.cat([x, tokens], dim=1)
        x_cat, _ = self.attn(x_cat, x_cat, x_cat)
        states = x_cat[:, -tokens.shape[1]:, :].contiguous()
        return self.fc(states.view(x.shape[0], -1)), tokens


class DLSSNetArchitecture(nn.Module):
    """
    Parameters
    ----------
    n_classes, n_channels, n_times : int
    sfreq : float
        Sampling rate; len_window and frame_stride are scaled by sfreq / 128.
    len_window, frame_stride : int
        Temporal window and stride of the functional patterns at 128 Hz (BCI2a config: 16, 1).
    d_model, num_heads, num_layers, d_ff_rate : int
        Feature size, attention heads, encoder layers, FFN width ratio (BCI2a config: 60, 1, 1, 1).
    low_p : float
        Task-irrelevance probability above which a frame is masked (0.5).
    dropout : float
        Dropout of the TRE, attention layers and summary attention (BCI2a config: 0.5).
    state_classes : int
        Number of summary tokens / functional states (BCI2a config: 23).
    """

    def __init__(
        self,
        n_classes:     int,
        n_channels:    int,
        n_times:       int,
        sfreq:         float,
        len_window:    int   = 16,
        frame_stride:  int   = 1,
        d_model:       int   = 60,
        num_heads:     int   = 1,
        num_layers:    int   = 1,
        d_ff_rate:     int   = 1,
        low_p:         float = 0.5,
        dropout:       float = 0.5,
        state_classes: int   = 23,
    ):
        super().__init__()
        scale    = sfreq / _REF_SFREQ
        window   = max(1, round(len_window * scale))
        stride   = max(1, round(frame_stride * scale))
        n_frames = (n_times - 1) // stride + 1
        d_ff     = d_model * d_ff_rate

        self.embedding = PatchEmbedding(window, n_channels, d_model, stride)
        self.posenc    = PositionalEncoding(d_model, n_frames)
        self.layers    = nn.ModuleList([
            EncoderLayer(d_model, num_heads, d_ff, dropout, low_p) for _ in range(num_layers)
        ])
        self.head    = ClassificationTransHead(d_model, num_heads, dropout, state_classes, n_classes)
        self.decoder = DecoderLayer(d_model, num_heads, d_ff, dropout)
        self._aux: Optional[torch.Tensor] = None

    def aux_loss(self) -> torch.Tensor:
        """Reconstruction + orthonormality loss of the last training forward pass."""
        return self._aux

    def _encode(self, x: torch.Tensor):
        embedded = self.embedding(x)
        x = self.posenc(embedded)
        relevant = None
        for i, layer in enumerate(self.layers):
            x, _, rel = layer(x)
            if i == 0:
                relevant = rel           # the reference keeps the first layer's mask
        return embedded, x, relevant

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Encoder output. Shape: (batch, n_frames * d_model)."""
        return self._encode(x)[1].flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        embedded, x, relevant = self._encode(x)
        logits, basis = self.head(x)
        if self.training:
            target = embedded.detach() * relevant
            rec    = F.mse_loss(self.decoder(target, basis), target)
            gram   = torch.bmm(basis, basis.transpose(-1, -2))
            eye    = torch.eye(gram.shape[1], device=gram.device, dtype=gram.dtype)
            orth   = torch.linalg.matrix_norm(gram - eye, ord='fro').mean()
            self._aux = rec + orth
        return logits
