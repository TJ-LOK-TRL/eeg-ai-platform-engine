# src/models/nn/blocks/transformers/performer.py
import torch
import torch.nn as nn


class PerformerBlock(nn.Module):
    """
    Performer: FAVOR+ approximation of softmax attention — O(n) complexity.

    Input:  (batch, seq_len, embed_dim)
    Output: (batch, seq_len, embed_dim)
    """

    def __init__(
        self,
        embed_dim:    int,
        num_heads:    int   = 4,
        num_features: int   = 64,
        num_layers:   int   = 2,
        dropout:      float = 0.1,
    ):
        super().__init__()
        self.layers = nn.ModuleList([
            _PerformerLayer(embed_dim, num_heads, num_features, dropout)
            for _ in range(num_layers)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class _PerformerLayer(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, num_features: int, dropout: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.attn  = _FAVORAttention(embed_dim, num_heads, num_features)
        self.ffn   = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 4, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class _FAVORAttention(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, num_features: int):
        super().__init__()
        self.num_heads    = num_heads
        self.head_dim     = embed_dim // num_heads
        self.num_features = num_features
        self.scale        = self.head_dim ** -0.25
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.out    = nn.Linear(embed_dim, embed_dim, bias=False)
        self.register_buffer('omega', torch.randn(num_features, self.head_dim))

    def _feature_map(self, x: torch.Tensor) -> torch.Tensor:
        xw    = torch.einsum('bhsd,fd->bhsf', x * self.scale, self.omega)
        norm2 = (x * self.scale).pow(2).sum(dim=-1, keepdim=True) / 2
        return torch.exp(xw - norm2) / (self.num_features ** 0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, _ = x.shape
        H, D    = self.num_heads, self.head_dim
        q = self.q_proj(x).view(B, N, H, D).transpose(1, 2)
        k = self.k_proj(x).view(B, N, H, D).transpose(1, 2)
        v = self.v_proj(x).view(B, N, H, D).transpose(1, 2)
        q_prime = self._feature_map(q)
        k_prime = self._feature_map(k)
        kv  = torch.einsum('bhnf,bhnd->bhfd', k_prime, v)
        qkv = torch.einsum('bhnf,bhfd->bhnd', q_prime, kv)
        norm = torch.einsum('bhnf,bhf->bhn', q_prime, k_prime.sum(dim=2)).unsqueeze(-1)
        out  = qkv / (norm + 1e-6)
        out  = out.transpose(1, 2).contiguous().view(B, N, H * D)
        return self.out(out)