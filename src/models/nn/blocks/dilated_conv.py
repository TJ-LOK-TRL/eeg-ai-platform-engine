# src/models/nn/blocks/dilated_conv.py
"""
Dilated Conv1d computed as one dilation-1 conv over the dilation phases.

With the framework's deterministic cuDNN settings, PyTorch runs dilated convolutions on its slow
per-sample im2col + gemm path (EEGEncoder's TCN: ~60% of the train step once its front end is
fused). A stride-1 conv with dilation d only combines inputs of the same phase (index mod d), so
    conv1d(x, w, padding=p, dilation=d)[..., d*u + r] = conv1d(x_pad[..., r::d], w)[..., u]
and the d phases are stacked on the batch axis for a single cuDNN conv. Same function (equal to
~1e-16 in float64, tests/models/test_dilated_conv.py); computed in full float32 (TF32 off), like
the im2col path it replaces.
"""

import torch
import torch.nn.functional as F

from src.models.nn.blocks.l2_layers import Conv1dL2


def phase_conv1d(x, weight, bias, padding: int, dilation: int, groups: int = 1):
    """F.conv1d(x, weight, bias, stride=1, padding=padding, dilation=dilation, groups=groups)."""
    k = weight.shape[-1]
    xp = F.pad(x, (padding, padding))
    n_out = xp.shape[-1] - dilation * (k - 1)
    xp = F.pad(xp, (0, (-xp.shape[-1]) % dilation))
    B, C, L = xp.shape
    phases = xp.reshape(B, C, L // dilation, dilation).permute(0, 3, 1, 2).reshape(B * dilation, C, L // dilation)
    y = F.conv1d(phases, weight, bias, groups=groups)
    y = y.reshape(B, dilation, y.shape[1], y.shape[2]).permute(0, 2, 3, 1).reshape(B, y.shape[1], -1)
    return y[..., :n_out]


class PhaseDilatedConv1dL2(Conv1dL2):
    """Conv1dL2 whose dilated (stride-1, zero-padded) conv runs as phase_conv1d. Same parameters."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c = self.conv
        if c.dilation[0] == 1 or c.stride[0] != 1 or c.padding_mode != 'zeros' or isinstance(c.padding, str):
            return super().forward(x)
        cudnn = torch.backends.cudnn
        with cudnn.flags(enabled=cudnn.enabled, benchmark=cudnn.benchmark,
                         deterministic=cudnn.deterministic, allow_tf32=False):
            return phase_conv1d(x, c.weight, c.bias, c.padding[0], c.dilation[0], c.groups)
