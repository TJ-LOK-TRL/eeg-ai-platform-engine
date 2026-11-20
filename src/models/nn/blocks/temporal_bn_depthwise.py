# src/models/nn/blocks/temporal_bn_depthwise.py
"""
EEGNet-style front end computed without its largest intermediate.

EEGNet and EEGEncoder's conv block start with
    temporal conv  (1 -> G filters, kernel K along time, zero padding, no bias)
    BatchNorm      (over the G filters)
    depthwise conv (groups=G, D outputs per group, kernel over the C electrodes, no bias)
The temporal conv output has shape (batch, G, C, time): with 64-128 electrodes it is by far the
largest tensor of the network, and the BatchNorm over it (only G channels) and the depthwise conv's
backward dominate the train step (EEGNet at 128 ch x 2001 samples: ~85% of 379 ms).

All three are linear per filter, so the same output is computed as
    z[b, gD+d, s] = a_g * conv1d(xp, W (x) f)[b, gD+d, s] + (beta_g - a_g * mu_g) * sum_c W[gD+d, c]
with a_g = gamma_g / sqrt(var_g + eps), xp the zero-padded input, and the BatchNorm batch statistics
of the (never materialized) temporal conv output taken from the input's moments:
    mu_g  = f_g . m,          m_k   = mean_{b,c,s} xp[b, c, s+k]
    var_g = f_g^T Cov f_g,    Cov   = M - m m^T,   M_kl = mean_{b,c,s} xp[b, c, s+k] xp[b, c, s+l]
(moments in float64). Same function, parameters, gradients and running statistics as the three
layers applied in sequence (equal to ~1e-15 in float64, tests/models/test_temporal_bn_depthwise.py);
in float32 results differ at rounding level.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def _input_moments(xp: torch.Tensor, kernel: int, n_out: int):
    """m (K,) and Cov (K, K), float64, over every (b, c, s) window start s = 0..n_out-1."""
    B, C, L = xp.shape
    U = xp.reshape(B * C, L).double()
    n = B * C * n_out
    k = torch.arange(kernel, device=xp.device)

    cs = F.pad(U.sum(0).cumsum(0), (1, 0))
    m = (cs[k + n_out] - cs[k]) / n

    # band[d, i] = gram[i, i + d]; zero columns appended so every band row has L entries
    gram = F.pad(U.T @ U, (0, kernel))
    band = gram.as_strided((kernel, L), (1, L + kernel + 1))
    cb = F.pad(band.cumsum(1), (1, 0))
    band_sums = (cb[:, k + n_out] - cb[:, k]) / n        # [d, k] = mean_{b,c,s} xp[s+k] xp[s+k+d]
    kk, ll = torch.meshgrid(k, k, indexing='ij')
    M = band_sums[(ll - kk).abs(), torch.minimum(kk, ll)]
    return m, M - torch.outer(m, m)


def temporal_bn_depthwise(
    x: torch.Tensor,
    temporal_weight: torch.Tensor,
    depthwise_weight: torch.Tensor,
    bn: nn.BatchNorm2d,
    pad_left: int,
    pad_right: int,
) -> torch.Tensor:
    """
    depthwise(bn(temporal(x))) without the (batch, G, C, time) intermediate.

    x                (batch, C, T)
    temporal_weight  (G, K)       the temporal conv's filters
    depthwise_weight (G * D, C)   the depthwise conv's filters (output o belongs to group o // D)
    bn               BatchNorm over the G filters; in training mode it is normalized with batch
                     statistics and its running statistics / num_batches_tracked are updated
                     exactly as nn.BatchNorm2d would.
    Returns (batch, G * D, T + pad_left + pad_right - K + 1).
    """
    G, K = temporal_weight.shape
    D = depthwise_weight.shape[0] // G
    xp = F.pad(x, (pad_left, pad_right))
    n_out = xp.shape[-1] - K + 1

    composed = (depthwise_weight.reshape(G, D, -1, 1) * temporal_weight.reshape(G, 1, 1, K)).reshape(G * D, -1, K)
    u = F.conv1d(xp, composed)

    if bn.training:
        with torch.no_grad():
            m, cov = _input_moments(xp, K, n_out)
        f64 = temporal_weight.double()
        mean = (f64 @ m).to(x.dtype)
        var = torch.einsum('gk,kl,gl->g', f64, cov, f64).to(x.dtype)
        if bn.track_running_stats:
            with torch.no_grad():
                n = x.shape[0] * x.shape[1] * n_out
                bn.num_batches_tracked.add_(1)
                momentum = bn.momentum if bn.momentum is not None else 1.0 / float(bn.num_batches_tracked)
                bn.running_mean.mul_(1 - momentum).add_(momentum * mean)
                bn.running_var.mul_(1 - momentum).add_(momentum * var * n / (n - 1))
    else:
        mean, var = bn.running_mean, bn.running_var

    scale = bn.weight / torch.sqrt(var + bn.eps)
    shift = bn.bias - scale * mean
    scale_o = scale.repeat_interleave(D)
    shift_o = shift.repeat_interleave(D) * depthwise_weight.sum(1)
    return u * scale_o[None, :, None] + shift_o[None, :, None]
