# tests/models/test_eeg_encoder_reference.py
"""EEGEncoder pieces that follow the reference implementation."""
import torch

from src.models.nn.architectures.eeg_encoder_architecture import EEGEncoderTCNBlock
from src.models.nn.blocks.transformers import LlamaTransformerBlock


def test_transformer_output_is_the_llama_hidden_state_without_a_residual():
    # the final RMSNorm (weight 1 at init) gives every position unit RMS; adding x would not
    torch.manual_seed(0)
    block = LlamaTransformerBlock(embed_dim=32).eval()
    rms = block(5 * torch.randn(3, 20, 32)).pow(2).mean(-1).sqrt()
    torch.testing.assert_close(rms, torch.ones_like(rms), rtol=0, atol=1e-4)


def test_tcn_residual_activation_is_relu():
    torch.manual_seed(0)
    block = EEGEncoderTCNBlock(input_dim=32, depth=2, kernel_size=4, filters=32, dropout=0.3).eval()
    assert block(torch.randn(3, 20, 32)).min() >= 0
