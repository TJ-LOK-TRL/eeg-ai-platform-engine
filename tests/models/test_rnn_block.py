# tests/models/test_rnn_block.py
"""RNNBlock summarises a sequence with the final state of each direction of the last layer."""
import pytest
import torch

from src.models.nn.blocks.rnn_blocks import RNNBlock


@pytest.mark.parametrize('rnn_type', ['lstm', 'gru'])
def test_unidirectional_output_is_the_last_timestep(rnn_type):
    torch.manual_seed(0)
    block = RNNBlock(input_size=3, hidden_size=5, num_layers=2, rnn_type=rnn_type).eval()
    x = torch.randn(4, 9, 3)
    out, _ = block.rnn(x)
    assert torch.equal(block(x), out[:, -1, :])


@pytest.mark.parametrize('rnn_type', ['lstm', 'gru'])
def test_backward_direction_sees_the_whole_sequence(rnn_type):
    torch.manual_seed(0)
    block = RNNBlock(input_size=3, hidden_size=5, num_layers=2, bidirectional=True, rnn_type=rnn_type).eval()
    x = torch.randn(4, 9, 3)
    y = block(x)
    assert y.shape == (4, block.output_size)
    out, _ = block.rnn(x)
    assert torch.equal(y[:, :5], out[:, -1, :5]) and torch.equal(y[:, 5:], out[:, 0, 5:])
