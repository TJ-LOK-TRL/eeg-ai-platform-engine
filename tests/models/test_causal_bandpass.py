# tests/models/test_causal_bandpass.py
"""CausalBandpass: scipy lfilter output as a torch layer, usable in raw specs."""
import numpy as np
import pytest
import torch
from scipy import signal

from src.models.nn.blocks.causal_bandpass import CausalBandpass


def test_matches_scipy_lfilter_with_zero_initial_state():
    x = np.random.default_rng(0).standard_normal((3, 4, 300))
    b, a = signal.butter(N=5, Wn=(4.0, 16.0), btype='bandpass', fs=250.0)
    y = CausalBandpass(4.0, 16.0, 250.0)(torch.tensor(x)).numpy()
    np.testing.assert_allclose(y, signal.lfilter(b, a, x, axis=-1), rtol=0, atol=1e-6)  # float32 response


def test_keeps_any_leading_shape_and_length():
    layer = CausalBandpass(8.0, 30.0, 128.0, order=4)
    for shape in [(50,), (2, 50), (2, 3, 4, 70)]:
        assert layer(torch.randn(*shape)).shape == shape


@pytest.mark.parametrize('low, high', [(0.0, 10.0), (12.0, 10.0), (4.0, 125.0)])
def test_rejects_band_edges_outside_the_nyquist_range(low, high):
    with pytest.raises(ValueError, match='Band edges'):
        CausalBandpass(low, high, 250.0)


def test_a_raw_spec_builds_it_as_a_layer_block():
    from src.registry.object_builder import ObjectBuilder
    block = ObjectBuilder(context={'sfreq': 250.0}).build(
        {'LayerBlock': {'layer_cls': '<CausalBandpass>', 'low': 4.0, 'high': 16.0, 'sfreq': '$sfreq'}})
    layer = block.build((6, 500))
    assert tuple(block.out_shape((6, 500))) == (6, 500)
    x = torch.randn(2, 6, 500)
    assert torch.equal(layer(x), CausalBandpass(4.0, 16.0, 250.0)(x))


def test_the_spectrum_is_a_buffer_ready_before_the_first_forward():
    # CUDA graph capture needs every tensor a forward reads to be a parameter or buffer that exists
    # before the first training step (plain attributes are copied and restored around captures)
    band = CausalBandpass(4.0, 16.0, 250.0, n_times=500)
    assert band.spectrum.shape == (501,)
    assert not any(isinstance(v, torch.Tensor) for v in vars(band).values())
    assert 'spectrum' not in band.state_dict()
