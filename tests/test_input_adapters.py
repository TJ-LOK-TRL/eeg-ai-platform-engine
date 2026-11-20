# tests/test_input_adapters.py
"""
Tests for input adapters — shape transforms from (n, C, T) EEG arrays
to the format expected by each model family.
"""

import numpy as np
import pytest
import torch

from src.input_adapters.cnn1d_adapter import CNN1DAdapter
from src.input_adapters.cnn2d_adapter import CNN2DAdapter
from src.input_adapters.image_adapter import ImageAdapter
from src.input_adapters.imagenet_adapter import ImageNetAdapter
from src.input_adapters.lstm_adapter import LSTMAdapter
from src.input_adapters.registry import get_adapter, list_adapters

# ── shared input shapes ───────────────────────────────────────────────────────

N, C, T = 4, 22, 250          # typical EEG batch
H, W    = 64, 64               # spatial dims for image adapters


def _eeg(n=N, c=C, t=T, dtype=np.float32) -> np.ndarray:
    return np.random.randn(n, c, t).astype(dtype)


def _rgb(n=N, h=H, w=W, dtype=np.float32) -> np.ndarray:
    return np.clip(np.random.randn(n, 3, h, w).astype(dtype), 0, 1)


# ── CNN1DAdapter ──────────────────────────────────────────────────────────────

class TestCNN1DAdapter:
    def test_shape_preserved(self):
        out = CNN1DAdapter().transform(_eeg())
        assert out.shape == (N, C, T)

    def test_output_is_float_tensor(self):
        out = CNN1DAdapter().transform(_eeg())
        assert isinstance(out, torch.Tensor)
        assert out.dtype == torch.float32

    def test_values_preserved(self):
        X = _eeg()
        out = CNN1DAdapter().transform(X)
        assert torch.allclose(out, torch.FloatTensor(X))

    def test_batch_size_one(self):
        out = CNN1DAdapter().transform(_eeg(n=1))
        assert out.shape == (1, C, T)

    def test_float64_input_becomes_float32(self):
        out = CNN1DAdapter().transform(_eeg(dtype=np.float64))
        assert out.dtype == torch.float32


# ── CNN2DAdapter ──────────────────────────────────────────────────────────────

class TestCNN2DAdapter:
    def test_adds_channel_dim(self):
        out = CNN2DAdapter().transform(_eeg())
        assert out.shape == (N, 1, C, T)

    def test_output_is_float_tensor(self):
        out = CNN2DAdapter().transform(_eeg())
        assert isinstance(out, torch.Tensor)
        assert out.dtype == torch.float32

    def test_values_preserved(self):
        X = _eeg()
        out = CNN2DAdapter().transform(X)
        assert torch.allclose(out.squeeze(1), torch.FloatTensor(X))

    def test_batch_size_one(self):
        out = CNN2DAdapter().transform(_eeg(n=1))
        assert out.shape == (1, 1, C, T)


# ── LSTMAdapter ───────────────────────────────────────────────────────────────

class TestLSTMAdapter:
    def test_permutes_to_sequence_format(self):
        # (n, C, T) → (n, T, C)
        out = LSTMAdapter().transform(_eeg())
        assert out.shape == (N, T, C)

    def test_output_is_float_tensor(self):
        out = LSTMAdapter().transform(_eeg())
        assert isinstance(out, torch.Tensor)
        assert out.dtype == torch.float32

    def test_values_preserved_after_permute(self):
        X = _eeg()
        out = LSTMAdapter().transform(X)
        # out[b, t, c] == X[b, c, t]
        assert torch.allclose(out, torch.FloatTensor(X).permute(0, 2, 1))

    def test_batch_size_one(self):
        out = LSTMAdapter().transform(_eeg(n=1))
        assert out.shape == (1, T, C)


# ── ImageAdapter ──────────────────────────────────────────────────────────────

class TestImageAdapter:
    def test_shape_preserved(self):
        out = ImageAdapter().transform(_rgb())
        assert out.shape == (N, 3, H, W)

    def test_output_is_float_tensor(self):
        out = ImageAdapter().transform(_rgb())
        assert isinstance(out, torch.Tensor)
        assert out.dtype == torch.float32

    def test_values_preserved(self):
        X = _rgb()
        out = ImageAdapter().transform(X)
        assert torch.allclose(out, torch.FloatTensor(X))


# ── ImageNetAdapter ───────────────────────────────────────────────────────────

class TestImageNetAdapter:
    def test_shape_preserved(self):
        out = ImageNetAdapter().transform(_rgb())
        assert out.shape == (N, 3, H, W)

    def test_output_is_float_tensor(self):
        out = ImageNetAdapter().transform(_rgb())
        assert isinstance(out, torch.Tensor)
        assert out.dtype == torch.float32

    def test_normalizes_channel_0(self):
        # constant input of 0.5 → (0.5 - 0.485) / 0.229
        X = np.ones((1, 3, 1, 1), dtype=np.float32) * 0.5
        out = ImageNetAdapter().transform(X)
        expected = (0.5 - 0.485) / 0.229
        assert out[0, 0, 0, 0].item() == pytest.approx(expected, abs=1e-4)

    def test_normalizes_channel_1(self):
        X = np.ones((1, 3, 1, 1), dtype=np.float32) * 0.5
        out = ImageNetAdapter().transform(X)
        expected = (0.5 - 0.456) / 0.224
        assert out[0, 1, 0, 0].item() == pytest.approx(expected, abs=1e-4)

    def test_normalizes_channel_2(self):
        X = np.ones((1, 3, 1, 1), dtype=np.float32) * 0.5
        out = ImageNetAdapter().transform(X)
        expected = (0.5 - 0.406) / 0.225
        assert out[0, 2, 0, 0].item() == pytest.approx(expected, abs=1e-4)

    def test_zero_input_gives_negative_output(self):
        # 0.0 < mean → result must be negative for all channels
        X = np.zeros((1, 3, 1, 1), dtype=np.float32)
        out = ImageNetAdapter().transform(X)
        assert (out < 0).all()

    def test_each_channel_normalized_independently(self):
        # channels should have different values even for uniform input
        X = np.ones((1, 3, 1, 1), dtype=np.float32) * 0.5
        out = ImageNetAdapter().transform(X)
        # channels differ because ImageNet mean/std differ per channel
        assert not torch.allclose(out[0, 0], out[0, 1])


# ── Registry ──────────────────────────────────────────────────────────────────

class TestRegistry:
    def test_get_adapter_cnn1d(self):
        adapter = get_adapter('CNN1DAdapter')
        assert isinstance(adapter, CNN1DAdapter)

    def test_get_adapter_cnn2d(self):
        adapter = get_adapter('CNN2DAdapter')
        assert isinstance(adapter, CNN2DAdapter)

    def test_get_adapter_lstm(self):
        adapter = get_adapter('LSTMAdapter')
        assert isinstance(adapter, LSTMAdapter)

    def test_get_adapter_image(self):
        adapter = get_adapter('ImageAdapter')
        assert isinstance(adapter, ImageAdapter)

    def test_get_adapter_imagenet(self):
        adapter = get_adapter('ImageNetAdapter')
        assert isinstance(adapter, ImageNetAdapter)

    def test_get_adapter_unknown_raises_value_error(self):
        with pytest.raises(ValueError, match='Unknown adapter'):
            get_adapter('NonExistentAdapter')

    def test_get_adapter_returns_new_instance_each_call(self):
        a1 = get_adapter('CNN1DAdapter')
        a2 = get_adapter('CNN1DAdapter')
        assert a1 is not a2

    def test_list_adapters_contains_all_known(self):
        adapters = list_adapters()
        for name in ('CNN1DAdapter', 'CNN2DAdapter', 'LSTMAdapter',
                     'ImageAdapter', 'ImageNetAdapter'):
            assert name in adapters, f'{name} missing from list_adapters()'

    def test_list_adapters_returns_list_of_strings(self):
        adapters = list_adapters()
        assert isinstance(adapters, list)
        assert all(isinstance(a, str) for a in adapters)

    def test_get_adapter_result_is_callable(self):
        adapter = get_adapter('CNN1DAdapter')
        X = _eeg()
        out = adapter.transform(X)
        assert out.shape == (N, C, T)
