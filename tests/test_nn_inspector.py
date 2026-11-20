# tests/test_nn_inspector.py
"""
Tests for src/utils/nn_inspector.py — torch.nn layer introspection utilities.

Four capabilities tested:
  1. Discovery   (get_all_nn_layers, describe_all)
  2. Params      (get_layer_params, layer_info)
  3. Shape       (infer_output_shape)
  4. Build       (build_layer, build_and_infer)
"""

import pytest
import torch
import torch.nn as nn

from src.utils.nn_inspector import (
    LayerInfo,
    ParamInfo,
    ShapeInferenceError,
    build_and_infer,
    build_layer,
    describe_all,
    get_all_nn_layers,
    get_layer_params,
    infer_output_shape,
    layer_info,
)


# ── Discovery ─────────────────────────────────────────────────────────────────

class TestGetAllNNLayers:
    def test_returns_nonempty_dict(self):
        layers = get_all_nn_layers()
        assert isinstance(layers, dict)
        assert len(layers) > 0

    def test_contains_common_layers(self):
        layers = get_all_nn_layers()
        for name in ('Linear', 'Conv1d', 'Conv2d', 'LSTM', 'BatchNorm1d', 'ReLU'):
            assert name in layers, f'{name} missing from get_all_nn_layers()'

    def test_values_are_nn_module_subclasses(self):
        layers = get_all_nn_layers()
        for cls in layers.values():
            assert issubclass(cls, nn.Module)

    def test_no_abstract_base_classes(self):
        layers = get_all_nn_layers()
        for name in ('Module', 'RNNBase', 'RNNCellBase', 'Container'):
            assert name not in layers

    def test_no_loss_functions_by_default(self):
        layers = get_all_nn_layers()
        for name in layers:
            assert not name.endswith('Loss'), f'{name} should not appear with include_losses=False'

    def test_include_losses_adds_crossentropy(self):
        layers = get_all_nn_layers(include_losses=True)
        assert 'CrossEntropyLoss' in layers

    def test_no_lazy_layers_by_default(self):
        layers = get_all_nn_layers()
        for name in layers:
            assert not name.startswith('Lazy'), f'Lazy layer {name} should not appear by default'

    def test_include_lazy_adds_lazy_linear(self):
        layers = get_all_nn_layers(include_lazy=True)
        assert 'LazyLinear' in layers

    def test_keys_are_alphabetically_sorted(self):
        layers = get_all_nn_layers()
        names  = list(layers.keys())
        assert names == sorted(names)

    def test_keys_match_class_names(self):
        for name, cls in get_all_nn_layers().items():
            assert cls.__name__ == name


# ── Param introspection ───────────────────────────────────────────────────────

class TestGetLayerParams:
    def test_linear_has_in_out_bias(self):
        params = {p.name for p in get_layer_params(nn.Linear)}
        assert {'in_features', 'out_features', 'bias'}.issubset(params)

    def test_linear_in_out_are_required(self):
        params = {p.name: p for p in get_layer_params(nn.Linear)}
        assert params['in_features'].required is True
        assert params['out_features'].required is True

    def test_linear_bias_has_default(self):
        params = {p.name: p for p in get_layer_params(nn.Linear)}
        assert params['bias'].required is False

    def test_relu_has_no_required_params(self):
        params = get_layer_params(nn.ReLU)
        required = [p for p in params if p.required]
        assert len(required) == 0

    def test_conv2d_in_channels_required(self):
        params = {p.name: p for p in get_layer_params(nn.Conv2d)}
        assert params['in_channels'].required is True
        assert params['out_channels'].required is True
        assert params['kernel_size'].required is True

    def test_returns_list_of_paraminfo(self):
        params = get_layer_params(nn.Linear)
        assert all(isinstance(p, ParamInfo) for p in params)

    def test_batchnorm1d_has_num_features(self):
        params = {p.name for p in get_layer_params(nn.BatchNorm1d)}
        assert 'num_features' in params


class TestLayerInfo:
    def test_returns_layer_info_object(self):
        info = layer_info(nn.Linear)
        assert isinstance(info, LayerInfo)

    def test_name_matches_class_name(self):
        info = layer_info(nn.Conv2d)
        assert info.name == 'Conv2d'
        assert info.cls  is nn.Conv2d

    def test_params_are_param_infos(self):
        info = layer_info(nn.Linear)
        assert all(isinstance(p, ParamInfo) for p in info.params)

    def test_describe_all_returns_layer_info_for_all(self):
        infos = describe_all()
        assert isinstance(infos, dict)
        for name, info in infos.items():
            assert isinstance(info, LayerInfo)
            assert info.name == name


# ── Shape inference ───────────────────────────────────────────────────────────

class TestInferOutputShape:
    def test_linear_1d(self):
        layer = nn.Linear(10, 20)
        out   = infer_output_shape(layer, (10,))
        assert out == (20,)

    def test_relu_preserves_shape(self):
        out = infer_output_shape(nn.ReLU(), (22, 250))
        assert out == (22, 250)

    def test_conv1d_reduces_time(self):
        # Conv1d(in_channels=22, out_channels=8, kernel_size=3), no padding
        # out_length = (250 - 3) / 1 + 1 = 248
        layer = nn.Conv1d(22, 8, kernel_size=3)
        out   = infer_output_shape(layer, (22, 250))
        assert out == (8, 248)

    def test_conv2d_reduces_spatial(self):
        # Conv2d(1, 8, 3), no padding: (22-3+1)=20, (250-3+1)=248
        layer = nn.Conv2d(1, 8, kernel_size=3)
        out   = infer_output_shape(layer, (1, 22, 250))
        assert out == (8, 20, 248)

    def test_maxpool1d_halves_time(self):
        out = infer_output_shape(nn.MaxPool1d(kernel_size=2), (8, 100))
        assert out == (8, 50)

    def test_flatten_collapses_to_1d(self):
        out = infer_output_shape(nn.Flatten(), (8, 16))
        assert out == (128,)

    def test_batchnorm1d_preserves_shape(self):
        out = infer_output_shape(nn.BatchNorm1d(22), (22,))
        assert out == (22,)

    def test_dropout_preserves_shape(self):
        out = infer_output_shape(nn.Dropout(0.5), (22, 250))
        assert out == (22, 250)

    def test_lstm_output_shape(self):
        layer = nn.LSTM(input_size=22, hidden_size=64, batch_first=True)
        # input: (batch, seq, features) -> (batch, seq, hidden_size)
        out = infer_output_shape(layer, (50, 22))
        assert out == (50, 64)

    def test_returns_tuple(self):
        out = infer_output_shape(nn.Linear(10, 5), (10,))
        assert isinstance(out, tuple)

    def test_bad_shape_raises_shape_inference_error(self):
        layer = nn.Linear(10, 20)
        with pytest.raises(ShapeInferenceError):
            infer_output_shape(layer, (999,))  # wrong in_features

    def test_multihead_attention_output_shape(self):
        # MHA: Q=K=V → output same shape as query
        layer = nn.MultiheadAttention(embed_dim=32, num_heads=4, batch_first=True)
        out   = infer_output_shape(layer, (10, 32))  # (seq, embed_dim)
        assert out == (10, 32)


# ── Smart construction ────────────────────────────────────────────────────────

class TestBuildLayer:
    def test_linear_auto_injects_in_features(self):
        layer = build_layer(nn.Linear, (512,), out_features=64)
        assert isinstance(layer, nn.Linear)
        assert layer.in_features == 512
        assert layer.out_features == 64

    def test_conv1d_auto_injects_in_channels(self):
        layer = build_layer(nn.Conv1d, (22, 250), out_channels=8, kernel_size=3)
        assert isinstance(layer, nn.Conv1d)
        assert layer.in_channels == 22

    def test_conv2d_auto_injects_in_channels(self):
        layer = build_layer(nn.Conv2d, (1, 22, 250), out_channels=8, kernel_size=3)
        assert isinstance(layer, nn.Conv2d)
        assert layer.in_channels == 1

    def test_batchnorm1d_auto_injects_num_features(self):
        layer = build_layer(nn.BatchNorm1d, (22,))
        assert isinstance(layer, nn.BatchNorm1d)
        assert layer.num_features == 22

    def test_layernorm_auto_injects_normalized_shape(self):
        layer = build_layer(nn.LayerNorm, (22, 128))
        assert isinstance(layer, nn.LayerNorm)
        assert layer.normalized_shape == (128,)  # last dim; PyTorch stores as tuple

    def test_relu_needs_no_args(self):
        layer = build_layer(nn.ReLU, (22, 250))
        assert isinstance(layer, nn.ReLU)

    def test_lstm_auto_injects_input_size(self):
        layer = build_layer(nn.LSTM, (22, 250), hidden_size=64)
        assert isinstance(layer, nn.LSTM)
        assert layer.input_size == 250  # last dim

    def test_explicit_arg_overrides_auto_inject(self):
        layer = build_layer(nn.Linear, (512,), in_features=256, out_features=64)
        # Caller explicitly passed in_features=256, should NOT be overridden
        assert layer.in_features == 256

    def test_transformer_encoder_with_build_override(self):
        layer = build_layer(nn.TransformerEncoder, (64,), num_layers=2)
        assert isinstance(layer, nn.TransformerEncoder)

    def test_bilinear_auto_injects_in1_features(self):
        layer = build_layer(nn.Bilinear, (32,), in2_features=16, out_features=8)
        assert isinstance(layer, nn.Bilinear)
        assert layer.in1_features == 32


class TestBuildAndInfer:
    def test_returns_layer_and_shape_tuple(self):
        result = build_and_infer(nn.Linear, (512,), out_features=64)
        assert isinstance(result, tuple)
        assert len(result) == 2

    def test_layer_is_correct_type(self):
        layer, _ = build_and_infer(nn.Linear, (512,), out_features=64)
        assert isinstance(layer, nn.Linear)

    def test_output_shape_is_correct(self):
        _, out_shape = build_and_infer(nn.Linear, (512,), out_features=64)
        assert out_shape == (64,)

    def test_conv1d_shape(self):
        _, out_shape = build_and_infer(
            nn.Conv1d, (22, 250), out_channels=8, kernel_size=3
        )
        assert out_shape == (8, 248)

    def test_maxpool1d_shape(self):
        _, out_shape = build_and_infer(nn.MaxPool1d, (8, 100), kernel_size=2)
        assert out_shape == (8, 50)
