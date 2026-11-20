# tests/test_fragment_blocks.py
"""
3-level pytest suite for the fragment block system.

Level 1 — LayerBlock (nn.* wrappers)
    Any nn.* layer wrapped via LayerBlock: out_shape() matches forward.

Level 2 — Composite blocks
    AutoConvBlock, AutoTCNBlock, AutoTransformerBlock:
    out_shape() matches forward; output is finite.

Level 3 — Complete architectures (EEGNet, ShallowConvNet)
    Built purely from fragment blocks; output shape and parameter count verified.
"""
import pytest
import torch
import torch.nn as nn

from src.data.data_specs import DataSpecs

from src.models.fragment import (
    Chain, Reshape,
    Square, SafeLog,
    LayerBlock,
    AutoConvBlock, AutoTCNBlock, AutoTransformerBlock,
)


def _checked(spec, path: str = 'blocks') -> list:
    """(severity, code, path) of every issue in a spec, checked like a model spec."""
    from src.models.fragment.shape_trace import CONTEXT_KEYS
    from src.registry.object_checker import IssueCollector, ObjectChecker
    issues = IssueCollector()
    ObjectChecker(issues, context_keys=('specs',) + CONTEXT_KEYS, expressions=True).check(spec, path)
    return [(i.severity, i.code, i.path) for i in issues.issues]


def _built(spec, context=None):
    from src.registry.object_builder import ObjectBuilder
    return ObjectBuilder(context=context or {}).build(spec)


# ── shared fixture ────────────────────────────────────────────────────────────

def _forward(block, in_shape, batch=4):
    """Build single-block chain, eval forward, return (predicted, actual, output)."""
    model = Chain([block], in_shape=in_shape)
    model.eval()
    x = torch.randn(batch, *in_shape)
    with torch.no_grad():
        y = model(x)
    return block.out_shape(in_shape), tuple(y.shape[1:]), y


# ─────────────────────────────────────────────────────────────────────────────
# Level 1 — LayerBlock
# ─────────────────────────────────────────────────────────────────────────────

class TestLayerBlock:
    """LayerBlock wraps any nn.* class: out_shape() must match the actual forward."""

    # Shape-preserving layers — output shape == input shape
    @pytest.mark.parametrize('block,in_shape', [
        (LayerBlock(nn.BatchNorm2d),           (1, 22, 1125)),
        (LayerBlock(nn.BatchNorm1d),           (8, 128)),
        (LayerBlock(nn.LayerNorm, normalized_shape=[128]), (16, 128)),
        (LayerBlock(nn.ELU),                   (1, 22, 1125)),
        (LayerBlock(nn.ReLU),                  (4, 32)),
        (LayerBlock(nn.GELU),                  (4, 32)),
        (LayerBlock(nn.Sigmoid),               (4, 32)),
        (LayerBlock(nn.Tanh),                  (4, 32)),
        (LayerBlock(nn.Dropout, p=0.5),        (4, 32)),
        (LayerBlock(nn.Identity),              (1, 22, 1125)),
    ])
    def test_shape_preserving(self, block, in_shape):
        p, a, y = _forward(block, in_shape)
        assert p == a == in_shape
        assert y.isfinite().all()

    # Shape-changing layers — out_shape() must equal actual forward shape
    @pytest.mark.parametrize('block,in_shape', [
        (LayerBlock(nn.Conv2d, out_channels=16, kernel_size=(1, 64), padding=(0, 32), bias=False),
         (1, 22, 1125)),
        (LayerBlock(nn.Conv2d, out_channels=32, kernel_size=(22, 1), groups=16, bias=False),
         (16, 22, 1126)),
        (LayerBlock(nn.Conv1d, out_channels=32, kernel_size=3, padding=1),
         (8, 128)),
        (LayerBlock(nn.AvgPool2d, kernel_size=(1, 4), stride=(1, 4)),
         (32, 1, 1126)),
        (LayerBlock(nn.MaxPool1d, kernel_size=2),
         (8, 128)),
        (LayerBlock(nn.Linear, out_features=64),
         (128,)),
        (LayerBlock(nn.Linear, out_features=4),
         (1120,)),
    ])
    def test_shape_changing_out_shape_matches_forward(self, block, in_shape):
        p, a, _ = _forward(block, in_shape)
        assert p == a

    def test_out_shape_cached(self):
        block = LayerBlock(nn.Linear, out_features=8)
        in_shape = (16,)
        s1 = block.out_shape(in_shape)
        s2 = block.out_shape(in_shape)
        assert s1 == s2
        assert in_shape in block._shape_cache

    def test_repr(self):
        b = LayerBlock(nn.Linear, out_features=64)
        assert 'Linear' in repr(b)
        assert 'out_features' in repr(b)


# ─────────────────────────────────────────────────────────────────────────────
# Level 2 — Composite blocks
# ─────────────────────────────────────────────────────────────────────────────

class TestCompositeBlocks:
    """Higher-level fragment blocks: out_shape() must match forward; output finite."""

    # AutoConvBlock: (C, T) input → unknown output shape (determined by dry-run)
    def test_convblock_out_shape_matches_forward(self):
        block = AutoConvBlock(filters=16, kernel_size=7, n_layers=1, pool_size=4)
        p, a, y = _forward(block, (4, 128))
        assert p == a
        assert y.isfinite().all()

    def test_convblock_reduces_time(self):
        block = AutoConvBlock(filters=16, kernel_size=7, n_layers=1, pool_size=4)
        in_shape = (4, 128)
        out = block.out_shape(in_shape)
        # AutoConvBlock pools over time — at least one spatial dim should shrink
        assert out != in_shape

    # AutoTCNBlock: (T, D) input, shape-preserving
    def test_tcnblock_shape_preserving(self):
        block = AutoTCNBlock(num_levels=2, kernel_size=4)
        p, a, y = _forward(block, (32, 16))
        assert p == a == (32, 16)
        assert y.isfinite().all()

    def test_tcnblock_out_shape_declared(self):
        block = AutoTCNBlock()
        assert block.out_shape((64, 32)) == (64, 32)

    # AutoTransformerBlock: (T, D) input, shape-preserving
    def test_transformerblock_shape_preserving(self):
        block = AutoTransformerBlock(num_heads=2, num_layers=1)
        p, a, y = _forward(block, (16, 16))
        assert p == a == (16, 16)
        assert y.isfinite().all()

    def test_transformerblock_out_shape_declared(self):
        block = AutoTransformerBlock()
        assert block.out_shape((64, 32)) == (64, 32)

    # Chain of composite blocks
    def test_tcn_then_linear_head(self):
        IN = (32, 16)
        model = Chain([
            AutoTCNBlock(num_levels=2, kernel_size=4),
            Reshape((-1,)),
            LayerBlock(nn.Linear, out_features=4),
        ], in_shape=IN)
        model.eval()
        x = torch.randn(4, *IN)
        with torch.no_grad():
            y = model(x)
        assert tuple(y.shape) == (4, 4)
        assert y.isfinite().all()


# ─────────────────────────────────────────────────────────────────────────────
# Level 3 — Complete architectures
# ─────────────────────────────────────────────────────────────────────────────

N_CHANNELS = 22
N_TIMES    = 1125
N_CLASSES  = 4
IN_SHAPE   = (1, N_CHANNELS, N_TIMES)


def _build_eegnet():
    return Chain([
        Chain([
            LayerBlock(nn.Conv2d, out_channels=16, kernel_size=(1, 64), padding=(0, 32), bias=False),
            LayerBlock(nn.BatchNorm2d),
        ]),
        Chain([
            LayerBlock(nn.Conv2d, out_channels=32, kernel_size=(N_CHANNELS, 1), groups=16, bias=False),
            LayerBlock(nn.BatchNorm2d),
            LayerBlock(nn.ELU),
            LayerBlock(nn.AvgPool2d, kernel_size=(1, 4), stride=(1, 4)),
            LayerBlock(nn.Dropout, p=0.5),
        ]),
        Chain([
            LayerBlock(nn.Conv2d, out_channels=32, kernel_size=(1, 16), padding=(0, 8), groups=32, bias=False),
            LayerBlock(nn.Conv2d, out_channels=32, kernel_size=(1, 1), bias=False),
            LayerBlock(nn.BatchNorm2d),
            LayerBlock(nn.ELU),
            LayerBlock(nn.AvgPool2d, kernel_size=(1, 8), stride=(1, 8)),
            LayerBlock(nn.Dropout, p=0.5),
        ]),
        Reshape((-1,)),
        LayerBlock(nn.Linear, out_features=N_CLASSES),
    ], in_shape=IN_SHAPE)


def _build_shallowconvnet():
    return Chain([
        LayerBlock(nn.Conv2d, out_channels=40, kernel_size=(1, 25), bias=False),
        LayerBlock(nn.Conv2d, out_channels=40, kernel_size=(N_CHANNELS, 1), bias=False),
        LayerBlock(nn.BatchNorm2d),
        Square(),
        LayerBlock(nn.AvgPool2d, kernel_size=(1, 75), stride=(1, 15)),
        SafeLog(),
        LayerBlock(nn.Dropout, p=0.5),
        Reshape((-1,)),
        LayerBlock(nn.Linear, out_features=N_CLASSES),
    ], in_shape=IN_SHAPE)


class TestArchitectures:

    def test_eegnet_output_shape(self):
        model = _build_eegnet()
        model.eval()
        x = torch.randn(8, *IN_SHAPE)
        with torch.no_grad():
            y = model(x)
        assert tuple(y.shape) == (8, N_CLASSES)

    def test_eegnet_parameter_count(self):
        model = _build_eegnet()
        model.eval()
        # Inner Chain([...]) blocks without in_shape are lazy: their _built_blocks
        # only materialise on the first forward, so count params after a warm-up pass.
        with torch.no_grad():
            model(torch.randn(1, *IN_SHAPE))
        n = sum(p.numel() for p in model.parameters())
        assert n == 7_908

    def test_eegnet_output_finite(self):
        model = _build_eegnet()
        model.eval()
        with torch.no_grad():
            y = model(torch.randn(4, *IN_SHAPE))
        assert y.isfinite().all()

    def test_shallowconvnet_output_shape(self):
        model = _build_shallowconvnet()
        model.eval()
        x = torch.randn(8, *IN_SHAPE)
        with torch.no_grad():
            y = model(x)
        assert tuple(y.shape) == (8, N_CLASSES)

    def test_shallowconvnet_parameter_count(self):
        model = _build_shallowconvnet()
        model.eval()
        with torch.no_grad():
            model(torch.randn(1, *IN_SHAPE))  # warm-up to materialise lazy blocks
        n = sum(p.numel() for p in model.parameters())
        assert n == 47_324

    def test_shallowconvnet_output_finite(self):
        model = _build_shallowconvnet()
        model.eval()
        with torch.no_grad():
            y = model(torch.randn(4, *IN_SHAPE))
        assert y.isfinite().all()

    def test_eegnet_eval_vs_train_shapes_match(self):
        """Eval and train mode must produce same output shape."""
        model = _build_eegnet()
        x = torch.randn(4, *IN_SHAPE)
        model.train()
        y_train = model(x)
        model.eval()
        with torch.no_grad():
            y_eval = model(x)
        assert y_train.shape == y_eval.shape

    def test_shallowconvnet_square_safelog_are_critical(self):
        """Square and SafeLog together form a nonlinear activation — output must differ from linear."""
        torch.manual_seed(0)
        model = _build_shallowconvnet()
        model.eval()
        x = torch.randn(4, *IN_SHAPE)
        with torch.no_grad():
            y1 = model(x)
            y2 = model(x * 2)   # scaling input changes output non-linearly
        # If Square+SafeLog work, doubling input ≠ doubling output
        assert not torch.allclose(y1 * 2, y2, atol=1e-3)


# ── LayerBlock max_norm ───────────────────────────────────────────────────────

class TestLayerBlockMaxNorm:
    def test_matches_the_engine_max_norm_layers_bit_for_bit(self) -> None:
        """Same outputs, gradients and constrained weights as EEG-ITNet's _MaxNormConv2d / _MaxNormLinear."""
        from src.models.nn.architectures.eeg_itnet_architecture import _MaxNormConv2d, _MaxNormLinear
        torch.manual_seed(0)
        cases = [
            (LayerBlock(nn.Conv2d, out_channels=16, kernel_size=(22, 1), groups=8, bias=False, max_norm=1.0),
             _MaxNormConv2d(8, 16, (22, 1), groups=8, bias=False, max_norm=1.0), (8, 22, 30)),
            (LayerBlock(nn.Linear, out_features=4, max_norm=0.25),
             _MaxNormLinear(40, 4, max_norm=0.25), (40,)),
        ]
        for block, reference, in_shape in cases:
            layer = block.build(in_shape)
            with torch.no_grad():
                layer.weight.mul_(5.0)                       # push every unit above the bound
                reference.load_state_dict(layer.state_dict())
            x = torch.randn(3, *in_shape)
            out, ref = layer(x), reference(x)
            assert torch.equal(out, ref)
            out.sum().backward(); ref.sum().backward()
            assert torch.equal(layer.weight, reference.weight)
            assert torch.equal(layer.weight.grad, reference.weight.grad)

    def test_units_within_the_bound_are_untouched(self) -> None:
        layer = LayerBlock(nn.Linear, out_features=3, max_norm=10.0).build((5,))
        before = layer.weight.detach().clone()
        layer(torch.randn(2, 5))
        assert torch.equal(layer.weight, before)

    def test_every_unit_is_bounded_after_a_forward(self) -> None:
        layer = LayerBlock(nn.Linear, out_features=3, max_norm=0.5).build((5,))
        with torch.no_grad():
            layer.weight.mul_(100.0)
        layer(torch.randn(2, 5))
        assert torch.all(layer.weight.norm(dim=1) <= 0.5 + 1e-6)

    def test_no_max_norm_keeps_the_plain_layer(self) -> None:
        layer = LayerBlock(nn.Linear, out_features=3).build((5,))
        assert not layer._forward_pre_hooks

    def test_invalid_values(self) -> None:
        with pytest.raises(ValueError, match='positive'):
            LayerBlock(nn.Linear, out_features=3, max_norm=0.0)
        with pytest.raises(ValueError, match="max_norm needs a layer with a 'weight'"):
            LayerBlock(nn.ReLU, max_norm=1.0).build((5,))

    def test_survives_deepcopy(self) -> None:
        import copy
        layer = copy.deepcopy(LayerBlock(nn.Linear, out_features=3, max_norm=0.5).build((5,)))
        with torch.no_grad():
            layer.weight.mul_(100.0)
        layer(torch.randn(2, 5))
        assert torch.all(layer.weight.norm(dim=1) <= 0.5 + 1e-6)

    def test_spec_validation(self) -> None:
        for value, expected in [(0.25, []), ('=1 / 4', []), (-1, ['invalid_value']), ('x', ['invalid_type'])]:
            spec = [{'LayerBlock': {'layer_cls': '<Linear>', 'out_features': 4, 'max_norm': value}}]
            assert [code for _, code, _ in _checked(spec)] == expected, value


# ── LayerBlock init ───────────────────────────────────────────────────────────

class TestLayerBlockInit:
    @staticmethod
    def _reference(layer: nn.Module, function, **kwargs) -> nn.Module:
        function(layer.weight, **kwargs)
        if layer.bias is not None:
            nn.init.zeros_(layer.bias)
        return layer

    @pytest.mark.parametrize('spec, function, kwargs', [
        ('xavier_uniform', nn.init.xavier_uniform_, {}),
        ('kaiming_uniform', nn.init.kaiming_uniform_, {}),
        ({'trunc_normal': {'std': 0.01}}, nn.init.trunc_normal_, {'std': 0.01}),
        ({'kaiming_normal': {'nonlinearity': 'relu'}}, nn.init.kaiming_normal_, {'nonlinearity': 'relu'}),
    ])
    def test_same_weights_as_torch_init_with_the_same_seed(self, spec, function, kwargs) -> None:
        torch.manual_seed(0)
        layer = LayerBlock(nn.Conv2d, out_channels=8, kernel_size=(1, 5), init=spec).build((1, 4, 20))
        torch.manual_seed(0)
        reference = self._reference(nn.Conv2d(1, 8, (1, 5)), function, **kwargs)
        for (name, a), b in zip(layer.state_dict().items(), reference.state_dict().values()):
            assert torch.equal(a, b), name

    def test_bias_is_zero_and_no_init_keeps_the_torch_default(self) -> None:
        assert torch.count_nonzero(LayerBlock(nn.Linear, out_features=3, init='xavier_uniform').build((5,)).bias) == 0
        torch.manual_seed(1)
        plain = LayerBlock(nn.Linear, out_features=3).build((5,))
        torch.manual_seed(1)
        assert torch.equal(plain.weight, nn.Linear(5, 3).weight)

    def test_with_max_norm(self) -> None:
        layer = LayerBlock(nn.Linear, out_features=3, init={'normal': {'std': 10.0}}, max_norm=0.5).build((5,))
        layer(torch.randn(2, 5))
        assert torch.all(layer.weight.norm(dim=1) <= 0.5 + 1e-6)

    def test_invalid(self) -> None:
        with pytest.raises(ValueError, match='Unknown init'):
            LayerBlock(nn.Linear, out_features=3, init='glorot')
        with pytest.raises(ValueError, match='no parameter'):
            LayerBlock(nn.Linear, out_features=3, init={'trunc_normal': {'stdd': 1.0}})
        with pytest.raises(ValueError, match="'weight'"):
            LayerBlock(nn.ReLU, init='xavier_uniform').build((5,))

    @pytest.mark.parametrize('value, expected', [
        ('xavier_uniform', []),
        ({'trunc_normal': {'std': 0.01}}, []),
        ({'trunc_normal': {'std': '=1 / 100'}}, []),
        ('glorot_uniform', [('invalid_value', 'blocks[0].LayerBlock.init')]),
        ({'trunc_normal': {'stdd': 0.01}}, [('unknown_param', 'blocks[0].LayerBlock.init.trunc_normal.stdd')]),
        ({'trunc_normal': {'std': 'big'}}, [('invalid_type', 'blocks[0].LayerBlock.init.trunc_normal.std')]),
        (3, [('invalid_type', 'blocks[0].LayerBlock.init')]),
    ])
    def test_spec_validation(self, value, expected) -> None:
        spec = [{'LayerBlock': {'layer_cls': '<Linear>', 'out_features': 4, 'init': value}}]
        assert [(code, path) for _, code, path in _checked(spec)] == expected


# ── LayerBlock regularizer ────────────────────────────────────────────────────

class TestLayerBlockRegularizer:
    @pytest.mark.parametrize('spec', [{'l2': 0.01}, {'l1': 0.003}, {'l1': 0.003, 'l2': 0.01}])
    def test_penalty_is_l1_abs_plus_l2_square_of_the_weight_only(self, spec) -> None:
        layer = LayerBlock(nn.Linear, out_features=3, regularizer=spec).build((5,))
        expected = spec.get('l1', 0.0) * layer.weight.abs().sum() + spec.get('l2', 0.0) * (layer.weight ** 2).sum()
        torch.testing.assert_close(layer.aux_loss(), expected)
        with torch.no_grad():
            layer.bias.fill_(100.0)
        torch.testing.assert_close(layer.aux_loss(), expected)

    def test_follows_the_current_weights_and_has_a_gradient(self) -> None:
        layer = LayerBlock(nn.Conv1d, out_channels=4, kernel_size=3, regularizer={'l2': 0.5}).build((2, 10))
        with torch.no_grad():
            layer.weight.fill_(1.0)
        loss = layer.aux_loss()
        assert loss.item() == pytest.approx(0.5 * layer.weight.numel())
        loss.backward()
        assert torch.equal(layer.weight.grad, torch.ones_like(layer.weight))   # d(0.5 * W^2)/dW = W

    def test_no_regularizer_adds_no_aux_loss(self) -> None:
        assert not hasattr(LayerBlock(nn.Linear, out_features=3).build((5,)), 'aux_loss')

    def test_trainer_adds_it_unscaled(self) -> None:
        from src.models.fragment.blocks.ops.shape import Reduce
        from src.models.fragment.fragment_model import FragmentHParams, FragmentModel
        from src.training.trainer import Trainer
        from src.training.trainer_config import TrainerConfig
        torch.manual_seed(0)
        blocks = [LayerBlock(nn.Conv1d, out_channels=6, kernel_size=3, regularizer={'l1': 0.01}),
                  Reduce(dim=-1, mode='mean'), LayerBlock(nn.Linear, out_features=3, regularizer={'l2': 0.2})]
        model = FragmentModel(specs=DataSpecs(n_channels=4, n_classes=3, n_times=32, sfreq=128.0),
                              hparams=FragmentHParams(), blocks=blocks)
        trainer = Trainer(model, torch.device('cpu'), TrainerConfig(l2_scale=7.0, label_smoothing=0.0))
        conv, linear = trainer._aux_modules
        x, y = torch.randn(5, 4, 32), torch.randint(0, 3, (5,))
        loss, logits = trainer._train_loss(x, y, nn.CrossEntropyLoss())
        expected = nn.functional.cross_entropy(logits, y) + 0.01 * conv.weight.abs().sum() + 0.2 * (linear.weight ** 2).sum()
        torch.testing.assert_close(loss, expected)

    def test_copies_regularize_their_own_weights(self) -> None:
        import copy
        import pickle
        layer = LayerBlock(nn.Linear, out_features=3, regularizer={'l2': 1.0}).build((5,))
        for other in (copy.deepcopy(layer), pickle.loads(pickle.dumps(layer))):
            with torch.no_grad():
                other.weight.zero_()
            assert other.aux_loss().item() == 0.0 and layer.aux_loss().item() > 0.0

    def test_attribute_snapshot_restore_keeps_the_live_layer(self) -> None:
        import copy
        layer = LayerBlock(nn.Linear, out_features=3, regularizer={'l2': 1.0}).build((5,))
        layer.__dict__.update(copy.deepcopy({k: v for k, v in layer.__dict__.items()
                                             if k not in ('_parameters', '_buffers', '_modules')}))
        with torch.no_grad():
            layer.weight.fill_(2.0)
        loss = layer.aux_loss()
        assert loss.item() == pytest.approx(4.0 * layer.weight.numel())
        loss.backward()
        assert torch.equal(layer.weight.grad, torch.full_like(layer.weight, 4.0))

    def test_fragment_model_clone_keeps_the_regularizer(self) -> None:
        from src.models.fragment.blocks.ops.shape import Reduce
        from src.models.fragment.fragment_model import FragmentHParams, FragmentModel
        model = FragmentModel(specs=DataSpecs(n_channels=4, n_classes=3, n_times=32, sfreq=128.0), hparams=FragmentHParams(),
                              blocks=[Reduce(dim=-1, mode='mean'), LayerBlock(nn.Linear, out_features=3, regularizer={'l2': 1.0})])
        linear = [m for m in model.clone().modules() if isinstance(m, nn.Linear)][0]
        torch.testing.assert_close(linear.aux_loss(), (linear.weight ** 2).sum())

    def test_invalid(self) -> None:
        for spec, match in [({}, 'mapping'), ({'l3': 0.1}, 'no key'), ({'l2': -1.0}, 'non-negative'), ({'l2': 'big'}, 'non-negative')]:
            with pytest.raises(ValueError, match=match):
                LayerBlock(nn.Linear, out_features=3, regularizer=spec)
        with pytest.raises(ValueError, match="regularizer needs a layer with a 'weight'"):
            LayerBlock(nn.ReLU, regularizer={'l2': 0.1}).build((5,))

    @pytest.mark.parametrize('value, expected', [
        ({'l2': 0.01}, []),
        ({'l1': 0.001, 'l2': 0.01}, []),
        ({'l2': '=1 / 100'}, []),
        ({}, [('invalid_value', 'blocks[0].LayerBlock.regularizer')]),
        ({'l3': 0.01}, [('unknown_param', 'blocks[0].LayerBlock.regularizer.l3')]),
        ({'l2': -0.1}, [('invalid_value', 'blocks[0].LayerBlock.regularizer.l2')]),
        ({'l2': 'big'}, [('invalid_type', 'blocks[0].LayerBlock.regularizer.l2')]),
        (0.01, [('invalid_type', 'blocks[0].LayerBlock.regularizer')]),
    ])
    def test_spec_validation(self, value, expected) -> None:
        spec = [{'LayerBlock': {'layer_cls': '<Linear>', 'out_features': 4, 'regularizer': value}}]
        assert [(code, path) for _, code, path in _checked(spec)] == expected

    @pytest.mark.parametrize('value', [{'l2': 0.01}, {'l1': 0.001, 'l2': 0.01}, {'l2': '=1 / 100'}])
    def test_spec_build(self, value) -> None:
        blocks = _built([{'LayerBlock': {'layer_cls': '<Linear>', 'out_features': 4, 'regularizer': value}}])
        assert blocks[0].regularizer == {key: (0.01 if item == '=1 / 100' else item) for key, item in value.items()}
        assert hasattr(blocks[0].build((5,)), 'aux_loss')


# ── InitScope and group init ──────────────────────────────────────────────────

def _const(value: float) -> dict:
    return {'constant': {'val': value}}


class TestInitScope:
    SPECS = DataSpecs(n_channels=4, n_classes=3, n_times=32, sfreq=128.0)

    @staticmethod
    def _weighted(module):
        return [m for m in module.modules() if isinstance(getattr(m, 'weight', None), torch.Tensor) and m.weight.dim() >= 2]

    def test_same_weights_as_torch_init_by_hand(self) -> None:
        from src.models.fragment import InitScope
        torch.manual_seed(0)
        scoped = InitScope(AutoConvBlock(filters=6, kernel_size=3, n_layers=2), init='xavier_uniform').build((4, 32))
        torch.manual_seed(0)
        reference = AutoConvBlock(filters=6, kernel_size=3, n_layers=2).build((4, 32))
        for module in self._weighted(reference):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        assert len(self._weighted(reference)) == 2      # the layers inside the composite block are reached
        for (name, a), b in zip(scoped.state_dict().items(), reference.state_dict().values()):
            assert torch.equal(a, b), name

    def test_module_tree_and_inspect_are_unchanged(self) -> None:
        from src.models.fragment import InitScope, inspect
        block = AutoConvBlock(filters=6, kernel_size=3, n_layers=2)
        plain, scoped = block.build((4, 32)), InitScope(block, init='xavier_uniform').build((4, 32))
        assert list(plain.state_dict()) == list(scoped.state_dict())
        assert str(inspect(InitScope(block, init='xavier_uniform'), (4, 32))) == str(inspect(block, (4, 32)))

    def test_unknown_init_raises(self) -> None:
        from src.models.fragment import InitScope
        with pytest.raises(ValueError, match='Unknown init'):
            InitScope(AutoConvBlock(), init='glorot')

    def _model(self, blocks: list, init=None):
        from src.models.fragment.fragment_model import FragmentHParams, FragmentModel
        return FragmentModel(specs=self.SPECS, hparams=FragmentHParams(), blocks=_built(blocks, {'n_channels': 4}), init=init)

    CONV = {'LayerBlock': {'layer_cls': '<Conv1d>', 'out_channels': 4, 'kernel_size': 3, 'padding': 1}}

    @staticmethod
    def _scoped(block: dict, init) -> dict:
        return {'InitScope': {'block': block, 'init': init}}

    def test_precedence_layer_then_inner_scope_then_outer_scope_then_network(self) -> None:
        conv, scoped = self.CONV, self._scoped
        own = {'LayerBlock': {**conv['LayerBlock'], 'init': _const(0.4)}}
        model = self._model([
            scoped(scoped(own, _const(0.3)), _const(0.2)),
            scoped(scoped(conv, _const(0.3)), _const(0.2)),
            scoped(conv, _const(0.2)),
            scoped({'AutoConvBlock': {'filters': 4, 'kernel_size': 3, 'n_layers': 1, 'pool_size': 1}}, _const(0.2)),
            conv,
            {'Reduce': {'dim': -1, 'mode': 'mean'}},
            {'LayerBlock': {'layer_cls': '<Linear>', 'out_features': 3}},
        ], init=_const(0.1))
        values = [m.weight.unique().tolist() for m in self._weighted(model)]
        assert values == [[pytest.approx(v)] for v in (0.4, 0.3, 0.2, 0.2, 0.1, 0.1)]

    def test_scope_inside_a_parallel_branch(self) -> None:
        model = self._model([{'Parallel': {'fuse': 'concat', 'blocks': [self._scoped(self.CONV, _const(0.5)), self.CONV]}}])
        a, b = self._weighted(model)
        assert torch.all(a.weight == 0.5) and not torch.all(b.weight == 0.5)

    def test_shape_trace_with_a_scoped_parallel(self) -> None:
        from src.models.fragment.shape_trace import block_plans, trace_blocks
        from src.registry.object_checker import IssueCollector
        blocks = [self._scoped({'Parallel': {'fuse': 'add', 'blocks': [self.CONV, self.CONV]}}, 'xavier_uniform')]
        issues = IssueCollector()
        assert _checked(blocks) == []
        assert trace_blocks(block_plans(blocks, 'blocks'), {}, (4, 32), None, issues, 'blocks') == (4, 32) and issues.issues == []

    def test_outer_scope_around_a_parallel_whose_branch_has_its_own_init(self) -> None:
        model = self._model([self._scoped({'Parallel': {'fuse': 'add', 'blocks': [
            self._scoped(self.CONV, _const(0.5)), self.CONV]}}, _const(0.2))])
        assert [m.weight.unique().tolist() for m in self._weighted(model)] == [[0.5], [pytest.approx(0.2)]]

    def test_same_seed_same_weights(self) -> None:
        blocks = [self._scoped(self.CONV, {'trunc_normal': {'std': 0.02}}), self.CONV]
        torch.manual_seed(3)
        first = self._model(blocks, init='xavier_uniform').state_dict()
        torch.manual_seed(3)
        second = self._model(blocks, init='xavier_uniform').state_dict()
        assert all(torch.equal(first[k], second[k]) for k in first)

    def test_expressions_in_the_init_are_computed(self) -> None:
        model = self._model([self._scoped(self.CONV, {'constant': {'val': '=1 / $n_channels'}})])
        assert torch.all(self._weighted(model)[0].weight == 0.25)

    def test_arch_init_still_reinitialises_on_clone(self) -> None:
        from src.models.fragment import Chain
        from src.models.fragment.blocks.ops.shape import Reduce
        from src.models.fragment.fragment_model import FragmentHParams, FragmentModel
        chain = Chain([LayerBlock(nn.Conv1d, out_channels=4, kernel_size=3)], in_shape=(4, 32))
        model = FragmentModel(specs=self.SPECS, hparams=FragmentHParams(), init=_const(0.5),
                              blocks=[chain, Reduce(dim=-1, mode='mean'), LayerBlock(nn.Linear, out_features=3)])
        with torch.no_grad():
            self._weighted(model)[0].weight.fill_(7.0)      # as if trained
        assert torch.all(self._weighted(model.clone())[0].weight == 0.5)

    def test_one_scope_over_a_chain(self) -> None:
        chain = {'Chain': {'blocks': [self.CONV, {'LayerBlock': {'layer_cls': '<ReLU>'}}, self.CONV]}}
        model = self._model([self._scoped(chain, _const(0.5))], init=_const(0.1))
        assert [m.weight.unique().tolist() for m in self._weighted(model)] == [[0.5], [0.5]]

    def test_raw_chain_and_parallel_are_the_python_classes(self) -> None:
        from src.models.fragment import Chain, Parallel
        [chain, parallel] = _built([{'Chain': {'blocks': [self.CONV]}},
                                    {'Parallel': {'fuse': 'add', 'blocks': [self.CONV, {'Chain': {'blocks': [self.CONV]}}]}}])
        assert type(chain) is Chain and type(parallel) is Parallel and parallel.fuse == 'add'
        assert chain.out_shape((4, 32)) == parallel.out_shape((4, 32)) == (4, 32)

    @pytest.mark.parametrize('blocks, expected', [
        ([{'InitScope': {'block': {'Chain': {'blocks': ['CONV', 'BAD']}}, 'init': 'zeros'}}],
         'blocks[0].InitScope.block.Chain.blocks[1].LayerBlock'),
        ([{'Parallel': {'fuse': 'concat', 'blocks': ['CONV', {'Chain': {'blocks': ['CONV', 'BAD']}}]}}],
         'blocks[0].Parallel.blocks[1].Chain.blocks[1].LayerBlock'),
        ([{'Parallel': {'blocks': ['CONV', {'Reduce': {'dim': -1, 'mode': 'mean'}}]}}],    # average needs equal shapes
         'blocks[0].Parallel'),
    ])
    def test_shape_trace_inside_composites(self, blocks, expected) -> None:
        from src.models.fragment.shape_trace import block_plans, trace_blocks
        from src.registry.object_checker import IssueCollector
        bad = {'LayerBlock': {'layer_cls': '<Conv2d>', 'out_channels': 4, 'kernel_size': 3}}

        def fill(value):
            if value == 'CONV':
                return self.CONV
            if value == 'BAD':
                return bad
            if isinstance(value, dict):
                return {k: fill(v) for k, v in value.items()}
            return [fill(v) for v in value] if isinstance(value, list) else value
        issues = IssueCollector()
        assert trace_blocks(block_plans(fill(blocks), 'blocks'), {}, (4, 32), None, issues, 'blocks') is None
        assert [(i.code, i.path) for i in issues.issues] == [('shape_mismatch', expected)]

    def test_init_scope_spec(self) -> None:
        [block] = _built([self._scoped(self.CONV, _const(0.5))])
        assert torch.all(self._weighted(block.build((4, 32)))[0].weight == 0.5)

    S = 'blocks[0].InitScope'

    @pytest.mark.parametrize('scope, expected', [
        ({'block': {'LayerBlock': {'layer_cls': '<Linear>', 'out_features': 4}}, 'init': 'glorot'}, [('error', 'invalid_value', S + '.init')]),
        ({'block': {'LayerBlock': {'layer_cls': '<Linaer>'}}, 'init': 'zeros'}, [('error', 'unknown_class', S + '.block.LayerBlock.layer_cls')]),
        ({'block': {'LayerBlock': {'layer_cls': '<Linear>', 'out_features': 4}}}, [('error', 'missing_param', S + '.init')]),
        ({'block': {'LayerBlock': {'layer_cls': '<Linear>', 'out_features': 4}}, 'init': {'trunc_normal': {'stdd': 0.02}}},
         [('error', 'unknown_param', S + '.init.trunc_normal.stdd')]),
    ])
    def test_init_scope_validation(self, scope, expected) -> None:
        assert _checked([{'InitScope': scope}]) == expected

    def test_validation_inside_a_parallel_branch_and_suggestion(self) -> None:
        from src.registry.object_checker import IssueCollector, ObjectChecker
        issues = IssueCollector()
        ObjectChecker(issues).check([{'Parallel': {'blocks': [self._scoped(self.CONV, 'xavier_unifrom')]}}], 'blocks')
        [issue] = issues.issues
        assert issue.path == 'blocks[0].Parallel.blocks[0].InitScope.init'
        assert issue.code == 'invalid_value' and 'xavier_uniform' in issue.message


# ── composites used as blocks ─────────────────────────────────────────────────

class TestCompositeAsBlock:
    SPECS = DataSpecs(n_channels=4, n_classes=3, n_times=32, sfreq=128.0)

    def _model(self, first_block):
        from src.models.fragment.blocks.ops.shape import Reduce
        from src.models.fragment.fragment_model import FragmentHParams, FragmentModel
        return FragmentModel(specs=self.SPECS, hparams=FragmentHParams(),
                             blocks=[first_block, Reduce(dim=-1, mode='mean'), LayerBlock(nn.Linear, out_features=3)])

    @staticmethod
    def _convs(module):
        return [m for m in module.modules() if isinstance(m, nn.Conv1d)]

    @pytest.mark.parametrize('kind', ['chain', 'nested parallel', 'lazy chain'])
    def test_clone_does_not_copy_trained_weights(self, kind) -> None:
        from src.models.fragment import Chain, Parallel
        conv = lambda: LayerBlock(nn.Conv1d, out_channels=4, kernel_size=3, padding=1)
        block = {'chain': lambda: Chain([conv()], in_shape=(4, 32)),
                 'nested parallel': lambda: Parallel([Chain([conv()], in_shape=(4, 32)), Chain([conv()])], fuse='add', in_shape=(4, 32)),
                 'lazy chain': lambda: Chain([conv()])}[kind]()
        model = self._model(block)
        with torch.no_grad():
            for m in self._convs(model):
                m.weight.fill_(7.0)                      # as if trained
        clone_convs = self._convs(model.clone())
        assert clone_convs and not any(torch.all(m.weight == 7.0) for m in clone_convs)

    def test_the_model_does_not_train_the_given_object(self) -> None:
        from src.models.fragment import Chain
        encoder = Chain([LayerBlock(nn.Conv1d, out_channels=4, kernel_size=3, padding=1)], in_shape=(4, 32))
        model = self._model(encoder)
        assert self._convs(model)[0] is not self._convs(encoder)[0]

    @staticmethod
    def _count_builds(monkeypatch) -> list:
        made = []
        build = LayerBlock.build
        def counting(self, in_shape):
            made.append(1)
            return build(self, in_shape)
        monkeypatch.setattr(LayerBlock, 'build', counting)
        return made

    def test_parallel_builds_each_layer_once_with_the_same_weights(self, monkeypatch) -> None:
        from src.models.fragment import Chain, Parallel
        conv = lambda: LayerBlock(nn.Conv1d, out_channels=4, kernel_size=3, padding=1)
        torch.manual_seed(0)
        reference = []
        for _ in range(2):
            reference.append(nn.Conv1d(4, 4, 3, padding=1))   # the branch layer
            nn.Conv1d(4, 4, 3, padding=1)                       # its output-shape dry run
        made = self._count_builds(monkeypatch)
        torch.manual_seed(0)
        module = Parallel([Chain([conv()]), Chain([conv()])], fuse='add').build((4, 32))
        assert len(made) == 4                                   # 2 layers + 2 dry runs, nothing built twice
        for built, expected in zip(self._convs(module), reference):
            assert torch.equal(built.weight, expected.weight) and torch.equal(built.bias, expected.bias)

    def test_nested_explore_templates_build_each_layer_once(self, monkeypatch) -> None:
        from src.models.fragment import XChain, XParallel
        conv = lambda k: LayerBlock(nn.Conv1d, out_channels=4, kernel_size=k, padding=k // 2)
        made = self._count_builds(monkeypatch)
        [(_, arch)] = list(XChain([XChain([conv(3), conv(5)]), XParallel([XChain([conv(3)]), XChain([conv(5)])], fuse='add')],
                                  in_shape=(4, 32)))
        assert len(self._convs(arch)) == 4 and len(made) == 8   # 4 layers + 4 dry runs
        assert tuple(arch(torch.randn(2, 4, 32)).shape) == (2, 4, 32)

    def test_clone_is_deterministic(self) -> None:
        from src.models.fragment import Chain
        model = self._model(Chain([LayerBlock(nn.Conv1d, out_channels=4, kernel_size=3, padding=1)], in_shape=(4, 32)))
        torch.manual_seed(5)
        first = model.clone().state_dict()
        torch.manual_seed(5)
        second = model.clone().state_dict()
        assert all(torch.equal(first[k], second[k]) for k in first)


# ── init under weight normalisation ───────────────────────────────────────────

class TestInitWithWeightNorm:
    @staticmethod
    def _layers():
        from torch.nn.utils import weight_norm
        from torch.nn.utils.parametrizations import weight_norm as parametrized_weight_norm
        return [weight_norm(nn.Conv1d(2, 3, 3)), parametrized_weight_norm(nn.Conv1d(2, 3, 3))]

    @pytest.mark.parametrize('index', [0, 1])
    def test_the_effective_weight_is_the_init(self, index) -> None:
        from src.models.fragment.blocks.primitive import initialize_layer
        torch.manual_seed(0)
        layer = self._layers()[index]
        initialize_layer(layer, 'xavier_uniform')
        torch.manual_seed(0)
        self._layers()
        expected = nn.init.xavier_uniform_(torch.empty(3, 2, 3))
        layer(torch.randn(1, 2, 8))                       # the forward pass recomputes the weight
        torch.testing.assert_close(layer.weight, expected)
        assert torch.count_nonzero(layer.bias) == 0

    def test_init_scope_reaches_the_tcn_convolutions(self) -> None:
        from src.models.fragment import InitScope
        module = InitScope(AutoTCNBlock(num_levels=1, kernel_size=3), init=_const(0.5)).build((4, 32))
        module(torch.randn(2, 4, 32))
        convs = [m for m in module.modules() if isinstance(m, nn.Conv1d) and hasattr(m, 'weight_v')]
        assert convs and all(torch.allclose(m.weight, torch.full_like(m.weight, 0.5)) for m in convs)


# ── FragmentModel network-wide init ───────────────────────────────────────────

class TestFragmentModelInit:
    SPECS = DataSpecs(n_channels=4, n_classes=3, n_times=32, sfreq=128.0)

    @staticmethod
    def _blocks():
        from src.models.fragment.blocks.ops.shape import Reduce
        return [LayerBlock(nn.Conv1d, out_channels=6, kernel_size=3), LayerBlock(nn.BatchNorm1d),
                Reduce(dim=-1, mode='mean'), LayerBlock(nn.Linear, out_features=3)]

    def _model(self, init=None):
        from src.models.fragment.fragment_model import FragmentHParams, FragmentModel
        return FragmentModel(specs=self.SPECS, hparams=FragmentHParams(), blocks=self._blocks(), init=init)

    @staticmethod
    def _weighted(model):
        return [m for m in model.modules() if isinstance(getattr(m, 'weight', None), torch.Tensor)]

    def test_same_weights_as_applying_torch_init_by_hand(self) -> None:
        torch.manual_seed(0)
        reference = self._model()
        for module in self._weighted(reference):
            if module.weight.dim() >= 2:
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
        torch.manual_seed(0)
        model = self._model(init='xavier_uniform')
        for (name, a), b in zip(model.state_dict().items(), reference.state_dict().values()):
            assert torch.equal(a, b), name

    def test_normalisation_layers_are_left_alone(self) -> None:
        bn = [m for m in self._weighted(self._model(init='xavier_uniform')) if isinstance(m, nn.BatchNorm1d)][0]
        assert torch.equal(bn.weight, torch.ones(6)) and torch.equal(bn.bias, torch.zeros(6))

    def test_a_layer_with_its_own_init_keeps_it(self) -> None:
        from src.models.fragment.fragment_model import FragmentHParams, FragmentModel
        blocks = self._blocks()
        blocks[0] = LayerBlock(nn.Conv1d, out_channels=6, kernel_size=3, init={'constant': {'val': 0.5}})
        model = FragmentModel(specs=self.SPECS, hparams=FragmentHParams(), blocks=blocks, init='xavier_uniform')
        conv = [m for m in self._weighted(model) if isinstance(m, nn.Conv1d)][0]
        assert torch.all(conv.weight == 0.5)

    def test_clone_keeps_the_init(self) -> None:
        clone = self._model(init={'constant': {'val': 0.25}}).clone()
        linear = [m for m in self._weighted(clone) if isinstance(m, nn.Linear)][0]
        assert torch.all(linear.weight == 0.25) and torch.count_nonzero(linear.bias) == 0

    def test_unknown_init_raises(self) -> None:
        with pytest.raises(ValueError, match='Unknown init'):
            self._model(init='glorot')

    @pytest.mark.parametrize('value, expected', [
        ('xavier_uniform', []),
        ({'trunc_normal': {'std': 0.01}}, []),
        ('glorot', [('invalid_value', 'm.FragmentModel.init')]),
    ])
    def test_spec_validation(self, value, expected) -> None:
        spec = {'FragmentModel': {'specs': '$specs', 'hparams': {'FragmentHParams': {}},
                                  'blocks': [{'LayerBlock': {'layer_cls': '<Linear>', 'out_features': 4}}], 'init': value}}
        assert [(code, path) for _, code, path in _checked(spec, 'm')] == expected


def test_every_exported_name_exists() -> None:
    import src.models.fragment as fragment
    assert [name for name in fragment.__all__ if not hasattr(fragment, name)] == []
