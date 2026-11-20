# tests/test_fragment_ops.py
"""
Pytest suite for fragment/blocks/ops — shape.py and math.py.

Covers:
  - out_shape() matches actual forward output shape for every op
  - EinopsRearrange dimension split ('b c (h w) -> b c h w')
  - TensorShapeExpr alias correctness
  - TensorMathExpr security: introspection, imports, builtins blocked
"""
import pytest
import torch
from simpleeval import simple_eval

from src.models.fragment import Chain
from src.models.fragment.blocks.ops.shape import (
    Permute, Select, Reduce, Reshape,
    EinopsRearrange, EinopsReduce, EinopsRepeat, TensorShapeExpr,
)
from src.models.fragment.blocks.ops.math import (
    Square, SafeLog, Abs, Clamp, Scale, Power, Exp, TensorMathExpr,
    _ALLOWED_FUNCS, _TENSOR_OPS,
)


def _context(sfreq: float) -> dict:
    return {'n_classes': 4, 'n_channels': 22, 'n_times': 1001, 'sfreq': sfreq}


def _checked(blocks: list):
    """Issues of a list of block specs, checked like a model spec's blocks."""
    from src.models.fragment.shape_trace import CONTEXT_KEYS
    from src.registry.object_checker import IssueCollector, ObjectChecker
    issues = IssueCollector()
    ObjectChecker(issues, context_keys=CONTEXT_KEYS, expressions=True).check(blocks, 'blocks')
    return issues


def _traced(blocks: list, sfreq: float, issues):
    from src.models.fragment.shape_trace import block_plans, trace_blocks
    return trace_blocks(block_plans(blocks, 'blocks'), _context(sfreq), (22, 1001), None, issues, 'blocks')


# ── helpers ───────────────────────────────────────────────────────────────────

def _run(block, in_shape, batch=2):
    """Build a single-block chain, run forward, return (predicted, actual, output)."""
    model = Chain([block], in_shape=in_shape)
    model.eval()
    x = torch.randn(batch, *in_shape)
    with torch.no_grad():
        y = model(x)
    return block.out_shape(in_shape), tuple(y.shape[1:]), y


# ── Shape ops ─────────────────────────────────────────────────────────────────

class TestPermute:
    IN = (1, 22, 1125)

    def test_out_shape_matches_forward(self):
        p, a, _ = _run(Permute((0, 1, 3, 2)), self.IN)
        assert p == a

    def test_shape_correct(self):
        _, a, _ = _run(Permute((0, 1, 3, 2)), self.IN)
        assert a == (1, 1125, 22)

    def test_invalid_dims_raises(self):
        with pytest.raises(ValueError):
            Permute((1, 0, 2))   # first dim must be 0


class TestSelect:
    IN = (1, 22, 1125)

    def test_out_shape_matches_forward(self):
        p, a, _ = _run(Select(dim=1, index=-1), self.IN)
        assert p == a

    def test_last_index_collapses_dim(self):
        _, a, _ = _run(Select(dim=1, index=-1), self.IN)
        assert a == (1, 1125)

    def test_first_index(self):
        p, a, _ = _run(Select(dim=0, index=0), self.IN)
        assert p == a
        assert a == (22, 1125)


class TestReduce:
    IN = (1, 22, 1125)

    @pytest.mark.parametrize('mode', ['mean', 'max', 'sum', 'last', 'first'])
    def test_out_shape_matches_forward(self, mode):
        p, a, _ = _run(Reduce(dim=0, mode=mode), self.IN)
        assert p == a

    def test_shape_correct(self):
        _, a, _ = _run(Reduce(dim=0, mode='mean'), self.IN)
        assert a == (22, 1125)

    def test_invalid_mode_raises(self):
        with pytest.raises(ValueError):
            Reduce(dim=0, mode='median')


class TestReshape:
    IN = (1, 22, 1125)

    def test_flatten(self):
        p, a, _ = _run(Reshape((-1,)), self.IN)
        assert p == a == (1 * 22 * 1125,)

    def test_partial_infer(self):
        p, a, _ = _run(Reshape((22, -1)), self.IN)
        assert p == a == (22, 1125)

    def test_explicit_shape(self):
        p, a, _ = _run(Reshape((1, 22, 1125)), self.IN)
        assert p == a == (1, 22, 1125)

    def test_multiple_minus_one_raises(self):
        with pytest.raises(ValueError):
            Reshape((-1, -1))


# ── Einops ops ────────────────────────────────────────────────────────────────

class TestEinopsRearrange:
    IN = (1, 22, 1125)

    def test_merge_dims(self):
        p, a, _ = _run(EinopsRearrange('b c h w -> b (c h) w'), self.IN)
        assert p == a == (22, 1125)

    def test_split_dim(self):
        # split W=1100 into h=44, w=25
        p, a, _ = _run(EinopsRearrange('b c (h w) -> b c h w', h=44, w=25), (1, 1100))
        assert p == a == (1, 44, 25)

    def test_transpose(self):
        p, a, _ = _run(EinopsRearrange('b c t -> b t c'), (8, 1125))
        assert p == a == (1125, 8)

    def test_tensor_shape_expr_is_alias(self):
        assert TensorShapeExpr is EinopsRearrange


class TestEinopsReduce:
    IN = (1, 22, 1125)

    @pytest.mark.parametrize('mode', ['mean', 'max', 'min', 'sum', 'prod'])
    def test_out_shape_matches_forward(self, mode):
        p, a, _ = _run(EinopsReduce('b c h w -> b c', mode), self.IN)
        assert p == a

    def test_collapses_to_scalar_per_batch(self):
        p, a, _ = _run(EinopsReduce('b c h w -> b', 'sum'), self.IN)
        assert p == a == ()

    def test_invalid_mode_raises(self):
        with pytest.raises(ValueError):
            EinopsReduce('b c h w -> b c', 'median')


class TestEinopsRepeat:
    IN = (1, 22, 1125)

    def test_repeat_channel(self):
        p, a, _ = _run(EinopsRepeat('b c h w -> b (r c) h w', r=3), self.IN)
        assert p == a == (3, 22, 1125)

    def test_add_dim(self):
        p, a, _ = _run(EinopsRepeat('b c t -> b c t r', r=4), (8, 1125))
        assert p == a == (8, 1125, 4)


# ── Math ops ──────────────────────────────────────────────────────────────────

IN_MATH = (4, 16)

@pytest.mark.parametrize('block', [
    Square(),
    SafeLog(),
    SafeLog(min_val=1e-4),
    Abs(),
    Clamp(min=0.0, max=1.0),
    Clamp(min=0.0),
    Clamp(max=1.0),
    Scale(2.0),
    Scale(-1.0),
    Power(2.0),
    Power(0.5),
    Exp(),
])
def test_math_op_shape_preserving(block):
    p, a, _ = _run(block, IN_MATH)
    assert p == a == IN_MATH


@pytest.mark.parametrize('block', [
    Square(),
    SafeLog(),
    Abs(),
    Clamp(min=0.0),
    Scale(2.0),
    Power(0.5),
    Exp(),
])
def test_math_op_output_finite(block):
    model = Chain([block], in_shape=IN_MATH)
    model.eval()
    x = torch.randn(4, *IN_MATH).abs() + 0.1
    with torch.no_grad():
        y = model(x)
    assert y.isfinite().all()


class TestTensorMathExpr:
    IN = (4, 16)

    @pytest.mark.parametrize('expr,ref_fn', [
        ('x ** 2',                    lambda x: x ** 2),
        ('clamp(x, min=0)',            lambda x: x.clamp(min=0)),
        ('log(clamp(x, min=1e-6))',   lambda x: torch.log(x.clamp(min=1e-6))),
        ('x * 0.5 + sigmoid(x)',       lambda x: x * 0.5 + torch.sigmoid(x)),
        ('abs(x) + exp(x)',            lambda x: x.abs() + torch.exp(x)),
    ])
    def test_shape_preserved(self, expr, ref_fn):
        p, a, _ = _run(TensorMathExpr(expr), self.IN)
        assert p == a == self.IN

    @pytest.mark.parametrize('expr,ref_fn', [
        ('x ** 2',                    lambda x: x ** 2),
        ('clamp(x, min=0)',            lambda x: x.clamp(min=0)),
    ])
    def test_numerical_equivalence(self, expr, ref_fn):
        torch.manual_seed(42)
        x = torch.randn(4, *self.IN).abs() + 0.1
        model = Chain([TensorMathExpr(expr)], in_shape=self.IN)
        model.eval()
        with torch.no_grad():
            got = model(x)
        expected = ref_fn(x)
        assert torch.allclose(got, expected, atol=1e-6)

    @pytest.mark.parametrize('expr', [
        "().__class__.__bases__[0].__subclasses__()",
        "__import__('os').system('id')",
        "open('/etc/passwd').read()",
        "exec('import os')",
    ])
    def test_security_blocked(self, expr):
        x = torch.randn(2, 4)
        with pytest.raises(Exception):
            simple_eval(expr, names={'x': x}, functions=_ALLOWED_FUNCS, operators=_TENSOR_OPS)


# ── SafeLog modes ─────────────────────────────────────────────────────────────

class TestSafeLogModes:
    X = torch.tensor([[0.0, 1e-8, 0.5, 2.0]])

    def test_clamp_is_the_default(self) -> None:
        module = SafeLog(min_val=1e-6).build((4,))
        assert torch.equal(module(self.X), torch.log(torch.clamp(self.X, min=1e-6)))

    def test_add_mode(self) -> None:
        module = SafeLog(min_val=1e-6, mode='add').build((4,))
        assert torch.equal(module(self.X), torch.log(self.X + 1e-6))

    def test_unknown_mode_raises(self) -> None:
        with pytest.raises(ValueError, match='mode'):
            SafeLog(mode='mul')


# ── SincResample ──────────────────────────────────────────────────────────────────

class TestSincResample:
    def test_matches_eeg_simpleconv_resampling_bit_for_bit(self) -> None:
        from src.models.fragment.blocks.ops.signal import SincResample
        from src.models.nn.architectures.eeg_simpleconv_architecture import EEGSimpleConvArchitecture
        reference = EEGSimpleConvArchitecture(n_classes=4, in_channels=22, sfreq=250.0, resample_freq=95).resample
        x = torch.randn(3, 22, 1001, generator=torch.Generator().manual_seed(0))
        assert torch.equal(SincResample(orig_freq=250.0, new_freq=95).build((22, 1001))(x), reference(x))

    def test_out_shape_matches_forward(self) -> None:
        from src.models.fragment.blocks.ops.signal import SincResample
        predicted, actual, _ = _run(SincResample(orig_freq=250.0, new_freq=95), (22, 1001))
        assert predicted == actual == (22, 381)

    @pytest.mark.parametrize('orig_freq', [95.0, 80.0, 95.4])
    def test_identity_when_not_downsampling(self, orig_freq: float) -> None:
        from src.models.fragment.blocks.ops.signal import SincResample
        x = torch.randn(2, 4, 50)
        assert torch.equal(SincResample(orig_freq=orig_freq, new_freq=95).build((4, 50))(x), x)

    def test_spec_takes_sfreq_from_the_context(self) -> None:
        issues = _checked([{'SincResample': {'orig_freq': '$sfreq', 'new_freq': 95}}, {'SafeLog': {'mode': 'add'}}])
        assert not issues.has_errors, issues.report().format()
        out = _traced([{'SincResample': {'orig_freq': '$sfreq', 'new_freq': 95}}, {'SafeLog': {'mode': 'add'}}], 250.0, issues)
        assert not issues.has_errors and out == (22, 381)

    def test_spec_rejects_an_unknown_safelog_mode(self) -> None:
        issues = _checked([{'SafeLog': {'mode': 'mul'}}])
        assert [(i.code, i.path) for i in issues.issues] == [('invalid_value', 'blocks[0].SafeLog.mode')]


# ── '=...' expressions in block parameters ────────────────────────────────────

class TestBlockExpressions:
    BLOCKS = [{'LayerBlock': {'layer_cls': '<Conv1d>', 'out_channels': 4, 'kernel_size': '=floor($sfreq * 0.1)'}}]

    @pytest.mark.parametrize('sfreq, kernel', [(250.0, 25), (160.0, 16)])
    def test_kernel_in_seconds(self, sfreq: float, kernel: int) -> None:
        from src.registry.object_builder import ObjectBuilder
        issues = _checked(self.BLOCKS)
        assert not issues.has_errors, issues.report().format()
        [block] = ObjectBuilder(context=_context(sfreq)).build(self.BLOCKS)
        assert block.build((22, 1001)).kernel_size == (kernel,)
        assert _traced(self.BLOCKS, sfreq, issues) == (4, 1001 - kernel + 1)

    def test_invalid_expression_is_reported_at_the_parameter(self) -> None:
        issues = _checked([{'LayerBlock': {'layer_cls': '<Conv1d>', 'out_channels': 4, 'kernel_size': '=floor($sfrq)'}}])
        assert [(i.code, i.path) for i in issues.issues] == [('invalid_value', 'blocks[0].LayerBlock.kernel_size')]

    def test_float_result_fails_in_the_shape_trace(self) -> None:
        from src.registry.object_checker import IssueCollector
        issues = IssueCollector()
        _traced([{'LayerBlock': {'layer_cls': '<Conv1d>', 'out_channels': 4, 'kernel_size': '=$sfreq * 0.1'}}], 250.0, issues)
        assert [i.path for i in issues.report().errors] == ['blocks[0].LayerBlock']