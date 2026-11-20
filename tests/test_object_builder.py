# tests/test_object_builder.py
"""
Tests for src/registry/object_builder.py.

ObjectBuilder constructs arbitrary objects from nested spec dicts.
Tests cover:
  - resolve_class: finds classes from imported src.* modules
  - _resolve_value: '$key' context injection and scalar passthrough
  - ObjectBuilder.build: scalars, lists, class dicts, nested class dicts
  - ObjectBuilder.with_context: context merging
  - Error paths: missing class, missing context key, bad constructor args
"""

import pytest

# Import target classes so they appear in sys.modules under 'src.*'
from src.data.data_specs import DataSpecs
from src.models.classifiers.lda_classifier import LDAClassifier
from src.models.classifiers.svm_classifier import SVMClassifier
from src.models.core.base_hparams import BaseHParams
from src.models.encoders.csp_encoder import CSPEncoder, CSPHParams
from src.models.encoders.hjorth_encoder import HjorthEncoder, HjorthHParams
from src.models.encoders.identity_encoder import IdentityEncoder
from src.models.wrappers.encoder_classifier_wrapper import EncoderClassifierWrapper
from src.registry.object_builder import ObjectBuilder, resolve_class, _resolve_value


# ── resolve_class ─────────────────────────────────────────────────────────────

class TestResolveClass:
    def test_finds_lda_classifier(self):
        cls = resolve_class('LDAClassifier')
        assert cls is LDAClassifier

    def test_finds_svm_classifier(self):
        cls = resolve_class('SVMClassifier')
        assert cls is SVMClassifier

    def test_finds_hjorth_encoder(self):
        cls = resolve_class('HjorthEncoder')
        assert cls is HjorthEncoder

    def test_finds_csp_hparams(self):
        cls = resolve_class('CSPHParams')
        assert cls is CSPHParams

    def test_finds_data_specs(self):
        cls = resolve_class('DataSpecs')
        assert cls is DataSpecs

    def test_unknown_class_raises_type_error(self):
        with pytest.raises(TypeError, match='not found'):
            resolve_class('NoSuchClassAnywhere')

    def test_returns_class_not_instance(self):
        cls = resolve_class('LDAClassifier')
        assert isinstance(cls, type)


# ── _resolve_value ────────────────────────────────────────────────────────────

class TestResolveValue:
    def test_dollar_key_resolved_from_context(self):
        ctx = {'specs': 'some_value'}
        result = _resolve_value('$specs', ctx)
        assert result == 'some_value'

    def test_dollar_key_with_object_value(self):
        specs = DataSpecs(n_channels=4, n_classes=2, n_times=128, sfreq=128.0)
        ctx   = {'specs': specs}
        result = _resolve_value('$specs', ctx)
        assert result is specs

    def test_missing_dollar_key_raises_value_error(self):
        with pytest.raises(ValueError, match='not found in context'):
            _resolve_value('$missing_key', {})

    def test_scalar_string_without_dollar_passthrough(self):
        assert _resolve_value('rbf', {}) == 'rbf'

    def test_integer_passthrough(self):
        assert _resolve_value(42, {}) == 42

    def test_none_passthrough(self):
        assert _resolve_value(None, {}) is None

    def test_dict_passthrough(self):
        d = {'a': 1}
        assert _resolve_value(d, {}) is d


# ── ObjectBuilder.build ───────────────────────────────────────────────────────

_SPECS = DataSpecs(n_channels=8, n_classes=2, n_times=256, sfreq=256.0)


class TestObjectBuilderBuild:
    def test_scalar_int_passthrough(self):
        assert ObjectBuilder().build(42) == 42

    def test_scalar_float_passthrough(self):
        assert ObjectBuilder().build(3.14) == pytest.approx(3.14)

    def test_scalar_string_passthrough(self):
        assert ObjectBuilder().build('hello') == 'hello'

    def test_none_passthrough(self):
        assert ObjectBuilder().build(None) is None

    def test_list_passthrough(self):
        result = ObjectBuilder().build([1, 2, 3])
        assert result == [1, 2, 3]

    def test_list_of_scalars_preserved(self):
        result = ObjectBuilder().build([True, False, True])
        assert result == [True, False, True]

    def test_context_reference_resolved(self):
        builder = ObjectBuilder(context={'x': 99})
        assert builder.build('$x') == 99

    def test_simple_class_instantiation(self):
        spec   = {'LDAClassifier': {}}
        result = ObjectBuilder().build(spec)
        assert isinstance(result, LDAClassifier)

    def test_class_with_kwargs(self):
        spec   = {'SVMClassifier': {'kernel': 'linear', 'C': 0.5}}
        result = ObjectBuilder().build(spec)
        assert isinstance(result, SVMClassifier)
        assert result.kernel == 'linear'
        assert result.C == pytest.approx(0.5)

    def test_hjorth_hparams_instantiation(self):
        spec   = {'HjorthHParams': {}}
        result = ObjectBuilder().build(spec)
        assert isinstance(result, HjorthHParams)

    def test_plain_dict_without_class_name_is_returned_as_dict(self):
        # lowercase key — not a class name
        spec   = {'solver': 'svd', 'n_components': 4}
        result = ObjectBuilder().build(spec)
        assert result == {'solver': 'svd', 'n_components': 4}


class TestObjectBuilderNested:
    def test_nested_encoder_with_context(self):
        spec = {
            'HjorthEncoder': {
                'specs':  '$specs',
                'hparams': {'HjorthHParams': {}},
            }
        }
        builder = ObjectBuilder(context={'specs': _SPECS})
        result  = builder.build(spec)
        assert isinstance(result, HjorthEncoder)
        assert result.specs.n_channels == 8

    def test_nested_csp_encoder_with_hparams(self):
        spec = {
            'CSPEncoder': {
                'specs':  '$specs',
                'hparams': {
                    'CSPHParams': {'n_components': 3}
                },
            }
        }
        builder = ObjectBuilder(context={'specs': _SPECS})
        result  = builder.build(spec)
        assert isinstance(result, CSPEncoder)
        assert result.hparams.n_components == 3

    def test_full_encoder_classifier_wrapper(self):
        spec = {
            'EncoderClassifierWrapper': {
                'encoder': {
                    'HjorthEncoder': {
                        'specs':  '$specs',
                        'hparams': {'HjorthHParams': {}},
                    }
                },
                'classifier': {'LDAClassifier': {}},
            }
        }
        builder = ObjectBuilder(context={'specs': _SPECS})
        result  = builder.build(spec)
        assert isinstance(result, EncoderClassifierWrapper)
        assert isinstance(result.encoder, HjorthEncoder)
        assert isinstance(result.classifier, LDAClassifier)

    def test_context_injected_into_nested_class(self):
        spec = {
            'CSPEncoder': {
                'specs':  '$specs',
                'hparams': {
                    'CSPHParams': {'n_components': 6}
                },
            }
        }
        builder = ObjectBuilder(context={'specs': _SPECS})
        result  = builder.build(spec)
        assert result.specs is _SPECS


class TestObjectBuilderWithContext:
    def test_with_context_merges_new_key(self):
        builder = ObjectBuilder(context={'a': 1})
        new_b   = builder.with_context(b=2)
        assert new_b.context['a'] == 1
        assert new_b.context['b'] == 2

    def test_with_context_does_not_mutate_original(self):
        builder = ObjectBuilder(context={'a': 1})
        builder.with_context(b=2)
        assert 'b' not in builder.context

    def test_with_context_overrides_existing_key(self):
        builder = ObjectBuilder(context={'x': 1})
        new_b   = builder.with_context(x=99)
        assert new_b.context['x'] == 99


class TestObjectBuilderErrors:
    def test_unknown_class_raises_type_error(self):
        spec = {'NoSuchClass': {}}
        with pytest.raises(TypeError):
            ObjectBuilder().build(spec)

    def test_missing_context_key_raises_value_error(self):
        spec = {'LDAClassifier': {'solver': '$missing'}}
        with pytest.raises((ValueError, TypeError)):
            ObjectBuilder().build(spec)

    def test_wrong_constructor_args_raises_type_error(self):
        spec = {'LDAClassifier': {'nonexistent_arg': 42}}
        with pytest.raises(TypeError):
            ObjectBuilder().build(spec)


# ── '=...' expressions ────────────────────────────────────────────────────────

class TestExpressions:
    def test_scalar_expression(self) -> None:
        assert ObjectBuilder(context={'sfreq': 250.0}).build('=floor($sfreq * 0.1)') == 25

    def test_expression_inside_a_list_and_a_class(self) -> None:
        ob = ObjectBuilder(context={'n_channels': 8})
        assert ob.build([1, '=$n_channels // 2']) == [1, 4]
        assert ob.build({'CSPHParams': {'n_components': '=$n_channels // 2'}}).n_components == 4

    def test_missing_variable_raises(self) -> None:
        with pytest.raises(ValueError, match=r'\$sfreq is not in the context'):
            ObjectBuilder(context={}).build('=$sfreq * 2')

    def test_plain_strings_are_untouched(self) -> None:
        assert ObjectBuilder().build('head$') == 'head$'
