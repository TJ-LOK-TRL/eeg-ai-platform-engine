# tests/registry/test_object_references.py
import re
import sys

import pytest
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init

from src.models.classifiers.svm_classifier import SVMClassifier
from src.models.fragment.blocks.primitive import LayerBlock
from src.registry import object_builder
from src.registry.auto_discovery_registry import AutoDiscoveryRegistry
from src.registry.object_builder import ObjectBuilder, is_class_name, is_object_reference, resolve_class, resolve_reference
from src.registry.object_checker import IssueCollector, ObjectChecker

AutoDiscoveryRegistry.discover()


def _issues(spec, context_keys=()):
    issues = IssueCollector()
    ObjectChecker(issues, context_keys=context_keys).check(spec, 'm')
    return [(i.code, i.path, i.message) for i in issues.issues]


def test_reference_syntax():
    assert is_object_reference('<Conv1d>') and is_object_reference('<torch.nn.init.xavier_uniform_>')
    assert not any(is_object_reference(v) for v in ('Conv1d', '<>', '<a b>', '<1x>', '$specs', 3))
    assert is_class_name('Conv1d') and is_class_name('torch.nn.Conv1d') and not is_class_name('torch.nn.functional')


@pytest.mark.parametrize('text, expected', [
    ('<Conv1d>', nn.Conv1d),
    ('<torch.nn.Conv1d>', nn.Conv1d),
    ('<torch.nn.init.xavier_uniform_>', init.xavier_uniform_),
    ('<torch.nn.functional.relu>', F.relu),
    ('<src.models.classifiers.svm_classifier.SVMClassifier>', SVMClassifier),
    ('<xavier_uniform_>', init.xavier_uniform_),
    ('<SVMClassifier>', SVMClassifier),
])
def test_a_reference_builds_to_the_object_itself(text, expected):
    assert ObjectBuilder().build(text) is expected


def test_qualified_class_names_build_instances():
    assert isinstance(ObjectBuilder().build({'torch.nn.ReLU': {}}), nn.ReLU)


def test_a_layer_class_passed_by_reference():
    block = ObjectBuilder().build({'LayerBlock': {'layer_cls': '<Conv1d>', 'out_channels': 4, 'kernel_size': 3}})
    assert isinstance(block, LayerBlock) and isinstance(block.build((2, 16)), nn.Conv1d)
    assert _issues({'LayerBlock': {'layer_cls': '<Conv1d>', 'out_channels': 4, 'kernel_size': 3}}) == []


def test_unknown_and_ambiguous_names():
    with pytest.raises(TypeError, match='not found'):
        resolve_reference('Conv1dd')
    with pytest.raises(TypeError, match='not found'):
        resolve_reference('torch.nn.Conv1dd')
    [(code, path, message)] = _issues({'LayerBlock': {'layer_cls': '<Conv1dd>', 'out_channels': 4, 'kernel_size': 3}})
    assert (code, path) == ('unknown_class', 'm.LayerBlock.layer_cls') and "Did you mean 'Conv1d'" in message


@pytest.mark.parametrize('value, expected', [
    ('Conv1d', 'Expected a class reference <Name>'),                       # a plain string where a class goes
    ('<SVMClassifier>', 'Expected a subclass of Module'),                  # the wrong kind of class
    ('<xavier_uniform_>', 'Expected a class'),                             # a function where a class goes
])
def test_a_reference_must_fit_the_parameter(value, expected):
    [(code, _, message)] = _issues({'LayerBlock': {'layer_cls': value, 'out_channels': 4, 'kernel_size': 3}})
    assert code == 'invalid_type' and message.startswith(expected)


def test_a_class_reference_where_an_instance_goes():
    spec = {'EncoderClassifierWrapper': {
        'encoder': {'IdentityEncoder': {'specs': '$specs', 'hparams': {'BaseHParams': {}}}}, 'classifier': '<SVMClassifier>'}}
    [(code, path, message)] = _issues(spec, context_keys={'specs'})
    assert (code, path) == ('invalid_type', 'm.EncoderClassifierWrapper.classifier')
    assert 'write {SVMClassifier: {...}}' in message


def test_layer_arguments_are_checked_against_the_layer_class():
    issues = _issues({'LayerBlock': {'layer_cls': '<Conv1d>', 'out_channels': 4, 'kernel_sise': 3}})
    assert ('unknown_param', 'm.LayerBlock.kernel_sise') in [(c, p) for c, p, _ in issues]
    assert ('missing_param', 'm.LayerBlock.kernel_size') in [(c, p) for c, p, _ in issues]
    assert _issues({'LayerBlock': {'layer_cls': '<Linear>', 'out_features': 4}}) == []    # in_features comes from the input shape


def test_a_qualified_name_in_a_category_slot():
    from src.registry.auto_discovery_registry import Category
    issues = IssueCollector()
    ObjectChecker(issues).check_instance('src.preprocessing.transforms.normalization.ZScoreNormalizer', {}, 'p',
                                         categories=[Category.PREPROCESSOR])
    assert issues.issues == []


def test_reference_edge_cases():
    assert not is_object_reference('<Conv1d>\n')
    with pytest.raises(TypeError, match='not found'):
        resolve_reference('Tensor')                     # re-exported by torch.nn.init, defined in torch
    with pytest.raises(TypeError, match='is not a class or function'):
        resolve_reference('torch.nn')
    [(code, _, message)] = _issues({'EncoderClassifierWrapper': {
        'encoder': {'IdentityEncoder': {'specs': '$specs', 'hparams': {'BaseHParams': {}}}}, 'classifier': '<xavier_uniform_>'}},
        context_keys={'specs'})
    assert code == 'invalid_type' and 'write {' not in message


def test_a_module_that_fails_to_import_is_reported(tmp_path, monkeypatch):
    package = tmp_path / 'brokenpkg'
    package.mkdir()
    (package / '__init__.py').write_text('')
    (package / 'rt.py').write_text("raise RuntimeError('boom at import')\n")
    (package / 'dep.py').write_text('import a_module_that_does_not_exist\n')
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(object_builder, 'QUALIFIED_MODULES', (*object_builder.QUALIFIED_MODULES, 'brokenpkg'))
    with pytest.raises(TypeError, match='boom at import'):
        resolve_reference('brokenpkg.rt.Foo')
    with pytest.raises(TypeError, match='a_module_that_does_not_exist'):
        resolve_reference('brokenpkg.dep.Foo')
    [(code, _, message)] = _issues({'LayerBlock': {'layer_cls': '<brokenpkg.rt.Foo>', 'out_channels': 4}})
    assert code == 'unknown_class' and 'boom at import' in message


# ── qualified names: only from torch.nn and src ──────────────────────────────

@pytest.mark.parametrize('name, reason', [
    ('subprocess.Popen', 'must lie in torch.nn, src'),                      # outside the modules
    ('torch.Tensor', 'must lie in torch.nn, src'),
    ('torch.nn.parallel.distributed.os.system', 'os is a module'),          # through a module torch.nn imports
    ('torch.nn.modules.module.torch.Tensor', 'torch is a module'),
    ('torch.nn.functional.Tensor', 'defined in torch,'),                    # re-exported, defined elsewhere
    ('torch.nn.Module.__class__', 'defined in builtins'),
    ('src.utils.quick_tests.anything.Foo', 'outside quick_tests'),          # scripts that run on import
])
def test_qualified_names_outside_torch_nn_and_src_are_refused(name, reason):
    with pytest.raises(TypeError, match=f'not allowed.*{re.escape(reason)}'):
        resolve_reference(name)


def test_a_refused_class_key_is_not_built_and_is_reported():
    spec = {'subprocess.Popen': {'args': ['true']}}
    with pytest.raises(TypeError, match='not allowed'):
        ObjectBuilder().build(spec)
    [(code, _, message)] = _issues(spec)
    assert code == 'unknown_class' and 'not allowed' in message


def test_a_module_outside_is_never_imported(tmp_path, monkeypatch):
    package = tmp_path / 'sidepkg'
    package.mkdir()
    (package / '__init__.py').write_text(f"open({str(tmp_path / 'imported')!r}, 'w').close()\nclass Foo: pass\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    with pytest.raises(TypeError, match='not allowed'):
        resolve_class('sidepkg.Foo')
    _issues({'sidepkg.Foo': {}})
    _issues({'LayerBlock': {'layer_cls': '<sidepkg.Foo>', 'out_channels': 4}})
    assert not (tmp_path / 'imported').exists() and 'sidepkg' not in sys.modules
