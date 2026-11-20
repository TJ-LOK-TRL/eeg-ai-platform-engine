# tests/registry/test_object_checker.py
"""
Tests for src/registry/object_checker.py.

ObjectChecker walks ObjectBuilder spec dicts without building anything and
collects every issue with its YAML path. Tests cover:
  - type_problem: lenient checks of plain annotations
  - signature_info: constructors, object.__init__, **kwargs
  - ObjectChecker.check: classes, categories, params, '$' references, paths
  - a {ClassName: {params}} value checked by its class against the annotation
  - ValidationReport / ConfigValidationError
"""
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import pytest

from src.models.core.i_encoder import IEncoder
from src.models.core.i_model import IModel
from src.registry.auto_discovery_registry import AutoDiscoveryRegistry, Category
from src.registry.object_builder import resolve_class
from src.registry.object_checker import (
    ConfigValidationError,
    IssueCollector,
    ObjectChecker,
    ValidationIssue,
    ValidationReport,
    did_you_mean,
    is_class_spec,
    join_path,
    signature_info,
    type_problem,
)

AutoDiscoveryRegistry.discover()


def _codes(issues: IssueCollector) -> List[str]:
    return [i.code for i in issues.issues]


def _by_path(issues: IssueCollector) -> Dict[str, ValidationIssue]:
    return {i.path: i for i in issues.issues}


# ── helpers ────────────────────────────────────────────────────────────────────

class TestHelpers:
    def test_join_path(self) -> None:
        assert join_path('', 'dataset') == 'dataset'
        assert join_path('a', 'b') == 'a.b'
        assert join_path('a', 2) == 'a[2]'

    def test_is_class_spec_mirrors_object_builder(self) -> None:
        assert is_class_spec({'CSPEncoder': {}})
        assert is_class_spec({'CSPEncoder': None})
        assert not is_class_spec({'lowercase': {}})
        assert not is_class_spec({'A': {}, 'B': {}})
        assert not is_class_spec({'CSPEncoder': [1]})
        assert not is_class_spec('CSPEncoder')

    def test_did_you_mean(self) -> None:
        assert did_you_mean('n_epoch', ['n_epochs', 'lr']) == " Did you mean 'n_epochs'?"
        assert did_you_mean('zzz', ['n_epochs']) == ''


# ── type_problem ───────────────────────────────────────────────────────────────

class TestTypeProblem:
    @pytest.mark.parametrize('value, hint', [
        (1, int), (1, float), (1.5, float), (True, bool), ('a', str), (None, Optional[int]),
        ('a', Literal['a', 'b']), ([1, 2], List[int]), ((1, 2), Sequence[int]), ([1, 2], Tuple[int, int]),
        ([1.0], Tuple[float, ...]), ({'a': 1}, Dict[str, int]), ('$n_classes', int), ({'Cls': {}}, int),
        (object(), Any), ([1, 'x'], list),
    ])
    def test_accepts(self, value: Any, hint: Any) -> None:
        assert type_problem(value, hint) is None

    @pytest.mark.parametrize('value, hint, code', [
        ('a', int, 'invalid_type'), (1.5, int, 'invalid_type'), (True, int, 'invalid_type'),
        ('a', float, 'invalid_type'), (1, str, 'invalid_type'), ('c', Literal['a', 'b'], 'invalid_value'),
        ('x', List[int], 'invalid_type'), ([1, 2, 3], Tuple[int, int], 'invalid_type'), (1, Dict[str, int], 'invalid_type'),
        ('x', Optional[int], 'invalid_type'),
    ])
    def test_rejects(self, value: Any, hint: Any, code: str) -> None:
        problem = type_problem(value, hint)
        assert problem is not None and problem[1] == code

    def test_element_problem_has_index_and_offending_value(self) -> None:
        problem = type_problem(['0train', '2x'], Sequence[Literal['0train', '1test']])
        assert problem == ('[1]', 'invalid_value', "one of ['0train', '1test']", '2x')

    def test_union_reports_the_problem_inside_the_member_that_fits_the_shape(self) -> None:
        # Optional[Sequence[Literal]]: a list fits Sequence, so the bad element is the problem.
        hint = Optional[Sequence[Literal['eeg', 'eog']]]
        assert type_problem(['eeg', 'nope'], hint) == ('[1]', 'invalid_value', "one of ['eeg', 'eog']", 'nope')
        assert type_problem(None, hint) is None
        assert type_problem(3, hint)[:2] == ('', 'invalid_type')

    def test_unknown_annotations_are_accepted(self) -> None:
        class Custom:
            pass
        assert type_problem('anything', Custom) is None


# ── signature_info ─────────────────────────────────────────────────────────────

class TestSignatureInfo:
    def test_regular_constructor(self) -> None:
        class A:
            def __init__(self, x: int, y: str = 'a') -> None:
                pass
        info = signature_info(A)
        assert info is not None and set(info.params) == {'x', 'y'}
        assert info.params['x'].required and not info.params['y'].required
        assert info.params['x'].hint is int and not info.accepts_var_kwargs

    def test_object_init_accepts_nothing(self) -> None:
        class B:
            pass
        info = signature_info(B)
        assert info is not None and info.params == {} and not info.accepts_var_kwargs

    def test_var_kwargs(self) -> None:
        class C:
            def __init__(self, **kwargs: Any) -> None:
                pass
        info = signature_info(C)
        assert info is not None and info.accepts_var_kwargs


# ── ObjectChecker ──────────────────────────────────────────────────────────────

class TestObjectChecker:
    def test_valid_spec_has_no_issues(self) -> None:
        issues = IssueCollector()
        ObjectChecker(issues, context_keys={'sfreq'}).check(
            {'BandpassFilter': {'sfreq': '$sfreq', 'l_freq': 4.0, 'h_freq': 38.0}}, 'preprocessing.global[0]')
        assert issues.issues == []

    def test_unknown_class_with_suggestion(self) -> None:
        issues = IssueCollector()
        ObjectChecker(issues).check({'BandpasFilter': {}}, 'x')
        issue = issues.issues[0]
        assert issue.code == 'unknown_class' and issue.path == 'x.BandpasFilter'
        assert "Did you mean 'BandpassFilter'" in issue.message

    def test_wrong_category(self) -> None:
        issues = IssueCollector()
        ObjectChecker(issues).check_instance('GaussianNoiseAugmentation', {}, 'p', categories=[Category.PREPROCESSOR])
        assert _codes(issues) == ['unknown_class']
        assert 'expected a preprocessor' in issues.issues[0].message and 'augmentation' in issues.issues[0].message

    def test_unknown_and_missing_params(self) -> None:
        issues = IssueCollector()
        ObjectChecker(issues).check({'BandpassFilter': {'sfreq': 250.0, 'l_freq': 4.0, 'h_frq': 38.0}}, 'p')
        by_path = _by_path(issues)
        assert by_path['p.BandpassFilter.h_frq'].code == 'unknown_param'
        assert "Did you mean 'h_freq'" in by_path['p.BandpassFilter.h_frq'].message
        assert by_path['p.BandpassFilter.h_freq'].code == 'missing_param'

    def test_type_and_literal_errors_point_at_the_element(self) -> None:
        issues = IssueCollector()
        ObjectChecker(issues).check({'BCICompIV2a': {'sessions': ['0train', '9x'], 'tmin': 'zero'}}, 'dataset')
        by_path = _by_path(issues)
        assert by_path['dataset.BCICompIV2a.sessions[1]'].code == 'invalid_value'
        assert by_path['dataset.BCICompIV2a.tmin'].code == 'invalid_type'

    def test_runtime_params_are_rejected_and_not_required(self) -> None:
        issues = IssueCollector()
        runtime = {'model', 'X', 'y', 'subject_ids', 'split_preprocessor'}
        checker = ObjectChecker(issues)
        checker.check_instance('IntraSubjectFixedEvaluator', {'test_ratio': 0.2}, 'e', runtime_params=runtime)
        assert issues.issues == []
        checker.check_instance('IntraSubjectFixedEvaluator', {'model': 1}, 'e', runtime_params=runtime)
        assert _codes(issues) == ['unknown_param']

    def test_references(self) -> None:
        issues = IssueCollector()
        ObjectChecker(issues, context_keys={'n_classes'}).check({'Reduce': {'dim': '$n_clases'}}, 'b')
        assert _codes(issues) == ['invalid_value']
        assert "Did you mean '$n_classes'" in issues.issues[0].message

        issues = IssueCollector()
        ObjectChecker(issues).check({'BandpassFilter': {'sfreq': '$sfreq', 'l_freq': 1.0, 'h_freq': 2.0}}, 'b')
        assert _codes(issues) == ['invalid_value'] and 'no variables are available' in issues.issues[0].message

    def test_nested_specs_and_lists_get_paths(self) -> None:
        issues = IssueCollector()
        spec = {'EncoderClassifierWrapper': {
            'encoder':    {'CSPEncoder': {'specs': '$specs', 'hparams': {'CSPHParams': {'n_comp': 3}}}},
            'classifier': {'SVMClasifier': {}},
        }}
        ObjectChecker(issues, context_keys={'specs'}).check(spec, 'models[0]')
        by_path = _by_path(issues)
        assert by_path['models[0].EncoderClassifierWrapper.encoder.CSPEncoder.hparams.CSPHParams.n_comp'].code == 'unknown_param'
        assert by_path['models[0].EncoderClassifierWrapper.classifier.SVMClasifier'].code == 'unknown_class'

    def test_params_must_be_a_mapping(self) -> None:
        issues = IssueCollector()
        ObjectChecker(issues).check_instance('ZScoreNormalizer', [1], 'p.ZScoreNormalizer')
        assert _codes(issues) == ['invalid_type']


# ── reports ────────────────────────────────────────────────────────────────────

class TestClassAgainstAnnotation:
    CSP = {'CSPEncoder': {'specs': '$specs', 'hparams': {'CSPHParams': {}}}}

    @staticmethod
    def _resolve(name: str) -> Any:
        try:
            return resolve_class(name)
        except TypeError:
            return None

    @pytest.mark.parametrize('value, hint', [
        (CSP, IEncoder), (CSP, Optional[IEncoder]), ([CSP], List[IEncoder]),
        ({'SVMClassifier': {}}, Any),
        ({'Nope': {}}, IEncoder),                   # unresolvable: left to the walk
        ({'SVMClassifier': {}}, 'IEncoder'),        # unresolved string annotation: not judged
    ])
    def test_accepts(self, value: Any, hint: Any) -> None:
        assert type_problem(value, hint, self._resolve) is None

    @pytest.mark.parametrize('value, hint, expected', [
        ({'SVMClassifier': {}}, IEncoder, 'IEncoder'),
        ({'SVMClassifier': {}}, Optional[IEncoder], 'IEncoder'),
        (CSP, IModel, 'IModel'),
        (CSP, int, 'integer'),
        (CSP, Literal['a'], "one of ['a']"),
    ])
    def test_rejects(self, value: Any, hint: Any, expected: str) -> None:
        assert type_problem(value, hint, self._resolve) == ('', 'unknown_class', expected, value)

    def test_list_element_gets_its_index(self) -> None:
        problem = type_problem([self.CSP, {'SVMClassifier': {}}], List[IEncoder], self._resolve)
        assert problem is not None and problem[:3] == ('[1]', 'unknown_class', 'IEncoder')

    def test_without_resolver_class_specs_are_not_judged(self) -> None:
        assert type_problem({'SVMClassifier': {}}, IEncoder) is None

    def test_nested_wrong_class_is_reported_at_the_class(self) -> None:
        issues = IssueCollector()
        ObjectChecker(issues, context_keys={'specs'}).check(
            {'EncoderClassifierWrapper': {'encoder': {'SVMClassifier': {}}, 'classifier': {'SVMClassifier': {}}}}, 'model')
        [issue] = issues.issues
        assert (issue.code, issue.path) == ('unknown_class', 'model.EncoderClassifierWrapper.encoder.SVMClassifier')
        assert 'expected IEncoder' in issue.message and 'classifier' in issue.message

    def test_right_classes_have_no_issues(self) -> None:
        issues = IssueCollector()
        ObjectChecker(issues, context_keys={'specs'}).check(
            {'EncoderClassifierWrapper': {'encoder': self.CSP, 'classifier': {'SVMClassifier': {}}}}, 'model')
        assert issues.issues == []

    def test_check_value_on_a_root_spec(self) -> None:
        issues = IssueCollector()
        ObjectChecker(issues).check_value(self.CSP, IModel, 'model')
        assert [(i.code, i.path) for i in issues.issues] == [('unknown_class', 'model.CSPEncoder')]


class TestExpressions:
    SPEC = {'LayerBlock': {'out_channels': 4, 'kernel_size': [1, '=floor($sfreq * 0.1)']}}

    def test_valid_expression_has_no_issues(self) -> None:
        issues = IssueCollector()
        ObjectChecker(issues, context_keys={'sfreq'}, expressions=True).check({'BandpassFilter': {
            'sfreq': '$sfreq', 'l_freq': 4.0, 'h_freq': '=$sfreq / 4'}}, 'x')
        assert issues.issues == []

    def test_invalid_expression_points_at_the_element(self) -> None:
        issues = IssueCollector()
        ObjectChecker(issues, context_keys={'sfreq'}, expressions=True).check({'BandpassFilter': {
            'sfreq': 250.0, 'l_freq': 4.0, 'h_freq': ['=$sfrq / 4']}}, 'x')
        assert ('invalid_value', 'x.BandpassFilter.h_freq[0]') in [(i.code, i.path) for i in issues.issues]

    def test_expressions_are_rejected_where_values_are_used_as_written(self) -> None:
        issues = IssueCollector()
        ObjectChecker(issues, context_keys={'sfreq'}).check({'BandpassFilter': {
            'sfreq': 250.0, 'l_freq': 4.0, 'h_freq': '=$sfreq / 4'}}, 'x')
        [issue] = issues.issues
        assert (issue.code, issue.path) == ('invalid_value', 'x.BandpassFilter.h_freq') and 'cannot be used here' in issue.message

    def test_type_is_not_judged_statically(self) -> None:
        assert type_problem('=floor($sfreq * 0.1)', int) is None


class TestReport:
    def _report(self) -> ValidationReport:
        issues = IssueCollector()
        issues.warning('a', 'unknown_section', 'ignored')
        issues.error('b.c', 'unknown_param', 'bad')
        return issues.report()

    def test_ok_and_partitions(self) -> None:
        report = self._report()
        assert not report.ok
        assert [i.path for i in report.errors] == ['b.c'] and [i.path for i in report.warnings] == ['a']
        assert ValidationReport(issues=[ValidationIssue('a', 'w', 'warning', 'unknown_section')]).ok

    def test_to_dict(self) -> None:
        assert self._report().to_dict() == {'ok': False, 'issues': [
            {'path': 'a', 'message': 'ignored', 'severity': 'warning', 'code': 'unknown_section'},
            {'path': 'b.c', 'message': 'bad', 'severity': 'error', 'code': 'unknown_param'},
        ]}

    def test_raise_if_errors_lists_only_errors(self) -> None:
        with pytest.raises(ConfigValidationError) as exc:
            self._report().raise_if_errors('Invalid config')
        assert isinstance(exc.value, ValueError)
        assert 'b.c: bad [unknown_param]' in str(exc.value) and 'ignored' not in str(exc.value)
        assert exc.value.report.errors[0].path == 'b.c'
        IssueCollector().report().raise_if_errors('never raises')
