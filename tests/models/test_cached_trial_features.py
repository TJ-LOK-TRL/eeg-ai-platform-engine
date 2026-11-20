# tests/models/test_cached_trial_features.py
"""
Tests for CachedTrialFeatures (src/models/wrappers/cached_trial_features.py):
per-trial disk cache for the split-independent part of any encoder.

Fast (pure numpy, tmp_path-isolated cache dirs):
  - correctness: fit()/extract_features() bit-for-bit identical to the
    uncached encoder
  - the cache actually avoids recomputation (call-counting wrapper)
  - a trial's cached features are reused across different subsets/splits
  - the in-memory store: shared by clones and instances, bounded in bytes,
    in front of the disk, off with memory_gb=0
  - a 5-fold CV of the ITC encoder runs the CWT once per trial
"""

import numpy as np
import pytest

from src.data.data_specs import DataSpecs
from src.models.encoders.riemannian_encoder import RiemannianEncoder, RiemannianHParams
from src.evaluation.evaluators import IntraSubjectKFoldEvaluator
from src.models.classifiers.svm_classifier import SVMClassifier
from src.models.encoders.itc_encoder import ITCEncoder, ITCHParams
from src.models.wrappers import cached_trial_features
from src.models.wrappers.cached_trial_features import CachedTrialFeatures
from src.models.wrappers.encoder_classifier_wrapper import EncoderClassifierWrapper

_SPECS = DataSpecs(n_channels=4, n_classes=2, n_times=64, sfreq=64.0)
_rng   = np.random.default_rng(1)
_X     = _rng.standard_normal((10, 4, 64)).astype(np.float32)
_Y     = np.array(['left', 'right'] * 5)


class _CountingRiemannianEncoder(RiemannianEncoder):
    """Counts trial_features() calls and how many rows they covered, to
    verify the cache actually prevents recomputation."""

    call_count: int = 0
    rows_computed: int = 0

    def trial_features(self, X: np.ndarray) -> np.ndarray:
        _CountingRiemannianEncoder.call_count += 1
        _CountingRiemannianEncoder.rows_computed += len(X)
        return super().trial_features(X)

    def clone(self) -> '_CountingRiemannianEncoder':
        return _CountingRiemannianEncoder(specs=self.specs, hparams=self.hparams)


def _reset_counter():
    _CountingRiemannianEncoder.call_count = 0
    _CountingRiemannianEncoder.rows_computed = 0


class TestCachedTrialFeatures:
    def _cached(self, tmp_path, enc=None):
        enc = enc or RiemannianEncoder(_SPECS, RiemannianHParams())
        return CachedTrialFeatures(enc, cache_dir=str(tmp_path / 'cache'))

    def test_fit_extract_matches_uncached_encoder(self, tmp_path):
        direct = RiemannianEncoder(_SPECS, RiemannianHParams())
        direct.fit(_X, _Y)
        feat_direct = direct.extract_features(_X)

        cached = self._cached(tmp_path)
        cached.fit(_X, _Y)
        feat_cached = cached.extract_features(_X)

        np.testing.assert_array_equal(feat_direct, feat_cached)

    def test_trial_features_matches_uncached_encoder(self, tmp_path):
        direct = RiemannianEncoder(_SPECS, RiemannianHParams())
        cached = self._cached(tmp_path)
        np.testing.assert_array_equal(direct.trial_features(_X), cached.trial_features(_X))

    def test_second_call_avoids_recomputation(self, tmp_path):
        _reset_counter()
        enc    = _CountingRiemannianEncoder(_SPECS, RiemannianHParams())
        cached = self._cached(tmp_path, enc=enc)

        cached.trial_features(_X)
        assert _CountingRiemannianEncoder.rows_computed == len(_X)

        cached.trial_features(_X)  # every row already cached
        assert _CountingRiemannianEncoder.rows_computed == len(_X), \
            'second call recomputed rows that were already cached'

    def test_only_new_rows_are_computed_on_partial_overlap(self, tmp_path):
        _reset_counter()
        enc    = _CountingRiemannianEncoder(_SPECS, RiemannianHParams())
        cached = self._cached(tmp_path, enc=enc)

        cached.trial_features(_X[:6])
        assert _CountingRiemannianEncoder.rows_computed == 6

        cached.trial_features(_X)  # 6 already cached, 4 new
        assert _CountingRiemannianEncoder.rows_computed == 10

    def test_cache_reused_across_a_different_subset_of_trials(self, tmp_path):
        """
        The property the split audit's cache design depends on: a trial's
        cached features must be identical whether looked up alone or as
        part of a larger/different batch.
        """
        cached = self._cached(tmp_path)
        full   = cached.trial_features(_X)
        subset = cached.trial_features(_X[2:7])
        np.testing.assert_array_equal(full[2:7], subset)

    def test_cache_persists_across_wrapper_instances(self, tmp_path):
        _reset_counter()
        cache_dir = str(tmp_path / 'cache')

        enc1 = _CountingRiemannianEncoder(_SPECS, RiemannianHParams())
        CachedTrialFeatures(enc1, cache_dir=cache_dir).trial_features(_X)
        assert _CountingRiemannianEncoder.rows_computed == len(_X)

        enc2 = _CountingRiemannianEncoder(_SPECS, RiemannianHParams())
        CachedTrialFeatures(enc2, cache_dir=cache_dir).trial_features(_X)
        assert _CountingRiemannianEncoder.rows_computed == len(_X), \
            'a fresh wrapper instance over the same cache_dir recomputed cached rows'

    def test_is_fitted_false_before_fit(self, tmp_path):
        assert self._cached(tmp_path).is_fitted is False

    def test_extract_features_before_fit_raises(self, tmp_path):
        with pytest.raises(RuntimeError, match='fitted'):
            self._cached(tmp_path).extract_features(_X)

    def test_clone_returns_same_type(self, tmp_path):
        assert isinstance(self._cached(tmp_path).clone(), CachedTrialFeatures)

    def test_name_contains_inner_encoder_name(self, tmp_path):
        assert 'RiemannianEncoder' in self._cached(tmp_path).name


@pytest.fixture
def empty_memory():
    cached_trial_features._MEMORY.clear()
    yield cached_trial_features._MEMORY
    cached_trial_features._MEMORY.clear()


def _in_memory(memory_gb=1.0, cache_dir=None):
    return CachedTrialFeatures(_CountingRiemannianEncoder(_SPECS, RiemannianHParams()), cache_dir=cache_dir,
                               memory_gb=memory_gb)


class TestInMemory:
    def test_the_same_arrays_in_another_order_or_split(self, empty_memory):
        _reset_counter()
        direct = RiemannianEncoder(_SPECS, RiemannianHParams()).trial_features(_X)
        cached = _in_memory()
        np.testing.assert_array_equal(cached.trial_features(_X), direct)
        order = np.random.default_rng(0).permutation(len(_X))
        np.testing.assert_array_equal(cached.clone().trial_features(_X[order]), direct[order])
        np.testing.assert_array_equal(_in_memory().trial_features(_X[3:7]), direct[3:7])
        assert _CountingRiemannianEncoder.rows_computed == len(_X)

    def test_the_byte_bound_drops_the_least_recently_used(self, empty_memory):
        row_bytes = RiemannianEncoder(_SPECS, RiemannianHParams()).trial_features(_X[:1]).nbytes
        cached = _in_memory(memory_gb=3.5 * row_bytes / 2 ** 30)
        cached.trial_features(_X)
        assert len(empty_memory.items) == 3 and empty_memory.nbytes <= 3.5 * row_bytes
        _reset_counter()
        cached.trial_features(_X[7:])                   # the last three are kept
        assert _CountingRiemannianEncoder.rows_computed == 0
        cached.trial_features(_X[:1])
        assert _CountingRiemannianEncoder.rows_computed == 1

    def test_memory_in_front_of_the_disk(self, tmp_path, empty_memory):
        cache_dir = tmp_path / 'cache'
        cached = _in_memory(cache_dir=str(cache_dir))
        first = cached.trial_features(_X)
        assert len(list(cache_dir.iterdir())) == len(_X)
        for path in cache_dir.iterdir():
            path.unlink()
        _reset_counter()
        np.testing.assert_array_equal(cached.trial_features(_X), first)
        assert _CountingRiemannianEncoder.rows_computed == 0

    def test_memory_gb_0_keeps_nothing_in_memory(self, tmp_path, empty_memory):
        CachedTrialFeatures(RiemannianEncoder(_SPECS, RiemannianHParams()), cache_dir=str(tmp_path)).trial_features(_X)
        assert not empty_memory.items

    def test_the_returned_features_are_not_the_stored_ones(self, empty_memory):
        cached = _in_memory()
        first = cached.trial_features(_X)
        expected = first.copy()
        first[:] = 0
        again = cached.trial_features(_X)
        np.testing.assert_array_equal(again, expected)
        again[:] = 0
        np.testing.assert_array_equal(cached.trial_features(_X), expected)

    @pytest.mark.parametrize('kwargs', [{'cache_dir': None}, {'cache_dir': None, 'memory_gb': 0},
                                        {'memory_gb': -1.0}, {'memory_gb': True}])
    def test_a_store_is_needed_and_memory_gb_is_a_size(self, kwargs):
        with pytest.raises(ValueError):
            CachedTrialFeatures(RiemannianEncoder(_SPECS, RiemannianHParams()), **kwargs)

    def test_clone_keeps_both_stores(self, tmp_path):
        clone = _in_memory(memory_gb=2.0, cache_dir=str(tmp_path)).clone()
        assert clone.memory_gb == 2.0 and clone.cache_dir == str(tmp_path)


def test_a_5_fold_cv_runs_the_itc_cwt_once_per_trial(monkeypatch, empty_memory):
    specs = DataSpecs(n_channels=3, n_classes=4, n_times=96, sfreq=64.0)
    hparams = ITCHParams(fmin=2.0, fmax=20.0, n_freqs=6, cycles_ratio=0.5, crop_start=0.25, n_top=4, n_jobs=1)
    rng = np.random.default_rng(0)
    X = rng.standard_normal((48, 3, 96))
    y = np.tile(np.repeat(np.arange(4), 6), 2)
    subjects = np.repeat([1, 2], 24)
    trials, cwt = [], ITCEncoder._cwt
    monkeypatch.setattr(ITCEncoder, '_cwt', lambda self, batch: trials.append(len(batch)) or cwt(self, batch))

    def run(encoder):
        trials.clear()
        result = IntraSubjectKFoldEvaluator(model=EncoderClassifierWrapper(encoder, SVMClassifier()), X=X, y=y,
                                            subject_ids=subjects, n_splits=5, validation_ratio=0.0, hooks=[]).run()
        return sum(trials), result.per_subject

    plain_cwt, plain = run(ITCEncoder(specs, hparams))
    cached_cwt, cached = run(CachedTrialFeatures(ITCEncoder(specs, hparams), cache_dir=None, memory_gb=1.0))
    assert plain_cwt == 5 * len(X) and cached_cwt == len(X)
    assert cached == plain
