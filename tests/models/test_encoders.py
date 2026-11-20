# tests/models/test_encoders.py
"""
Tests for feature extractor encoders.

Fast (pure numpy, no I/O):
  - HjorthEncoder, PSDEncoder, IdentityEncoder: output shape/dtype, clone, roundtrip
  - CSPEncoder: fit/predict cycle, is_fitted guard, clone resets state
  - FBCSPEncoder: fit/predict cycle, and the trial_features()/fit_from_trial_features()/
    transform_from_trial_features() split reproducing fit()/extract_features() exactly
  - csp_rank: rank='full' only on clearly full-rank data, bit-identical to mne's rank=None,
    and CSP/FBCSP still fit rank-deficient data (mne's own rank estimate)
"""

import numpy as np
import pytest
from mne.decoding import CSP
from sklearn.preprocessing import LabelEncoder

from src.data.data_specs import DataSpecs
from src.models.core.base_hparams import BaseHParams
from src.models.encoders.csp_encoder import CSPEncoder, CSPHParams, csp_rank
from src.models.encoders.fbcsp_encoder import FBCSPEncoder, FBCSPHParams
from src.models.encoders.hjorth_encoder import HjorthEncoder, HjorthHParams
from src.models.encoders.identity_encoder import IdentityEncoder
from src.models.encoders.psd_encoder import PSDEncoder, PSDHParams
from src.models.encoders.riemannian_encoder import RiemannianEncoder, RiemannianHParams
from src.models.encoders.wavelet_scattering_encoder import WaveletScatteringEncoderV1, WaveletScatteringV1HParams

_SPECS = DataSpecs(n_channels=8, n_classes=2, n_times=256, sfreq=256.0)
_rng   = np.random.default_rng(0)
_X     = _rng.standard_normal((20, 8, 256)).astype(np.float32)
_Y     = np.array(['left', 'right'] * 10)


# ── HjorthEncoder ─────────────────────────────────────────────────────────────

class TestHjorthEncoder:
    def _enc(self):
        return HjorthEncoder(_SPECS, HjorthHParams())

    def test_output_shape(self):
        feat = self._enc().extract_features(_X)
        assert feat.shape == (20, 8 * 3)

    def test_output_dtype_is_float32(self):
        feat = self._enc().extract_features(_X)
        assert feat.dtype == np.float32

    def test_no_fit_required(self):
        enc  = self._enc()
        feat = enc.extract_features(_X)
        assert feat.ndim == 2

    def test_clone_returns_same_type(self):
        assert isinstance(self._enc().clone(), HjorthEncoder)

    def test_clone_is_independent_object(self):
        enc = self._enc()
        assert enc.clone() is not enc

    def test_get_hyperparams_returns_dict(self):
        assert isinstance(self._enc().get_hyperparams(), dict)

    def test_get_specs_has_correct_fields(self):
        specs_dict = self._enc().get_specs()
        assert specs_dict['n_channels'] == 8
        assert specs_dict['n_classes']  == 2
        assert specs_dict['n_times']    == 256

    def test_from_specs_and_hparams_roundtrip(self):
        enc  = self._enc()
        enc2 = HjorthEncoder.from_specs_and_hparams(enc.get_specs(), enc.get_hyperparams())
        assert isinstance(enc2, HjorthEncoder)
        np.testing.assert_allclose(
            enc.extract_features(_X),
            enc2.extract_features(_X),
            rtol=1e-5,
        )

    def test_name_contains_class_name(self):
        assert 'HjorthEncoder' in self._enc().name


# ── PSDEncoder ────────────────────────────────────────────────────────────────

class TestPSDEncoder:
    def _enc(self, **kwargs):
        return PSDEncoder(_SPECS, PSDHParams(**kwargs))

    def test_default_output_shape(self):
        # 5 default frequency bands
        feat = self._enc().extract_features(_X)
        assert feat.shape == (20, 8 * 5)

    def test_output_dtype_is_float32(self):
        assert self._enc().extract_features(_X).dtype == np.float32

    def test_custom_bands_shape(self):
        enc  = self._enc(bands=[(1.0, 4.0), (4.0, 8.0)])
        feat = enc.extract_features(_X)
        assert feat.shape == (20, 8 * 2)

    def test_clone_returns_same_type(self):
        assert isinstance(self._enc().clone(), PSDEncoder)

    def test_clone_preserves_bands(self):
        bands  = [(1.0, 4.0), (4.0, 8.0)]
        cloned = self._enc(bands=bands).clone()
        assert cloned.bands == bands

    def test_get_hyperparams_has_bands_and_nperseg(self):
        hp = self._enc(nperseg=128).get_hyperparams()
        assert 'bands'   in hp
        assert 'nperseg' in hp
        assert hp['nperseg'] == 128

    def test_from_specs_and_hparams_roundtrip(self):
        enc  = self._enc()
        enc2 = PSDEncoder.from_specs_and_hparams(enc.get_specs(), enc.get_hyperparams())
        assert isinstance(enc2, PSDEncoder)

    def test_output_shape_single_band(self):
        enc  = self._enc(bands=[(8.0, 13.0)])
        feat = enc.extract_features(_X)
        assert feat.shape == (20, 8)


# ── IdentityEncoder ───────────────────────────────────────────────────────────

class TestIdentityEncoder:
    def _enc(self):
        return IdentityEncoder(_SPECS, BaseHParams())

    def test_output_is_flat(self):
        feat = self._enc().extract_features(_X)
        assert feat.ndim == 2

    def test_output_shape(self):
        feat = self._enc().extract_features(_X)
        assert feat.shape == (20, 8 * 256)

    def test_values_preserved(self):
        feat = self._enc().extract_features(_X)
        np.testing.assert_array_equal(feat, _X.reshape(20, -1))

    def test_clone_returns_same_type(self):
        assert isinstance(self._enc().clone(), IdentityEncoder)

    def test_get_specs_roundtrip(self):
        specs = self._enc().get_specs()
        assert specs['n_channels'] == 8
        assert specs['n_times']    == 256

    def test_from_specs_and_hparams_roundtrip(self):
        enc  = self._enc()
        enc2 = IdentityEncoder.from_specs_and_hparams(enc.get_specs(), enc.get_hyperparams())
        assert isinstance(enc2, IdentityEncoder)


# ── CSPEncoder ────────────────────────────────────────────────────────────────

class TestCSPEncoder:
    def _enc(self, n_components: int = 4):
        return CSPEncoder(_SPECS, CSPHParams(n_components=n_components))

    def test_is_fitted_false_before_fit(self):
        assert self._enc().is_fitted is False

    def test_extract_features_before_fit_raises(self):
        with pytest.raises(RuntimeError, match='must be fitted'):
            self._enc().extract_features(_X)

    def test_fit_sets_is_fitted(self):
        enc = self._enc()
        enc.fit(_X, _Y)
        assert enc.is_fitted is True

    def test_output_shape_after_fit(self):
        enc = self._enc(n_components=4)
        enc.fit(_X, _Y)
        feat = enc.extract_features(_X)
        assert feat.shape == (20, 4)

    def test_output_is_floating(self):
        enc = self._enc()
        enc.fit(_X, _Y)
        assert np.issubdtype(enc.extract_features(_X).dtype, np.floating)

    def test_clone_creates_unfitted_copy(self):
        enc = self._enc()
        enc.fit(_X, _Y)
        cloned = enc.clone()
        assert isinstance(cloned, CSPEncoder)
        assert cloned.is_fitted is False

    def test_clone_has_same_n_components(self):
        enc    = self._enc(n_components=6)
        cloned = enc.clone()
        assert cloned.n_components == 6

    def test_get_hyperparams_has_n_components(self):
        hp = self._enc(n_components=6).get_hyperparams()
        assert hp['n_components'] == 6

    def test_from_specs_and_hparams_roundtrip(self):
        enc  = self._enc()
        enc2 = CSPEncoder.from_specs_and_hparams(enc.get_specs(), enc.get_hyperparams())
        assert isinstance(enc2, CSPEncoder)
        assert enc2.is_fitted is False

    def test_custom_n_components_2(self):
        enc = self._enc(n_components=2)
        enc.fit(_X, _Y)
        feat = enc.extract_features(_X)
        assert feat.shape == (20, 2)


# ── FBCSPEncoder ──────────────────────────────────────────────────────────────

class TestFBCSPEncoder:
    _BANDS = [(8.0, 16.0), (16.0, 24.0), (24.0, 32.0)]

    def _enc(self, n_components: int = 4):
        return FBCSPEncoder(_SPECS, FBCSPHParams(n_components=n_components, bands=self._BANDS))

    def test_is_fitted_false_before_fit(self):
        assert self._enc().is_fitted is False

    def test_extract_features_before_fit_raises(self):
        with pytest.raises(RuntimeError, match='must be fitted'):
            self._enc().extract_features(_X)

    def test_fit_sets_is_fitted(self):
        enc = self._enc()
        enc.fit(_X, _Y)
        assert enc.is_fitted is True

    def test_output_shape_after_fit(self):
        enc = self._enc(n_components=4)
        enc.fit(_X, _Y)
        feat = enc.extract_features(_X)
        assert feat.shape == (20, len(self._BANDS) * 4)

    def test_clone_creates_unfitted_copy(self):
        enc = self._enc()
        enc.fit(_X, _Y)
        cloned = enc.clone()
        assert isinstance(cloned, FBCSPEncoder)
        assert cloned.is_fitted is False

    def test_trial_features_shape(self):
        # (n_trials, n_bands, n_channels, n_times), independent of fit/split.
        tf = self._enc().trial_features(_X)
        assert tf.shape == (20, len(self._BANDS), 8, 256)

    def test_trial_features_split_matches_fit_extract(self):
        """
        trial_features() -> fit_from_trial_features() -> transform_from_trial_features()
        must reproduce fit() -> extract_features() bit-for-bit, since this split is the
        seam the per-trial feature cache (see HANDOFF_feature_cache.md) relies on.
        """
        enc_direct = self._enc()
        enc_direct.fit(_X, _Y)
        feat_direct = enc_direct.extract_features(_X)

        enc_split = self._enc()
        tf = enc_split.trial_features(_X)
        enc_split.fit_from_trial_features(tf, _Y)
        feat_split = enc_split.transform_from_trial_features(enc_split.trial_features(_X))

        np.testing.assert_array_equal(feat_direct, feat_split)

    def test_trial_features_reusable_across_different_subsets(self):
        """trial_features() output for a subset of trials matches slicing the full output."""
        enc = self._enc()
        tf_full   = enc.trial_features(_X)
        tf_subset = enc.trial_features(_X[:5])
        np.testing.assert_array_equal(tf_full[:5], tf_subset)


# ── csp_rank (CSP/FBCSP rank shortcut) ────────────────────────────────────────

def _flat_channel(X: np.ndarray) -> np.ndarray:
    X = X.copy()
    X[:, 3, :] = 0.0
    return X


class TestCspRank:
    def test_full_rank_data_is_full(self):
        assert csp_rank(_X) == 'full'

    def test_flat_channel_defers_to_mne(self):
        assert csp_rank(_flat_channel(_X)) is None

    def test_duplicated_channel_defers_to_mne(self):
        X = _X.copy()
        X[:, 3, :] = X[:, 4, :]
        assert csp_rank(X) is None

    def test_average_reference_in_float64_defers_to_mne(self):
        X = _X.astype(np.float64)
        assert csp_rank(X - X.mean(axis=1, keepdims=True)) is None

    def test_non_finite_defers_to_mne(self):
        X = _X.copy()
        X[0, 0, 0] = np.nan
        assert csp_rank(X) is None

    def test_csp_encoder_matches_mne_rank_none_bit_for_bit(self):
        enc = CSPEncoder(_SPECS, CSPHParams(n_components=4))
        enc.fit(_X, _Y)
        ref = CSP(n_components=4, reg=None, log=True, rank=None)
        ref.fit(_X, LabelEncoder().fit_transform(_Y))
        np.testing.assert_array_equal(enc.extract_features(_X), ref.transform(_X))

    def test_csp_encoder_really_uses_the_shortcut(self):
        # mne binds rank at CSP construction: a later .rank assignment would be ignored.
        enc = CSPEncoder(_SPECS, CSPHParams(n_components=4))
        enc.fit(_X, _Y)
        assert enc._csp.rank == 'full'

    def test_csp_encoder_fits_rank_deficient_data(self):
        X = _flat_channel(_X)
        enc = CSPEncoder(_SPECS, CSPHParams(n_components=4))
        enc.fit(X, _Y)
        assert enc._csp.rank is None
        assert np.all(np.isfinite(enc.extract_features(X)))

    def test_fbcsp_encoder_fits_rank_deficient_data(self):
        X = _flat_channel(_X)
        enc = FBCSPEncoder(_SPECS, FBCSPHParams(n_components=4, bands=[(8.0, 16.0), (16.0, 24.0)]))
        enc.fit(X, _Y)
        assert [csp.rank for csp in enc._csp_list] == [None, None]
        assert np.all(np.isfinite(enc.extract_features(X)))


# ── RiemannianEncoder ─────────────────────────────────────────────────────────

class TestRiemannianEncoder:
    def _enc(self):
        return RiemannianEncoder(_SPECS, RiemannianHParams())

    def test_is_fitted_false_before_fit(self):
        assert self._enc().is_fitted is False

    def test_extract_features_before_fit_raises(self):
        with pytest.raises(RuntimeError, match='must be fitted'):
            self._enc().extract_features(_X)

    def test_fit_sets_is_fitted(self):
        enc = self._enc()
        enc.fit(_X, _Y)
        assert enc.is_fitted is True

    def test_output_shape_after_fit(self):
        enc = self._enc()
        enc.fit(_X, _Y)
        feat = enc.extract_features(_X)
        # tangent space dimension for n_channels=8: 8*(8+1)/2 = 36
        assert feat.shape == (20, 36)

    def test_trial_features_shape(self):
        # per-trial covariance: (n_trials, n_channels, n_channels), independent of fit/split.
        tf = self._enc().trial_features(_X)
        assert tf.shape == (20, 8, 8)

    def test_trial_features_reusable_across_different_subsets(self):
        """
        The per-trial covariance must not depend on which other trials share
        the batch - this is exactly the property the per-trial feature cache
        (see HANDOFF_feature_cache.md) relies on to be valid across different
        splits.
        """
        enc = self._enc()
        tf_full   = enc.trial_features(_X)
        tf_subset = enc.trial_features(_X[:5])
        np.testing.assert_array_equal(tf_full[:5], tf_subset)

    def test_trial_features_split_matches_fit_extract(self):
        """
        trial_features() -> fit_from_trial_features() -> transform_from_trial_features()
        must reproduce fit() -> extract_features() bit-for-bit.
        """
        enc_direct = self._enc()
        enc_direct.fit(_X, _Y)
        feat_direct = enc_direct.extract_features(_X)

        enc_split = self._enc()
        tf = enc_split.trial_features(_X)
        enc_split.fit_from_trial_features(tf, _Y)
        feat_split = enc_split.transform_from_trial_features(enc_split.trial_features(_X))

        np.testing.assert_array_equal(feat_direct, feat_split)

    def test_clone_creates_unfitted_copy(self):
        enc = self._enc()
        enc.fit(_X, _Y)
        cloned = enc.clone()
        assert isinstance(cloned, RiemannianEncoder)
        assert cloned.is_fitted is False


# ── WaveletScatteringEncoderV1 ────────────────────────────────────────────────

class TestWaveletScatteringEncoderV1:
    """
    Uses torch (GPU when available) internally, but must behave like any
    other stateless-fit encoder from the outside - trial_features() doesn't
    need y or a prior fit(), and device must never leak into
    get_hyperparams() (it isn't a scientific hyperparameter, and an on-disk
    feature cache keyed by (class name, J, Q) must keep matching regardless
    of which device computed it).
    """

    def _enc(self, **kwargs):
        return WaveletScatteringEncoderV1(_SPECS, WaveletScatteringV1HParams(J=3, Q=1), **kwargs)

    def test_output_shape(self):
        feat = self._enc().trial_features(_X)
        assert feat.shape[0] == _X.shape[0]
        assert feat.ndim == 2

    def test_output_dtype_is_float32(self):
        assert self._enc().trial_features(_X).dtype == np.float32

    def test_no_fit_required(self):
        feat = self._enc().extract_features(_X)
        assert feat.ndim == 2

    def test_get_hyperparams_excludes_device(self):
        hp = self._enc().get_hyperparams()
        assert set(hp.keys()) == {'J', 'Q'}

    def test_device_defaults_to_a_string(self):
        assert self._enc().device in ('cpu', 'cuda')

    def test_device_override_is_respected(self):
        assert self._enc(device='cpu').device == 'cpu'

    def test_clone_preserves_device(self):
        enc = self._enc(device='cpu')
        assert enc.clone().device == 'cpu'

    def test_clone_returns_same_type(self):
        assert isinstance(self._enc().clone(), WaveletScatteringEncoderV1)

    def test_trial_features_reusable_across_different_subsets(self):
        enc = self._enc()
        full   = enc.trial_features(_X)
        subset = enc.trial_features(_X[:5])
        np.testing.assert_allclose(full[:5], subset, atol=1e-5)
