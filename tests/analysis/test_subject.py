# tests/analysis/test_subject.py
import numpy as np

from src.analysis.psd import band_power
from src.analysis.quality import check_quality
from src.analysis.subject import per_subject
from src.analysis.temporal import hjorth


class TestPerSubject:
    def test_subject_keys(self, eeg):
        X, y, sfreq, subject_ids = eeg
        out = per_subject(band_power, X, subject_ids, sfreq)
        assert set(out.keys()) == {1, 2}

    def test_per_subject_trial_count(self, eeg):
        X, y, sfreq, subject_ids = eeg
        out = per_subject(hjorth, X, subject_ids)
        # 10 trials per subject
        assert out[1].activity.shape[0] == 10
        assert out[2].activity.shape[0] == 10

    def test_with_y(self, eeg):
        X, y, sfreq, subject_ids = eeg
        out = per_subject(check_quality, X, subject_ids, y=y)
        assert out[1].n_trials == 10
        assert out[2].n_trials == 10
        assert out[1].class_counts == {'A': 10}
        assert out[2].class_counts == {'B': 10}

    def test_kwargs_passed_through(self, eeg):
        X, y, sfreq, subject_ids = eeg
        custom_bands = {'mu': (8.0, 12.0)}
        out = per_subject(band_power, X, subject_ids, sfreq, bands=custom_bands)
        for result in out.values():
            assert list(result.keys()) == ['mu']

    def test_three_subjects(self):
        rng = np.random.default_rng(0)
        X   = rng.standard_normal((30, 4, 128)).astype(np.float32)
        sids = np.array([1] * 10 + [2] * 10 + [3] * 10)
        out  = per_subject(hjorth, X, sids)
        assert set(out.keys()) == {1, 2, 3}
        for v in out.values():
            assert v.activity.shape[0] == 10
