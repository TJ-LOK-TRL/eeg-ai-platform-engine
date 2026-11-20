# tests/preprocessing/test_recordings.py
"""Recordings, recording steps, epoching and the new preprocessors, on synthetic signals."""
import numpy as np
import pandas as pd
import pytest
from scipy import signal

from src.data import Markers, Recording, RecordingSpecs, TrialSet
from src.datasets.dummy_dataset import DummySyntheticDataset
from src.preprocessing.base_preprocessor import BasePreprocessor
from src.preprocessing.epoching import EventEpoching, FixedLengthEpoching
from src.preprocessing.pipelines import RecordingPipeline, TrialPipeline
from src.preprocessing.recording_steps import ConcatenateRecordings, SelectChannels, ToMicrovolts
from src.preprocessing.transforms.causal_filtering import CausalBandpassFilter
from src.preprocessing.transforms.filtering import BandpassFilter
from src.preprocessing.transforms.moving_standardize import ExponentialMovingStandardize
from src.preprocessing.transforms.normalization import ZScoreNormalizer
from src.preprocessing.transforms.resampling import Resample

SFREQ = 100.0


def _recording(n_times=1000, onsets=(1.0, 4.0), labels=('a', 'b'), run='0', session='s1', seed=0, durations=None):
    data = np.random.default_rng(seed).standard_normal((3, n_times))
    return Recording(data=data, sfreq=SFREQ, channel_names=['C3', 'C4', 'EOG'], channel_types=['eeg', 'eeg', 'eog'], unit='V',
                     markers=Markers(onsets, labels, durations), subject=1, session=session, run=run)


def _specs(task_duration=None):
    return RecordingSpecs(sfreq=SFREQ, channel_names=['C3', 'C4', 'EOG'], channel_types=['eeg', 'eeg', 'eog'],
                          task_duration=task_duration)


class TestTypes:
    def test_markers_need_one_label_per_onset(self):
        with pytest.raises(ValueError, match='equal length'):
            Markers([1.0, 2.0], ['a'])

    def test_marker_durations_are_unknown_by_default_and_travel_with_the_markers(self):
        assert np.isnan(Markers([1.0, 2.0], ['a', 'b']).durations).all()
        markers = Markers([1.0, 2.0], ['a', 'b'], 0.5)
        np.testing.assert_array_equal(markers.durations, [0.5, 0.5])
        np.testing.assert_array_equal(markers.shifted(3.0).durations, [0.5, 0.5])
        joined = Markers.concatenate([markers, Markers([1.0], ['c'])])
        np.testing.assert_array_equal(joined.durations, [0.5, 0.5, np.nan])

    def test_recording_checks_its_channels(self):
        with pytest.raises(ValueError, match='channels'):
            Recording(data=np.zeros((2, 10)), sfreq=SFREQ, channel_names=['a'], channel_types=['eeg'], unit='V')

    def test_with_data_keeps_the_markers_and_pick_keeps_names_and_types(self):
        rec = _recording()
        assert rec.with_data(rec.data * 2).markers is rec.markers
        picked = rec.pick([2, 0])
        assert picked.channel_names == ['EOG', 'C3'] and picked.channel_types == ['eog', 'eeg']
        np.testing.assert_array_equal(picked.data, rec.data[[2, 0]])

    def test_trial_set_checks_lengths_and_gives_specs(self):
        X = np.zeros((4, 2, 50))
        with pytest.raises(ValueError, match='labels'):
            TrialSet(X, np.zeros(3), np.zeros(4), np.zeros(4), SFREQ, ['a', 'b'])
        trials = TrialSet(X, np.array([0, 1, 0, 1]), np.ones(4), np.zeros(4), SFREQ, ['a', 'b'])
        assert (trials.specs.n_channels, trials.specs.n_classes, trials.specs.n_times) == (2, 2, 50)
        assert len(TrialSet.concatenate([trials, trials])) == 8


class TestBridge:
    def test_a_preprocessor_runs_on_each_recording_as_one_signal(self):
        recs = [_recording(seed=0), _recording(seed=1)]
        out = ZScoreNormalizer().apply(recs)
        for rec, before in zip(out, recs):
            np.testing.assert_allclose(rec.data, ZScoreNormalizer().fit_transform(before.data[None])[0])
            assert rec.markers is before.markers

    def test_resampling_updates_sfreq_and_keeps_markers_in_seconds(self):
        rec = Resample(SFREQ, 50.0).apply([_recording()])[0]
        assert rec.sfreq == 50.0 and rec.n_times == 500
        np.testing.assert_array_equal(rec.markers.onsets, [1.0, 4.0])

    def test_a_time_axis_change_is_refused(self):
        class CropStart(BasePreprocessor):
            def fit(self, X):
                return self

            def transform(self, X):
                return X[..., 10:]

        with pytest.raises(ValueError, match='recording step'):
            CropStart().apply([_recording()])

    def test_a_pipeline_applies_its_steps_in_order(self):
        out = RecordingPipeline([SelectChannels(types=['eeg']), ZScoreNormalizer()]).apply([_recording()])
        assert out[0].channel_names == ['C3', 'C4']
        np.testing.assert_allclose(out[0].data.mean(axis=-1), 0, atol=1e-12)

    def test_a_pipeline_with_a_selection_leaves_the_other_recordings_in_place(self):
        recs = [_recording(run='0'), _recording(run='1', seed=1), _recording(run='2', seed=2)]
        out = RecordingPipeline([Resample(SFREQ, 50.0)], runs=['0', '2']).apply(recs)
        assert [r.run for r in out] == ['0', '1', '2'] and [r.sfreq for r in out] == [50.0, SFREQ, 50.0]
        assert out[1] is recs[1]
        nested = RecordingPipeline([RecordingPipeline([ZScoreNormalizer()], subjects=[2]), Resample(SFREQ, 50.0)])
        assert all(r.sfreq == 50.0 for r in nested.apply(recs))
        np.testing.assert_array_equal(nested.apply(recs)[0].data, Resample(SFREQ, 50.0).apply([recs[0]])[0].data)

    def test_a_selection_whose_steps_join_recordings_puts_them_at_the_first_selected_place(self):
        recs = [_recording(run='0', session='s1'), _recording(run='0', session='s2'), _recording(run='1', session='s1')]
        joined = ConcatenateRecordings(by='session')
        out = RecordingPipeline([joined], sessions=['s1']).apply(recs)
        assert [(r.session, r.run) for r in out] == [('s1', '0+1'), ('s2', '0')]


class TestStructureSteps:
    def test_select_by_type_or_name(self):
        rec = _recording()
        assert SelectChannels(types=['eog']).apply([rec])[0].channel_names == ['EOG']
        assert SelectChannels(channels=['C4', 'C3']).apply([rec])[0].channel_names == ['C4', 'C3']
        with pytest.raises(ValueError, match='not among the channels'):
            SelectChannels(channels=['Cz']).apply([rec])
        with pytest.raises(ValueError, match='exactly one'):
            SelectChannels()

    def test_specs_follow_the_steps_without_data(self):
        assert SelectChannels(types=['eog']).output_recording_specs(_specs()).channel_names == ['EOG']
        assert SelectChannels(channels=['C4', 'C3']).output_recording_specs(_specs()).channel_types == ['eeg', 'eeg']
        with pytest.raises(ValueError, match='not among the channels'):
            SelectChannels(channels=['Cz']).output_recording_specs(_specs())
        pipeline = RecordingPipeline([SelectChannels(types=['eeg']), Resample(SFREQ, 50.0), ToMicrovolts()])
        specs = pipeline.output_recording_specs(_specs(2.0))
        assert (specs.channel_names, specs.sfreq, specs.task_duration) == (['C3', 'C4'], 50.0, 2.0)
        rec = pipeline.apply([_recording()])[0]
        assert (rec.channel_names, rec.sfreq) == (specs.channel_names, specs.sfreq)
        # a selection adapts some recordings to the others: the specs of the whole stay
        assert RecordingPipeline([Resample(SFREQ, 50.0)], subjects=[2]).output_recording_specs(_specs()) == _specs()

    def test_to_microvolts_scales_by_the_recorded_unit(self):
        rec = _recording()
        uv = ToMicrovolts().apply([rec])[0]
        np.testing.assert_array_equal(uv.data, rec.data * 1e6)
        assert uv.unit == 'uV'
        np.testing.assert_array_equal(ToMicrovolts().apply([uv])[0].data, uv.data)
        with pytest.raises(ValueError, match='unit'):
            EventEpoching(0.0, 0.5).apply([rec, uv])

    def test_concatenate_shifts_markers_by_the_duration_before(self):
        recs = [_recording(run='0'), _recording(run='1', onsets=(2.0,), labels=('c',)),
                _recording(run='0', session='s2')]
        joined = ConcatenateRecordings(by='session').apply(recs)
        assert [r.session for r in joined] == ['s1', 's2'] and joined[0].n_times == 2000
        np.testing.assert_array_equal(joined[0].markers.onsets, [1.0, 4.0, 12.0])
        assert list(joined[0].markers.labels) == ['a', 'b', 'c'] and joined[0].run == '0+1'
        assert len(ConcatenateRecordings(by='subject').apply(recs)) == 1


class TestEpoching:
    def test_event_epoching_includes_the_start_excludes_the_end_and_drops_trials_outside(self):
        rec = _recording(onsets=(1.0, 4.0, 9.8), labels=('a', 'b', 'c'))
        trials = EventEpoching(tmin=-0.5, tmax=1.0).apply([rec])
        assert trials.X.shape == (2, 3, 150) and EventEpoching(-0.5, 1.0).n_times(_specs()) == 150
        assert trials.X.dtype == np.float32
        np.testing.assert_array_equal(trials.X[1], rec.data[:, 350:500].astype(np.float32))
        assert list(trials.y) == ['a', 'b'] and list(trials.subjects) == [1, 1] and list(trials.sessions) == ['s1', 's1']
        # a window may end at the last sample
        assert len(EventEpoching(0.0, 1.0).apply([_recording(onsets=(9.0,), labels=('a',))])) == 1

    def test_without_a_window_each_marker_is_cut_from_its_onset_for_its_duration(self):
        rec = _recording(onsets=(1.0, 4.0), durations=2.5)
        trials = EventEpoching().apply([rec])
        assert trials.X.shape == (2, 3, 250) and EventEpoching().n_times(_specs(2.5)) == 250
        np.testing.assert_array_equal(trials.X, EventEpoching(0.0, 2.5).apply([rec]).X)
        with pytest.raises(ValueError, match='no task duration'):
            EventEpoching().apply([_recording()])
        with pytest.raises(ValueError, match='no task duration'):
            EventEpoching().n_times(_specs())
        with pytest.raises(ValueError, match='one length'):
            EventEpoching().apply([_recording(durations=[1.0, 2.0])])
        with pytest.raises(ValueError, match='both tmin and tmax'):
            EventEpoching(tmin=0.0)

    def test_baseline_subtracts_the_mean_of_its_samples_from_each_trial_and_channel(self):
        rec = _recording(onsets=(1.0, 4.0))
        plain = EventEpoching(-0.5, 1.0).apply([rec]).X
        corrected = EventEpoching(-0.5, 1.0, baseline=(-0.1, 0.0)).apply([rec])
        expected = rec.data[:, 350:500] - rec.data[:, 390:400].mean(axis=1, keepdims=True)   # 10 samples before 4.0 s
        np.testing.assert_array_equal(corrected.X[1], expected.astype(np.float32))
        assert not np.array_equal(corrected.X, plain)
        # a baseline that does not fit inside the recording drops the trial, as the window does
        assert len(EventEpoching(0.0, 1.0, baseline=(-2.0, 0.0)).apply([rec])) == 1
        with pytest.raises(ValueError, match='baseline'):
            EventEpoching(0.0, 1.0, baseline=(0.0, -0.1))
        assert repr(EventEpoching(baseline=(-0.1, 0.0))) == 'EventEpoching(baseline=(-0.1, 0.0))'

    def test_a_recording_set_without_any_trial_is_refused(self):
        with pytest.raises(ValueError, match='no trial'):
            EventEpoching(0.0, 1.0).apply([_recording(onsets=(), labels=())])

    def test_fixed_length_windows_take_the_label_of_the_marker_before(self):
        trials = FixedLengthEpoching(length=1.0, step=1.0).apply([_recording(onsets=(1.0, 4.0))])
        assert trials.X.shape == (9, 3, 100)
        assert list(trials.y) == ['a'] * 3 + ['b'] * 6


class TestNewPreprocessors:
    def test_causal_bandpass_is_scipy_lfilter(self):
        X = np.random.default_rng(0).standard_normal((2, 3, 500))
        b, a = signal.butter(3, [4 / 50, 30 / 50], btype='bandpass')
        np.testing.assert_array_equal(CausalBandpassFilter(SFREQ, 4, 30, order=3).transform(X), signal.lfilter(b, a, X, axis=-1))
        b, a = signal.butter(3, 30 / 50, btype='lowpass')
        np.testing.assert_array_equal(CausalBandpassFilter(SFREQ, 0, 30, order=3).transform(X), signal.lfilter(b, a, X, axis=-1))
        with pytest.raises(ValueError):
            CausalBandpassFilter(SFREQ, 30, 4)

    def test_exponential_moving_standardize_matches_its_formula(self):
        x = np.random.default_rng(0).standard_normal((2, 400)) * 5 + 3
        out = ExponentialMovingStandardize(factor_new=0.01, init_block_size=50, eps=1e-4).transform(x[None])[0]
        df = pd.DataFrame(x.T)
        meaned = df.ewm(alpha=0.01).mean()
        demeaned = df - meaned
        expected = np.array(demeaned) / np.maximum(1e-4, np.sqrt(np.array((demeaned * demeaned).ewm(alpha=0.01).mean())))
        block = x.T[:50]
        expected[:50] = (block - block.mean(axis=0)) / np.maximum(1e-4, block.std(axis=0))
        np.testing.assert_allclose(out, expected.T, rtol=0, atol=1e-12)

    def test_preprocessors_keep_the_dtype_they_receive(self):
        X = np.random.default_rng(0).standard_normal((2, 3, 500))
        steps = [BandpassFilter(SFREQ, 4, 30), CausalBandpassFilter(SFREQ, 4, 30),
                 ExponentialMovingStandardize(init_block_size=50), Resample(SFREQ, 50.0)]
        for step in steps:
            assert step.transform(X).dtype == np.float64
            out32 = step.transform(X.astype(np.float32))
            assert out32.dtype == np.float32
            np.testing.assert_array_equal(out32, step.transform(X.astype(np.float32).astype(np.float64)).astype(np.float32))

    def test_resample_matches_its_specs(self):
        X = np.random.default_rng(0).standard_normal((2, 3, 1001))
        out = Resample(250, 128).transform(X)
        assert out.shape[-1] == Resample(250, 128).output_specs(TrialSet(
            X, np.zeros(2), np.zeros(2), np.zeros(2), 250.0, ['a', 'b', 'c']).specs).n_times
        assert Resample(250, 250).transform(X) is X


class TestTrialPipeline:
    def test_load_cuts_every_subject_and_fits_on_trials_once_on_all(self):
        dataset = DummySyntheticDataset(subjects=[1, 2], n_trials_per_subject=10, n_channels=3, n_times=32)
        pipeline = TrialPipeline(on_recordings=SelectChannels(channels=['ch2', 'ch0']), epoching=EventEpoching(),
                                 on_trials=ZScoreNormalizer())
        trials = pipeline.load(dataset)
        assert trials.X.shape == (20, 2, 32) and list(np.unique(trials.subjects)) == [1, 2]
        assert trials.channel_names == ['ch2', 'ch0']
        raw = TrialPipeline(on_recordings=SelectChannels(channels=['ch2', 'ch0']), epoching=EventEpoching()).load(dataset)
        np.testing.assert_allclose(trials.X, ZScoreNormalizer().fit_transform(raw.X))
        specs = pipeline.specs(dataset)
        assert (specs.n_channels, specs.n_classes, specs.n_times, specs.sfreq) == (2, 2, 32, dataset.sfreq)

    def test_load_refuses_trials_that_contradict_the_specs(self):
        class WrongSpecs(ToMicrovolts):
            def output_recording_specs(self, specs):
                return specs.__class__(specs.sfreq * 2, specs.channel_names, specs.channel_types, specs.task_duration)

        dataset = DummySyntheticDataset(subjects=[1])
        with pytest.raises(ValueError, match='known without data'):
            TrialPipeline(on_recordings=WrongSpecs(), epoching=EventEpoching(0.0, 0.25)).load(dataset)

    def test_on_trials_must_keep_the_channels(self):
        class DropFirst(BasePreprocessor):
            def fit(self, X):
                return self

            def transform(self, X):
                return X[:, 1:]

        with pytest.raises(ValueError, match='drops channels'):
            TrialPipeline(epoching=EventEpoching(), on_trials=DropFirst()).load(DummySyntheticDataset(subjects=[1]))
