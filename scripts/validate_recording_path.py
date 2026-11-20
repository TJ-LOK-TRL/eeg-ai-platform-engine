# scripts/validate_recording_path.py
"""
Checks, subject by subject and for every dataset, that
  1. get_data() is still bit-identical to a snapshot taken by scripts/snapshot_datasets.py;
  2. the recording path (get_raw -> recording steps -> epoching -> trial steps) rebuilds the same
     trials as get_data(): same shape, labels and subjects, X within a few float32 ulps;
  3. TrialPipeline.load() with every channel and each marker's own window (an explicit one when
     the dataset has no task duration) gives trials that match the specs known without data.

    python scripts/validate_recording_path.py --snapshot before.jsonl --out check.jsonl [--jobs 8]
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import sys
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _window(tmin, tmax, sfreq, baseline=None):
    """The cut of get_data(), which includes both ends of the window and of the baseline."""
    from src.preprocessing.epoching import EventEpoching
    return EventEpoching(tmin, tmax + 1 / sfreq,
                         baseline=(baseline[0], baseline[1] + 1 / sfreq) if baseline is not None else None)


def _recording_path(ds):
    """The steps that rebuild ds.get_data() from ds.get_raw(), per kind of dataset."""
    from src.datasets.core.base_moabb_dataset import BaseMoabbDataset
    from src.preprocessing.epoching import EventEpoching
    from src.preprocessing.pipelines import RecordingPipeline
    from src.preprocessing.recording_steps import SelectChannels, ToMicrovolts
    from src.preprocessing.transforms.filtering import BandpassFilter
    from src.preprocessing.transforms.resampling import Resample

    name = type(ds).__name__
    select = SelectChannels(channels=ds.channel_names)
    native = float(ds.NATIVE_SFREQ)
    if name == 'PhysionetMI':                                    # three subjects recorded at 128 Hz
        slow = [88, 92, 100]
        rate = 128.0 if ds.subjects[0] in slow else native
        return ([select,
                 RecordingPipeline([BandpassFilter(128.0, ds.fmin, ds.fmax)], subjects=slow),
                 RecordingPipeline([BandpassFilter(native, ds.fmin, ds.fmax)],
                                   subjects=[s for s in ds.SUBJECTS if s not in slow]),
                 ToMicrovolts()],
                _window(ds.tmin, ds.tmax, rate), [Resample(rate, ds.sfreq)])
    if isinstance(ds, BaseMoabbDataset):
        return ([select, BandpassFilter(native, ds.fmin, ds.fmax), ToMicrovolts()], _window(ds.tmin, ds.tmax, native),
                [Resample(native, ds.sfreq)])
    if name == 'KaraOne':
        return ([select, BandpassFilter(native, 1.0, 50.0, method='fir')],
                EventEpoching(ds.tmin, ds.tmin + ds.n_times / native), [])
    if name == 'RekrutRobot':
        return ([select, BandpassFilter(native, 1.0, None, method='fir')],
                _window(ds.tmin, ds.tmax, native, baseline=(-0.1, 0.0)), [])
    if name == 'InnerSpeech':                                    # markers at the action onset
        return [select], _window(ds.tmin - ds.ACTION_ONSET, ds.tmax - ds.ACTION_ONSET, native), []
    return [select], EventEpoching(0.0, ds.n_times / native), []          # FEIS, Chisco, Kumar


def _check_specs(cls, subject):
    """TrialPipeline.load() raises when the trials contradict its specs."""
    from src.preprocessing.epoching import EventEpoching
    from src.preprocessing.pipelines import RecordingPipeline, TrialPipeline
    from src.preprocessing.transforms.resampling import Resample
    ds = cls(subjects=[subject])
    epoching = EventEpoching() if ds.task_duration is not None else EventEpoching(0.0, 1.0)
    on_recordings = None
    if cls.__name__ == 'PhysionetMI':                            # three subjects recorded at 128 Hz
        on_recordings = RecordingPipeline([Resample(128.0, float(ds.NATIVE_SFREQ))], subjects=[88, 92, 100])
    trials = TrialPipeline(on_recordings=on_recordings, epoching=epoching).load(ds)
    return list(trials.X.shape)


def _check(task):
    name, subject, snapshot = task
    from src.datasets.imagined_speech import KumarImagedSpeechCharacter  # noqa: F401  (registers all)
    from scripts.snapshot_datasets import _dataset_classes
    from src.preprocessing.pipelines import RecordingPipeline
    record = {'key': f'{name}:{subject}', 'dataset': name, 'subject': str(subject)}
    try:
        cls = _dataset_classes()[name]
        ds = cls(subjects=[subject])
        X_old, y_old = ds.get_data()
        record['old_identical'] = hashlib.sha256(np.ascontiguousarray(X_old).tobytes()).hexdigest() == snapshot['X_sha256']

        steps, epoching, trial_steps = _recording_path(ds)
        trials = epoching.apply(RecordingPipeline(steps).apply(cls(subjects=[subject]).get_raw()))
        X = trials.X
        for step in trial_steps:
            X = step.fit_transform(X)
        X = X.astype(np.float32)
        record['shape_ok'] = X.shape == X_old.shape
        record['labels_ok'] = list(map(str, trials.y)) == list(map(str, y_old))
        record['subjects_ok'] = list(map(int, trials.subjects)) == list(map(int, ds.subjects_per_trial))
        if record['shape_ok']:
            d = np.abs(X.astype(np.float64) - X_old.astype(np.float64))
            ulp = np.spacing(np.abs(X_old)).astype(np.float64)
            record['max_ulp'] = float((d / ulp).max()) if d.size else 0.0
            record['n_differing'] = int((d > 0).sum())
            record['max_rel'] = float(d.max() / max(np.abs(X_old).max(), 1e-30)) if d.size else 0.0
        else:
            record['shapes'] = [list(X.shape), list(X_old.shape)]
        record['all_channels_shape'] = _check_specs(cls, subject)
    except Exception as e:  # noqa: BLE001
        record['error'] = f'{type(e).__name__}: {e}'
        record['traceback'] = traceback.format_exc()[-1500:]
    return record


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--snapshot', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--jobs', type=int, default=8)
    ap.add_argument('--datasets', nargs='*')
    ap.add_argument('--subjects', nargs='*', help='dataset:subject keys to check (default: every one)')
    args = ap.parse_args()
    done = {json.loads(l)['key'] for l in args.out.read_text().splitlines()} if args.out.exists() else set()
    tasks = [(r['dataset'], int(r['subject']), r) for r in map(json.loads, args.snapshot.read_text().splitlines())
             if 'error' not in r and ':repeat' not in r['key'] and r['key'] not in done
             and (not args.datasets or r['dataset'] in args.datasets)
             and (not args.subjects or r['key'] in args.subjects)]
    print(f'{len(tasks)} subjects to check', flush=True)
    with mp.get_context('spawn').Pool(args.jobs, maxtasksperchild=1) as pool, args.out.open('a') as f:
        for i, record in enumerate(pool.imap_unordered(_check, tasks), 1):
            f.write(json.dumps(record) + '\n')
            f.flush()
            status = record.get('error') or {k: record.get(k) for k in ('old_identical', 'shape_ok', 'labels_ok', 'max_ulp')}
            print(f'[{i}/{len(tasks)}] {record["key"]}: {status}', flush=True)


if __name__ == '__main__':
    main()
