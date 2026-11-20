# scripts/snapshot_datasets.py
"""
Snapshot of what every dataset returns, subject by subject, to check that a refactor of the
dataset layer leaves the data unchanged.

For each dataset (default constructor arguments) and each of its subjects it records:
    epochs      shape, dtype, sha256 of X, y, subjects and sessions per trial, sums of X, specs,
                and 16 evenly spaced trials of X saved next to the output (samples/), so a
                difference can be measured, not only detected
    continuous  for datasets with continuous recordings: sha256, sfreq, channels and annotations
                of every recording (MOABB: every session/run the MOABB dataset returns)

    python scripts/snapshot_datasets.py --out snapshot.jsonl [--datasets BCICompIV2a Cho2017]
                                        [--jobs 6] [--repeat]
    python scripts/snapshot_datasets.py --compare before.jsonl after.jsonl

Records already in --out are skipped, so an interrupted run resumes. --repeat loads each subject a
second time into a separate file entry (key suffix ':repeat') to check that loading is
deterministic.
"""
import argparse
import hashlib
import json
import subprocess
import sys
import traceback
import multiprocessing as mp
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _dataset_classes():
    import src.datasets.imagined_speech as speech
    import src.datasets.motor_imagery as mi
    from src.datasets.core.base_dataset import BaseDataset
    classes = {}
    for module in (mi, speech):
        for name in dir(module):
            obj = getattr(module, name)
            if isinstance(obj, type) and issubclass(obj, BaseDataset) and not name.startswith('Base'):
                classes[name] = obj
    return classes


def _sha(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _strings(values) -> list:
    return [str(v) for v in np.asarray(values).tolist()]


def _continuous(ds) -> list:
    """Every continuous recording of the dataset's (single) subject, as a list of records."""
    out = []
    if hasattr(ds, '_moabb_dataset'):
        subject = ds.subjects[0]
        sessions = ds._moabb_dataset.get_data(subjects=[subject])[subject]
        for session, runs in sessions.items():
            for run, raw in runs.items():
                out.append(_raw_record(f'{session}/{run}', raw))
    elif hasattr(ds, '_load_raw_subject'):
        try:
            raw = ds._load_raw_subject(ds.subjects[0])
        except NotImplementedError:
            return out
        out.append(_raw_record('all', raw))
    return out


def _raw_record(name: str, raw) -> dict:
    data = raw.get_data()
    ann = raw.annotations
    return {
        'recording': name, 'shape': list(data.shape), 'sha256': _sha(data),
        'sfreq': float(raw.info['sfreq']), 'ch_names': list(raw.ch_names),
        'annotations_sha256': hashlib.sha256(json.dumps(
            [list(map(float, ann.onset)), list(map(float, ann.duration)), list(ann.description)]
        ).encode()).hexdigest(),
        'n_annotations': len(ann),
    }


N_SAMPLE_TRIALS = 16


def _save_samples(out_dir: Path, key: str, X: np.ndarray) -> str:
    idx = np.unique(np.linspace(0, len(X) - 1, N_SAMPLE_TRIALS).round().astype(int)) if len(X) else []
    path = out_dir / 'samples' / (key.replace(':', '__').replace('/', '_') + '.npz')
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, idx=np.asarray(idx), X=X[idx] if len(X) else X)
    return str(path)


def _snapshot_subject(name: str, subject, key: str, out_dir: Path) -> dict:
    record = {'key': key, 'dataset': name, 'subject': str(subject)}
    try:
        cls = _dataset_classes()[name]
        ds = cls(subjects=[subject])
        X, y = ds.get_data()
        X = np.asarray(X)
        record.update({
            'shape': list(X.shape), 'dtype': str(X.dtype), 'X_sha256': _sha(X),
            'X_sum': float(X.astype(np.float64).sum()), 'X_abs_sum': float(np.abs(X.astype(np.float64)).sum()),
            'y': _strings(y), 'subjects': _strings(ds.subjects_per_trial),
            'sessions': _strings(ds.sessions_per_trial),
            'specs': {k: (list(v) if isinstance(v, tuple) else v)
                      for k, v in vars(ds.specs).items()} if hasattr(ds, 'specs') else None,
            'samples': _save_samples(out_dir, key, X),
        })
        record['continuous'] = _continuous(cls(subjects=[subject]))
    except Exception as e:  # noqa: BLE001 - the error itself is the record
        record['error'] = f'{type(e).__name__}: {e}'
        record['traceback'] = traceback.format_exc()[-2000:]
    return record


def _task(task: tuple) -> dict:
    return _snapshot_subject(*task)


def _subjects(name: str) -> list:
    cls = _dataset_classes()[name]
    return list(cls().subjects)


def run(out: Path, names: list, jobs: int, repeat: bool) -> None:
    done = set()
    if out.exists():
        done = {json.loads(line)['key'] for line in out.read_text().splitlines() if line.strip()}
    commit = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    tasks = []
    for name in names:
        try:
            subjects = _subjects(name)
        except Exception as e:  # noqa: BLE001
            print(f'{name}: cannot list subjects ({e})', flush=True)
            continue
        for s in subjects:
            for suffix in ([''] + ([':repeat'] if repeat else [])):
                key = f'{name}:{s}{suffix}'
                if key not in done:
                    tasks.append((name, s, key, out.parent))
    print(f'commit {commit}: {len(tasks)} subject loads to run', flush=True)
    # one task per worker process: each subject loads in a fresh process, so memory is returned
    with mp.get_context('spawn').Pool(jobs, maxtasksperchild=1) as pool, out.open('a') as f:
        for i, record in enumerate(pool.imap_unordered(_task, tasks), 1):
            record['commit'] = commit
            f.write(json.dumps(record) + '\n')
            f.flush()
            status = record.get('error', record.get('shape'))
            print(f'[{i}/{len(tasks)}] {record["key"]}: {status}', flush=True)


def _sample_diff(a: dict, b: dict) -> str:
    """Largest absolute and relative difference over the saved sample trials."""
    try:
        xa, xb = np.load(a['samples'])['X'].astype(np.float64), np.load(b['samples'])['X'].astype(np.float64)
    except (KeyError, OSError, ValueError):
        return ''
    if xa.shape != xb.shape:
        return ', samples differ in shape'
    diff = np.abs(xa - xb).max()
    return f', sample max |diff| {diff:.3g}, relative to max |X| {diff / max(np.abs(xa).max(), 1e-30):.3g}'


def compare(before: Path, after: Path) -> int:
    def load(p):
        return {r['key']: r for r in map(json.loads, p.read_text().splitlines()) if r}
    a, b = load(before), load(after)
    fields = ['error', 'shape', 'dtype', 'X_sha256', 'y', 'subjects', 'sessions', 'specs', 'continuous']
    n_diff = 0
    for key in sorted(set(a) | set(b)):
        if key not in a or key not in b:
            print(f'{key}: only in {"after" if key in b else "before"}')
            n_diff += 1
            continue
        diffs = [f for f in fields if a[key].get(f) != b[key].get(f)]
        if diffs:
            n_diff += 1
            extra = ''
            if 'X_sha256' in diffs and 'shape' not in diffs:
                extra = f" (sum {a[key]['X_sum']:.6g} -> {b[key]['X_sum']:.6g}{_sample_diff(a[key], b[key])})"
            print(f'{key}: differs in {diffs}{extra}')
    print(f'{n_diff} of {len(set(a) | set(b))} records differ')
    return 1 if n_diff else 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', type=Path)
    ap.add_argument('--datasets', nargs='*')
    ap.add_argument('--jobs', type=int, default=6)
    ap.add_argument('--repeat', action='store_true')
    ap.add_argument('--compare', nargs=2, type=Path)
    args = ap.parse_args()
    if args.compare:
        sys.exit(compare(*args.compare))
    names = args.datasets or sorted(_dataset_classes())
    run(args.out, names, args.jobs, args.repeat)


if __name__ == '__main__':
    main()
