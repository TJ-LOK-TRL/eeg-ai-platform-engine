#!/usr/bin/env python3
# scripts/build_inner_speech_raw_derivative.py
"""
Builds a "raw" (unfiltered) derivative of the Thinking Out Loud / Inner
Speech dataset (Nieto et al. 2022, ds003626), matching the exact file
layout and formats that src/datasets/imagined_speech/inner_speech.py
already reads (sub-XX/ses-0X/{sub}_{ses}_eeg-epo.fif, _events.dat,
_report.pkl) - so InnerSpeech(data_path=<this output dir>, ...) works
completely unmodified, just pointed at different data.

Why: NetTraST (Gallo & Corchs, IJCNN 2024) reports 40.8% mean accuracy on
this dataset using a version they built themselves with the notch filter,
bandpass filter, and ICA all stripped out - not the officially released
derivative (bandpass 0.5-100Hz + 50Hz notch + ICA) this project already has
locally, which produced a chance-level result for NetTraST (see
src/utils/quick_tests/think_out_loud_tests/study_2_ispeech_intersubject/
paper_replication_nettrast.py). This script reproduces that unfiltered
version from the original raw BDF files so the comparison can actually be
made apples-to-apples.

Source of truth for what steps to skip / keep, and how to interpret this
dataset's specific trigger scheme: Nieto et al.'s own published processing
pipeline, N-Nieto/Inner_Speech_Dataset on GitHub (GPL-3.0) - in particular
Python_Processing/InnerSpeech_preprocessing.py and Python_Processing/lib/
{events_analysis,data_extractions,EMG_Control}.py. This is an independent
reimplementation (not a copy of that GPL code) that follows the same
documented steps and event-code semantics, adapted to this project's own
output format - which differs from the current version of that repo's
script (it now saves events as a pandas-DataFrame CSV; the events.dat this
project's InnerSpeech loader already reads is a plain pickled (n_trials, 4)
int64 array: [raw_sample_at_tag_onset, class 0-3, condition 0/1/2, session]
- confirmed by inspecting the existing local derivative directly).

Steps kept (same as the official pipeline):
  - trigger detection + event-sequence correction (BioSemi/Presentation
    occasionally drops or duplicates a trigger; this fills the gaps using
    the same expected-transition table and sanity-checks the result)
  - EXG1/EXG2 re-referencing
  - subject 3 / session 1 ad-hoc fix (self-reported doing the visualized
    task instead of inner speech for trials 80-119 of that session)
  - EMG-based trial rejection (EXG7/EXG8 power vs. baseline threshold,
    filtered 1-20Hz - this filter is local to EMG *detection* and does not
    touch the saved EEG signal, so it applies the same way in both the
    official and this raw derivative)
  - epoching: tmin=-0.5, tmax=4 relative to each trial tag (31-34),
    decim=4 (1024Hz -> 256Hz)

Steps skipped (this is the actual "raw" deviation from the official
pipeline): the 50Hz notch filter, the 0.5-100Hz bandpass filter and the ICA
on the saved EEG. The released derivative did go through ICA (Nieto et al.
2022, "Independent components analysis"): band-passed 1-40Hz, its EEG's
strongest correlation with the EOG channels EXG3-6 is at most 0.49 in each
of the 30 sessions, against at least 0.79 for this derivative.

Usage:
    python scripts/build_inner_speech_raw_derivative.py \\
        --bdf-root /path/to/datasets/inner_speech_raw_bdf \\
        --out-root /path/to/datasets/inner_speech_raw
"""

import argparse
import pickle
from pathlib import Path

import mne
import numpy as np

# ── dataset-fixed constants (BioSemi 128 montage, Nieto et al. trigger scheme) ─

SUBJECTS = list(range(1, 11))
SESSIONS = [1, 2, 3]

EXG_CHANNELS = [f'EXG{i}' for i in range(1, 9)]
REF_CHANNELS = ['EXG1', 'EXG2']

TAG_CODES = [31, 32, 33, 34]           # Arriba/Abajo/Derecha/Izquierda
EVENT_ID  = {'Arriba': 31, 'Abajo': 32, 'Derecha': 33, 'Izquierda': 34}
BLOCK_CODES = {21: 0, 22: 1, 23: 2}    # Pron, Inner speech, Visualized

EXCLUDE_CODE = 65536                    # BioSemi trigger-overflow artifact

# expected_next[code] -> set of codes that may legally follow it
# (42 isn't here: its valid-next check is against TAG_CODES directly, with a
# next==44 special case - see _fill_missing_events)
EXPECTED_NEXT = {
    46: {42, 16, 17},
    17: {61, 62, 63, 64},
    44: {45},
    45: {46},
}
# code -> (time offset in samples to insert a correction at, at 1024Hz)
TIME_OFFSETS = {42: 1945, 44: 2594, 45: 1075, 46: 1075, 17: 2092}
ANSWER_OFFSET = 2092
TAG_OFFSET    = 563
ANSWERS = {61, 62, 63, 64}

DECIM      = 4       # 1024Hz -> 256Hz, matches the official derivative
EPOCH_TMIN = -0.5
EPOCH_TMAX = 4.0

EMG_LOW_HZ, EMG_HIGH_HZ = 1.0, 20.0
EMG_WINDOW_LEN, EMG_WINDOW_STEP = 0.5, 0.05
EMG_STD_TIMES = 3
BASELINE_TMIN, BASELINE_TMAX = 0.0, 15.0
EMG_TMIN, EMG_TMAX = 1.0, 3.5   # "trial time" window used for EMG scoring

ADHOC_SUBJECT3_SESSION1_SLICE = slice(80, 120)  # 0-based, matches the official fix


def sub_name(n: int) -> str:
    return f'sub-{n:02d}'


# ── event detection + correction ────────────────────────────────────────────

def find_and_correct_events(raw: mne.io.Raw, subject: int, session: int) -> np.ndarray:
    if subject == 10 and session == 1:
        # spurious trigger on this recording - matches official pipeline's special case
        events = mne.find_events(raw, initial_event=True, consecutive=True, min_duration=0.002)
    else:
        events = mne.find_events(raw, initial_event=True, consecutive=True)

    events = events[events[:, 2] != EXCLUDE_CODE]
    events = _ensure_baseline_end_tag(events)
    events = _fill_missing_events(events)
    _sanity_check(events)
    return events


def _ensure_baseline_end_tag(events: np.ndarray) -> np.ndarray:
    """Insert the baseline-end tag (14) if the recording never fired it -
    found relative to the baseline-start tag (13), not a fixed row index
    (the fixed-index-3 assumption in the reference pipeline didn't hold
    here - real data already had 14 at index 2)."""
    idx13 = np.where(events[:, 2] == 13)[0]
    if len(idx13) == 0:
        return events  # malformed; _sanity_check will catch it
    idx13 = int(idx13[0])
    if 14 in events[idx13:idx13 + 5, 2]:
        return events
    t = int(events[idx13, 0]) + 15 * 1024
    return np.insert(events, idx13 + 1, [t, 0, 14], axis=0)


def _fill_missing_events(events: np.ndarray) -> np.ndarray:
    codes = events[:, 2]
    tag_counts = {c: int((codes == c).sum()) for c in TAG_CODES}
    insertions = []

    for i in range(len(events) - 1):
        cur, nxt = int(codes[i]), int(codes[i + 1])
        missing = None

        if cur == 42 and nxt not in TAG_CODES and nxt == 44:
            missing = min(tag_counts, key=tag_counts.get)  # likely-missing tag
        elif cur in TAG_CODES and nxt != 44:
            missing = 44
        elif cur == 44 and nxt not in EXPECTED_NEXT[44]:
            missing = 45
        elif cur == 45 and nxt != 46:
            missing = 46
        elif cur == 46 and nxt not in EXPECTED_NEXT[46]:
            if nxt in ANSWERS:
                missing = 17
            elif nxt in TAG_CODES:
                missing = 42
            elif nxt == 51:
                missing = 16
        elif cur in BLOCK_CODES and nxt != 42:
            missing = 42
        elif cur in ANSWERS and nxt not in (42, 16):
            missing = 42 if nxt in TAG_CODES else (16 if nxt == 51 else None)
        elif cur == 17 and nxt not in EXPECTED_NEXT[17]:
            missing = 61

        if missing is not None:
            offset = TIME_OFFSETS.get(missing, ANSWER_OFFSET if missing in ANSWERS else TAG_OFFSET)
            insertions.append([int(events[i, 0]) + offset, 0, missing])

    if not insertions:
        return events
    events = np.concatenate([events, np.array(insertions, dtype=events.dtype)], axis=0)
    return events[events[:, 0].argsort()]


def _sanity_check(events: np.ndarray) -> None:
    codes = events[:, 2]
    count = lambda c: int((codes == c).sum())

    assert count(11) == 1 and count(13) == 1, 'missing/duplicate start codes'
    assert count(15) == count(16) == count(51) + 1, 'inconsistent block start/end counts'
    tag_counts = [count(c) for c in TAG_CODES]
    assert len(set(tag_counts)) == 1, f'inconsistent tag counts: {tag_counts}'
    mark_counts = [count(c) for c in (42, 44, 45, 46)]
    assert len(set(mark_counts)) == 1, f'inconsistent mark counts: {mark_counts}'
    assert count(17) == sum(count(c) for c in ANSWERS), 'question/answer count mismatch'


# ── per-session processing ──────────────────────────────────────────────────

def build_events_array(events: np.ndarray, subject: int, session: int) -> np.ndarray:
    """Returns (n_tag_trials, 4) int64: [sample, class 0-3, condition 0-2, session]."""
    condition = -1
    rows = []
    for sample, _, code in events:
        code = int(code)
        if code in BLOCK_CODES:
            condition = BLOCK_CODES[code]
        elif code in TAG_CODES:
            rows.append([int(sample), code - 31, condition, session])
    arr = np.array(rows, dtype=np.int64)

    if subject == 3 and session == 1:
        arr[ADHOC_SUBJECT3_SESSION1_SLICE, 2] = 2  # self-reported visualized task

    return arr


def _power_windowed(signal: np.ndarray, sfreq: float, tmin: float, tmax: float) -> float:
    win, step = int(EMG_WINDOW_LEN * sfreq), int(EMG_WINDOW_STEP * sfreq)
    start, end = int(tmin * sfreq), int(tmax * sfreq)
    powers = [
        signal[i:i + win].mean()
        for i in range(start, max(start, end - win) + 1, step)
    ]
    return float(np.mean(powers)) if powers else 0.0


def detect_emg_trials(raw: mne.io.Raw, events: np.ndarray) -> np.ndarray:
    """EXG7/EXG8 power vs. baseline threshold -> indices of contaminated trials
    (row-order matching the tag-only events array / the saved EEG epochs).

    Filters the continuous EXG signal once, before epoching - filtering each
    short epoch independently (as the reference pipeline does, harmless
    there since its input was already bandpass-filtered upstream) creates a
    filter-transient at every epoch boundary when the input is fully raw,
    which on unfiltered data was inflating the rejection rate ~7x."""
    sfreq = raw.info['sfreq']
    exg_raw = raw.copy().pick(EXG_CHANNELS).filter(EMG_LOW_HZ, EMG_HIGH_HZ, verbose='WARNING')
    exg_idx = {ch: i for i, ch in enumerate(exg_raw.ch_names)}

    baseline_epochs = mne.Epochs(
        exg_raw, events, event_id={'Baseline': 13}, tmin=BASELINE_TMIN, tmax=round(
            (events[events[:, 2] == 14, 0][0] - events[events[:, 2] == 13, 0][0]) / sfreq
        ),
        preload=True, baseline=None, verbose='WARNING',
    )
    base = np.abs(baseline_epochs.get_data()[0])  # (n_exg, n_times)
    thresholds = {}
    for ch in ('EXG7', 'EXG8'):
        mean, std = 0.0, 0.0
        vals = [
            base[exg_idx[ch]][i:i + int(EMG_WINDOW_LEN * sfreq)].mean()
            for i in range(0, base.shape[1] - int(EMG_WINDOW_LEN * sfreq) + 1, int(EMG_WINDOW_STEP * sfreq))
        ]
        if vals:
            mean, std = float(np.mean(vals)), float(np.std(vals))
        thresholds[ch] = mean + EMG_STD_TIMES * std

    tag_events = events[np.isin(events[:, 2], TAG_CODES)]
    trial_epochs = mne.Epochs(
        exg_raw, tag_events, event_id=EVENT_ID, tmin=EPOCH_TMIN, tmax=EPOCH_TMAX,
        preload=True, baseline=None, verbose='WARNING',
    )
    data = np.abs(trial_epochs.get_data())  # (n_trials, n_exg, n_times)

    # Pronounced-speech trials (condition 0) involve real mouth movement, so
    # EXG7/EXG8 (mouth-movement channels) are expected to fire - excluded
    # from EMG control same as the reference pipeline, not "contamination".
    condition = _condition_per_trial(events)
    pronounced = condition == 0

    rejected = []
    for trial_i in range(data.shape[0]):
        if pronounced[trial_i]:
            continue
        p7 = _power_windowed(data[trial_i, exg_idx['EXG7']], sfreq, EMG_TMIN, EMG_TMAX)
        p8 = _power_windowed(data[trial_i, exg_idx['EXG8']], sfreq, EMG_TMIN, EMG_TMAX)
        if p7 > thresholds['EXG7'] or p8 > thresholds['EXG8']:
            rejected.append(trial_i)
    return np.array(rejected, dtype=np.int64)


def _condition_per_trial(events: np.ndarray) -> np.ndarray:
    """condition (0/1/2) for each tag (31-34) event, in the same order as
    the tag-only epochs - tracks the last-seen block-start code (21/22/23)."""
    conditions = []
    current = -1
    for code in events[:, 2]:
        code = int(code)
        if code in BLOCK_CODES:
            current = BLOCK_CODES[code]
        elif code in TAG_CODES:
            conditions.append(current)
    return np.array(conditions, dtype=np.int64)


def process_session(bdf_root: Path, out_root: Path, subject: int, session: int, decim: int = DECIM) -> None:
    num_s = sub_name(subject)
    bdf_path = bdf_root / num_s / f'ses-0{session}' / 'eeg' / f'{num_s}_ses-0{session}_task-innerspeech_eeg.bdf'
    out_dir  = out_root / num_s / f'ses-0{session}'
    out_dir.mkdir(parents=True, exist_ok=True)

    eeg_out = out_dir / f'{num_s}_ses-0{session}_eeg-epo.fif'
    if eeg_out.exists():
        print(f'  [skip] {num_s} ses-0{session} already built')
        return

    print(f'  loading {bdf_path.name} ...', flush=True)
    raw = mne.io.read_raw_bdf(str(bdf_path), preload=True, verbose='WARNING')
    raw.set_eeg_reference(ref_channels=REF_CHANNELS, verbose='WARNING')
    # deliberately NOT applying the notch (50Hz) / bandpass (0.5-100Hz) filter here -
    # that's the entire point of this "raw" derivative, see module docstring.

    events = find_and_correct_events(raw, subject, session)
    events_arr = build_events_array(events, subject, session)

    emg_trials = detect_emg_trials(raw, events)

    tag_events = events[np.isin(events[:, 2], TAG_CODES)]
    eeg_picks = mne.pick_types(raw.info, eeg=True, exclude=EXG_CHANNELS, stim=False)
    eeg_epochs = mne.Epochs(
        raw, tag_events, event_id=EVENT_ID, tmin=EPOCH_TMIN, tmax=EPOCH_TMAX,
        picks=eeg_picks, preload=True, detrend=0, decim=decim, baseline=None,
        verbose='WARNING',
    )
    assert len(eeg_epochs) == len(events_arr), (
        f'{num_s} ses-0{session}: {len(eeg_epochs)} epochs vs {len(events_arr)} event rows'
    )

    eeg_epochs.save(eeg_out, fmt='double', overwrite=True, verbose='WARNING')
    with open(out_dir / f'{num_s}_ses-0{session}_events.dat', 'wb') as f:
        pickle.dump(events_arr, f, pickle.HIGHEST_PROTOCOL)
    with open(out_dir / f'{num_s}_ses-0{session}_report.pkl', 'wb') as f:
        pickle.dump({'EMG_trials': emg_trials}, f, pickle.HIGHEST_PROTOCOL)

    print(f'  [done] {num_s} ses-0{session}: {len(eeg_epochs)} trials, '
          f'{len(emg_trials)} EMG-flagged', flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--bdf-root', required=True, type=Path)
    p.add_argument('--out-root', required=True, type=Path)
    p.add_argument('--subjects', type=int, nargs='+', default=SUBJECTS)
    p.add_argument('--sessions', type=int, nargs='+', default=SESSIONS)
    p.add_argument('--decim', type=int, default=DECIM, help='epoch decimation: 4 gives 256 Hz, 1 keeps 1024 Hz')
    args = p.parse_args()

    for subject in args.subjects:
        print(f'Subject {subject}')
        for session in args.sessions:
            process_session(args.bdf_root, args.out_root, subject, session, args.decim)


if __name__ == '__main__':
    main()
