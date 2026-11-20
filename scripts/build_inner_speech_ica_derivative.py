#!/usr/bin/env python3
# scripts/build_inner_speech_ica_derivative.py
"""
Builds an ICA-cleaned derivative of the Thinking Out Loud / Inner Speech
dataset (Nieto et al. 2022, ds003626), same output layout as
build_inner_speech_raw_derivative.py, so InnerSpeech(data_path=<this
output dir>, ...) works unmodified.

Why: this was written believing that the officially released derivative
(bandpass 0.5-100Hz + 50Hz notch) had no ICA. It has one: Nieto et al.
2022 remove the blink, gaze and mouth components by ICA, and its EEG
barely correlates with the EOG channels (see
build_inner_speech_raw_derivative.py). This derivative replaces that ICA
with this project's own automatic one over the same filtering. It was
meant as a noise-reduction lever for study_2
(Inner Speech, condition=1) - see the conversation this script comes from:
187+ configs, trial averaging (16_trial_averaging_noise_combat.py) and a
regularized crossnobis distance test all landed at chance/null on the
official derivative; ICA is the next candidate before considering this a
settled negative result.

Reuses build_inner_speech_raw_derivative.py's event-detection/correction,
EMG-trial-flagging and epoching code unchanged (imported directly, not
copied) - only the filtering/ICA step in between is new.

Pipeline per (subject, session):
  1. Load raw BDF, EXG1/EXG2 re-reference (same as the raw derivative).
  2. Official-equivalent filtering on EEG channels only: 50Hz notch,
     0.5-100Hz bandpass (EXG channels are left alone here - EMG detection
     re-filters its own EXG copy from scratch regardless, see
     detect_emg_trials).
  3. ICA, fit on a 1Hz-high-passed COPY of the filtered EEG (standard
     practice - ICA convergence is unreliable below ~1Hz, but the
     unmixing matrix it learns is then applied to the actual 0.5-100Hz
     signal, not the 1Hz copy). fastica (infomax/extended was tried first
     but didn't converge within 10 minutes on a single 128-channel
     session - too slow across 30 sessions; fastica is the standard,
     much faster alternative, adequate for EOG/muscle component removal),
     n_components=0.99 (variance-based, not a fixed count).
  4. Automatic component flagging, no manual/visual step:
       - find_bads_eog() correlated against EXG3-6 (the 4 non-reference,
         non-EXG7/8 external channels - horizontal+vertical EOG proxies;
         confirmed present via raw BDF inspection, not itself labeled
         'eog' in this dataset's channel types).
       - find_bads_muscle() (mne's built-in gamma-power-ratio detector,
         needs no reference channel).
     Union of both sets excluded; ICA applied (reconstructs cleaned EEG,
     doesn't drop trials).
  5. Same event detection/correction, EMG-trial flagging (report.pkl,
     trial exclusion list only - not applied to X here, same convention
     as the raw derivative) and epoching as the existing scripts.

Usage:
    python scripts/build_inner_speech_ica_derivative.py \\
        --bdf-root /path/to/datasets/inner_speech_raw_bdf \\
        --out-root /path/to/datasets/inner_speech_ica
"""

import argparse
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import mne
import numpy as np

import build_inner_speech_raw_derivative as base

EOG_PROXY_CHANNELS = ['EXG3', 'EXG4', 'EXG5', 'EXG6']
ICA_HIGHPASS_HZ    = 1.0
ICA_RANDOM_STATE   = 42
ICA_N_COMPONENTS   = 40  # fixed (not variance-based) - only need enough to isolate EOG/muscle sources


def clean_with_ica(raw: mne.io.Raw) -> tuple[mne.io.Raw, list[str], dict]:
    """Filters (notch + bandpass, EEG channels only), fits ICA on a
    1Hz-highpassed copy, flags EOG/muscle components against EXG3-6 and
    mne's built-in muscle detector, applies to the filtered raw."""
    eeg_picks = mne.pick_types(raw.info, eeg=True, exclude=base.EXG_CHANNELS)

    # sensor positions let find_bads_muscle() use its spatial-pattern criterion
    # too (not just the slope-only fallback) - biosemi128 matches this
    # dataset's channel names exactly (confirmed: 128/128).
    raw.set_montage(mne.channels.make_standard_montage('biosemi128'), on_missing='ignore', verbose='WARNING')

    raw.notch_filter(50.0, picks=eeg_picks, verbose='WARNING')
    raw.filter(0.5, 100.0, picks=eeg_picks, verbose='WARNING')

    # fit on a decimated, 1Hz-highpassed COPY - ICA fitting cost scales with
    # n_samples, and the unmixing matrix it learns (spatial, not temporal) is
    # then applied to the full-rate signal below. At 1024Hz a ~15-20min
    # session is ~1M samples/channel - fastica with n_components=0.99 (often
    # 60-100+ of 120 correlated channels) didn't finish in 8 minutes at full
    # rate; resampling to 128Hz for fitting only cuts that ~8x with no loss
    # for this purpose (EOG/muscle components are low/broadband, not
    # dependent on >64Hz content to identify).
    raw_for_ica = raw.copy().filter(ICA_HIGHPASS_HZ, None, picks=eeg_picks, verbose='WARNING')
    raw_for_ica.resample(128.0, npad='auto', verbose='WARNING')

    ica = mne.preprocessing.ICA(
        n_components=ICA_N_COMPONENTS, method='fastica',
        random_state=ICA_RANDOM_STATE, max_iter=200,
    )
    ica.fit(raw_for_ica, picks=eeg_picks, verbose='WARNING')

    eog_bads, eog_scores = ica.find_bads_eog(raw, ch_name=EOG_PROXY_CHANNELS, verbose='WARNING')
    muscle_bads, muscle_scores = ica.find_bads_muscle(raw, verbose='WARNING')

    excluded = sorted(set(eog_bads) | set(muscle_bads))
    ica.exclude = excluded
    ica.apply(raw, verbose='WARNING')

    report = {
        'n_components': ica.n_components_,
        'eog_bads': eog_bads, 'muscle_bads': muscle_bads,
        'excluded': excluded,
    }
    return raw, excluded, report


def process_session(bdf_root: Path, out_root: Path, subject: int, session: int) -> None:
    num_s = base.sub_name(subject)
    bdf_path = bdf_root / num_s / f'ses-0{session}' / 'eeg' / f'{num_s}_ses-0{session}_task-innerspeech_eeg.bdf'
    out_dir  = out_root / num_s / f'ses-0{session}'
    out_dir.mkdir(parents=True, exist_ok=True)

    eeg_out = out_dir / f'{num_s}_ses-0{session}_eeg-epo.fif'
    if eeg_out.exists():
        print(f'  [skip] {num_s} ses-0{session} already built', flush=True)
        return

    t0 = time.time()
    print(f'  loading {bdf_path.name} ...', flush=True)
    raw = mne.io.read_raw_bdf(str(bdf_path), preload=True, verbose='WARNING')
    raw.set_eeg_reference(ref_channels=base.REF_CHANNELS, verbose='WARNING')

    events = base.find_and_correct_events(raw, subject, session)
    events_arr = base.build_events_array(events, subject, session)
    emg_trials = base.detect_emg_trials(raw, events)

    raw, ica_excluded, ica_report = clean_with_ica(raw)
    print(f'    ICA: {ica_report["n_components"]} components, '
          f'excluded {ica_excluded} (eog={ica_report["eog_bads"]}, muscle={ica_report["muscle_bads"]})  '
          f'[{time.time() - t0:.1f}s]', flush=True)

    tag_events = events[np.isin(events[:, 2], base.TAG_CODES)]
    eeg_picks = mne.pick_types(raw.info, eeg=True, exclude=base.EXG_CHANNELS, stim=False)
    eeg_epochs = mne.Epochs(
        raw, tag_events, event_id=base.EVENT_ID, tmin=base.EPOCH_TMIN, tmax=base.EPOCH_TMAX,
        picks=eeg_picks, preload=True, detrend=0, decim=base.DECIM, baseline=None,
        verbose='WARNING',
    )
    assert len(eeg_epochs) == len(events_arr), (
        f'{num_s} ses-0{session}: {len(eeg_epochs)} epochs vs {len(events_arr)} event rows'
    )

    eeg_epochs.save(eeg_out, fmt='double', overwrite=True, verbose='WARNING')
    with open(out_dir / f'{num_s}_ses-0{session}_events.dat', 'wb') as f:
        pickle.dump(events_arr, f, pickle.HIGHEST_PROTOCOL)
    with open(out_dir / f'{num_s}_ses-0{session}_report.pkl', 'wb') as f:
        pickle.dump({'EMG_trials': emg_trials, 'ICA': ica_report}, f, pickle.HIGHEST_PROTOCOL)

    print(f'  [done] {num_s} ses-0{session}: {len(eeg_epochs)} trials, '
          f'{len(emg_trials)} EMG-flagged  [{time.time() - t0:.1f}s]', flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--bdf-root', required=True, type=Path)
    p.add_argument('--out-root', required=True, type=Path)
    p.add_argument('--subjects', type=int, nargs='+', default=base.SUBJECTS)
    p.add_argument('--sessions', type=int, nargs='+', default=base.SESSIONS)
    args = p.parse_args()

    for subject in args.subjects:
        print(f'Subject {subject}', flush=True)
        for session in args.sessions:
            process_session(args.bdf_root, args.out_root, subject, session)


if __name__ == '__main__':
    main()
