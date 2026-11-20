# src/utils/moabb.py

import mne
import numpy as np
from mne.io import BaseRaw
from moabb.datasets.base import BaseDataset as MOABBBase
from typing import List


def get_raw(moabb_dataset: MOABBBase, subjects: List[int]) -> BaseRaw:
    """Return concatenated MNE Raw object with electrode positions."""
    raw_structure = moabb_dataset.get_data(subjects=subjects)

    def _get_all_raws(data):
        if isinstance(data, mne.io.BaseRaw):
            return [data]
        if isinstance(data, dict):
            return [r for v in data.values() for r in _get_all_raws(v)]
        if isinstance(data, (list, tuple)):
            return [r for v in data for r in _get_all_raws(v)]
        return []

    raws = _get_all_raws(raw_structure)
    if not raws:
        raise RuntimeError('No Raw data found.')

    raw: BaseRaw = mne.concatenate_raws(raws)
    raw.load_data()

    picks = mne.pick_types(raw.info, eeg=True, exclude='bads')
    pos3d = np.array([raw.info['chs'][p]['loc'][:3] for p in picks])
    has_pos = (
        pos3d.size > 0 and
        not np.isnan(pos3d).all() and
        not np.all(pos3d == 0) and
        np.count_nonzero(np.any(pos3d != 0, axis=1)) > len(picks) * 0.8
    )

    if not has_pos:
        montage = mne.channels.make_standard_montage('standard_1005')
        raw.set_montage(montage, on_missing='warn')

    return raw