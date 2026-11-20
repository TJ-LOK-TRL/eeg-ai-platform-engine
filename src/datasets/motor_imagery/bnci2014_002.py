from collections.abc import Sequence
from typing import Literal, Optional
import numpy as np
from moabb.datasets import BNCI2014_002

from src.datasets.core.base_moabb_dataset import BaseMoabbMiDataset


class BNCIHorizon2014002(BaseMoabbMiDataset):
    """
    Dataset: BNCI Horizon 2014-002.
    15 EEG channels, 14 subjects, classes: right hand / feet.
    The source paper reports 13 participants; the public release has 14
    recordings. See the investigation notes below the class.
    Source: http://bnci-horizon-2020.eu/database/data-sets
    Loaded via MOABB (BNCI2014_002).

    Stimulus protocol:
        t=0  cue onset (after MOABB shift)
        t=5  MI end / trial end
    Default window: tmin=0.0, tmax=5.0 (MI window).
    Pass tmin=None, tmax=None for full trial.
    """

    MI_WINDOW = (0.0, 5.0)
    FULL_WINDOW = (-3.0, 5.0)
    SESSIONS = ('0',)

    SUBJECTS     = tuple(range(1, 15))
    NATIVE_SFREQ = 512.0
    TASK_DURATION = 5.0
    CHANNELS     = {
        'eeg': (
            'EEG1', 'EEG2', 'EEG3', 'EEG4', 'EEG5', 'EEG6', 'EEG7', 'EEG8', 'EEG9', 'EEG10',
            'EEG11', 'EEG12', 'EEG13', 'EEG14', 'EEG15',
        ),
    }
    CLASSES      = ('right_hand', 'feet')

    def __init__(
        self,
        subjects: Sequence[int] = SUBJECTS,
        sessions: Sequence[Literal['0']] = ('0',),
        classes: Sequence[Literal['right_hand', 'feet']] = ('right_hand', 'feet'),
        tmin: Optional[float] = 0.0,
        tmax: Optional[float] = 5.0,
        fmin: float = 8,
        fmax: float = 32,
        resample: float = 250.0,
        channel_types: Optional[Sequence[Literal['eeg']]] = ('eeg',),
        channels: Optional[Sequence[str]] = None,
    ):
        super().__init__(
            moabb_dataset=BNCI2014_002(),
            subjects=subjects,
            sessions=sessions or self.SESSIONS,
            resample=resample,
            tmin=tmin if tmin is not None else -3.0,
            tmax=tmax if tmax is not None else 5.0,
            fmin=fmin,
            fmax=fmax,
            class_names=classes,
            channel_types=channel_types,
            channels=channels,
        )

# -----------------------------------------------------------------------------
# Subject count: 13 participants (paper) vs 14 recordings (repository)
# Investigation of 2026-10-10. Scripts, outputs and details:
#   src/utils/quick_tests/bnci2014_002_subject_count/ (01-06, FINDINGS.md)
#   results/bnci2014_002_subject_count/
#
# Conclusion (inference, not proof; only the authors can confirm,
# david.steyrl@tugraz.at): S14 is most likely a 14th person recorded after the
# source paper was written, not a second session of one of the 13. No evidence
# of a duplicated person among the 14 files, so LOSO over 14 subjects is
# defensible. Suggested wording for papers: "14 participants (the original
# description reports 13; the 14th recording was added to the public release)".
# The default `subjects` above is 1-14 (S14 included) since 2026-10-10.
#
# 1. Documents and timeline
#   - Source paper (it is the dataset's description PDF): Steyrl, Scherer,
#     Foerstner, Mueller-Putz, "Motor Imagery Brain-Computer Interfaces: Random
#     Forests vs Regularized LDA - Non-linear Beats Linear", Proc. 6th Int. BCI
#     Conference 2014, DOI 10.3217/978-3-85125-378-8-61. It says "The 13
#     participants were aged between 20 and 30 years, 8 naive to the task" and
#     "all 5 data-sets of the non-naive participants": 5 + 8 = 13 data sets,
#     one per person, at the time of writing.
#   - MOABB cites Scherer et al. 2015 (Soft Computing) for this dataset, which
#     is not the source paper. MOABB also has n_subjects=13 but
#     subjects=range(1, 15).
#   - The "detailed results" paper (Steyrl et al. 2016, Biomed Tech
#     61(1):77-86, DOI 10.1515/bmt-2014-0117) is closed access; its abstract
#     gives no participant count.
#   - The `__header__` of all 28 .mat files says they were exported on
#     2014-11-17 in a single loop (S01T..S14T, then S01E..S14E, ~9 s apart).
#     S14 was part of the original export, not added later.
#   - Wayback Machine, BNCI listing page: on 2014-11-25 (first capture) S14T and
#     S14E were already listed, with no participant count. By 2015-01-10 the
#     curators (the same Graz lab) had added "Participants 14", while keeping
#     the PDF that says 13.
#
# 2. File numbering follows the paper's grouping
#   - Reproduced the paper's simulated online BCI (15-band filter bank, CSP 3+3
#     per band, 1 s log band power, sLDA and RF, train on T, running classifier
#     on E) in 84 pipeline variants and matched its Table 1 (P1..P10) to files
#     with an optimal assignment.
#   - Modal file of each non-naive participant: P1->S01 (48/72 fine variants),
#     P2->S02 (56/72), P3->S03 (72/72), P4->S04 (57/72), P5->S05 (42/72). Index
#     equality in order cannot come from the matching itself (by chance about
#     1 in 240,000), so S01-S05 are the paper's 5 non-naive participants.
#   - With 8 naive participants that gives S06-S13 as the naive ones, and S14
#     sits outside the paper's grouping, appended at the end.
#   - P10 (the poorest naive participant) is not identifiable: S13 (49/72),
#     S14 (17/72), S10 (6/72), forcing any of them costs < 0.4 pp. So Table 1
#     cannot tell whether S14 was analysed in the paper.
#
# 3. Subject fingerprints
#   - Fingerprint: aperiodic-removed log-PSD (mu/beta peaks, 5-35 Hz) at
#     C3/Cz/C4, as small Laplacians and as front-back bipolars.
#   - Channel layout, inferred from the channel correlation matrix: EEG1-3 front
#     row, EEG4-12 central row with centres C3=EEG5, Cz=EEG8, C4=EEG11, EEG13-15
#     back row (each centre has 4 neighbours at 2.5 cm).
#   - Calibrated on Graz datasets with the same person recorded on different
#     days: BNCI2014_001 (9 x 2), BNCI2015_001 (12 x 2-3), BNCI2014_004 (9 x 5).
#     Cross-day re-identification: 97-100% rank-1. Lowest same-person cross-day
#     similarity: 0.51 (Laplacian, 29 pairs), 0.63 (bipolar, 119 pairs).
#   - S14 has a reproducible fingerprint (T vs E of its own session: 0.71
#     Laplacian, 0.80 bipolar), but its best match to any other file is 0.33
#     (Laplacian) and 0.55 (bipolar), below every same-person pair in the
#     calibration. S10 cannot be tested with the Laplacian (unreliable there),
#     but is excluded by the bipolar (S14-S10 = 0.41, S10 reliable at 0.73).
#   - Limitations: the calibration covers days to weeks only. The method can
#     exclude a match but not confirm one (S02-S07 reach 0.84 although the paper
#     lists them as different participants).
#   - Pitfall: centring fingerprints on the dataset mean makes all files without
#     SMR peaks (S10, S12, S13, S14) look alike. Use uncentred similarity.
#
# 4. Recording forensics
#   - All 28 files share the same acquisition chain (same 50 Hz notch, same
#     low-pass roll-off, DC removed, float64) and all 112 run class sequences
#     are distinct. No sign of a separate equipment batch for S14.
#   - Data quality note: S14E run 0 has a few very large transients (channel std
#     ~150-270 uV against ~10-17 uV elsewhere, but only ~2% of 1 s windows above
#     200 uV peak-to-peak).
# -----------------------------------------------------------------------------


if __name__ == '__main__':
    dataset = BNCIHorizon2014002()
    print(dataset)
    X, y = dataset.get_data()
    print(f'X shape: {X.shape}')
    print(f'Classes: {np.unique(y)}')
