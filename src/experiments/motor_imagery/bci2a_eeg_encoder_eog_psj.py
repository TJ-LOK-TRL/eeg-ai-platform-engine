# src/experiments/motor_imagery/bci2a_eeg_encoder_eog_psj.py
"""
Experiment: EEGEncoder + EOG removal — Glorot baseline vs PSJ initialisation.

Baseline (Glorot): replicates BCI2aEEGEncoderEOGExperiment → expected ~85%
PSJ:               same model + PSJHead + PSJ init → does it improve on 85%?

Key details:
  - EOG regression removal (channels 22,23,24) fit on full dataset
  - tmin=-0.5, tmax=4.0 (1125 samples @ 250Hz)
  - 22 EEG channels after EOG removal
  - PSJHead probe_input=(1,1,22,1125) — matches EEGEncoder input shape
  - n_neurons=32 for PSJHead fc1 (same as EEGNet experiment)
  - psj_fc1_amp=0.3799 (professor's value)

Run:
    python -m src.experiments.motor_imagery.bci2a_eeg_encoder_psj --mode baseline
    python -m src.experiments.motor_imagery.bci2a_eeg_encoder_psj --mode psj
    python -m src.experiments.motor_imagery.bci2a_eeg_encoder_psj --mode both
"""

from __future__ import annotations

import argparse
from typing import Optional, Tuple

import numpy as np
import torch

from src.datasets.core.base_dataset import BaseDataset
from src.data.data_specs import DataSpecs
from src.datasets.motor_imagery.bci_comp_iv_2a import BCICompIV2a
from src.evaluation.reporting import generate_report
from src.evaluation.results import EvaluationResult
from src.evaluation.evaluators import IntraSubjectFixedEvaluator
from src.experiments.base_experiment import BaseExperiment, ExperimentConfig
from src.input_adapters.cnn2d_adapter import CNN2DAdapter
from src.models.eeg_encoder import EEGEncoderHParams, EEGEncoderModel
from src.models.wrappers.nn_wrapper import NNWrapper
from src.training.procedures import SingleRun
from src.models.wrappers.psj.psj_wrapper import PSJWrapper
from src.models.wrappers.psj.eeg_encoder_psj_wrapper import EEGEncoderPSJWrapper
from src.preprocessing.transforms.artifacts import RegressionRemover
from src.training.callbacks import EarlyStoppingCallback, LoggerCallback
from src.training.trainer_config import TrainerConfig
from src.utils.setup_seed import set_global_seed


# ── Constants ─────────────────────────────────────────────────────────────────

EOG_INDICES = [22, 23, 24]

ENCODER_HPARAMS = EEGEncoderHParams(eegn_kern_size=64)

ENCODER_TRAINER = TrainerConfig(
    lr=1e-3,
    n_epochs=200,
    loss_scale=2.0,
    l2_scale=2.0,
    label_smoothing=0.2,
    grad_clip=0.0,
    callbacks=[
        LoggerCallback(every_n_epochs=10),
        EarlyStoppingCallback(patience=50),
    ],
)

PSJ_FC1_AMP = 0.001   # calibrated for EEGEncoder (zscore features, std~1.0 vs EEGNet std~0.006)
N_NEURONS   = 32
# probe_input matches EEGEncoder input after CNN2DAdapter: (batch, 1, 22, 1125)
PROBE_INPUT = torch.zeros(1, 1, 22, 1125)


# ── Shared helpers ────────────────────────────────────────────────────────────

def _prepare_data() -> Tuple[BaseDataset, np.ndarray, np.ndarray, np.ndarray]:
    set_global_seed()
    dataset = BCICompIV2a(
        subject_ids=list(range(1, 10)),
        tmin=-0.5,
        tmax=4.0 - 1/250,
        include_eog=True,
    )
    X, y = dataset.get_data()
    subject_ids = dataset.subject_ids_array

    remover = RegressionRemover(
        artifact_channel_indices=EOG_INDICES,
        artifact_type='eog',
    )
    X = remover.fit_transform(X)
    return dataset, X, y, subject_ids

def _build_base(specs: DataSpecs) -> NNWrapper:
    return NNWrapper(
        nn_model=EEGEncoderModel(specs, ENCODER_HPARAMS),
        training=SingleRun(ENCODER_TRAINER),
    )


# ── Experiments ───────────────────────────────────────────────────────────────

class BCI2aEEGEncoderPSJBaselineExperiment(BaseExperiment):
    """
    EEGEncoder + EOG removal + PSJHead structure + Glorot init.
    Replicates BCI2aEEGEncoderEOGExperiment (~85%) with PSJHead structure
    for fair comparison with PSJ experiment.
    """

    @property
    def config(self) -> ExperimentConfig:
        return ExperimentConfig(
            name='bci2a_eeg_encoder_psj_baseline',
            dataset='BCI Competition IV 2a (9 subjects, 4 classes)',
            model='EEGEncoder + Glorot init (baseline, no PSJHead)',
            preprocessing='EOG regression removal (channels 22,23,24)',
            evaluation='intra-subject fixed split, test_ratio=0.2',
            notes=(
                'tmin=-0.5, tmax=4.0 (1125 samples). EOG removal fit on full dataset. '
                'Plain EEGEncoder, no PSJHead. '
                'lr=1e-3, loss_scale=2.0, l2_scale=2.0, label_smoothing=0.2, patience=50.'
            ),
        )

    def prepare_data(self):
        return _prepare_data()

    def build_model(self, specs=None, **kwargs) -> NNWrapper:
        resolved = specs or DataSpecs(n_channels=22, n_classes=4, n_times=1125)
        return _build_base(resolved)

    def run(self, model, dataset, X, y, subject_ids, test_ratio=0.2) -> EvaluationResult:
        result = IntraSubjectFixedEvaluator(
            model=model, X=X, y=y, subject_ids=subject_ids, test_ratio=test_ratio,
        ).run()
        print(self)
        print(result)
        generate_report(result=result, dataset=dataset, model=model,
                        preprocessing=self.config.preprocessing,
                        output_dir='reports', notes=self.config.notes)
        return result


class BCI2aEEGEncoderPSJExperiment(BaseExperiment):
    """
    EEGEncoder + EOG removal + PSJHead + PSJ init.
    Does PSJ improve on the 85% baseline?
    """

    def __init__(self, psj_fc1_amp: float = PSJ_FC1_AMP):
        self.psj_fc1_amp = psj_fc1_amp

    @property
    def config(self) -> ExperimentConfig:
        return ExperimentConfig(
            name='bci2a_eeg_encoder_psj',
            dataset='BCI Competition IV 2a (9 subjects, 4 classes)',
            model='EEGEncoder + PSJ on dense_layers (no PSJHead)',
            preprocessing='EOG regression removal (channels 22,23,24)',
            evaluation='intra-subject fixed split, test_ratio=0.2',
            notes=(
                f'tmin=-0.5, tmax=4.0 (1125 samples). EOG removal fit on full dataset. '
                f'PSJ directly on dense_layers (no PSJHead). psj_fc1_amp={self.psj_fc1_amp}. '
                f'lr=1e-3, loss_scale=2.0, l2_scale=2.0, label_smoothing=0.2, patience=50.'
            ),
        )

    def prepare_data(self):
        return _prepare_data()

    def build_model(self, specs=None, **kwargs) -> EEGEncoderPSJWrapper:
        resolved = specs or DataSpecs(n_channels=22, n_classes=4, n_times=1125)
        return EEGEncoderPSJWrapper(
            model=_build_base(resolved),
            psj_fc1_amp=self.psj_fc1_amp,
            feature_norm='zscore',
            verbose=True,
        )

    def run(self, model, dataset, X, y, subject_ids, test_ratio=0.2) -> EvaluationResult:
        result = IntraSubjectFixedEvaluator(
            model=model, X=X, y=y, subject_ids=subject_ids, test_ratio=test_ratio,
        ).run()
        print(self)
        print(result)
        generate_report(result=result, dataset=dataset, model=model,
                        preprocessing=self.config.preprocessing,
                        output_dir='reports', notes=self.config.notes)
        return result


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode',        choices=['baseline', 'psj', 'both'], default='both')
    parser.add_argument('--psj_fc1_amp', type=float, default=PSJ_FC1_AMP)
    args = parser.parse_args()

    if args.mode in ('baseline', 'both'):
        print('\n' + '='*60)
        print('BASELINE: EEGEncoder + EOG + Glorot init (no PSJHead)')
        print('='*60)
        result_baseline = BCI2aEEGEncoderPSJBaselineExperiment().run_default()

    if args.mode in ('psj', 'both'):
        print('\n' + '='*60)
        print(f'PSJ: EEGEncoder + EOG + PSJ on dense_layers (amp={args.psj_fc1_amp})')
        print('='*60)
        result_psj = BCI2aEEGEncoderPSJExperiment(args.psj_fc1_amp).run_default()

    if args.mode == 'both':
        print('\n' + '='*60)
        print('COMPARISON')
        print('='*60)
        print(f'Glorot : {result_baseline.accuracy_mean:.3f} ± {result_baseline.accuracy_std:.3f}')
        print(f'PSJ    : {result_psj.accuracy_mean:.3f} ± {result_psj.accuracy_std:.3f}')
        delta = result_psj.accuracy_mean - result_baseline.accuracy_mean
        print(f'Delta  : {delta:+.3f}')
        print(f'Baseline target: ~0.850 (BCI2aEEGEncoderEOGExperiment)')