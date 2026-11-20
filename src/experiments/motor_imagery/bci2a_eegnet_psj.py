# src/experiments/motor_imagery/bci2a_eegnet_psj.py
"""
Experiment: EEGNet Glorot baseline vs PSJ initialisation on BCI-IV-2a.

Both experiments use the SAME model structure (--use_head 1):
    backbone → pre_fc1_bn → fc1 → fc1_bn → classifier

Professor's command:
    --backbones eegnet --subjects 1,2,3 --seeds 1
    --init_methods PSJ,glorot_uniform --use_head 1
    --psj_fc1_amp 0.3799 --optimizer adamw
    --pre_fc1_norm batchnorm_featurewise

Professor's results (seed=1, subjects 1,2,3):
    PSJ          : 0.652  (0.776, 0.293, 0.888)
    glorot_uniform: 0.615  (0.741, 0.250, 0.853)
    Delta: +0.037

Run:
    python -m src.experiments.motor_imagery.bci2a_eegnet_psj --mode both --subjects 1,2,3 --seed 1
"""

from __future__ import annotations

import argparse
from typing import Optional

import numpy as np

from src.data.data_specs import DataSpecs
from src.datasets.motor_imagery.bci_comp_iv_2a import BCICompIV2a
from src.evaluation.reporting import generate_report
from src.evaluation.results import EvaluationResult
from src.evaluation.evaluators import IntraSubjectFixedEvaluator
from src.experiments.base_experiment import BaseExperiment, ExperimentConfig
from src.input_adapters.cnn2d_adapter import CNN2DAdapter
from src.models.eegnet_model import EEGNetHParams, EEGNetModel
from src.models.wrappers.nn_wrapper import NNWrapper
from src.training.procedures import SingleRun
from src.models.wrappers.psj.psj_wrapper import PSJWrapper
from src.training.callbacks import EarlyStoppingCallback, LoggerCallback
from src.training.trainer_config import TrainerConfig
from src.utils.setup_seed import set_global_seed


# ── Hyperparameters — professor's BEST_PARAMS ────────────────────────────────
# F2=16 independently of D → feat_dim=368, matching professor's architecture
# depthwise_kern=32, pool1=4, pool2=8 → faithful to professor's EEGNet standalone

PROFESSOR_HPARAMS = EEGNetHParams(
    F1=16, D=4, F2=16,
    kern_length=96, depthwise_kern=32,
    pool1=4, pool2=8,
    dropout=0.585,
)

PROFESSOR_TRAINER = TrainerConfig(
    lr=0.001334,
    weight_decay=0.0001086,
    n_epochs=180,
    batch_size=64,
    loss_scale=1.0,
    l2_scale=0.0,
    label_smoothing=0.0,
    grad_clip=0.0,
    optimizer='adamw',
    callbacks=[
        LoggerCallback(every_n_epochs=20),
        EarlyStoppingCallback(patience=50),
    ],
)

PSJ_FC1_AMP = 0.3799
N_NEURONS   = 32


# ── GlorotWithPSJHeadWrapper ──────────────────────────────────────────────────

class GlorotWithPSJHeadWrapper(PSJWrapper):
    """
    Same PSJHead structure as PSJWrapper but skips PSJ weight computation.
    Weights stay Glorot — matches professor's glorot_uniform with --use_head 1.
    """

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        **kwargs,
    ) -> None:
        self._fitted_model = self._base_model.clone()
        self._fitted_model._label_encoder.fit(y)
        n_classes = len(self._fitted_model._label_encoder.classes_)
        self._ensure_psj_head(self._fitted_model, n_classes)
        if self.verbose:
            print('[Glorot] PSJHead injected — weights stay Glorot.')
        self._fitted_model.fit(X, y, X_val=X_val, y_val=y_val)
        self.is_fitted = True

    def clone(self) -> 'GlorotWithPSJHeadWrapper':
        return GlorotWithPSJHeadWrapper(
            model=self._base_model.clone(),
            n_neurons=self.n_neurons,
            verbose=self.verbose,
        )

    @property
    def name(self) -> str:
        base = (self._fitted_model or self._base_model).name
        return f'Glorot({base})'


# ── Shared helpers ────────────────────────────────────────────────────────────

def _prepare_data(subjects: list[int], seed: int):
    set_global_seed(seed)
    dataset = BCICompIV2a(subject_ids=subjects, tmin=0.5, tmax=3.5)
    X, y    = dataset.get_data()
    return dataset, X, y, dataset.subject_ids_array

def _build_base(specs: DataSpecs) -> NNWrapper:
    return NNWrapper(
        nn_model=EEGNetModel(specs, PROFESSOR_HPARAMS),
        training=SingleRun(PROFESSOR_TRAINER),
    )


# ── Experiments ───────────────────────────────────────────────────────────────

class BCI2aEEGNetBaselineExperiment(BaseExperiment):
    """EEGNet (feat_dim=368) + PSJHead + Glorot init. Expected ~0.615."""

    def __init__(self, subjects: list[int] = None, seed: int = 1):
        self.subjects = subjects or list(range(1, 4))
        self.seed     = seed

    @property
    def config(self) -> ExperimentConfig:
        return ExperimentConfig(
            name='bci2a_eegnet_baseline',
            dataset='BCI Competition IV 2a',
            model='EEGNet (F1=16,D=4,F2=16) + PSJHead, Glorot init',
            preprocessing='None — raw EEG, tmin=0.5, tmax=3.5',
            evaluation='intra-subject fixed split, test_ratio=0.2',
            notes=f'Subjects={self.subjects}, seed={self.seed}. feat_dim=368.',
        )

    def prepare_data(self):
        return _prepare_data(self.subjects, self.seed)

    def build_model(self, specs=None, **kwargs) -> GlorotWithPSJHeadWrapper:
        resolved = specs or DataSpecs(n_channels=22, n_classes=4, n_times=751)
        return GlorotWithPSJHeadWrapper(
            model=_build_base(resolved),
            n_neurons=N_NEURONS,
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


class BCI2aEEGNetPSJExperiment(BaseExperiment):
    """EEGNet (feat_dim=368) + PSJHead + PSJ init. Expected ~0.652."""

    def __init__(self, psj_fc1_amp: float = PSJ_FC1_AMP, subjects=None, seed: int = 1):
        self.psj_fc1_amp = psj_fc1_amp
        self.subjects    = subjects or list(range(1, 4))
        self.seed        = seed

    @property
    def config(self) -> ExperimentConfig:
        return ExperimentConfig(
            name='bci2a_eegnet_psj',
            dataset='BCI Competition IV 2a',
            model='EEGNet (F1=16,D=4,F2=16) + PSJHead + PSJ init',
            preprocessing='None — raw EEG, tmin=0.5, tmax=3.5',
            evaluation='intra-subject fixed split, test_ratio=0.2',
            notes=(
                f'Subjects={self.subjects}, seed={self.seed}. feat_dim=368. '
                f'PSJ on raw features. '
                f'psj_fc1_amp={self.psj_fc1_amp}, n_neurons={N_NEURONS}.'
            ),
        )

    def prepare_data(self):
        return _prepare_data(self.subjects, self.seed)

    def build_model(self, specs=None, **kwargs) -> PSJWrapper:
        resolved = specs or DataSpecs(n_channels=22, n_classes=4, n_times=751)
        return PSJWrapper(
            model=_build_base(resolved),
            n_neurons=N_NEURONS,
            psj_fc1_amp=self.psj_fc1_amp,
            feature_norm='none',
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
    parser.add_argument('--subjects',    type=str,   default='1,2,3')
    parser.add_argument('--seed',        type=int,   default=1)
    args = parser.parse_args()

    subjects = [int(s) for s in args.subjects.split(',')]

    if args.mode in ('baseline', 'both'):
        print('\n' + '='*60)
        print('BASELINE: EEGNet + PSJHead + Glorot init')
        print('='*60)
        result_baseline = BCI2aEEGNetBaselineExperiment(
            subjects=subjects, seed=args.seed
        ).run_default()

    if args.mode in ('psj', 'both'):
        print('\n' + '='*60)
        print(f'PSJ: EEGNet + PSJHead + PSJ init (amp={args.psj_fc1_amp})')
        print('='*60)
        result_psj = BCI2aEEGNetPSJExperiment(
            psj_fc1_amp=args.psj_fc1_amp, subjects=subjects, seed=args.seed
        ).run_default()

    if args.mode == 'both':
        print('\n' + '='*60)
        print('COMPARISON')
        print('='*60)
        print(f'Glorot : {result_baseline.accuracy_mean:.3f} ± {result_baseline.accuracy_std:.3f}')
        print(f'PSJ    : {result_psj.accuracy_mean:.3f} ± {result_psj.accuracy_std:.3f}')
        delta = result_psj.accuracy_mean - result_baseline.accuracy_mean
        print(f'Delta  : {delta:+.3f}')
        print(f'Professor: Glorot 0.615 | PSJ 0.652 (delta +0.037)')
        print(f'         Subjects: Glorot (0.741,0.250,0.853) | PSJ (0.776,0.293,0.888)')