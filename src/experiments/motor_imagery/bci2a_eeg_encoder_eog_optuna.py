# src/experiments/motor_imagery/bci2a_eeg_encoder_eog.py
from typing import Tuple, Optional

import numpy as np
from src.datasets.core.base_dataset import BaseDataset
from src.data.data_specs import DataSpecs
from src.experiments.base_experiment import BaseExperiment, ExperimentConfig
from src.datasets.motor_imagery.bci_comp_iv_2a import BCICompIV2a
from src.input_adapters.cnn2d_adapter import CNN2DAdapter
from src.models.core import IModel
from src.models.eeg_encoder import EEGEncoderHParams, EEGEncoderModel
from src.evaluation.evaluators import IntraSubjectFixedEvaluator
from src.evaluation.results import EvaluationResult
from src.models.wrappers.nn_wrapper import NNWrapper
from src.training.procedures import SingleRun
from src.preprocessing.transforms.artifacts import RegressionRemover
from src.training.callbacks import EarlyStoppingCallback, LoggerCallback
from src.training.trainer_config import TrainerConfig
from src.utils.setup_seed import set_global_seed
from src.evaluation.reporting import generate_report


class BCI2aEEGEncoderEOGExperimentOptuna(BaseExperiment):
    """
    Result: 85% ± 11.4%
    Subject scores: [88.8, 69.0, 93.1, 72.4, 92.2, 66.4, 94.8, 96.6, 91.4]

    Key findings:
    - EOG regression removal + wider time window (1125 samples) gives +9% over baseline
    - Without EOG removal but same time window: 76.1% (confirmed)
    - EOG removal alone accounts for the full improvement
    - Subjects 2 and 6 remain the most difficult

    Comparison:
    - EEGEncoder no EOG (tmin=-0.5):  76.1%
    - EEGEncoder + EOG removal:       85.0%  ← this experiment
    - RiemannianSVM no EOG:           75.8%
    - This same paper reported:       86.0%
    """

    EOG_INDICES = [22, 23, 24]

    @property
    def config(self) -> ExperimentConfig:
        return ExperimentConfig(
            name='bci2a_eeg_encoder_eog_regression_optuna',
            dataset='BCI Competition IV 2a (9 subjects, 4 classes)',
            model='EEGEncoder (ConvBlock + 5x DSTS: TCN + LLaMA transformer)',
            preprocessing='EOG regression removal (channels 22,23,24) — fit on full dataset',
            evaluation='intra-subject fixed split, test_ratio=0.1 (stratified)',
            notes=(
                'tmin=-0.5, tmax=4.0-1/250 (1125 samples), '
                'include_eog=True, RegressionRemover fit on full X (data leakage caveat), '
                'l2_scale=2.0, label_smoothing=0.2, lr=1e-3, '
                'batch_size=64, n_epochs=200, eegn_kern_size=64, '
                'EarlyStoppingCallback(patience=50), seed=42'
            ),
        )

    def prepare_data(self) -> Tuple[BaseDataset, np.ndarray, np.ndarray, np.ndarray]:
        set_global_seed()
        dataset = BCICompIV2a(
            tmin=-0.5,
            tmax=4.0 - 1/250,
            channel_types=['eeg', 'eog'],
            sessions=['0train', '1test'],
        )
        X, y = dataset.get_data()
        subject_ids = dataset.subjects_per_trial
        return dataset, X, y, subject_ids

    def per_subject_preprocessor(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val:   Optional[np.ndarray],
        y_val:   Optional[np.ndarray],
        X_test:  np.ndarray,
        y_test:  np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray], np.ndarray, np.ndarray]:
        remover = RegressionRemover(
            artifact_channel_indices=self.EOG_INDICES,
            artifact_type='eog',
        )
        X_train = remover.fit_transform(X_train)
        X_val   = remover.transform(X_val) if X_val is not None else None
        X_test  = remover.transform(X_test)
        return X_train, y_train, X_val, y_val, X_test, y_test

    def build_model(
        self,
        specs: Optional[DataSpecs] = None,
        hparams: Optional[EEGEncoderHParams] = None,
        trainer: Optional[TrainerConfig] = None,
    ) -> NNWrapper:
        hparams = hparams or EEGEncoderHParams(
            eegn_kern_size=49,
            eegn_dropout=0.4812661919286881,
        )
        trainer = trainer or TrainerConfig(
            lr=0.003577260607012756,
            n_epochs=200,
            loss_scale=1.3438580504328197,
            l2_scale=1.7617774663881525,
            label_smoothing=0.2,
            grad_clip=0.0,
            scheduler='cosine',
            callbacks=[
                LoggerCallback(every_n_epochs=10),
                EarlyStoppingCallback(patience=50),
            ],
        )
        resolved_specs = DataSpecs(n_channels=22, n_classes=4, n_times=1125, sfreq=250)
        return NNWrapper(nn_model=EEGEncoderModel(resolved_specs, hparams), training=SingleRun(trainer))

    def run(
        self,
        model: IModel,
        dataset: BaseDataset,
        X: np.ndarray,
        y: np.ndarray,
        subjects_per_trial: np.ndarray,
        test_ratio: float = 0.2,
    ) -> EvaluationResult:
        result = IntraSubjectFixedEvaluator(
            model=model,
            X=X,
            y=y,
            subject_ids=subjects_per_trial,
            test_ratio=test_ratio,
            split_preprocessor=self.per_subject_preprocessor
        ).run()
        print(self)
        print(result)

        generate_report(
            study_name=self.config.name,
            result=result,
            dataset=dataset,
            model=model,
            preprocessing=self.config.preprocessing,
            output_dir='reports',
            notes=self.config.notes,
        )

        return result

if __name__ == '__main__':
    experiment = BCI2aEEGEncoderEOGExperimentOptuna()
    result = experiment.run_default(test_ratio=0.1)