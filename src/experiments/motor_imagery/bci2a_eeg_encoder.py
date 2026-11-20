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
from src.evaluation.reporting import generate_report
from src.models.wrappers.nn_wrapper import NNWrapper
from src.training.procedures import SingleRun
from src.training.callbacks import EarlyStoppingCallback, LoggerCallback
from src.training.trainer_config import TrainerConfig
from src.utils.setup_seed import set_global_seed


class BCI2aEEGEncoderExperiment(BaseExperiment):
    """
    Result: 76.1% ± 13.6%
    Subject scores: [85.3, 67.2, 93.1, 61.2, 56.9, 60.3, 89.7, 82.8, 87.9]

    Confirmed reproducible with global seed=42.
    """

    @property
    def config(self) -> ExperimentConfig:
        return ExperimentConfig(
            name='bci2a_eeg_encoder',
            dataset='BCI Competition IV 2a (9 subjects, 4 classes)',
            model='EEGEncoder (ConvBlock + 5x DSTS: TCN + LLaMA transformer)',
            preprocessing='None — raw EEG, tmin=-0.5, tmax=4.0-1/250',
            evaluation='intra-subject fixed split, test_ratio=0.2 (stratified)',
            notes=(
                'l2_scale=2.0, label_smoothing=0.2, lr=1e-3, '
                'batch_size=64, n_epochs=200, eegn_kern_size=64, '
                'EarlyStoppingCallback(patience=50), '
                'val split 20% of train, best weights restored after ES or end of training'
            ),
        )

    def prepare_data(self) -> Tuple[BaseDataset, np.ndarray, np.ndarray, np.ndarray]:
        set_global_seed()
        dataset = BCICompIV2a(
            subject_ids=list(range(1, 10)),
            tmin=-0.5,
            tmax=4.0 - 1/250,
        )
        X, y = dataset.get_data()
        subject_ids = dataset.subject_ids_array
        return dataset, X, y, subject_ids

    def build_model(
        self,
        specs: Optional[DataSpecs] = None,
        hparams: Optional[EEGEncoderHParams] = None,
        trainer: Optional[TrainerConfig] = None,
    ) -> NNWrapper:
        hparams = hparams or EEGEncoderHParams(
            eegn_kern_size=64,
        )
        trainer = trainer or TrainerConfig(
            lr=1e-3,
            n_epochs=200,
            loss_scale=2.0,
            l2_scale=2.0,
            label_smoothing=0.2,
            callbacks=[
                LoggerCallback(every_n_epochs=10),
                EarlyStoppingCallback(patience=50),
            ],
        )
        resolved_specs = specs or DataSpecs(n_channels=22, n_classes=4, n_times=1125)
        return NNWrapper(nn_model=EEGEncoderModel(resolved_specs, hparams), training=SingleRun(trainer))

    def run(
        self,
        model: IModel,
        dataset: BaseDataset,
        X: np.ndarray,
        y: np.ndarray,
        subject_ids: np.ndarray,
        test_ratio: float = 0.2,
    ) -> EvaluationResult:
        result = IntraSubjectFixedEvaluator(
            model=model,
            X=X,
            y=y,
            subject_ids=subject_ids,
            test_ratio=test_ratio,
        ).run()
        print(self)
        print(result)
        generate_report(
            result=result,
            dataset=dataset,
            model=model,
            preprocessing=self.config.preprocessing,
            output_dir='reports',
            notes=self.config.notes,
        )
        return result


if __name__ == '__main__':
    experiment = BCI2aEEGEncoderExperiment()
    result = experiment.run_default()