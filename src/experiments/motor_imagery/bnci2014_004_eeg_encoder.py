from typing import Tuple, Optional

import numpy as np
from src.datasets.core.base_dataset import BaseDataset
from src.data.data_specs import DataSpecs
from src.experiments.base_experiment import BaseExperiment, ExperimentConfig
from src.datasets.motor_imagery import BNCI2014004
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


class BNCI2014004EEGEncoderExperiment(BaseExperiment):
    """
    Result: 81.0% ± 11.8% (intra-subject, 9 subjects, 2 classes, NO EOG removal)
    Subject scores: [81.2, 66.9, 55.6, 97.3, 87.8, 86.1, 80.6, 84.9, 88.2]

    EEGEncoder on BNCI2014_004 — 2 class MI (left/right hand), no EOG removal.
    Only 3 EEG channels (C3, Cz, C4) — central channels, low EOG contamination.
    """

    @property
    def config(self) -> ExperimentConfig:
        return ExperimentConfig(
            name='bnci2014_004_eeg_encoder',
            dataset='BNCI2014_004 (9 subjects, 2 classes: left/right hand)',
            model='EEGEncoder (ConvBlock + 5x DSTS: TCN + LLaMA transformer)',
            preprocessing='None — no EOG removal',
            evaluation='intra-subject fixed split, test_ratio=0.2 (stratified)',
            notes=(
                'n_channels=3, n_classes=2, n_epochs=200, eegn_kern_size=65, '
                'tmin=-0.5, tmax=4.5-1/250, resample=250Hz, '
                'EarlyStoppingCallback(patience=50), seed=42.'
            ),
        )

    def prepare_data(self) -> Tuple[BaseDataset, np.ndarray, np.ndarray, np.ndarray]:
        set_global_seed()
        dataset = BNCI2014004(
            subject_ids=list(range(1, 10)),
            tmin=-0.5,
            tmax=4.5 - 1/250,
            include_eog=False,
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
        hparams = hparams or EEGEncoderHParams(eegn_kern_size=65)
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
        resolved_specs = specs or DataSpecs(n_channels=3, n_classes=2, n_times=1250)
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
    experiment = BNCI2014004EEGEncoderExperiment()
    result = experiment.run_default()