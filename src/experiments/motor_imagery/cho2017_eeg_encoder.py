from typing import Tuple, Optional

import numpy as np
from src.datasets.core.base_dataset import BaseDataset
from src.data.data_specs import DataSpecs
from src.experiments.base_experiment import BaseExperiment, ExperimentConfig
from src.datasets.motor_imagery.cho2017 import Cho2017
from src.input_adapters.cnn2d_adapter import CNN2DAdapter
from src.models.core import IModel
from src.models.eeg_encoder import EEGEncoderHParams, EEGEncoderModel
from src.evaluation import IntraSubjectFixedEvaluator
from src.evaluation.results import EvaluationResult
from src.evaluation.reporting import generate_report
from src.models.wrappers.nn_wrapper import NNWrapper
from src.training.procedures import SingleRun
from src.training.callbacks import EarlyStoppingCallback, LoggerCallback
from src.training.trainer_config import TrainerConfig
from src.utils.setup_seed import set_global_seed


class Cho2017EEGEncoderExperiment_9subjects(BaseExperiment):
    """
    Result: 69.3% ± 17.3% (intra-subject, 9 subjects, 2 classes)
    Subject scores: [90.0, 37.5, 87.5, 90.0, 75.0, 70.0, 56.2, 52.5, 64.6]

    EEGEncoder on Cho2017 (GigaDB) — 2 class MI (left/right hand).
    No EOG removal applied.
    Only 9 of 52 subjects tested.
    """

    @property
    def config(self) -> ExperimentConfig:
        return ExperimentConfig(
            name='cho2017_eeg_encoder',
            dataset='Cho2017 GigaDB (9/52 subjects, 2 classes: left/right hand)',
            model='EEGEncoder (ConvBlock + 5x DSTS: TCN + LLaMA transformer)',
            preprocessing='None — no EOG removal (Cho2017 has no EOG channels)',
            evaluation='intra-subject fixed split, test_ratio=0.2 (stratified)',
            notes=(
                'n_channels=64, n_classes=2, n_epochs=200, eegn_kern_size=65, '
                'tmin=0.0, tmax=3.0, resample=250Hz, '
                'EarlyStoppingCallback(patience=50), seed=42. '
                'Only 9 subjects tested — full 52 subjects pending.'
            ),
        )

    def prepare_data(self) -> Tuple[BaseDataset, np.ndarray, np.ndarray, np.ndarray]:
        set_global_seed()
        dataset = Cho2017(
            subject_ids=list(range(1, 10)),
            tmin=0.0,
            tmax=3.0,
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
        resolved_specs = specs or DataSpecs(n_channels=64, n_classes=2, n_times=750)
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
    experiment = Cho2017EEGEncoderExperiment_9subjects()
    result = experiment.run_default()