from typing import Tuple, Optional

import numpy as np
from src.datasets.core.base_dataset import BaseDataset
from src.data.data_specs import DataSpecs
from src.experiments.base_experiment import BaseExperiment, ExperimentConfig
from src.datasets.motor_imagery.bci_comp_iv_2a import BCICompIV2a
from src.input_adapters.cnn2d_adapter import CNN2DAdapter
from src.models.core import IModel
from src.models.shallow_convnet import ShallowConvNet, ShallowConvNetHParams
from src.evaluation.evaluators import IntraSubjectFixedEvaluator
from src.evaluation.results import EvaluationResult
from src.models.wrappers.nn_wrapper import NNWrapper
from src.training.procedures import SingleRun
from src.preprocessing.transforms.artifacts import RegressionRemover
from src.training.callbacks import EarlyStoppingCallback, LoggerCallback
from src.training.trainer_config import TrainerConfig
from src.utils.setup_seed import set_global_seed
from src.evaluation.reporting import generate_report


class BCI2aShallowConvNetEOGExperiment(BaseExperiment):
    """
    Result: TBD
    ShallowConvNet on BCI Competition IV 2a with EOG regression removal.

    Comparison:
    - EEGEncoder no EOG:    76.1%
    - EEGEncoder + EOG:     85.0%
    - ShallowConvNet + EOG: TBD  ← this experiment
    """

    EOG_INDICES = [22, 23, 24]

    @property
    def config(self) -> ExperimentConfig:
        return ExperimentConfig(
            name='bci2a_shallow_convnet_eog_regression',
            dataset='BCI Competition IV 2a (9 subjects, 4 classes)',
            model='ShallowConvNet',
            preprocessing='EOG regression removal (channels 22,23,24) — fit on full dataset',
            evaluation='intra-subject fixed split, test_ratio=0.2 (stratified)',
            notes=(
                'tmin=-0.5, tmax=4.0-1/250 (1125 samples), '
                'include_eog=True, RegressionRemover fit on full X (data leakage caveat), '
                'EarlyStoppingCallback(patience=50), seed=42'
            ),
        )

    def prepare_data(self) -> Tuple[BaseDataset, np.ndarray, np.ndarray, np.ndarray]:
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
            artifact_channel_indices=self.EOG_INDICES,
            artifact_type='eog',
        )
        X = remover.fit_transform(X)
        return dataset, X, y, subject_ids

    def build_model(
        self,
        specs: Optional[DataSpecs] = None,
        hparams: Optional[ShallowConvNetHParams] = None,
        trainer: Optional[TrainerConfig] = None,
    ) -> NNWrapper:
        hparams = hparams or ShallowConvNetHParams(dropout=0.5)
        trainer = trainer or TrainerConfig(
            n_epochs=200,
            grad_clip=0.0,
            callbacks=[
                LoggerCallback(every_n_epochs=10),
                EarlyStoppingCallback(patience=50),
            ],
        )
        resolved_specs = specs or DataSpecs(n_channels=22, n_classes=4, n_times=1125)
        return NNWrapper(nn_model=ShallowConvNet(resolved_specs, hparams), training=SingleRun(trainer))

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
    experiment = BCI2aShallowConvNetEOGExperiment()
    result = experiment.run_default()