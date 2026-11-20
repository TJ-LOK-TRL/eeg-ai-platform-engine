# src/experiments/motor_imagery/bci2a_cnn1d.py
from typing import Tuple, Optional
import numpy as np
from src.datasets.core.base_dataset import BaseDataset
from src.data.data_specs import DataSpecs
from src.experiments.base_experiment import BaseExperiment, ExperimentConfig
from src.datasets.motor_imagery.bci_comp_iv_2a import BCICompIV2a
from src.input_adapters.cnn1d_adapter import CNN1DAdapter
from src.models.core import IModel
from src.models.cnn1d_model import CNN1DModel, CNN1DHParams
from src.evaluation.evaluators import IntraSubjectFixedEvaluator
from src.evaluation.results import EvaluationResult
from src.models.wrappers.nn_wrapper import NNWrapper
from src.training.procedures import SingleRun
from src.training.callbacks import EarlyStoppingCallback, LoggerCallback
from src.training.trainer_config import TrainerConfig
from src.utils.setup_seed import set_global_seed
from src.evaluation.reporting import generate_report


class BCI2aCNN1DExperiment(BaseExperiment):
    """
    Result: TBD
    CNN1D on BCI Competition IV 2a — baseline.
    """

    @property
    def config(self) -> ExperimentConfig:
        return ExperimentConfig(
            name='bci2a_cnn1d',
            dataset='BCI Competition IV 2a (9 subjects, 4 classes)',
            model='CNN1D',
            preprocessing='None — raw EEG, tmin=-0.5, tmax=4.0-1/250',
            evaluation='intra-subject fixed split, test_ratio=0.2 (stratified)',
            notes='n_filters=64, kernel_size=25, n_layers=3, dropout=0.3, lr=1e-3, n_epochs=200, patience=50, seed=42',
        )

    def prepare_data(self) -> Tuple[BaseDataset, np.ndarray, np.ndarray, np.ndarray]:
        set_global_seed()
        dataset = BCICompIV2a(subject_ids=list(range(1, 10)), tmin=-0.5, tmax=4.0 - 1/250)
        X, y = dataset.get_data()
        return dataset, X, y, dataset.subject_ids_array

    def build_model(
        self,
        specs: Optional[DataSpecs] = None,
        hparams: Optional[CNN1DHParams] = None,
        trainer: Optional[TrainerConfig] = None,
    ) -> NNWrapper:
        hparams = hparams or CNN1DHParams()
        trainer = trainer or TrainerConfig(
            lr=1e-3,
            n_epochs=200,
            l2_scale=1.0,
            callbacks=[
                LoggerCallback(every_n_epochs=10),
                EarlyStoppingCallback(patience=50),
            ],
        )
        resolved_specs = specs or DataSpecs(n_channels=22, n_classes=4, n_times=1125)
        return NNWrapper(nn_model=CNN1DModel(resolved_specs, hparams), training=SingleRun(trainer))

    def run(self, model: IModel, dataset: BaseDataset, X: np.ndarray, y: np.ndarray, subject_ids: np.ndarray, test_ratio: float = 0.2) -> EvaluationResult:
        result = IntraSubjectFixedEvaluator(model=model, X=X, y=y, subject_ids=subject_ids, test_ratio=test_ratio).run()
        print(self)
        print(result)
        generate_report(result=result, dataset=dataset, model=model, preprocessing=self.config.preprocessing, output_dir='reports', notes=self.config.notes)
        return result

if __name__ == '__main__':
    experiment = BCI2aCNN1DExperiment()
    result = experiment.run_default()