from typing import Tuple, Optional

import numpy as np
from src.datasets.core.base_dataset import BaseDataset
from src.data.data_specs import DataSpecs
from src.experiments.base_experiment import BaseExperiment, ExperimentConfig
from src.datasets.motor_imagery.bci_comp_iv_2a import BCICompIV2a
from src.models.core.trainable import ITrainableModel
from src.models.riemannian_svm import RiemannianSVM
from src.evaluation.evaluators import IntraSubjectFixedEvaluator
from src.evaluation.results import EvaluationResult
from src.preprocessing.transforms.filtering import FilterBankTransform
from src.utils.setup_seed import set_global_seed
from src.evaluation.reporting import generate_report


class BCI2aRiemannianSVMExperiment(BaseExperiment):
    """
    Result: 75.8% ± 14.1%
    Subject scores: [85.0, 58.4, 90.2, 68.2, 61.3, 54.3, 90.8, 85.5, 88.4]
    """

    FILTER_BANDS = [(8,12),(12,16),(16,20),(20,24),(24,28),(28,32)]

    @property
    def config(self) -> ExperimentConfig:
        return ExperimentConfig(
            name='bci2a_riemannian_svm',
            dataset='BCI Competition IV 2a (9 subjects, 4 classes)',
            model='RiemannianSVM (filter bank 6 bands, OAS covariance, tangent space, SVM rbf)',
            preprocessing='FilterBankTransform (8-32Hz, 6 bands)',
            evaluation='intra-subject fixed split 80/20 (stratified)',
            notes='band_mode=True, tmin=0.5, tmax=3.5',
        )

    def prepare_data(self) -> Tuple[BaseDataset, np.ndarray, np.ndarray, np.ndarray]:
        set_global_seed()
        dataset = BCICompIV2a(
            subject_ids=list(range(1, 10)),
            tmin=0.5,
            tmax=3.5,
        )
        X, y = dataset.get_data()
        X = FilterBankTransform(
            bands=self.FILTER_BANDS,
            sfreq=dataset.sfreq,
        ).fit_transform(X)
        subject_ids = dataset.subject_ids_array
        return dataset, X, y, subject_ids

    def build_model(
        self,
        specs: Optional[DataSpecs] = None,
        hparams=None,
        trainer=None,
    ) -> RiemannianSVM:
        return RiemannianSVM(band_mode=True)

    def run(
        self,
        model: ITrainableModel,
        dataset: BaseDataset,
        X: np.ndarray,
        y: np.ndarray,
        subject_ids: np.ndarray,
        test_ratio: float = 0.2,
    ) -> EvaluationResult:
        result = IntraSubjectFixedEvaluator(
            model=model, X=X, y=y,
            subject_ids=subject_ids,
            test_ratio=test_ratio,
            validation_ratio=0.0,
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
    experiment = BCI2aRiemannianSVMExperiment()
    result = experiment.run_default()