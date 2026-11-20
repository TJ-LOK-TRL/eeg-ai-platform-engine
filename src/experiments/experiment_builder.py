# src/experiments/generic_experiment.py
import numpy as np
from typing import Optional, Callable
from src.datasets.core.base_dataset import BaseDataset
from src.models.core import IModel
from src.evaluation import IntraSubjectFixedEvaluator
from src.evaluation.results import EvaluationResult
from src.utils.setup_seed import set_global_seed


class ExperimentBuilder:
    """
    Generic experiment — accepts any dataset + model combination.

    Data flow:
        load()       → carrega dados brutos do disco (feito uma vez)
        preprocess() → aplica transforms (pode variar por trial no Optuna)
        run()        → treina e avalia
    """

    def __init__(
        self,
        dataset: BaseDataset,
        model: Optional[IModel] = None,
        test_ratio: float = 0.2,
        validation_ratio: float = 0.2,
        save_dir: Optional[str] = None,
        preprocessor: Optional[Callable] = None,
    ):
        self.dataset = dataset
        self.model = model
        self.test_ratio = test_ratio
        self.validation_ratio = validation_ratio
        self.save_dir = save_dir
        self.preprocessor = preprocessor  # opcional - fn(X, y) → (X, y)

        # Raw data cache— filled by load()
        self._X_raw: Optional[np.ndarray] = None
        self._y_raw: Optional[np.ndarray] = None
        self._subject_ids: Optional[np.ndarray] = None

    def load(self) -> 'ExperimentBuilder':
        """
        Load raw data from disk — call once before Optuna loop.
        Returns self for chaining.
        """
        set_global_seed()
        self._X_raw, self._y_raw = self.dataset.get_data()
        self._subject_ids = self.dataset.subjects_per_trial
        return self

    def preprocess(
        self,
        preprocessor: Optional[Callable] = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Apply preprocessing to raw data.
        Uses self.preprocessor by default, or override per-trial.

        preprocessor: fn(X, y) → (X, y) or fn(X) → X
        """
        if self._X_raw is None:
            self.load()

        X = self._X_raw.copy()
        y = self._y_raw.copy()

        fn = preprocessor or self.preprocessor
        if fn is not None:
            result = fn(X, y)
            if isinstance(result, tuple):
                X, y = result
            else:
                X = result

        return X, y, self._subject_ids

    def prepare_data(
        self,
        preprocessor: Optional[Callable] = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Convenience — load + preprocess in one call.
        Use this for simple experiments without Optuna.
        """
        if self._X_raw is None:
            self.load()
        return self.preprocess(preprocessor)

    def run(
        self,
        X: Optional[np.ndarray] = None,
        y: Optional[np.ndarray] = None,
        subject_ids: Optional[np.ndarray] = None,
    ) -> EvaluationResult:
        if self.model is None:
            raise RuntimeError('model is None - set model before calling run()')

        if X is None:
            X, y, subject_ids = self.prepare_data()

        result = IntraSubjectFixedEvaluator(
            model=self.model,
            X=X,
            y=y,
            subject_ids=subject_ids,
            test_ratio=self.test_ratio,
            validation_ratio=self.validation_ratio,
            save_dir=self.save_dir,
        ).run()
        print(result)
        return result