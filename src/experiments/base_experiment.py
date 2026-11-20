from abc import ABC, abstractmethod
from typing import Optional, Tuple
import numpy as np
from dataclasses import dataclass, field
from src.datasets.core.base_dataset import BaseDataset
from src.evaluation.results import EvaluationResult


@dataclass
class ExperimentConfig:
    """Human-readable description of the experiment setup."""
    name: str
    dataset: str
    model: str
    preprocessing: str
    evaluation: str
    notes: str = ''

class BaseExperiment(ABC):

    @property
    @abstractmethod
    def config(self) -> ExperimentConfig:
        pass

    @abstractmethod
    def prepare_data(self) -> Tuple[BaseDataset, np.ndarray, np.ndarray, np.ndarray]:
        """Load data and apply global preprocessing. Returns (dataset, X, y, subject_ids)."""
        pass

    def per_subject_preprocessor(
        self,
        X_train: np.ndarray, y_train: np.ndarray,
        X_val:   Optional[np.ndarray], y_val: Optional[np.ndarray],
        X_test:  np.ndarray, y_test:   np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray], np.ndarray, np.ndarray]:
        return X_train, y_train, X_val, y_val, X_test, y_test  # no-op by default

    @abstractmethod
    def build_model(self, *args, **kwargs):
        """Instantiate and return the model."""
        pass

    @abstractmethod
    def run(self, *args, **kwargs) -> EvaluationResult:
        """Run experiment given prepared data and model."""
        pass

    def run_default(self, test_ratio: float = 0.2) -> EvaluationResult:
        """Convenience: prepare_data + build_model + run with defaults."""
        dataset, X, y, subjects_per_trial = self.prepare_data()
        specs = dataset.specs
        model = self.build_model(specs=specs)
        
        return self.run(
            model=model,
            dataset=dataset,
            X=X,
            y=y,
            subjects_per_trial=subjects_per_trial,
            test_ratio=test_ratio,
        )

    def __repr__(self) -> str:
        c = self.config
        return f'Experiment({c.name} | {c.dataset} | {c.model} | {c.evaluation})'