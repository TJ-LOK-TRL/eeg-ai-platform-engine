# src/models/core/base_signal_model.py
import dataclasses
from abc import ABC
from typing import Dict, TypeVar, Generic, Type

from src.data.data_specs import DataSpecs
from src.models.core.base_hparams import BaseHParams
from src.utils.generics import get_generic_arg

T_HP = TypeVar('T', bound=BaseHParams)
T_SIGNAL_MODEL = TypeVar('T_MODEL', bound='BaseSignalModel')

class BaseSignalModel(ABC, Generic[T_HP]):
    """
    Shared base for all signal-processing models that follow the specs+hparams pattern.
    Covers BaseNN and BaseEncoder — NOT classifiers (sklearn-style, no specs needed).

    Owns:
      - specs:   DataSpecs  — dataset metadata (n_channels, n_classes, sampling_rate, …)
      - hparams: T          — model hyperparameters (dataclass, serialisable)

    Provides:
      - get_hyperparams()          → Dict
      - get_specs()                → Dict
      - from_specs_and_hparams()   → cls instance  (classmethod)
    """

    def __init__(self, specs: DataSpecs, hparams: T_HP):
        self.specs   = specs
        self.hparams = hparams

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def get_hyperparams(self) -> Dict:
        return self.hparams.to_dict()

    def get_specs(self) -> Dict:
        return dataclasses.asdict(self.specs)

    # ------------------------------------------------------------------
    # Construction from dicts  (e.g. loading from checkpoint)
    # ------------------------------------------------------------------

    @classmethod
    def from_specs_and_hparams(cls: Type[T_SIGNAL_MODEL], specs: Dict, hparams: Dict) -> T_SIGNAL_MODEL:
        """
        Reconstruct instance from plain dicts (e.g. loaded from YAML / .pt).
        Resolves the concrete HParams subclass via the Generic type argument.
        """
        hparams_cls = get_generic_arg(cls)
        return cls(
            specs=DataSpecs(**specs) if specs else None,
            hparams=hparams_cls(**hparams),
        )
    
    def clone(self: T_SIGNAL_MODEL) -> T_SIGNAL_MODEL:
        """
        Default clone via from_specs_and_hparams().
        Returns a fresh unfitted instance with the same specs and hparams.
        Override if the subclass has constructor args outside of hparams.
        """
        return self.__class__.from_specs_and_hparams(
            specs=self.get_specs(),
            hparams=self.get_hyperparams(),
        )
    
    @property
    def name(self) -> str:
        params = ', '.join(f'{k}={v}' for k, v in self.hparams.to_dict().items())
        return f'{self.__class__.__name__}({params})'