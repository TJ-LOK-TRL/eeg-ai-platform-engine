# src/models/core/i_model.py
import json
from abc import ABC, abstractmethod
from src.models.core.i_encoder import IEncoder
from src.models.core.i_predictable import IPredictable

# For complete models
class IModel(IEncoder, IPredictable, ABC): 
    @abstractmethod
    def save(self, path: str) -> None: ...

    @classmethod
    @abstractmethod
    def load(cls, path: str) -> 'IModel': ...

    def fingerprint(self) -> str:
        identity = {
            'name':    self.name,
            'class':   self.__class__.__name__,
            'hparams': self.get_hyperparams(),
            'specs':   self.get_specs(),
        }
        return json.dumps(identity, sort_keys=True, default=str)