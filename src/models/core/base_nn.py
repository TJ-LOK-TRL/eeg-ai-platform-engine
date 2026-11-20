# src/models/core/base_nn.py
from abc import ABC
from typing import TypeVar, runtime_checkable, Protocol
import numpy as np
import torch
import torch.nn as nn
from src.input_adapters.base_input_adapter import BaseInputAdapter
from src.models.core.base_hparams import BaseHParams
from src.data.data_specs import DataSpecs
from src.models.core.base_signal_model import BaseSignalModel
from src.models.core.i_feature_extractor import IFeatureExtractor
from src.utils.torch_utils import get_model_device

T = TypeVar('T', bound=BaseHParams)

@runtime_checkable
class ArchWithFeatures(Protocol):
    """
    Structural contract for architecture modules that expose
    an intermediate feature extractor alongside the full forward pass.
    Any nn.Module implementing both methods satisfies this protocol
    without inheriting from it - pytorch-pure architectures are unaffected.
    """
    def forward(self, x: torch.Tensor) -> torch.Tensor: ...
    def extract_features(self, x: torch.Tensor) -> torch.Tensor: ...

class BaseNN(nn.Module, BaseSignalModel[T], IFeatureExtractor, ABC):

    def __init__(
        self,
        specs: DataSpecs,
        hparams: T,
        arch: ArchWithFeatures,
        input_adapter: BaseInputAdapter,
    ):
        nn.Module.__init__(self)
        BaseSignalModel.__init__(self, specs=specs, hparams=hparams)
        self._arch         = arch
        self.input_adapter = input_adapter

    def extract_features(self, X: np.ndarray) -> np.ndarray:
        """
        Converts numpy input via input_adapter, runs backbone,
        returns numpy features. Shape depends on architecture.
        """
        self.eval()
        with torch.no_grad():
            device: torch.device = get_model_device(self._arch)
            x: torch.Tensor      = self.input_adapter.transform(X).to(device)
            return self._arch.extract_features(x).cpu().numpy()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._arch(x)