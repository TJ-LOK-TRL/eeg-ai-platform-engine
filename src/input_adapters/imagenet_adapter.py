# src/input_adapters/imagenet_adapter.py
from src.input_adapters.registry import register_adapter
from src.input_adapters.base_input_adapter import BaseInputAdapter
import torch
import numpy as np

_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_STD  = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

@register_adapter
class ImageNetAdapter(BaseInputAdapter):
    """(n, 3, H, W) in [0,1] → normalized with ImageNet mean/std."""
    def transform(self, X: np.ndarray) -> torch.Tensor:
        X = torch.as_tensor(X, dtype=torch.float32)
        return (X - _MEAN.to(X.device)) / _STD.to(X.device)