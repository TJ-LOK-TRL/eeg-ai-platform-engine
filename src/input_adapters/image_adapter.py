# src/input_adapters/image_adapter.py
from src.input_adapters.registry import register_adapter
from src.input_adapters.base_input_adapter import BaseInputAdapter
import torch
import numpy as np

@register_adapter
class ImageAdapter(BaseInputAdapter):
    """(n, 3, H, W) → (n, 3, H, W) - RGB images already in the correct format"""
    def transform(self, X: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(X, dtype=torch.float32)