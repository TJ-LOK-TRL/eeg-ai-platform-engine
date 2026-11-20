# src/utils/torch_utils.py
import hashlib
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterator, Optional

import torch
import torch.nn as nn

_CPU_ONLY: ContextVar[bool] = ContextVar('cpu_only', default=False)


def resolve_device(device: Optional[str] = None) -> str:
    """
    Device a class puts its tensors on: 'cpu' inside cpu_only(); otherwise
    the device asked for; otherwise 'cuda' when a GPU is available. A bare
    'cuda' follows torch.cuda.current_device() of the process.
    """
    if _CPU_ONLY.get():
        return 'cpu'
    if device:
        return device
    return 'cuda' if torch.cuda.is_available() else 'cpu'


@contextmanager
def cpu_only() -> Iterator[None]:
    """Every resolve_device() call in this context (this thread or task only) returns 'cpu'."""
    token = _CPU_ONLY.set(True)
    try:
        yield
    finally:
        _CPU_ONLY.reset(token)


def get_model_device(model: nn.Module) -> torch.device:
    """
    Retrieves the device where the model's parameters or buffers are located.
    Safe for models without parameters but with buffers, and falls back to CPU.
    """
    try:
        return next(model.parameters()).device
    except StopIteration:
        try:
            return next(model.buffers()).device
        except StopIteration:
            # Fallback
            return torch.device('cpu')
        
def cuda_empty_cache() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

class RNGDebugger:
    def __init__(self, prefix="[RNG]"):
        self.prefix = prefix
        self.counter = 0
        self.last_cpu_hash = None
        self.last_cuda_hash = None

    def _hash_state(self, state):
        return hashlib.md5(state.numpy().tobytes()).hexdigest()[:8]

    def log(self, title=""):
        self.counter += 1

        cpu_state = torch.random.get_rng_state()
        cpu_hash = self._hash_state(cpu_state)

        cpu_changed = (
            "CHANGED"
            if self.last_cpu_hash is not None
            and cpu_hash != self.last_cpu_hash
            else "same"
        )

        self.last_cpu_hash = cpu_hash

        msg = (
            f"{self.counter} {self.prefix} "
            f"{title} | cpu={cpu_hash} ({cpu_changed})"
        )

        if torch.cuda.is_available():
            cuda_state = torch.cuda.get_rng_state()
            cuda_hash = self._hash_state(cuda_state)

            cuda_changed = (
                "CHANGED"
                if self.last_cuda_hash is not None
                and cuda_hash != self.last_cuda_hash
                else "same"
            )

            self.last_cuda_hash = cuda_hash

            msg += (
                f" | cuda={cuda_hash} ({cuda_changed})"
            )

        print(msg)







