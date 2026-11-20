# src/training/test_time.py
"""
Test-time adaptation: a change a trained network makes from the trials it is about to predict
(without their labels), for that prediction only.
"""
from abc import ABC, abstractmethod
from contextlib import contextmanager
from typing import Any, ClassVar, Dict, Iterator, Type

import torch
import torch.nn as nn

from src.training.callbacks.batchnorm_recalibration import recalibrate_batchnorm

_ADAPTATIONS: Dict[str, Type['TestTimeAdaptation']] = {}


class TestTimeAdaptation(ABC):
    """
    adapted(model, X) is a context in which the model is adapted to the trials X (as the network
    receives them, on its device); on leaving it the model is as it was. Transductive: each
    trial's prediction then depends on the other trials predicted with it.
    """

    __test__: ClassVar[bool] = False     # not a pytest test class, despite its name

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        _ADAPTATIONS[cls.__name__] = cls

    @abstractmethod
    @contextmanager
    def adapted(self, model: nn.Module, X: torch.Tensor) -> Iterator[None]:
        ...

    def to_dict(self) -> Dict[str, Any]:
        return {'adaptation': type(self).__name__, **vars(self)}

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> 'TestTimeAdaptation':
        d = dict(d)
        return _ADAPTATIONS[d.pop('adaptation')](**d)


class BatchNormOnTest(TestTimeAdaptation):
    """
    Every BatchNorm normalises with the statistics of the trials being predicted instead of the
    training ones (AdaBN, Li et al. 2016; EEG-SimpleConv's "BN trick", which predicts a whole test
    session as one batch in training mode). The statistics come from one pass over all the trials
    of the prediction (several sessions together, if it holds several; it needs several trials)
    and are restored after it. Only predictions are adapted, not the validation during training.
    """

    @contextmanager
    def adapted(self, model: nn.Module, X: torch.Tensor) -> Iterator[None]:
        norms = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm) and m.track_running_stats]
        statistics = [(b, b.clone()) for m in norms for b in m.buffers()]
        recalibrate_batchnorm(model, X)
        try:
            yield
        finally:
            with torch.no_grad():
                for buffer, saved in statistics:
                    buffer.copy_(saved)

    def __repr__(self) -> str:
        return 'BatchNormOnTest()'
