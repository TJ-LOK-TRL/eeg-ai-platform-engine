from typing import Dict, Optional, Type

from src.utils.reflection import (
    discover_nn_subclasses,
    snake_to_pascal,
    pascal_to_snake,
)

# ── lazy caches ────────────────────────────────────────────────────────────────

_MODEL_CACHE:   Dict[str, Type] = {}
_ADAPTER_MAP:   Dict[str, Optional[Type]] = {}
_TYPE_MAP:      Dict[str, str]  = {}   # 'nn' | 'sklearn'
_HPARAMS_MAP:   Dict[str, Optional[Type]] = {}


def _build_caches() -> None:
    """
    Discover all BaseNN subclasses dynamically and populate caches.
    Called once on first access — subsequent calls are no-ops.
    """
    global _MODEL_CACHE, _ADAPTER_MAP, _TYPE_MAP, _HPARAMS_MAP
    if _MODEL_CACHE:
        return

    from src.models.core.base_nn import BaseNN
    from src.input_adapters.cnn2d_adapter import CNN2DAdapter
    from src.input_adapters.lstm_adapter import LSTMAdapter
    from src.input_adapters.cnn1d_adapter import CNN1DAdapter
    from src.utils.reflection import get_hparams_cls_from_model

    # discover all BaseNN subclasses
    nn_classes = discover_nn_subclasses(BaseNN, 'src.models')

    # adapter heuristics based on class name
    def _infer_adapter(cls_name: str):
        lower = cls_name.lower()
        if 'lstm' in lower or 'gru' in lower or 'liquid' in lower:
            return LSTMAdapter
        if 'cnn1d' in lower:
            return CNN1DAdapter
        return CNN2DAdapter  # default for EEGEncoder, ShallowConvNet, etc.

    for name, cls in nn_classes.items():
        snake = pascal_to_snake(name).replace('_model', '')
        _MODEL_CACHE[snake] = cls
        _MODEL_CACHE[name]  = cls   # also register PascalCase
        _ADAPTER_MAP[snake] = _infer_adapter(name)
        _TYPE_MAP[snake]    = 'nn'

        try:
            _HPARAMS_MAP[snake] = get_hparams_cls_from_model(cls)
        except ValueError:
            _HPARAMS_MAP[snake] = None

    # register sklearn models manually - they don't inherit BaseNN
    #from src.models.csp_lda import CSPLDAModel
    #from src.models.riemannian_svm import RiemannianSVM

    #for snake, cls in [('csp_lda', CSPLDAModel), ('riemannian_svm', RiemannianSVM)]:
    #    _MODEL_CACHE[snake] = cls
    #    _ADAPTER_MAP[snake] = None
    #    _TYPE_MAP[snake]    = 'sklearn'
    #    _HPARAMS_MAP[snake] = None


# ── public API ─────────────────────────────────────────────────────────────────

def get_model_cls(name: str) -> Type:
    _build_caches()
    if name not in _MODEL_CACHE:
        raise ValueError(
            f'Unknown model: {name!r}. '
            f'Available: {list_models()}'
        )
    return _MODEL_CACHE[name]


def get_model_adapter(name: str):
    """Return instantiated adapter for model, or None for sklearn models."""
    _build_caches()
    adapter_cls = _ADAPTER_MAP.get(name)
    return adapter_cls() if adapter_cls is not None else None


def get_model_hparams_cls(name: str) -> Optional[Type]:
    """Return HParams dataclass for model, or None for sklearn models."""
    _build_caches()
    return _HPARAMS_MAP.get(name)


def is_nn_model(name: str) -> bool:
    """Return True if model uses NNWrapper + Trainer."""
    _build_caches()
    return _TYPE_MAP.get(name) == 'nn'


def list_models() -> list:
    _build_caches()
    return [k for k in _MODEL_CACHE.keys()
            if not any(c.isupper() for c in k)]  # only snake_case names


def list_nn_models() -> list:
    _build_caches()
    return [k for k, v in _TYPE_MAP.items() if v == 'nn']


def list_sklearn_models() -> list:
    _build_caches()
    return [k for k, v in _TYPE_MAP.items() if v == 'sklearn']