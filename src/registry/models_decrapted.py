from src.models.eeg_encoder import EEGEncoderModel, EEGEncoderHParams
from src.models.shallow_convnet import ShallowConvNet, ShallowConvNetHParams
from src.models.lstm_model import LSTMModel, LSTMHParams
from src.models.gru_model import GRUModel, GRUHParams
from src.models.cnn1d_model import CNN1DModel, CNN1DHParams
from src.models.liquid_model import LiquidModel, LiquidHParams
from src.models.csp_lda import CSPLDAModel
from src.models.riemannian_svm import RiemannianSVM
from src.input_adapters.cnn2d_adapter import CNN2DAdapter
from src.input_adapters.lstm_adapter import LSTMAdapter
from src.input_adapters.cnn1d_adapter import CNN1DAdapter
from typing import Dict, Type, Optional, List


MODEL_REGISTRY: Dict[str, Dict] = {
    'eeg_encoder':     {'class': EEGEncoderModel,  'hparams': EEGEncoderHParams,      'adapter': CNN2DAdapter, 'type': 'nn'},
    'shallow_convnet': {'class': ShallowConvNet,   'hparams': ShallowConvNetHParams,  'adapter': CNN2DAdapter, 'type': 'nn'},
    'lstm':            {'class': LSTMModel,        'hparams': LSTMHParams,            'adapter': LSTMAdapter,  'type': 'nn'},
    'gru':             {'class': GRUModel,         'hparams': GRUHParams,             'adapter': LSTMAdapter,  'type': 'nn'},
    'cnn1d':           {'class': CNN1DModel,       'hparams': CNN1DHParams,           'adapter': CNN1DAdapter, 'type': 'nn'},
    'liquid':          {'class': LiquidModel,      'hparams': LiquidHParams,          'adapter': LSTMAdapter,  'type': 'nn'},
    'csp_lda':         {'class': CSPLDAModel,      'hparams': None,                   'adapter': None,         'type': 'sklearn'},
    'riemannian_svm':  {'class': RiemannianSVM,    'hparams': None,                   'adapter': None,         'type': 'sklearn'},
}


def get_model_cls(name: str) -> Type:
    if name not in MODEL_REGISTRY:
        raise ValueError(f'Unknown model: {name!r}. Available: {list(MODEL_REGISTRY.keys())}')
    return MODEL_REGISTRY[name]['class']


def get_model_hparams_cls(name: str) -> Optional[Type]:
    if name not in MODEL_REGISTRY:
        raise ValueError(f'Unknown model: {name!r}.')
    return MODEL_REGISTRY[name]['hparams']


def get_model_adapter(name: str) -> Optional[object]:
    if name not in MODEL_REGISTRY:
        raise ValueError(f'Unknown model: {name!r}.')
    adapter_cls = MODEL_REGISTRY[name]['adapter']
    return adapter_cls() if adapter_cls is not None else None


def is_nn_model(name: str) -> bool:
    return MODEL_REGISTRY[name]['type'] == 'nn'


def list_models() -> List[str]:
    return list(MODEL_REGISTRY.keys())


def list_nn_models() -> List[str]:
    return [k for k, v in MODEL_REGISTRY.items() if v['type'] == 'nn']


def list_sklearn_models() -> List[str]:
    return [k for k, v in MODEL_REGISTRY.items() if v['type'] == 'sklearn']