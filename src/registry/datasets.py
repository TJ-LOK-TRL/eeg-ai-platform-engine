import os
from typing import Dict, Type, List
from src.datasets.motor_imagery.bci_comp_iv_2a import BCICompIV2a
from src.datasets.motor_imagery.cho2017 import Cho2017
from src.datasets.motor_imagery.bnci2014_004 import BNCI2014004
from src.datasets.motor_imagery.physionet import PhysionetMI
from src.datasets.motor_imagery.lee2019_mi import Lee2019MI
from src.datasets.motor_imagery.schirrmeister2017 import Schirrmeister2017
from src.datasets.motor_imagery.bnci2014_002 import BNCIHorizon2014002
from src.datasets.motor_imagery.bnci2015_001 import BNCI2015001
from src.datasets.imagined_speech.feis import FEIS
from src.datasets.imagined_speech.kumar_imagined_speech import KumarImagedSpeechDigit

BCI_DATASETS = os.environ.get('BCI_DATASETS', 'data')

DATASETS: Dict[str, Dict] = {
    # Motor Imagery
    'bci2a':             {'class': BCICompIV2a,        'paradigm': 'motor_imagery', 'default_kwargs': {}},
    'cho2017':           {'class': Cho2017,            'paradigm': 'motor_imagery', 'default_kwargs': {}},
    'bnci2014_004':      {'class': BNCI2014004,      'paradigm': 'motor_imagery', 'default_kwargs': {}},
    'physionet_mi':      {'class': PhysionetMI,        'paradigm': 'motor_imagery', 'default_kwargs': {}},
    'lee2019_mi':        {'class': Lee2019MI,          'paradigm': 'motor_imagery', 'default_kwargs': {}},
    'schirrmeister2017': {'class': Schirrmeister2017,  'paradigm': 'motor_imagery', 'default_kwargs': {}},
    'bnci2014_002':      {'class': BNCIHorizon2014002, 'paradigm': 'motor_imagery', 'default_kwargs': {}},
    'bnci2015_001':      {'class': BNCI2015001,        'paradigm': 'motor_imagery', 'default_kwargs': {}},
    # Imagined Speech
    'feis':  {'class': FEIS, 'paradigm': 'imagined_speech', 'default_kwargs': {
        'data_path': f'{BCI_DATASETS}/imagined_speech/scottwellington-FEIS-7e726fd/experiments',
    }},
    'kumar': {'class': KumarImagedSpeechDigit, 'paradigm': 'imagined_speech', 'default_kwargs': {
        'data_path': f'{BCI_DATASETS}/imagined_speech/Imagined_speech_EEG_edf',
    }},
}


def get_dataset_cls(name: str) -> Type:
    if name not in DATASETS:
        raise ValueError(
            f'Unknown dataset: {name!r}. '
            f'Available: {list(DATASETS.keys())}'
        )
    return DATASETS[name]['class']

def get_dataset_default_kwargs(name: str) -> Dict:
    if name not in DATASETS:
        raise ValueError(f'Unknown dataset: {name!r}.')
    return DATASETS[name].get('default_kwargs', {})

def get_datasets_for_paradigm(paradigm: str) -> List[str]:
    return [k for k, v in DATASETS.items() if v['paradigm'] == paradigm]


def list_datasets() -> List[str]:
    return list(DATASETS.keys())


def list_paradigms() -> List[str]:
    return list({v['paradigm'] for v in DATASETS.values()})