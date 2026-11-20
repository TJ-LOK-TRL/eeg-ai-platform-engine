# src/registry/experiments.py
from typing import Type
from src.experiments.base_experiment import BaseExperiment
from src.experiments.motor_imagery.bci2a_eeg_encoder import BCI2aEEGEncoderExperiment
from src.experiments.motor_imagery.bci2a_eeg_encoder_eog import BCI2aEEGEncoderEOGExperiment
from src.experiments.motor_imagery.bci2a_shallow_conv_eog import BCI2aShallowConvNetEOGExperiment
from src.experiments.motor_imagery.bnci2014_004_eeg_encoder import BNCI2014004EEGEncoderExperiment
from src.experiments.motor_imagery.bnci2014_004_eeg_encoder_eog import BNCI2014004EEGEncoderEOGExperiment
from src.experiments.motor_imagery.cho2017_eeg_encoder import Cho2017EEGEncoderExperiment_9subjects

EXPERIMENT_REGISTRY = {
    'bci2a_eeg_encoder':             BCI2aEEGEncoderExperiment,
    'bci2a_eeg_encoder_eog':         BCI2aEEGEncoderEOGExperiment,
    'bci2a_shallow_convnet_eog':     BCI2aShallowConvNetEOGExperiment,
    'bnci2014_004_eeg_encoder':      BNCI2014004EEGEncoderExperiment,
    'bnci2014_004_eeg_encoder_eog':  BNCI2014004EEGEncoderEOGExperiment,
    'cho2017_eeg_encoder':           Cho2017EEGEncoderExperiment_9subjects,
}

def get_experiment_cls(name: str) -> Type[BaseExperiment]:
    if name not in EXPERIMENT_REGISTRY:
        raise ValueError(
            f'Unknown experiment: {name!r}. '
            f'Available: {list(EXPERIMENT_REGISTRY.keys())}'
        )
    return EXPERIMENT_REGISTRY[name]