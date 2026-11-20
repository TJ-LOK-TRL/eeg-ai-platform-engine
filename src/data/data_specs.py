from dataclasses import dataclass

@dataclass
class DataSpecs:
    """Fixed properties derived from the dataset"""
    n_channels: int
    n_classes: int
    n_times: int
    sfreq: float