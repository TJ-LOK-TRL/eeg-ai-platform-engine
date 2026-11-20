# src/config/env.py
import os
from pathlib import Path
from typing import Optional
from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[2]

def _get(key: str) -> Path:
    val = os.getenv(key)
    if val is None:
        raise RuntimeError(f'Environment variable {key!r} not set. Check your .env file.')
    return Path(val)

# dataset paths
class DatasetPaths:
    @staticmethod
    def chisco()       -> Path: return _get('DATASET_CHISCO_PATH')
    @staticmethod
    def inner_speech() -> Path: return _get('DATASET_INNER_SPEECH_PATH')
    @staticmethod
    def feis()         -> Path: return _get('DATASET_FEIS_PATH')
    @staticmethod
    def karaone()      -> Path: return _get('DATASET_KARAONE_PATH')
    @staticmethod
    def kumar()        -> Path: return _get('DATASET_KUMAR_PATH')
    @staticmethod
    def rekrut()       -> Path: return _get('DATASET_REKRUT_PATH')

# CUDA graph training (src/training/cuda_graphs.py) - both optional
class CudaGraphsSettings:
    @staticmethod
    def mode() -> Optional[str]:
        """EEG_CUDA_GRAPHS: 'off' | 'auto' | 'force' (default 'auto')."""
        return os.getenv('EEG_CUDA_GRAPHS') or None

    @staticmethod
    def registry() -> Path:
        """EEG_CUDA_GRAPHS_REGISTRY, relative paths taken from the project root
        (default configs/cuda_graphs_validated.yaml)."""
        path = Path(os.getenv('EEG_CUDA_GRAPHS_REGISTRY') or 'configs/cuda_graphs_validated.yaml')
        return path if path.is_absolute() else PROJECT_ROOT / path
