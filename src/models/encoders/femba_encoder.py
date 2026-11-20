# src/models/encoders/femba_encoder.py
import os
import numpy as np
import torch
from dataclasses import dataclass
from typing import Literal, Optional
from safetensors.torch import load_file

from src.data.data_specs import DataSpecs
from src.models.core.base_hparams import BaseHParams
from src.models.core.base_encoder import BaseEncoder
from src.models.nn.architectures.femba_architecture import FEMBA
from src.utils.torch_utils import resolve_device


@dataclass
class FEMBAHParams(BaseHParams):
    """Tunable hyperparameters - variant and task only."""
    variant: Literal['base', 'large'] = 'base'
    task:    Literal['TUAB', 'TUAR', 'TUSL'] = 'TUAB'


class FEMBAEncoder(BaseEncoder[FEMBAHParams]):
    """
    FEMBA foundation model used as a frozen feature extractor.
    Loads pretrained SSL weights and extracts EEG representations.
    Not a standalone classifier — pair with EncoderClassifierWrapper.

    Usage:
        encoder = FEMBAEncoder(specs, hparams)
        features = encoder.extract_features(X)  # (n_trials, n_features)
    """

    _DEFAULT_CHECKPOINT_DIR = '~/.cache/huggingface/hub/models--PulpBio--FEMBA/snapshots/c7437ad8b7d171f5498e037e18f072a341e13a42'

    _VARIANT_CONFIG = {
        'base':  {'embed_dim': 35, 'num_blocks': 12},
        'large': {'embed_dim': 70, 'num_blocks': 4},
    }

    def __init__(
        self,
        specs:   DataSpecs,
        hparams: FEMBAHParams,
        *,
        device:         Optional[str] = None,
        checkpoint_dir: Optional[str] = None,
    ) -> None:
        super().__init__(specs=specs, hparams=hparams)

        self._device_str     = resolve_device(device)
        self.device          = torch.device(self._device_str)
        self._checkpoint_dir = checkpoint_dir or self._DEFAULT_CHECKPOINT_DIR

        cfg = self._VARIANT_CONFIG[self.hparams.variant]

        self._model = FEMBA(
            seq_length=specs.n_times,
            num_channels=specs.n_channels,
            num_classes=0,
            embed_dim=cfg['embed_dim'],
            num_blocks=cfg['num_blocks'],
            patch_size=(2, 16),
            stride=(2, 16),
            classification_type='bc',
        ).to(self.device)

        ckpt_path = os.path.expanduser(
            f'{self._checkpoint_dir}/{self.hparams.task}/FEMBA_{self.hparams.variant}.safetensors'
        )
        state_dict = load_file(ckpt_path, device=self._device_str)
        missing, unexpected = self._model.load_state_dict(state_dict, strict=False)
        if missing:
            print(f'  [FEMBA] Missing keys: {missing[:5]}...')
        if unexpected:
            print(f'  [FEMBA] Unexpected keys: {unexpected[:5]}...')

        for param in self._model.parameters():
            param.requires_grad = False

        print(f'  [FEMBA] Loaded {self.hparams.variant} from {self.hparams.task} — device={self._device_str}')

    def trial_features(self, X: np.ndarray) -> np.ndarray:
        """
        Extract features from raw EEG.
        Input:  X (n_trials, n_channels, n_times)
        Output: features (n_trials, n_features)
        """
        self._model.eval()
        with torch.no_grad():
            x    = torch.tensor(X, dtype=torch.float32).to(self.device)
            mask = torch.zeros(x.shape, dtype=torch.bool).to(self.device)
            features: torch.Tensor = self._model.patch_embed(x)
            for block, norm in zip(self._model.mamba_blocks, self._model.norm_layers):
                res      = features
                features = block(features)
                features = res + features
                features = norm(features)
            return features.mean(dim=1).cpu().numpy()  # (n_trials, embed_dim * grid_h)

    def clone(self) -> 'FEMBAEncoder':
        """
        Shares the loaded _model to avoid reloading weights from disk.
        Override of BaseEncoder.clone() — from_specs_and_hparams() would
        trigger a full checkpoint reload which is expensive.
        """
        new                  = FEMBAEncoder.__new__(FEMBAEncoder)
        new.specs            = self.specs
        new.hparams          = self.hparams
        new._device_str      = self._device_str
        new.device           = self.device
        new._checkpoint_dir  = self._checkpoint_dir
        new._model           = self._model
        # No fit_from_trial_features override - nothing to fit, ready to
        # extract right away (matches what BaseEncoder.__init__ would set).
        new.is_fitted        = True
        return new


if __name__ == '__main__':
    specs = DataSpecs(
        n_channels=19,
        n_classes=2,
        n_times=1000,
        sfreq=250.0,
    )
    hparams = FEMBAHParams(variant='base', task='TUAB')

    encoder = FEMBAEncoder(
        specs=specs,
        hparams=hparams,
        checkpoint_dir='~/.cache/huggingface/hub/models--PulpBio--FEMBA/snapshots/c7437ad8b7d171f5498e037e18f072a341e13a42',
    )

    X_dummy = np.random.randn(4, specs.n_channels, specs.n_times).astype(np.float32)
    features = encoder.extract_features(X_dummy)
    print(f'Input:  {X_dummy.shape}')
    print(f'Output: {features.shape}')