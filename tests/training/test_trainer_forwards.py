# tests/training/test_trainer_forwards.py
"""The trainer runs no train-mode forward outside a training step."""
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import LabelEncoder

from src.data.data_specs import DataSpecs
from src.models.fragment.blocks.ops.shape import Reduce
from src.models.fragment.blocks.primitive import LayerBlock
from src.models.fragment.fragment_model import FragmentHParams, FragmentModel
from src.training.trainer import Trainer
from src.training.trainer_config import TrainerConfig
from src.utils.torch_utils import cpu_only


def test_every_train_mode_forward_is_a_training_step():
    with cpu_only():
        torch.manual_seed(0)
        blocks = [LayerBlock(nn.Conv1d, out_channels=4, kernel_size=5), LayerBlock(nn.BatchNorm1d),
                  LayerBlock(nn.Dropout, p=0.5), Reduce(dim=-1, mode='mean'), LayerBlock(nn.Linear, out_features=2)]
        model = FragmentModel(specs=DataSpecs(n_channels=3, n_classes=2, n_times=16, sfreq=16.0),
                              hparams=FragmentHParams(), blocks=blocks)
        counts = {'forward': 0, 'backward': 0}
        model.register_forward_hook(lambda m, i, o: counts.__setitem__('forward', counts['forward'] + m.training))
        model.register_full_backward_hook(lambda m, gi, go: counts.__setitem__('backward', counts['backward'] + 1))

        X = np.random.default_rng(0).standard_normal((20, 3, 16)).astype(np.float32)
        y = np.array([0, 1] * 10)
        trainer = Trainer(model, torch.device('cpu'), TrainerConfig(n_epochs=3, batch_size=8))
        trainer.fit(X, y, LabelEncoder().fit(y), X_val=X[:6], y_val=y[:6])

        assert counts['forward'] == counts['backward'] > 0
