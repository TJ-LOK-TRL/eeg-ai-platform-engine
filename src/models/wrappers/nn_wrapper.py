import json
from contextlib import ExitStack
from typing import Any, Optional, Literal, Dict, List
from pathlib import Path
import importlib
import numpy as np
import torch
from sklearn.preprocessing import LabelEncoder

from src.models.core.i_model import IModel
from src.models.core.base_nn import BaseNN
from src.training.procedures import BaseTrainingProcedure, SingleRun
from src.training.test_time import TestTimeAdaptation
from src.training.trainer import eval_logits
from src.utils.torch_utils import resolve_device


class NNWrapper(IModel):
    """
    Generic wrapper - pairs any BaseNN with a training procedure.
    Handles: fit, predict, clone, save, load, label encoding.
    predict and extract_features see the trials as the training evaluated its validation trials
    (the procedure's test_view, e.g. a random crop's fixed window).
    test_time: adaptations predict applies, in order, to the network for the trials it predicts
    (e.g. BatchNormOnTest); none by default.
    Model handles: forward, get_hyperparams, from_hyperparams.

    save/load is fully automatic for any BaseNN + Hyperparametrizable subclass.

    Usage:
        wrapper = NNWrapper(
            nn_model=EEGNetModel(specs, EEGNetHParams()),
            training=SingleRun(TrainerConfig(n_epochs=150)),
        )
    """

    def __init__(
        self,
        nn_model: BaseNN,
        training: Optional[BaseTrainingProcedure] = None,
        device: Optional[Literal['cuda', 'cpu']] = None,
        test_time: Optional[List[TestTimeAdaptation]] = None,
    ):
        super().__init__()
        if training is not None and not isinstance(training, BaseTrainingProcedure):
            raise TypeError(f'training must be a training procedure, e.g. SingleRun(TrainerConfig(...)), '
                            f'got {type(training).__name__}.')
        self._device_str = resolve_device(device)
        self.device = torch.device(self._device_str)
        self._label_encoder = LabelEncoder()
        self.training = training if training is not None else SingleRun()
        self.test_time = list(test_time or [])
        self.model = nn_model.to(self.device)
        #self._init_lazy_blocks()
        self.is_fitted = False
        self._run_id: Optional[str] = None
        self._fit_info: Dict[str, Any] = {}

    @property
    def uses_checkpoints(self) -> bool:
        return self.training.uses_checkpoints

    def set_run_id(self, run_id: str) -> None:
        """Names this model's checkpoint files, so a killed run can find them again."""
        self._run_id = run_id

    def _init_lazy_blocks(self):
        """Runs a dummy forward to initialize any lazy blocks."""
        import torch, numpy as np
        specs = self.model.specs
        dummy = np.zeros((1, specs.n_channels, specs.n_times), dtype=np.float32)
        with torch.no_grad():
            try:
                self.model(self.model.input_adapter.transform(dummy).to(self.device))
            except Exception:
                pass

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        **kwargs,
    ) -> None:
        self._fit_info = self.training.fit(
            self.model, self.device,
            X, self._label_encoder.fit_transform(y),
            X_val, self._label_encoder.transform(y_val) if y_val is not None else None,
            self._label_encoder, run_id=self._run_id,
        )
        self.is_fitted = True

    def fit_info(self) -> Dict[str, Any]:
        """What the training did, e.g. its epochs and the epoch whose weights it kept."""
        return dict(self._fit_info)

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError('Model is not fitted yet, call fit() first')
        self.model.eval()
        with torch.no_grad():
            # full precision, like training and validation: the model is chosen on float32 logits
            X_tensor = self.model.input_adapter.transform(self.training.test_view(X)).to(self.device)
            with ExitStack() as adaptations:
                for adaptation in self.test_time:
                    adaptations.enter_context(adaptation.adapted(self.model, X_tensor))
                logits = eval_logits(self.model, X_tensor)
            # the network has one output per class of the dataset; a subject that lacks some
            # classes is trained on fewer, so pick among the classes seen in fit() only
            y_encoded = torch.argmax(logits[:, :len(self._label_encoder.classes_)], dim=1).cpu().numpy()
        return self._label_encoder.inverse_transform(y_encoded)
    
    def clone(self) -> 'NNWrapper':
        return NNWrapper(
            nn_model=self.model.clone(),
            training=self.training,
            device=self._device_str,
            test_time=self.test_time,
        )

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            'arch_class':       self.model.__class__.__name__,
            'arch_module':      self.model.__class__.__module__,
            'arch_specs':       self.model.get_specs(),
            'arch_hyperparams': self.model.get_hyperparams(),
            'state_dict':       self.model.state_dict(),
            'label_classes':    self._label_encoder.classes_.tolist(),
            'training':         self.training.to_dict(),
            'test_time':        [a.to_dict() for a in self.test_time],
            'device':           self._device_str,
        }, path)
        print(f'  Model saved to {path}')

    @classmethod
    def load(cls, path: str) -> 'NNWrapper':
        from sklearn.preprocessing import LabelEncoder
        import numpy as np
        ckpt     = torch.load(path, map_location='cpu', weights_only=True)
        module   = importlib.import_module(ckpt['arch_module'])
        arch_cls: BaseNN = getattr(module, ckpt['arch_class'])
        arch     = arch_cls.from_specs_and_hparams(ckpt['arch_specs'], ckpt['arch_hyperparams'])
        training = BaseTrainingProcedure.from_dict(ckpt['training'])
        test_time = [TestTimeAdaptation.from_dict(a) for a in ckpt.get('test_time', [])]
        wrapper  = cls(nn_model=arch, training=training, device=ckpt['device'], test_time=test_time)
        wrapper.model.load_state_dict(ckpt['state_dict'])
        le = LabelEncoder()
        le.classes_ = np.array(ckpt['label_classes'])
        wrapper._label_encoder = le
        wrapper.is_fitted = True
        print(f'  Model loaded from {path}')
        return wrapper
    
    def extract_features(self, X: np.ndarray) -> np.ndarray:
        """
        Extract intermediate features via the underlying BaseNN.
        Shape: (n_samples, n_features) - depends on architecture.
        """
        if not self.is_fitted:
            raise RuntimeError('Model is not fitted yet, call fit() first.')
        return self.model.extract_features(self.training.test_view(X))

    def get_hyperparams(self) -> Dict:
        return self.model.get_hyperparams()
    
    def get_specs(self):
        return self.model.get_specs()
    
    def fingerprint(self) -> str:
        identity = {
            'name':   self.name,
            'class':  self.__class__.__name__,
            'hparams': self.get_hyperparams(),
            'specs':   self.get_specs(),
            'training': self.training.to_dict(),
        }
        if self.test_time:
            identity['test_time'] = [a.to_dict() for a in self.test_time]
        return json.dumps(identity, sort_keys=True, default=str)

    @property
    def name(self) -> str:
        return f'NNWrapper({self.model.__class__.__name__})'

    def __repr__(self) -> str:
        return (
            f'NNWrapper('
            f'arch={self.model.__class__.__name__}, '
            f'device={self.device}, '
            f'test_time={self.test_time}, '
            f'fitted={self.is_fitted})'
        )
