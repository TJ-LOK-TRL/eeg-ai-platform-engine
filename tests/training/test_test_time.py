# tests/training/test_test_time.py
"""NNWrapper's test-time adaptations: BatchNormOnTest normalises with the predicted trials' statistics."""
import copy

import numpy as np
import torch

from src.data.data_specs import DataSpecs
from src.models.eegnet_model import EEGNetHParams, EEGNetModel
from src.models.wrappers.nn_wrapper import NNWrapper
from src.training.callbacks.batchnorm_recalibration import recalibrate_batchnorm
from src.training.procedures import SingleRun
from src.training.test_time import BatchNormOnTest
from src.training.trainer_config import TrainerConfig
from src.utils.torch_utils import cpu_only

SPECS = DataSpecs(n_channels=4, n_classes=2, n_times=128, sfreq=128.0)


def _fitted(test_time):
    rng = np.random.default_rng(0)
    X, y = rng.standard_normal((48, 4, 128)).astype(np.float32), np.array(['a', 'b'] * 24)
    torch.manual_seed(0)
    wrapper = NNWrapper(EEGNetModel(SPECS, EEGNetHParams()), SingleRun(TrainerConfig(n_epochs=1, batch_size=16, callbacks=[])),
                        device='cpu', test_time=test_time)
    wrapper.fit(X, y)
    return wrapper


def test_predictions_use_the_test_trials_statistics_and_the_model_is_left_as_it_was():
    X_test = (np.random.default_rng(1).standard_normal((30, 4, 128)) * 3 + 1).astype(np.float32)
    with cpu_only():
        wrapper = _fitted([BatchNormOnTest()])
        statistics = lambda: {k: v.clone() for k, v in wrapper.model.state_dict().items()
                              if 'running_' in k or 'num_batches_tracked' in k}
        before = statistics()
        predicted = wrapper.predict(X_test)
        assert before and all(torch.equal(before[k], v) for k, v in statistics().items())

        adapted = copy.deepcopy(wrapper.model)
        X_tensor = adapted.input_adapter.transform(X_test)
        recalibrate_batchnorm(adapted, X_tensor)
        with torch.no_grad():
            expected = adapted.eval()(X_tensor).argmax(dim=1).numpy()
    assert list(predicted) == list(wrapper._label_encoder.inverse_transform(expected))


def test_the_adaptations_travel_with_the_model(tmp_path):
    with cpu_only():
        wrapper = _fitted([BatchNormOnTest()])
        assert repr(wrapper.clone().test_time) == '[BatchNormOnTest()]'
        assert 'BatchNormOnTest' in wrapper.fingerprint()
        wrapper.save(str(tmp_path / 'model.pt'))
        assert repr(NNWrapper.load(str(tmp_path / 'model.pt')).test_time) == '[BatchNormOnTest()]'
        assert _fitted(None).test_time == []
