# tests/training/test_procedures.py
"""Training procedures, the optimizer state they carry between runs, model selection and checkpoints."""
import copy
from typing import ClassVar, List

import numpy as np
import pytest
import torch
from sklearn.preprocessing import LabelEncoder

from src.augmentation.random_crop import RandomCropAugmentation
from src.data.data_specs import DataSpecs
from src.models.cnn1d_model import CNN1DHParams, CNN1DModel
from src.models.wrappers.nn_wrapper import NNWrapper
from src.training.callbacks import (AugmentationCallback, BestModelCallback, Callback, CheckpointCallback,
                                    EarlyStoppingCallback, LoggerCallback)
from src.training.procedures import BaseTrainingProcedure, RetrainOnValidation, SingleRun
from src.training.trainer import EVAL_BATCH_SIZE, Trainer, eval_logits
from src.training.trainer_config import TrainerConfig
from src.utils.setup_seed import set_global_seed
from src.utils.torch_utils import cpu_only

SPECS = DataSpecs(n_channels=3, n_classes=2, n_times=32, sfreq=32.0)
CPU = torch.device('cpu')


def _data(n=40, seed=0, n_times=32):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, 3, n_times)).astype(np.float32)
    y = np.array([0, 1] * (n // 2))
    X[y == 1, 0] += 0.3
    return X, y


def _model():
    return CNN1DModel(SPECS, CNN1DHParams(n_filters=4, kernel_size=3, n_layers=1))


class _Record(Callback):
    """Keeps every epoch's logs that the tests look at."""
    name: ClassVar[str] = 'record'

    def __init__(self, sink: List[dict]):
        self.sink = sink

    def on_epoch_end(self, epoch, logs) -> bool:
        self.sink.append({'epoch': epoch, 'val_loss': logs['val_loss'], 'val_acc': logs['val_acc'],
                          'lr': [g['lr'] for g in logs['optimizer_state']['param_groups']]})
        return False

    def clone(self):
        return _Record(self.sink)

    def to_dict(self):
        return {}


class _Kill(Callback):
    """Raises at the first batch after a given number of epochs: a job killed mid-training."""
    name: ClassVar[str] = 'kill'

    def __init__(self, after_epochs: int):
        self.after_epochs, self._done = after_epochs, 0

    def reset(self):
        self._done = 0

    def on_epoch_end(self, epoch, logs) -> bool:
        self._done = epoch + 1
        return False

    def on_batch_start(self, X, y):
        if self._done >= self.after_epochs:
            raise RuntimeError('killed')
        return X, y

    def clone(self):
        return _Kill(self.after_epochs)

    def to_dict(self):
        return {}


class TestModelSelection:
    def _values(self, callback, values):
        """Feeds callback a val_acc per epoch; returns the epoch it selected."""
        callback.reset()
        for epoch, value in enumerate(values):
            callback.on_epoch_end(epoch, {'val_acc': value, 'val_loss': 1.0, 'model_state': {},
                                          'optimizer_state': {'state': {}}})
        return callback.best_epoch

    def test_ties_pick_the_first_or_the_last_equal_epoch(self):
        values = [0.5, 0.7, 0.6, 0.7, 0.7]
        assert self._values(BestModelCallback(monitor='val_acc'), values) == 2
        assert self._values(BestModelCallback(monitor='val_acc', ties='last'), values) == 5
        early = dict(monitor='val_acc', mode='max', patience=10, min_delta=0.0)
        assert self._values(EarlyStoppingCallback(**early), values) == 2
        assert self._values(EarlyStoppingCallback(**early, ties='last'), values) == 5

    def test_a_tie_does_not_reset_the_patience(self):
        callback = EarlyStoppingCallback(monitor='val_acc', mode='max', patience=2, min_delta=0.0, ties='last')
        callback.reset()
        logs = {'val_loss': 1.0, 'model_state': {}, 'optimizer_state': {'state': {}}}
        stops = [callback.on_epoch_end(e, {**logs, 'val_acc': v}) for e, v in enumerate([0.5, 0.5, 0.5])]
        assert stops == [False, False, True] and callback.best_epoch == 3

    def test_min_rel_delta_needs_an_improvement_of_that_fraction(self):
        callback = BestModelCallback(monitor='val_loss', mode='min', min_rel_delta=0.01)
        callback.reset()
        for epoch, loss in enumerate([1.0, 0.995, 0.98]):
            callback.on_epoch_end(epoch, {'val_loss': loss, 'model_state': {}, 'optimizer_state': {'state': {}}})
        assert callback.best_epoch == 3 and callback._best_value == 0.98

    def test_min_rel_delta_is_a_fraction_of_the_magnitude(self):
        callback = BestModelCallback(monitor='val_loss', mode='min', min_rel_delta=0.01)
        callback.reset()
        for epoch, value in enumerate([-1.0, -1.005, -1.02]):
            callback.on_epoch_end(epoch, {'val_loss': value, 'model_state': {}, 'optimizer_state': {'state': {}}})
        assert callback.best_epoch == 3

    def test_one_selecting_callback_per_config(self):
        with pytest.raises(ValueError, match='Only one callback may select'):
            TrainerConfig(callbacks=[EarlyStoppingCallback(), BestModelCallback()])

    def test_the_optimizer_state_is_kept_only_when_asked_and_as_a_copy(self):
        with cpu_only():
            X, y = _data()
            for keep in (False, True):
                torch.manual_seed(0)
                trainer = Trainer(_model(), CPU, TrainerConfig(n_epochs=4, batch_size=8, callbacks=[BestModelCallback()]))
                outcome = trainer.fit(X, y, LabelEncoder().fit(y), X, y, keep_best_optimizer_state=keep)
                assert (outcome.best_optimizer_state is not None) == keep
            last_step = trainer._selector.best_optimizer_state['state'][0]['step']
            assert float(last_step) == outcome.best_epoch * 5        # 40 trials / 8 per batch


class TestEvalInParts:
    def test_a_set_up_to_the_part_size_is_one_forward_and_a_larger_one_near_equal_parts(self):
        with cpu_only():
            model = _model().eval()
            sizes: List[int] = []
            model.register_forward_hook(lambda m, i, o: sizes.append(len(i[0])))
            with torch.no_grad():
                for n, expected in [(EVAL_BATCH_SIZE, [EVAL_BATCH_SIZE]), (EVAL_BATCH_SIZE + 1, [129, 128]), (600, [200] * 3)]:
                    sizes.clear()
                    X = torch.randn(n, 3, 32)
                    logits = eval_logits(model, X)
                    assert sizes == expected and logits.shape == (n, 2)
                    parts = torch.cat([model(part) for part in torch.tensor_split(X, len(expected))])
                    assert torch.equal(logits, parts)

    def test_validation_and_predict_cover_every_trial(self):
        with cpu_only():
            X, y = _data(n=600)
            torch.manual_seed(0)
            model = NNWrapper(_model(), SingleRun(TrainerConfig(n_epochs=1, batch_size=64, callbacks=[BestModelCallback()])),
                              device='cpu')
            model.fit(X, y, X, y)
            assert model.predict(X).shape == (600,)
            trainer = Trainer(model.model, CPU, TrainerConfig())
            assert trainer.eval_loss(X, y) == pytest.approx(
                torch.nn.functional.cross_entropy(model.model.eval()(torch.from_numpy(X)), torch.from_numpy(y)).item(), rel=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='needs CUDA')
def test_gpu_predictions_come_from_float32_logits():
    X, y = _data()
    torch.manual_seed(0)
    model = NNWrapper(_model(), SingleRun(TrainerConfig(n_epochs=1, batch_size=8, callbacks=[])), device='cuda')
    model.fit(X, y)
    dtypes = []
    model.model.register_forward_hook(lambda m, i, o: dtypes.append(o.dtype))
    predictions = model.predict(X)
    assert dtypes == [torch.float32]
    with torch.no_grad():
        logits = model.model.eval()(torch.from_numpy(X).cuda())
    assert np.array_equal(predictions, logits.argmax(dim=1).cpu().numpy())


class TestOptimizerState:
    def test_the_per_parameter_state_moves_and_the_hyperparameters_stay(self):
        param = torch.nn.Parameter(torch.ones(3))
        first = torch.optim.Adam([param], lr=1e-2)
        param.grad = torch.ones(3)
        first.step()
        saved = copy.deepcopy(first.state_dict())
        second = torch.optim.Adam([param], lr=5e-4)
        Trainer._load_optimizer_state(second, first.state_dict())
        assert second.param_groups[0]['lr'] == 5e-4
        assert torch.equal(second.state[param]['exp_avg'], first.state[param]['exp_avg'])
        second.step()
        assert torch.equal(first.state_dict()['state'][0]['exp_avg'], saved['state'][0]['exp_avg'])


class TestSingleRun:
    def test_fit_info_reports_the_run(self):
        with cpu_only():
            X, y = _data()
            torch.manual_seed(0)
            model = NNWrapper(_model(), SingleRun(TrainerConfig(
                n_epochs=6, batch_size=8, callbacks=[EarlyStoppingCallback(patience=2)])), device='cpu')
            model.fit(X, y, X, y)
            info = model.fit_info()
            assert set(info) == {'epochs', 'best_epoch', 'stopped_by'}
            assert 1 <= info['best_epoch'] <= info['epochs'] <= 6

    def test_drop_last_trains_on_full_batches_only(self):
        with cpu_only():
            X, y = _data()                                              # 40 trials
            for drop_last, trained in ((False, 40), (True, 32)):
                seen = []
                model = _model()
                model.register_forward_pre_hook(lambda m, args: seen.append(len(args[0])) if m.training else None)
                Trainer(model, CPU, TrainerConfig(n_epochs=1, batch_size=16, drop_last=drop_last, callbacks=[])).fit(
                    X, y, LabelEncoder().fit(y))
                assert sum(seen) == trained and set(seen) <= {16, 8}
            with pytest.raises(ValueError, match='every batch would be dropped'):
                Trainer(_model(), CPU, TrainerConfig(n_epochs=1, batch_size=64, drop_last=True, callbacks=[])).fit(
                    X, y, LabelEncoder().fit(y))

    def test_a_training_procedure_is_required(self):
        with pytest.raises(TypeError, match='training procedure'):
            NNWrapper(_model(), TrainerConfig())


class TestRetrainOnValidation:
    def _config(self, **kwargs):
        return TrainerConfig(batch_size=8, **{'n_epochs': 6, 'callbacks': [BestModelCallback(monitor='val_loss', mode='min')],
                                              **kwargs})

    def test_construction_checks(self):
        with pytest.raises(ValueError, match='selects the model'):
            RetrainOnValidation(TrainerConfig(callbacks=[LoggerCallback()]))
        with pytest.raises(ValueError, match='same optimizer'):
            RetrainOnValidation(self._config(), retrain_config=self._config(optimizer='sgd'))
        with pytest.raises(ValueError, match='monitor_on'):
            RetrainOnValidation(self._config(), monitor_on='test')

    def test_needs_validation_trials(self):
        with cpu_only():
            X, y = _data()
            model = NNWrapper(_model(), RetrainOnValidation(self._config()), device='cpu')
            with pytest.raises(ValueError, match='validation'):
                model.fit(X, y)

    def test_phase2_trains_on_both_sets_and_stops_at_the_target_or_its_cap(self):
        with cpu_only():
            X, y = _data(seed=0)
            X_val, y_val = _data(n=16, seed=1)
            log: List[dict] = []
            torch.manual_seed(0)
            procedure = RetrainOnValidation(self._config(callbacks=[BestModelCallback(monitor='val_loss', mode='min'),
                                                                    _Record(log)]))
            model = NNWrapper(_model(), procedure, device='cpu')
            model.fit(X, y, X_val, y_val)
            info = model.fit_info()
            assert info['phase2_max_epochs'] == info['best_epoch']
            assert 1 <= info['phase2_epochs'] <= info['phase2_max_epochs']
            phase2 = log[info['phase1_epochs']:]
            assert len(phase2) == info['phase2_epochs']
            reached = [r['val_loss'] < info['target'] for r in phase2]
            assert info['reached_target'] == reached[-1] and not any(reached[:-1])

    def test_the_check_before_training_counts_as_an_epoch(self):
        with cpu_only():
            X, y = _data(seed=0)
            X_val, y_val = _data(n=16, seed=1)
            torch.manual_seed(0)
            procedure = RetrainOnValidation(self._config(), max_epochs=1, check_before_training=True)
            model = NNWrapper(_model(), procedure, device='cpu')
            model.fit(X, y, X_val, y_val)
            info = model.fit_info()
            assert info['phase2_epochs'] == 0
            # nothing trained after phase 1: the model is still the selected one, and the target its loss
            target = Trainer(model.model, CPU, self._config()).eval_loss(X, y)
            assert info['target'] == target

    def test_round_trip_through_a_dict(self):
        procedure = RetrainOnValidation(self._config(), retrain_config=self._config(lr=1e-4), monitor_on='train_and_validation',
                                        max_epochs=500, target_inclusive=True)
        again = BaseTrainingProcedure.from_dict(procedure.to_dict())
        assert isinstance(again, RetrainOnValidation) and again.to_dict() == procedure.to_dict()

    def test_a_resumed_fit_skips_a_finished_phase1(self, tmp_path, capsys):
        with cpu_only():
            X, y = _data(seed=0)
            X_val, y_val = _data(n=16, seed=1)
            callbacks = [BestModelCallback(monitor='val_loss', mode='min'), CheckpointCallback(str(tmp_path), every_n_epochs=4)]
            first = NNWrapper(_model(), RetrainOnValidation(self._config(callbacks=callbacks)), device='cpu')
            first.set_run_id('run')
            first.fit(X, y, X_val, y_val)
            assert {p.name for p in tmp_path.iterdir()} == {
                'checkpoint_run_phase1.pt', 'checkpoint_run_phase1_done.pt', 'checkpoint_run_phase2.pt'}

            # a refit of the finished work (e.g. after a kill later in the same combination) trains nothing
            second = NNWrapper(_model(), RetrainOnValidation(self._config(callbacks=callbacks)), device='cpu')
            second.set_run_id('run')
            capsys.readouterr()
            second.fit(X, y, X_val, y_val)
            out = capsys.readouterr().out
            assert 'Phase 1 already done' in out and 'Resumed from epoch' in out
            assert second.fit_info() == first.fit_info()
            assert all(torch.equal(a, b) for a, b in zip(first.model.state_dict().values(), second.model.state_dict().values()))


class TestRandomCrop:
    """Whole 48-sample trials, a random 32-sample crop for training and the window [8, 40) for evaluation."""

    @staticmethod
    def _split():
        X, y = _data(n=40, seed=0, n_times=48)
        X_val, y_val = _data(n=16, seed=1, n_times=48)
        X, y, X_val, y_val, _, _ = RandomCropAugmentation(window_size=32)(X, y, X_val, y_val, X_val, y_val)
        assert X.shape[2] == X_val.shape[2] == 48                       # the validation trials arrive whole
        return X, y, X_val, y_val

    @staticmethod
    def _config(eval_start=8, n_epochs=4, extra=()):
        return TrainerConfig(batch_size=8, n_epochs=n_epochs, callbacks=[
            AugmentationCallback([RandomCropAugmentation(window_size=32, eval_start=eval_start)]),
            BestModelCallback(monitor='val_loss', mode='min'), *extra])

    @staticmethod
    def _fit(procedure, X, y, X_val, y_val, run_id=None):
        forwards = []
        torch.manual_seed(0)
        model = NNWrapper(_model(), procedure, device='cpu')
        if run_id is not None:
            model.set_run_id(run_id)
        model.model.register_forward_pre_hook(lambda m, args: forwards.append((m.training, tuple(args[0].shape))))
        model.fit(X, y, X_val, y_val)
        return model, forwards

    def test_single_run_validates_on_the_window(self):
        with cpu_only():
            _, forwards = self._fit(SingleRun(self._config()), *self._split())
        assert {shape for _, shape in forwards} == {(8, 3, 32), (16, 3, 32)}

    @pytest.mark.parametrize('procedure', [SingleRun, RetrainOnValidation])
    def test_predict_cuts_the_test_trials_on_the_validation_window(self, procedure):
        X, y, X_val, y_val = self._split()
        with cpu_only():
            model, _ = self._fit(procedure(self._config()), X, y, X_val, y_val)
            seen = []
            model.model.register_forward_pre_hook(lambda m, args: seen.append(args[0]))
            model.predict(X_val)
        assert len(seen) == 1 and torch.equal(seen[0], torch.from_numpy(X_val[:, :, 8:40]))

    def test_a_saved_and_loaded_model_predicts_as_before(self, tmp_path):
        X, y, X_val, y_val = self._split()
        with cpu_only():
            model, _ = self._fit(SingleRun(self._config()), X, y, X_val, y_val)
            model.save(str(tmp_path / 'model.pt'))
            again = NNWrapper.load(str(tmp_path / 'model.pt'))
            assert again.training.to_dict() == model.training.to_dict()
            assert np.array_equal(again.predict(X_val), model.predict(X_val))

    def test_trials_the_network_is_not_built_for_are_reported(self):
        X, y, X_val, y_val = self._split()
        with cpu_only():
            with pytest.raises(ValueError, match='network is built for'):    # no crop: whole 48-sample trials
                self._fit(SingleRun(TrainerConfig(batch_size=8, n_epochs=1)), X, y, X_val, y_val)
            short = TrainerConfig(batch_size=8, n_epochs=1, callbacks=[
                AugmentationCallback([RandomCropAugmentation(window_size=24)])])
            with pytest.raises(ValueError, match='network is built for'):    # a crop of another size
                self._fit(SingleRun(short), X, y, X_val, y_val)
            with pytest.raises(ValueError, match='cut them through'):        # whole validation trials straight to a run
                Trainer(_model(), CPU, self._config()).fit(X, y, LabelEncoder().fit(y), X_val, y_val)

    @pytest.mark.parametrize('monitor_on', ['validation', 'train_and_validation'])
    def test_phase2_crops_the_validation_trials_too_and_every_evaluation_sees_the_window(self, monitor_on):
        with cpu_only():
            model, forwards = self._fit(RetrainOnValidation(self._config(), monitor_on=monitor_on, max_epochs=3),
                                        *self._split())
        info = model.fit_info()
        assert info['phase2_epochs'] >= 1 and {shape[1:] for _, shape in forwards} == {(3, 32)}
        trained = sum(shape[0] for training, shape in forwards if training)
        assert trained == 40 * info['phase1_epochs'] + (40 + 16) * info['phase2_epochs']

    def test_the_target_is_the_loss_on_the_training_trials_window(self):
        X, y, X_val, y_val = self._split()
        with cpu_only():
            model, _ = self._fit(RetrainOnValidation(self._config(), max_epochs=1, check_before_training=True),
                                 X, y, X_val, y_val)
            assert model.fit_info()['phase2_epochs'] == 0                   # still phase 1's model
            assert model.fit_info()['target'] == Trainer(model.model, CPU, self._config()).eval_loss(X[:, :, 8:40], y)

    def test_trials_that_cannot_be_joined_or_compared_are_reported(self):
        X, y, X_val, y_val = self._split()
        with cpu_only():
            with pytest.raises(ValueError, match='arrive as the training trials do'):
                self._fit(RetrainOnValidation(self._config()), X, y, X_val[:, :, 8:40], y_val)
            X_flat = X.copy()
            X_flat[0] = 0.0                                                 # the check does not look at the values
            with pytest.raises(ValueError, match='evaluate the trials differently'):
                self._fit(RetrainOnValidation(self._config(), retrain_config=self._config(eval_start=0)),
                          X_flat, y, X_val, y_val)
            model, _ = self._fit(RetrainOnValidation(self._config(), retrain_config=self._config(), max_epochs=1),
                                 X, y, X_val, y_val)                         # equal configs pass
            assert model.fit_info()['phase2_epochs'] == 1

    def test_a_resumed_fit_skips_a_finished_phase1(self, tmp_path):
        X, y, X_val, y_val = self._split()
        config = self._config(extra=[CheckpointCallback(str(tmp_path), every_n_epochs=4)])
        with cpu_only():
            first, _ = self._fit(RetrainOnValidation(config, monitor_on='train_and_validation', max_epochs=2),
                                 X, y, X_val, y_val, run_id='run')
            second, forwards = self._fit(RetrainOnValidation(config, monitor_on='train_and_validation', max_epochs=2),
                                         X, y, X_val, y_val, run_id='run')
        assert second.fit_info() == first.fit_info() and not any(training for training, _ in forwards)
        assert all(torch.equal(a, b) for a, b in zip(first.model.state_dict().values(), second.model.state_dict().values()))


class TestCheckpointResume:
    def test_a_finished_run_is_not_trained_past_its_stop(self, tmp_path):
        with cpu_only():
            X, y = _data()

            def fit():
                torch.manual_seed(0)
                config = TrainerConfig(n_epochs=20, batch_size=8, callbacks=[
                    EarlyStoppingCallback(patience=2, monitor='val_acc', mode='max', ties='last'),
                    CheckpointCallback(str(tmp_path), every_n_epochs=5)])
                trainer = Trainer(_model(), CPU, config)
                trainer.set_run_id('run')
                return trainer.fit(X, y, LabelEncoder().fit(y), X, y), trainer.model_arch.state_dict()

            first, weights = fit()
            again, weights_again = fit()
            assert first.stopped_by == 'early_stopping' and again == first
            assert all(torch.equal(weights[k], weights_again[k]) for k in weights)

    def test_without_a_run_id_nothing_resumes(self, tmp_path, capsys):
        with cpu_only():
            X, y = _data()
            config = TrainerConfig(n_epochs=2, batch_size=8, callbacks=[CheckpointCallback(str(tmp_path), every_n_epochs=1)])
            for _ in range(2):
                Trainer(_model(), CPU, config).fit(X, y, LabelEncoder().fit(y))
            assert 'Resuming' not in capsys.readouterr().out

    def test_a_resumed_run_ends_bit_identical_to_an_uninterrupted_one(self, tmp_path):
        """The scheduler, the callbacks and the random generators (shuffling, dropout) resume where they were."""
        with cpu_only():
            X, y = _data()

            def run(callbacks):
                log: List[dict] = []
                set_global_seed(0)
                config = TrainerConfig(n_epochs=6, batch_size=8, scheduler='cosine', callbacks=[
                    EarlyStoppingCallback(patience=50), _Record(log), *callbacks])
                trainer = Trainer(_model(), CPU, config)
                trainer.set_run_id('run')
                trainer.fit(X, y, LabelEncoder().fit(y), X, y)
                return log, trainer

            whole, uninterrupted = run([])
            checkpoint = CheckpointCallback(str(tmp_path), every_n_epochs=1)
            with pytest.raises(RuntimeError, match='killed'):
                run([checkpoint, _Kill(after_epochs=3)])
            saved = torch.load(tmp_path / 'checkpoint_run.pt', map_location='cpu', weights_only=False)
            assert saved['epoch'] == 2 and saved['scheduler_state']['last_epoch'] == 3
            assert saved['callbacks_state']['early_stopping']['best_epoch'] >= 1

            resumed, trainer = run([checkpoint])
            assert [r['epoch'] for r in resumed] == [3, 4, 5]
            assert [r['lr'] for r in resumed] == [r['lr'] for r in whole[3:]]
            assert trainer._selector.best_epoch == uninterrupted._selector.best_epoch
            assert [r['val_loss'] for r in resumed] == [r['val_loss'] for r in whole[3:]]
            weights, expected = trainer.model_arch.state_dict(), uninterrupted.model_arch.state_dict()
            assert all(torch.equal(weights[k], expected[k]) for k in expected)
