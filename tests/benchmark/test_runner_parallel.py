# tests/benchmark/test_runner_parallel.py
"""
Tests for BenchmarkRunner's parallel (GPU pool / CPU pool) execution path,
using the in-memory DummySyntheticDataset so this stays fast.

Covers a real bug: parallel.gpu_ids resolves to an empty list when no GPU
hardware is available (torch.cuda.device_count() == 0). Before the fix,
running a GPU-kind model combination in that situation crashed with an
opaque ZeroDivisionError from `gpu_ids[i % len(gpu_ids)]` inside a
background thread whose exception was silently swallowed by
threading.Thread (join() does not re-raise) - the run would appear to
"succeed" with the GPU combination simply missing from the results. It now
raises a clear RuntimeError that actually propagates out of run().
"""

from __future__ import annotations

import pytest

from src.benchmark.config import BenchmarkConfig, ModelEntry
from src.benchmark.parallel_config import ParallelConfig, ResourceKind
from src.benchmark.runner import BenchmarkRunner
from src.models.cnn1d_model import CNN1DHParams, CNN1DModel
from src.models.classifiers.pipeline_classifier import PipelineClassifier
from src.models.classifiers.svm_classifier import SVMClassifier
from src.models.encoders.hjorth_encoder import HjorthEncoder, HjorthHParams
from src.models.wrappers.encoder_classifier_wrapper import EncoderClassifierWrapper
from src.models.wrappers.nn_wrapper import NNWrapper
from src.training.procedures import SingleRun
from src.training.trainer_config import TrainerConfig
from ._helpers import dummy_entry, fixed_split


def _nn_model(name='CNN1D') -> ModelEntry:
    return ModelEntry(name, lambda specs: NNWrapper(
        nn_model=CNN1DModel(specs, CNN1DHParams(n_filters=8, kernel_size=3, n_layers=1)),
        # no validation split is used below (validation_ratio=0.0), so skip
        # the default EarlyStoppingCallback: it requires val_loss in logs.
        training=SingleRun(TrainerConfig(n_epochs=1, batch_size=4, callbacks=[])),
        device='cpu',
    ), resource=ResourceKind.GPU)


def _classical_model(name='Hjorth+SVM') -> ModelEntry:
    return ModelEntry(name, lambda specs: EncoderClassifierWrapper(
        encoder=HjorthEncoder(specs=specs, hparams=HjorthHParams()),
        classifier=PipelineClassifier(classifier=SVMClassifier(), param_grid={}),
    ))


class TestGpuPoolWithoutGpu:
    def test_gpu_kind_combo_raises_clear_error_without_gpu(self, tmp_path, monkeypatch):
        """parallel.gpu_ids=[] with no GPU hardware must fail loudly with an
        actionable message, not silently run on CPU and not crash with a
        bare ZeroDivisionError."""
        monkeypatch.setattr('torch.cuda.device_count', lambda: 0)

        config = BenchmarkConfig(
            name='no_gpu_test',
            datasets=[dummy_entry()],
            models=[_nn_model()],
            evaluation=fixed_split(test_ratio=0.3, validation_ratio=0.0),
            output_dir=str(tmp_path / 'bench_out'),
            seeds=[42],
            parallel=ParallelConfig(gpu_ids=[]),
            verbose=0,
        )

        with pytest.raises(RuntimeError, match='no GPU is available'):
            BenchmarkRunner(config).run()

    def test_cpu_only_combos_unaffected_by_missing_gpu(self, tmp_path, monkeypatch):
        """No GPU-kind combinations at all -> the empty gpu_ids never gets
        touched, CPU-kind combos must still run fine."""
        monkeypatch.setattr('torch.cuda.device_count', lambda: 0)

        config = BenchmarkConfig(
            name='cpu_only_test',
            datasets=[dummy_entry()],
            models=[_classical_model()],
            evaluation=fixed_split(test_ratio=0.3, validation_ratio=0.0),
            output_dir=str(tmp_path / 'bench_out'),
            seeds=[42],
            parallel=ParallelConfig(gpu_ids=[]),
            verbose=0,
        )

        result = BenchmarkRunner(config).run()
        assert len(result.combinations) == 1  # 1 dataset x 1 model x 1 seed
        assert not result.combinations[0].failed, result.combinations[0].error
        assert len(result.combinations[0].per_subject) == 2  # both subjects evaluated

    def test_gpu_kind_combo_works_when_gpu_ids_given_explicitly(self, tmp_path, monkeypatch):
        """Even with device_count() mocked to 0, explicit gpu_ids in config
        must be trusted as-is (resolved_gpu_ids only auto-detects when
        gpu_ids is empty)."""
        monkeypatch.setattr('torch.cuda.device_count', lambda: 0)
        monkeypatch.setattr('torch.cuda.is_available', lambda: False)
        monkeypatch.setattr('torch.cuda.set_device', lambda i: None)

        config = BenchmarkConfig(
            name='explicit_gpu_ids_test',
            datasets=[dummy_entry()],
            models=[_nn_model()],
            evaluation=fixed_split(test_ratio=0.3, validation_ratio=0.0),
            output_dir=str(tmp_path / 'bench_out'),
            seeds=[42],
            parallel=ParallelConfig(gpu_ids=[0]),
            verbose=0,
        )

        result = BenchmarkRunner(config).run()
        assert len(result.combinations) == 1
        assert not result.combinations[0].failed, result.combinations[0].error
        assert len(result.combinations[0].per_subject) == 2
