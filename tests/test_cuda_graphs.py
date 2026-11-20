# tests/test_cuda_graphs.py
"""
Tests for src/training/cuda_graphs.py and its use by Trainer.fit.

CPU (always run):
  - mode and registry path resolution (configure / environment / .env), registry lookup,
    fingerprint check, RNN rule
CUDA (skipped without a GPU), real Trainer on small synthetic data, final weights compared
bit-for-bit with a pure eager fit from the same initial state:
  - a plain model is graphed and identical
  - lazy layers (materialized by an eager step first) are graphed and identical
  - a forward that re-allocates a parameter (`w.data = ...`) falls back to eager, identical
  - a forward that updates a parameter in place (non-idempotently) is graphed and identical
  - Python-side randomness in forward is caught on first replay, the fit is rerun in eager, identical
  - a validation set forwarded in several parts that start at unaligned rows is graphed and identical
"""

import importlib
import os
import random
import sys
import uuid

import numpy as np
import pytest
import torch
import torch.nn as nn
import yaml

import src.utils.setup_seed  # noqa: F401  (sets the framework's cuDNN determinism flags)
from src.config.env import PROJECT_ROOT
from src.training import cuda_graphs
from src.training.trainer import Trainer
from src.training.trainer_config import TrainerConfig


class _Adapter:
    def transform(self, X):
        return torch.from_numpy(np.asarray(X, dtype=np.float32))


class _Plain(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_adapter = _Adapter()
        self.net = nn.Sequential(nn.Conv1d(4, 8, 5), nn.BatchNorm1d(8), nn.ELU(), nn.Dropout(0.3),
                                 nn.Flatten(), nn.Linear(8 * 28, 2))

    def forward(self, x):
        return self.net(x)


class _Lazy(_Plain):
    def __init__(self):
        super().__init__()
        self.net[-1] = nn.LazyLinear(2)


class _Renorm(_Plain):
    def forward(self, x):
        conv = self.net[0]
        conv.weight.data = torch.renorm(conv.weight.data, p=2, dim=0, maxnorm=1.0)
        return self.net(x)


class _InPlaceDecay(_Plain):
    # updates a parameter in place in forward (like a max-norm constraint), but not idempotently:
    # every extra forward changes the weights, so the graphed fit must run exactly as many as eager
    def forward(self, x):
        with torch.no_grad():
            self.net[0].weight.mul_(0.999)
        return self.net(x)


class _PyRandom(_Plain):
    def forward(self, x):
        if self.training and random.random() < 0.5:
            x = x.flip(-1)
        return self.net(x)


class _WithRNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.rnn = nn.GRU(4, 8, batch_first=True)


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.delenv('EEG_CUDA_GRAPHS', raising=False)
    monkeypatch.delenv('EEG_CUDA_GRAPHS_REGISTRY', raising=False)
    cuda_graphs.configure(mode=None, registry=str(tmp_path / 'user.yaml'))
    cuda_graphs.REPORT.clear()
    yield
    cuda_graphs.configure(mode=None, registry=None)
    cuda_graphs.REPORT.clear()


def _register(tmp_path, model):
    path = tmp_path / 'user.yaml'
    path.write_text(yaml.safe_dump({cuda_graphs.model_name(model): {'source_hash': cuda_graphs.model_fingerprint(model)}}))


_CUDA = torch.device('cuda')
_CPU = torch.device('cpu')


# ── decision rules ────────────────────────────────────────────────────────────

class TestDecision:
    def test_default_mode_is_auto(self):
        assert cuda_graphs.get_mode() == 'auto'

    def test_env_var_sets_mode(self, monkeypatch):
        monkeypatch.setenv('EEG_CUDA_GRAPHS', 'off')
        assert cuda_graphs.get_mode() == 'off'

    def test_configure_overrides_env(self, monkeypatch, tmp_path):
        monkeypatch.setenv('EEG_CUDA_GRAPHS', 'off')
        cuda_graphs.configure(mode='force', registry=str(tmp_path / 'user.yaml'))
        assert cuda_graphs.get_mode() == 'force'

    def test_invalid_mode_raises(self):
        with pytest.raises(ValueError):
            cuda_graphs.configure(mode='always')

    def test_unregistered_model_is_not_graphed(self):
        assert cuda_graphs._decide(_Plain(), _CUDA) == (False, 'not validated')

    def test_registered_model_is_graphed(self, tmp_path):
        _register(tmp_path, _Plain())
        assert cuda_graphs._decide(_Plain(), _CUDA)[0] is True

    def test_fingerprint_mismatch_is_not_graphed(self, tmp_path):
        (tmp_path / 'user.yaml').write_text(yaml.safe_dump({'_Plain': {'source_hash': 'stale'}}))
        use, reason = cuda_graphs._decide(_Plain(), _CUDA)
        assert use is False and 'source changed' in reason

    def test_registry_path_from_environment(self, monkeypatch, tmp_path):
        cuda_graphs.configure(mode=None, registry=None)
        monkeypatch.setenv('EEG_CUDA_GRAPHS_REGISTRY', str(tmp_path / 'other.yaml'))
        assert cuda_graphs.registry_path() == tmp_path / 'other.yaml'

    def test_relative_registry_path_is_from_project_root(self, monkeypatch):
        cuda_graphs.configure(mode=None, registry=None)
        monkeypatch.setenv('EEG_CUDA_GRAPHS_REGISTRY', 'configs/x.yaml')
        assert cuda_graphs.registry_path() == PROJECT_ROOT / 'configs' / 'x.yaml'

    def test_default_registry_is_in_configs(self):
        cuda_graphs.configure(mode=None, registry=None)
        assert cuda_graphs.registry_path() == PROJECT_ROOT / 'configs' / 'cuda_graphs_validated.yaml'

    def test_cpu_is_never_graphed(self, tmp_path):
        _register(tmp_path, _Plain())
        assert cuda_graphs._decide(_Plain(), _CPU)[0] is False

    def test_rnn_is_never_graphed_even_forced(self, tmp_path):
        cuda_graphs.configure(mode='force', registry=str(tmp_path / 'user.yaml'))
        assert cuda_graphs._decide(_WithRNN(), _CUDA)[0] is False

    def test_off_wins_over_registry(self, tmp_path):
        _register(tmp_path, _Plain())
        cuda_graphs.configure(mode='off', registry=str(tmp_path / 'user.yaml'))
        assert cuda_graphs._decide(_Plain(), _CUDA)[0] is False

    def test_fingerprint_ignores_library_sources(self):
        # Only library modules (torch) -> no project file contributes; a class defined here does.
        lib_only = nn.Sequential(nn.Linear(2, 2))
        assert cuda_graphs.model_fingerprint(lib_only) == cuda_graphs.model_fingerprint(nn.Sequential(nn.ReLU()))
        assert cuda_graphs.model_fingerprint(_Plain()) != cuda_graphs.model_fingerprint(lib_only)


def _make_package(tmp_path, helper_body='    return x * 2\n'):
    """A throwaway package: model.py (class M(Base), uses helper.f), base.py, helper.py."""
    name = f'cg_pkg_{uuid.uuid4().hex[:8]}'
    pkg = tmp_path / name
    pkg.mkdir()
    (pkg / '__init__.py').write_text('')
    (pkg / 'base.py').write_text('import torch.nn as nn\n\nclass Base(nn.Module):\n    pass\n')
    (pkg / 'helper.py').write_text('def f(x):\n' + helper_body)
    (pkg / 'model.py').write_text(
        f'import torch.nn as nn\nfrom {name}.base import Base\nfrom {name}.helper import f\n\n'
        'class M(Base):\n    def __init__(self):\n        super().__init__()\n        self.lin = nn.Linear(2, 2)\n'
        '    def forward(self, x):\n        return f(self.lin(x))\n')
    sys.path.insert(0, str(tmp_path))
    importlib.invalidate_caches()
    try:
        return name, importlib.import_module(f'{name}.model')
    finally:
        sys.path.remove(str(tmp_path))


class TestFingerprint:
    def test_covers_base_classes_and_helpers_of_the_package(self, tmp_path):
        name, mod = _make_package(tmp_path)
        files = {os.path.basename(f) for f in cuda_graphs.model_source_files(mod.M())}
        assert {'model.py', 'base.py', 'helper.py'} <= files
        assert files == {'model.py', 'base.py', 'helper.py'}  # no torch, site-packages or standard library files

    def test_helper_change_changes_fingerprint(self, tmp_path):
        _, a = _make_package(tmp_path)
        _, b = _make_package(tmp_path, helper_body='    return x * 3\n')
        assert cuda_graphs.model_fingerprint(a.M()) != cuda_graphs.model_fingerprint(b.M())

    def test_same_sources_same_fingerprint_across_packages(self, tmp_path):
        _, a = _make_package(tmp_path)
        _, b = _make_package(tmp_path)
        # model.py differs only in the package name it imports from -> different file content;
        # helper.py and base.py are identical, so their digests match
        assert cuda_graphs._file_digest(os.path.join(os.path.dirname(a.__file__), 'helper.py')) == \
            cuda_graphs._file_digest(os.path.join(os.path.dirname(b.__file__), 'helper.py'))

    def test_file_read_once_per_process(self, tmp_path):
        # Editing a source file while a run is going must not change that run's fingerprint.
        _, mod = _make_package(tmp_path)
        before = cuda_graphs.model_fingerprint(mod.M())
        helper = os.path.join(os.path.dirname(mod.__file__), 'helper.py')
        with open(helper, 'a') as fh:
            fh.write('# edited while running\n')
        assert cuda_graphs.model_fingerprint(mod.M()) == before


# ── Trainer integration (CUDA) ────────────────────────────────────────────────

_rng = np.random.default_rng(0)
_X = _rng.standard_normal((150, 4, 32)).astype(np.float32)  # 64 + 64 + 22: two batch shapes
_Y = _rng.integers(0, 2, 150)
_XV = _rng.standard_normal((40, 4, 32)).astype(np.float32)
_YV = _rng.integers(0, 2, 40)


def _fit(cls, mode, tmp_path):
    cuda_graphs.configure(mode=mode, registry=str(tmp_path / 'user.yaml'))
    torch.manual_seed(0)
    random.seed(0)
    np.random.seed(0)
    model = cls().to(_CUDA)
    trainer = Trainer(model_arch=model, device=_CUDA, config=TrainerConfig(n_epochs=6, batch_size=64))
    trainer.fit(_X, _Y, None, X_val=_XV, y_val=_YV)
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def _assert_identical(a, b):
    assert a.keys() == b.keys()
    for k in a:
        assert torch.equal(a[k], b[k]), k


@pytest.mark.skipif(not torch.cuda.is_available(), reason='needs CUDA')
class TestTrainerGraphs:
    def test_plain_model_graphed_bit_identical(self, tmp_path):
        eager = _fit(_Plain, 'off', tmp_path)
        graphed = _fit(_Plain, 'force', tmp_path)
        _assert_identical(eager, graphed)
        assert cuda_graphs.REPORT['_Plain']['graphed_fits'] == 1

    def test_lazy_model_graphed_bit_identical(self, tmp_path):
        eager = _fit(_Lazy, 'off', tmp_path)
        graphed = _fit(_Lazy, 'force', tmp_path)
        _assert_identical(eager, graphed)
        assert cuda_graphs.REPORT['_Lazy']['graphed_fits'] == 1

    def test_reallocating_forward_falls_back_bit_identical(self, tmp_path):
        eager = _fit(_Renorm, 'off', tmp_path)
        fallback = _fit(_Renorm, 'force', tmp_path)
        _assert_identical(eager, fallback)
        assert cuda_graphs.REPORT['_Renorm'].get('not_graphable', 0) >= 1
        assert cuda_graphs.REPORT['_Renorm'].get('graphed_fits', 0) == 0

    def test_in_place_parameter_update_in_forward_graphed_bit_identical(self, tmp_path):
        eager = _fit(_InPlaceDecay, 'off', tmp_path)
        graphed = _fit(_InPlaceDecay, 'force', tmp_path)
        _assert_identical(eager, graphed)
        assert cuda_graphs.REPORT['_InPlaceDecay']['graphed_fits'] == 1
        assert cuda_graphs.REPORT['_InPlaceDecay'].get('mismatches', 0) == 0

    def test_python_randomness_caught_and_rerun_bit_identical(self, tmp_path):
        eager = _fit(_PyRandom, 'off', tmp_path)
        rerun = _fit(_PyRandom, 'force', tmp_path)
        _assert_identical(eager, rerun)
        assert cuda_graphs.REPORT['_PyRandom']['mismatches'] == 1

    def test_validation_in_parts_graphed_bit_identical(self, tmp_path):
        # 700 validation trials: three parts, the later ones starting at rows whose address is not
        # 16-byte aligned (n_times odd). cuDNN picks its kernel by input alignment, so a graph
        # (fixed buffer) and eager (a view into the set) would differ without a copy per part.
        from src.data.data_specs import DataSpecs
        from src.models.shallow_convnet import ShallowConvNet, ShallowConvNetHParams
        from src.training.callbacks import Callback

        class Losses(Callback):
            name = 'losses'

            def __init__(self, sink):
                self.sink = sink

            def on_epoch_end(self, epoch, logs):
                self.sink.append(logs['val_loss'])
                return False

            def clone(self):
                return Losses(self.sink)

            def to_dict(self):
                return {}

        specs = DataSpecs(n_channels=22, n_classes=2, n_times=1001, sfreq=250.0)
        rng = np.random.default_rng(1)
        X, y = rng.standard_normal((128, 22, 1001)).astype(np.float32), rng.integers(0, 2, 128)
        X_val, y_val = rng.standard_normal((700, 22, 1001)).astype(np.float32), rng.integers(0, 2, 700)

        def fit(mode):
            cuda_graphs.configure(mode=mode, registry=str(tmp_path / 'user.yaml'))
            torch.manual_seed(0)
            losses = []
            model = ShallowConvNet(specs, ShallowConvNetHParams()).to(_CUDA)
            config = TrainerConfig(n_epochs=2, batch_size=64, callbacks=[Losses(losses)])
            Trainer(model_arch=model, device=_CUDA, config=config).fit(X, y, None, X_val=X_val, y_val=y_val)
            return losses, {k: v.detach().clone() for k, v in model.state_dict().items()}

        eager_losses, eager = fit('off')
        graphed_losses, graphed = fit('force')
        assert graphed_losses == eager_losses
        _assert_identical(eager, graphed)
        assert cuda_graphs.REPORT['ShallowConvNet']['graphed_fits'] == 1
        assert cuda_graphs.REPORT['ShallowConvNet'].get('mismatches', 0) == 0

    def test_graph_memory_released_after_fit(self, tmp_path):
        _fit(_Plain, 'force', tmp_path)
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        _fit(_Plain, 'force', tmp_path)
        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated() <= before + 1024 * 1024

    def test_cached_memory_released_before_capture(self, tmp_path, monkeypatch):
        # A capture cannot free cached blocks, so memory cached by earlier eager work must be
        # released before capture_begin (else OOM on large inputs, seen on Schirrmeister2017).
        big = torch.empty(256 * 1024 * 1024 // 4, device=_CUDA)
        del big  # 256 MB now reserved but unallocated
        reserved_at_capture = []
        begin = torch.cuda.CUDAGraph.capture_begin
        def spy(graph, *a, **k):
            reserved_at_capture.append(torch.cuda.memory_reserved())
            return begin(graph, *a, **k)
        monkeypatch.setattr(torch.cuda.CUDAGraph, 'capture_begin', spy)
        cached_before = torch.cuda.memory_reserved()
        _fit(_Plain, 'force', tmp_path)
        assert reserved_at_capture and reserved_at_capture[0] < cached_before - 200 * 1024 * 1024

    def test_all_graphs_of_a_fit_share_one_pool(self, tmp_path, monkeypatch):
        # Two train batch shapes (64, 22) and the validation forward: 3 captures, one shared pool,
        # so graph memory is about the largest capture's peak instead of the sum.
        pools = []
        begin = torch.cuda.CUDAGraph.capture_begin
        def spy(graph, *a, pool=None, **k):
            pools.append(pool)
            return begin(graph, *a, pool=pool, **k)
        monkeypatch.setattr(torch.cuda.CUDAGraph, 'capture_begin', spy)
        _fit(_Plain, 'force', tmp_path)
        assert len(pools) == 3 and pools[0] is not None and all(p == pools[0] for p in pools)
