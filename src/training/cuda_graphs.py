# src/training/cuda_graphs.py
"""
CUDA graph replay of the training step, bit-identical to the eager Trainer loop.

Each distinct batch shape gets one CUDA graph holding forward + loss + backward
(the optimizer step stays eager), and each distinct shape of the validation forward one more.
Replaying a graph launches exactly the kernels eager would launch, with the same
graph-safe RNG stream, so results are bit-for-bit identical - but without the
per-kernel CPU launch overhead that dominates small-batch EEG models (measured
3-4x faster fits on EEGEncoder, DeepConvNet, EEGNet and 5 other architectures).

A graph freezes whatever the forward decides on the Python side at capture time,
so it is only used for architectures that were validated bit-for-bit against
eager (scripts/validate_cuda_graphs.py) and whose source has not changed since
(model_fingerprint: a hash of the non-library source files the model's modules, their base
classes and the helpers they use within the same package come from; stored as `source_hash`):

registry: configs/cuda_graphs_validated.yaml at the project root, or the file named by
EEG_CUDA_GRAPHS_REGISTRY (environment or .env, see src/config/env.py). Written only by
scripts/validate_cuda_graphs.py, never by hand.

Mode, from configure(mode=...) or EEG_CUDA_GRAPHS (environment or .env):
  'auto'  (default) graphs for registered architectures with a matching fingerprint
  'off'   never
  'force' every architecture the generic rules allow (used by the validation script)

Generic rules, checked before any capture (a failure inside a capture corrupts the
process's CUDA RNG state, so nothing may be left to fail there):
  - no nn.RNNBase modules: cuDNN RNN dropout keeps an internal RNG buffer that
    advances on every call and cannot be saved or restored;
  - lazy parameters are materialized by an eager step first;
  - a parameter or buffer re-allocated during a step (e.g. `w.data = ...` in
    forward) makes the model not graphable for that fit;
  - the first replay of every graph is compared bit-for-bit with an eager step
    from the same state (loss, logits, gradients, parameters, buffers, RNG states); any
    difference raises GraphMismatch and the Trainer reruns the fit in eager.

Execution detail only: not part of TrainerConfig, so cache keys are unaffected.
"""

from __future__ import annotations

import copy
import hashlib
import os
import random
import site
import sys
import sysconfig
import types
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.nn.parameter import is_lazy

from src.config.env import CudaGraphsSettings

_MODES = ('off', 'auto', 'force')

_config: Dict[str, Optional[str]] = {'mode': None, 'registry': None}
_announced: set = set()
# Per-model fit outcomes of this process; scripts/validate_cuda_graphs.py checks them.
REPORT: Dict[str, Dict] = {}

StepFn = Callable[[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]


class GraphMismatch(Exception):
    """A graph replay differed from eager: the fit must be rerun in eager."""


class _NotGraphable(Exception):
    pass


# ── configuration ─────────────────────────────────────────────────────────────

def configure(mode: Optional[str] = None, registry: Optional[str] = None) -> None:
    """Override the mode and/or the registry file for this process (else EEG_CUDA_GRAPHS /
    EEG_CUDA_GRAPHS_REGISTRY from the environment or .env)."""
    if mode is not None and mode not in _MODES:
        raise ValueError(f'cuda_graphs mode must be one of {_MODES}, got {mode!r}')
    _config['mode'] = mode
    _config['registry'] = registry


def get_mode() -> str:
    mode = _config['mode'] or CudaGraphsSettings.mode() or 'auto'
    if mode not in _MODES:
        raise ValueError(f'EEG_CUDA_GRAPHS must be one of {_MODES}, got {mode!r}')
    return mode


def registry_path() -> Path:
    return Path(_config['registry']) if _config['registry'] else CudaGraphsSettings.registry()


def load_registry() -> Dict[str, Dict]:
    path = registry_path()
    return (yaml.safe_load(path.read_text()) or {}) if path.exists() else {}


def _library_dirs() -> List[str]:
    # torch, installed packages and the standard library (e.g. abc.ABC / typing.Generic in a model's MRO)
    dirs = [os.path.dirname(torch.__file__)] + site.getsitepackages() + [site.getusersitepackages()]
    dirs += [sysconfig.get_paths()['stdlib'], sysconfig.get_paths()['platstdlib']]
    return [os.path.realpath(d) for d in dirs]


# Digest of each source file as first read by this process. A long run is judged on the source
# it started with: editing a model file while it runs cannot switch its graphs on or off.
_FILE_DIGESTS: Dict[str, str] = {}


def _file_digest(path: str) -> str:
    if path not in _FILE_DIGESTS:
        _FILE_DIGESTS[path] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return _FILE_DIGESTS[path]


def _package(module_name: str) -> str:
    """The package a module belongs to, at most two levels deep: src.models.nn.blocks.x ->
    src.models, pkg.model -> pkg, a top-level script module -> itself."""
    parts = module_name.split('.')
    return '.'.join(parts[:min(2, max(1, len(parts) - 1))])


def model_source_files(model: nn.Module) -> List[str]:
    """Non-library source files whose code can run inside this model's graphs: the modules
    defining its nn.Module classes and all their base classes, plus every module those reference
    (imported helpers, functions, classes) within the same package (see _package), followed
    transitively."""
    libs = _library_dirs()
    seeds = {cls.__module__ for m in model.modules() for cls in type(m).__mro__}
    packages = {_package(name) for name in seeds}
    queue = [sys.modules[name] for name in seeds if name in sys.modules]
    seen, files = set(), set()
    while queue:
        module = queue.pop()
        if module.__name__ in seen:
            continue
        seen.add(module.__name__)
        path = getattr(module, '__file__', None)
        if path is None:
            continue
        path = os.path.realpath(path)
        if any(path.startswith(d + os.sep) for d in libs):
            continue
        files.add(path)
        for value in vars(module).values():
            ref = value if isinstance(value, types.ModuleType) else sys.modules.get(getattr(value, '__module__', None) or '')
            if ref is not None and ref.__name__ not in seen and _package(ref.__name__) in packages:
                queue.append(ref)
    return sorted(files)


def model_fingerprint(model: nn.Module) -> str:
    """sha256 over the contents of model_source_files(model) (paths are ignored, so the
    fingerprint is the same on every machine)."""
    digests = sorted(_file_digest(f) for f in model_source_files(model))
    return hashlib.sha256('\n'.join(digests).encode()).hexdigest()


def model_name(model: nn.Module) -> str:
    return type(model).__name__


def _decide(model: nn.Module, device: torch.device) -> Tuple[bool, str]:
    mode = get_mode()
    if mode == 'off':
        return False, 'mode off'
    if device.type != 'cuda':
        return False, 'not on CUDA'
    if any(isinstance(m, nn.RNNBase) for m in model.modules()):
        return False, 'has RNN modules (cuDNN dropout state cannot be restored)'
    if mode == 'force':
        return True, 'mode force'
    entry = load_registry().get(model_name(model))
    if entry is None:
        return False, 'not validated'
    if entry.get('source_hash') != model_fingerprint(model):
        return False, 'source changed since validation - rerun scripts/validate_cuda_graphs.py'
    return True, 'validated'


def _report(model: nn.Module, key: str) -> None:
    name = model_name(model)
    rec = REPORT.setdefault(name, {'source_hash': model_fingerprint(model), 'graphed_fits': 0,
                                   'eager_fits': 0, 'not_graphable': 0, 'mismatches': 0})
    rec[key] += 1


# ── state helpers ─────────────────────────────────────────────────────────────

_TORCH_SLOTS = ('_parameters', '_buffers', '_modules')


def _rng_state():
    return torch.get_rng_state(), torch.cuda.get_rng_state(), random.getstate(), np.random.get_state()


def _set_rng_state(state) -> None:
    torch.set_rng_state(state[0])
    torch.cuda.set_rng_state(state[1])
    random.setstate(state[2])
    np.random.set_state(state[3])


def _same_rng_state(a, b) -> bool:
    return (torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) and a[2] == b[2]
            and all(np.array_equal(x, y) for x, y in zip(a[3], b[3])))


def _python_state(model: nn.Module) -> Dict[str, Dict]:
    return {name: copy.deepcopy({k: v for k, v in m.__dict__.items() if k not in _TORCH_SLOTS})
            for name, m in model.named_modules()}


def _set_python_state(model: nn.Module, state: Dict[str, Dict]) -> None:
    for name, m in model.named_modules():
        m.__dict__.update(copy.deepcopy(state[name]))


class FitSnapshot:
    """Everything an eager rerun of a fit needs restored: tensors, RNG streams and the plain
    Python attributes of every submodule (e.g. a call counter)."""

    def __init__(self, model: nn.Module):
        self.state = copy.deepcopy(model.state_dict())
        self.rng = _rng_state()
        self.python = _python_state(model)

    def restore(self, model: nn.Module) -> None:
        with torch.no_grad():
            for k, v in model.state_dict().items():
                v.copy_(self.state[k])
        for p in model.parameters():
            p.grad = None
        _set_python_state(model, self.python)
        _set_rng_state(self.rng)


def _ptrs(model: nn.Module) -> List[int]:
    return [t.data_ptr() for t in list(model.parameters()) + list(model.buffers())]


def _release_cache_before_capture() -> None:
    # A capture cannot free cached blocks to satisfy an allocation (cudaFree is illegal while
    # capturing), so memory cached by earlier eager work (e.g. the previous model in the same
    # process) turns into OOM during capture. Seen on Schirrmeister2017 (128 ch, full trials):
    # 24.9 GB reserved but unallocated, capture OOM. Release it right before capturing.
    torch.cuda.synchronize()
    torch.cuda.empty_cache()


_STREAM: List[torch.cuda.Stream] = []


def _side_stream() -> torch.cuda.Stream:
    # One stream for every capture: PyTorch caches a cuBLAS workspace per stream for the
    # life of the process, so a fresh stream per capture grows memory.
    if not _STREAM:
        _STREAM.append(torch.cuda.Stream())
    return _STREAM[0]


# ── graphs ────────────────────────────────────────────────────────────────────

class _GraphedStep:
    """forward + loss + backward of one batch shape in one CUDA graph ("whole network capture"),
    captured with CUDAGraph.capture_begin/end - torch.cuda.graph() would run gc.collect() on every
    capture (~0.5 s with a large Python heap). Replay writes the gradients into static tensors that
    are handed to p.grad (eager: a fresh tensor per step, same values)."""

    def __init__(self, step_fn: StepFn, model: nn.Module, x: torch.Tensor, y: torch.Tensor, pool):
        self.params = [p for p in model.parameters() if p.requires_grad]
        self.sx, self.sy = x.clone(), y.clone()
        ptrs = _ptrs(model)
        stream = _side_stream()
        stream.wait_stream(torch.cuda.current_stream())
        # The wait in `finally` also covers a raise: the caller restores buffers on the current
        # stream, which must not race the warmup's pending BatchNorm updates on the side stream.
        try:
            with torch.cuda.stream(stream):
                for i in range(3):
                    for p in self.params:
                        p.grad = None
                    loss, _ = step_fn(self.sx, self.sy)
                    loss.backward()
                    if i == 0 and _ptrs(model) != ptrs:
                        raise _NotGraphable('a parameter or buffer is re-allocated during the training step')
                for p in self.params:
                    p.grad = None
                loss = None
                _release_cache_before_capture()
                self.graph = torch.cuda.CUDAGraph()
                self.graph.capture_begin(pool=pool)
                try:
                    loss, logits = step_fn(self.sx, self.sy)
                    loss.backward()
                finally:
                    self.graph.capture_end()
        finally:
            torch.cuda.current_stream().wait_stream(stream)
        self.loss, self.logits = loss.detach(), logits.detach()
        self.grads = [p.grad for p in self.params]

    def __call__(self, x: torch.Tensor, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        self.sx.copy_(x)
        self.sy.copy_(y)
        self.graph.replay()
        for p, g in zip(self.params, self.grads):
            p.grad = g
        return self.loss, self.logits


class _GraphedEval:
    """Eval-mode forward of one input shape in one CUDA graph; replay copies the input in."""

    def __init__(self, model: nn.Module, x: torch.Tensor, pool):
        self.sx = x.clone()
        ptrs = _ptrs(model)
        stream = _side_stream()
        stream.wait_stream(torch.cuda.current_stream())
        self.graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.stream(stream), torch.no_grad():
                for _ in range(2):
                    model(self.sx)
                if _ptrs(model) != ptrs:
                    raise _NotGraphable('a parameter or buffer is re-allocated during the validation forward')
                _release_cache_before_capture()
                self.graph.capture_begin(pool=pool)
                try:
                    self.out = model(self.sx)
                finally:
                    self.graph.capture_end()
        finally:
            torch.cuda.current_stream().wait_stream(stream)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        self.sx.copy_(x)
        self.graph.replay()
        return self.out


class GraphedFit:
    """Per-fit graph state used by Trainer: train_step()/val_forward() return None when the caller
    should run its own eager code for that batch."""

    def __init__(self, model: nn.Module, step_fn: StepFn):
        self.model = model
        self.step_fn = step_fn
        self.steps: Dict[tuple, _GraphedStep] = {}
        self.evals: Dict[tuple, _GraphedEval] = {}
        self.off = False
        self.closed = False
        self.pool = None

    @classmethod
    def plan(cls, model: nn.Module, device: torch.device, step_fn: StepFn) -> Optional['GraphedFit']:
        use, reason = _decide(model, device)
        name = model_name(model)
        if name not in _announced:
            _announced.add(name)
            print(f'  CUDA graphs {"on" if use else "off"} for {name} ({reason})')
        if not use:
            _report(model, 'eager_fits')
            return None
        return cls(model, step_fn)

    def _restoring(self, fn):
        """Runs fn (a capture) and puts params, buffers, grads and every RNG stream back as found."""
        rng = _rng_state()
        saved = copy.deepcopy(self.model.state_dict())
        try:
            return fn()
        finally:
            with torch.no_grad():
                for k, v in self.model.state_dict().items():
                    v.copy_(saved[k])
            for p in self.model.parameters():
                p.grad = None
            _set_rng_state(rng)

    def _pool(self):
        """One memory pool for every graph of this fit (train batch shapes and validation), so graph
        memory is about the largest capture's peak rather than the sum of all of them. Safe: the
        graphs replay one at a time on one stream, and each graph's outputs (static loss, logits,
        grads, validation logits) stay referenced, so a later capture only reuses memory another
        graph frees inside its own replay. Measured: same speed, bit-identical weights, peak memory
        ~eager + 9% instead of + 56% with one pool per graph (large validation set)."""
        if self.pool is None:
            self.pool = torch.cuda.graph_pool_handle()
        return self.pool

    def _not_graphable(self, e: Exception) -> None:
        print(f'  CUDA graphs: {model_name(self.model)} not graphable ({e}) - eager for this fit')
        _report(self.model, 'not_graphable')
        self.off = True

    def train_step(self, x: torch.Tensor, y: torch.Tensor) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """Graphed loss/logits with p.grad filled (backward already done), or None: run eager."""
        if self.off:
            return None
        key = (tuple(x.shape), tuple(y.shape), y.dtype)    # labels: class indices or class distributions
        step = self.steps.get(key)
        if step is None:
            if any(is_lazy(p) for p in self.model.parameters()):
                return None  # lazy layers materialize (and draw init RNG) in an eager forward first
            try:
                step = self._restoring(lambda: _GraphedStep(self.step_fn, self.model, x, y, self._pool()))
            except _NotGraphable as e:
                self._not_graphable(e)
                return None
            self.steps[key] = step
            return self._verified_step(step, x, y)
        return step(x, y)

    def _verified_step(self, step: _GraphedStep, x: torch.Tensor, y: torch.Tensor):
        # Parameters are restored too: a forward that updates them in place (e.g. a max-norm
        # constraint) must run once on the state eager would see, not on the eager step's output.
        params = list(self.model.parameters())
        buffers = list(self.model.buffers())
        tensors = params + buffers
        state0 = [t.detach().clone() for t in tensors]
        rng0 = _rng_state()
        python0 = _python_state(self.model)
        loss_e, logits_e = self.step_fn(x, y)
        loss_e.backward()
        loss_e, logits_e = loss_e.detach(), logits_e.detach()
        grads_e = [p.grad for p in params]
        state_e = [t.detach().clone() for t in tensors]
        rng_e = _rng_state()
        with torch.no_grad():
            for t, v in zip(tensors, state0):
                t.copy_(v)
        for p in params:
            p.grad = None
        _set_python_state(self.model, python0)
        _set_rng_state(rng0)
        loss_g, logits_g = step(x, y)
        same = (all((ge is None) == (p.grad is None) for ge, p in zip(grads_e, params))
                and _same_rng_state(_rng_state(), rng_e))
        if same:
            diffs = [(loss_g != loss_e).any(), (logits_g != logits_e).any()]
            diffs += [(ge != p.grad).any() for ge, p in zip(grads_e, params) if ge is not None]
            diffs += [(t != v).any() for t, v in zip(tensors, state_e)]
            same = not bool(torch.stack(diffs).any())
        if not same:
            raise GraphMismatch(f'training step, batch shape {tuple(x.shape)}')
        return loss_g, logits_g

    def val_forward(self, x: torch.Tensor) -> Optional[torch.Tensor]:
        """
        Graphed eval-mode logits of x (the validation set, or one part of it), or None: run eager.
        Call under no_grad. The logits are a copy: the next replay of the same shape overwrites
        the graph's output.
        """
        if self.off:
            return None
        key = tuple(x.shape)
        graph = self.evals.get(key)
        if graph is None:
            try:
                graph = self._restoring(lambda: _GraphedEval(self.model, x, self._pool()))
            except _NotGraphable as e:
                self._not_graphable(e)
                return None
            self.evals[key] = graph
            # the eager check runs from the state the replay started from (see _verified_step)
            tensors = list(self.model.parameters()) + list(self.model.buffers())
            state0 = [t.detach().clone() for t in tensors]
            out_g = graph(x).clone()
            state_g = [t.detach().clone() for t in tensors]
            with torch.no_grad():
                for t, v in zip(tensors, state0):
                    t.copy_(v)
                same = torch.equal(out_g, self.model(x))
            if not (same and all(torch.equal(t, v) for t, v in zip(tensors, state_g))):
                raise GraphMismatch(f'validation forward, shape {key}')
            return out_g
        return graph(x).clone()

    def close(self, outcome: Optional[str] = None) -> None:
        """Hand p.grad ordinary copies (it may alias graph memory) and release every graph pool.
        Idempotent; outcome ('graphed_fits' or 'mismatches') is recorded in REPORT once."""
        if self.closed:
            return
        self.closed = True
        if outcome is not None:
            _report(self.model, outcome if (outcome != 'graphed_fits' or self.steps) else 'eager_fits')
        if self.steps:
            for p in self.model.parameters():
                if p.grad is not None:
                    p.grad = p.grad.clone()
        self.steps.clear()
        self.evals.clear()
        self.pool = None
        # Released private pools stay reserved (unusable by other GPU processes) until this.
        torch.cuda.empty_cache()
