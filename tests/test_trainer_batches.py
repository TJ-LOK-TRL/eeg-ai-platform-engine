# tests/test_trainer_batches.py
"""
Trainer._shuffled_batches must be a drop-in for DataLoader(TensorDataset(X, y), batch_size,
shuffle=True): same batches bit-for-bit, same order, and the same global RNG state afterwards
(full epochs and a single next(), as the trainer's epoch-0 debug line does), so any training
run gives the same result as before the switch.
"""

import random

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.training.trainer import _shuffled_batches

_DEVICES = [torch.device('cpu')] + ([torch.device('cuda')] if torch.cuda.is_available() else [])


def _rng_state():
    state = [torch.get_rng_state(), random.getstate(), np.random.get_state()[1]]
    if torch.cuda.is_available():
        state.append(torch.cuda.get_rng_state())
    return state


def _same_rng(a, b):
    return (torch.equal(a[0], b[0]) and a[1] == b[1] and np.array_equal(a[2], b[2])
            and (len(a) == 3 or torch.equal(a[3], b[3])))


def _data(n, device):
    g = torch.Generator().manual_seed(n)
    X = torch.randn(n, 3, 17, generator=g).to(device)
    y = torch.randint(0, 4, (n,), generator=g).to(device)
    return X, y


@pytest.mark.parametrize('device', _DEVICES, ids=str)
@pytest.mark.parametrize('n,batch_size', [(150, 64), (128, 64), (7, 64), (1, 1), (101, 1), (64, 200)])
def test_epochs_match_dataloader(device, n, batch_size):
    X, y = _data(n, device)
    torch.manual_seed(3)
    ref = [list(DataLoader(TensorDataset(X, y), batch_size=batch_size, shuffle=True)) for _ in range(3)]
    ref_state = _rng_state()
    torch.manual_seed(3)
    new = [list(_shuffled_batches(X, y, batch_size)) for _ in range(3)]
    assert _same_rng(ref_state, _rng_state())
    for ref_epoch, new_epoch in zip(ref, new):
        assert len(ref_epoch) == len(new_epoch) == -(-n // batch_size)
        for (xr, yr), (xn, yn) in zip(ref_epoch, new_epoch):
            assert xr.device == xn.device and xr.dtype == xn.dtype and yr.dtype == yn.dtype
            assert torch.equal(xr, xn) and torch.equal(yr, yn)


@pytest.mark.parametrize('device', _DEVICES, ids=str)
@pytest.mark.parametrize('n,batch_size', [(150, 64), (128, 64), (7, 64)])
def test_drop_last_matches_dataloader(device, n, batch_size):
    X, y = _data(n, device)
    torch.manual_seed(3)
    ref = [list(DataLoader(TensorDataset(X, y), batch_size=batch_size, shuffle=True, drop_last=True)) for _ in range(2)]
    ref_state = _rng_state()
    torch.manual_seed(3)
    new = [list(_shuffled_batches(X, y, batch_size, drop_last=True)) for _ in range(2)]
    assert _same_rng(ref_state, _rng_state())
    for ref_epoch, new_epoch in zip(ref, new):
        assert len(ref_epoch) == len(new_epoch) == n // batch_size
        assert all(torch.equal(xr, xn) and torch.equal(yr, yn) for (xr, yr), (xn, yn) in zip(ref_epoch, new_epoch))


@pytest.mark.parametrize('device', _DEVICES, ids=str)
def test_single_next_matches_dataloader(device):
    X, y = _data(150, device)
    torch.manual_seed(5)
    xr, yr = next(iter(DataLoader(TensorDataset(X, y), batch_size=64, shuffle=True)))
    after_ref = torch.randn(4)
    torch.manual_seed(5)
    xn, yn = next(_shuffled_batches(X, y, 64))
    after_new = torch.randn(4)
    assert torch.equal(xr, xn) and torch.equal(yr, yn) and torch.equal(after_ref, after_new)
