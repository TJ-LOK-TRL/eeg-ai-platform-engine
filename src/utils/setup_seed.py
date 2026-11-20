import random
import numpy as np
import torch

def set_global_seed(seed: int = 42, seed_cuda: bool = True) -> None:
    """
    seed_cuda: classical (sklearn/mrmr) models never read torch's CUDA RNG
    state, so seeding it for them is pure dead weight - pass
    seed_cuda=False when this run/process will never touch a GPU model.
    Defaults to True so every other existing call site is unaffected.

    Note: torch.cuda.manual_seed_all() itself is lazy (torch's
    _lazy_call) and does NOT force real CUDA context creation on its own -
    verified directly against this torch version. It only matters if this
    same process later triggers a real CUDA op some other way, in which
    case the deferred seed call would otherwise fire pointlessly.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if seed_cuda:
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# Baseline default at import time only - always overwritten by an explicit
# set_global_seed(seed, ...) call before any real run. seed_cuda=False here
# since a plain import should never have an opinion on GPU RNG state.
set_global_seed(42, seed_cuda=False)