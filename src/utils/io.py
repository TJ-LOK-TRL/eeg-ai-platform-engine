# src/utils/io.py
"""
Generic file I/O utilities — atomic writes, JSON serialisation helpers and
YAML config loading.

These primitives are shared across the codebase wherever crash-safe file
writing or numpy-aware JSON serialisation is needed (e.g. src/benchmark/cache.py,
src/evaluation/seeded/cache.py).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Union


def load_yaml(path_or_dict: Union[str, Path, Dict[str, Any]], what: str = 'YAML') -> Any:
    """
    Return an already-loaded dict unchanged, or parse a YAML file.

    Shared by the per-domain YAML loaders. `what` names the file in the
    FileNotFoundError message (e.g. 'Experiment YAML'). The parsed value is
    returned as-is: callers validate that it is a mapping.
    """
    if isinstance(path_or_dict, dict):
        return path_or_dict
    import yaml  # local import - keeps this module importable without PyYAML
    p = Path(path_or_dict)
    if not p.exists():
        raise FileNotFoundError(f'{what} not found: {p}')
    with open(p, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

def json_default(obj: Any) -> Any:
    """
    JSON serialisation fallback for types not handled by the standard library.
    Pass as the `default` argument to json.dumps / json.dump.
    """
    import numpy as np  # local import - keeps this module importable without numpy
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)

def atomic_write_json(path: Path, payload: Dict[str, Any], *, indent: int = 2) -> None:
    """
    Write a JSON payload to *path* atomically via a sibling .tmp file.

    rename(2) is atomic on Linux/macOS: the destination either contains the
    full payload or does not exist — there is no intermediate corrupt state.
    Safe for single-process use; for multi-process writes each process must
    write to a distinct path.

    Parameters
    ----------
    path : Path
        Final destination file. Parent directory must already exist.
    payload : dict
        JSON-serialisable payload. Numpy scalars and arrays are handled via
        json_default.
    indent : int
        JSON indentation level (default 2).
    """
    tmp = path.with_suffix('.tmp')
    tmp.write_text(
        json.dumps(payload, indent=indent, default=json_default),
        encoding='utf-8',
    )
    tmp.rename(path)