# src/utils/ablation.py
"""
Generic layer-by-layer ablation for any nn.Module.

ablation(model, x) systematically bypasses each leaf module in the model
and measures the output difference. Works on fragment models, standard
nn.Sequential, or any arbitrary nn.Module hierarchy.

Usage
-----
    from src.utils.ablation import ablation

    ablation(my_model, x, title='MyModel')
"""
from __future__ import annotations

from typing import List, Optional
import torch
import torch.nn as nn


def ablation(
    model:  nn.Module,
    x:      torch.Tensor,
    *,
    title:  str = '',
    print_structural: bool = True,
) -> List[dict]:
    """
    Ablation study via forward hooks — no model modifications required.

    For each leaf module (no children):
    - Shape-preserving (in == out): hooks output → returns input unchanged,
      measures mean absolute difference in the final model output.
    - Shape-changing (Conv, Pool, Reshape, …): marks as 'structural', skips.

    Results are sorted by importance (largest diff first).

    Parameters
    ----------
    model  : Any nn.Module (fragment Chain, nn.Sequential, custom class, …).
    x      : Input batch tensor.
    title  : Optional header for the printed table.
    print_structural : Include structural (shape-changing) rows in output.

    Returns
    -------
    List of dicts with keys:
        path, type, shape_in, shape_out, params, diff, status
    """
    model.eval()
    with torch.no_grad():
        baseline = model(x)

    rows: List[dict] = []

    for path, mod in model.named_modules():
        if list(mod.children()):    # containers — skip, only visit leaves
            continue

        captured: dict = {}

        def _make_hook(cap: dict):
            def _fn(_, inp, out):
                cap['in']  = tuple(inp[0].shape[1:]) if inp else ()
                cap['out'] = tuple(out.shape[1:])
                if cap['in'] == cap['out']:
                    return inp[0]   # bypass: pass input unchanged (Identity)
                # structural block: return None → PyTorch uses the original output
            return _fn

        h = mod.register_forward_hook(_make_hook(captured))
        with torch.no_grad():
            ablated = model(x)
        h.remove()

        shape_in  = captured.get('in',  ())
        shape_out = captured.get('out', ())
        bypassed  = shape_in == shape_out
        diff      = (ablated - baseline).abs().mean().item() if bypassed else None
        n_params  = sum(p.numel() for p in mod.parameters())

        rows.append(dict(
            path=path,
            type=type(mod).__name__,
            shape_in=shape_in,
            shape_out=shape_out,
            params=n_params,
            diff=diff,
            status='ablated' if bypassed else 'structural',
        ))

    ablatable  = sorted([r for r in rows if r['status'] == 'ablated'],
                        key=lambda r: -(r['diff'] or 0.0))
    structural = [r for r in rows if r['status'] == 'structural']

    _print_table(ablatable, structural, title, print_structural)

    return ablatable + structural


def _print_table(
    ablatable:        List[dict],
    structural:       List[dict],
    title:            str,
    print_structural: bool,
) -> None:
    hdr = f'Ablation — {title}' if title else 'Ablation'
    W = 72
    print(f'\n{"=" * W}')
    print(hdr)
    print('=' * W)
    print(f'  {"type":<22}  {"shape_in":>16}  {"shape_out":>14}  {"diff":>9}  {"params":>7}')
    print('  ' + '─' * (W - 2))

    print('  ── ablatable (shape-preserving, sorted by importance) ──')
    for r in ablatable:
        diff_s = f'{r["diff"]:.5f}'
        print(f'  {r["type"]:<22}  {str(r["shape_in"]):>16}  '
              f'{str(r["shape_out"]):>14}  {diff_s:>9}  {r["params"]:>7,}')

    if print_structural:
        print('  ── structural (shape-changing) ──')
        for r in structural:
            print(f'  {r["type"]:<22}  {str(r["shape_in"]):>16}  '
                  f'{str(r["shape_out"]):>14}  {"--":>9}  {r["params"]:>7,}')
