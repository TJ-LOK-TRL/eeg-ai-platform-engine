# src/models/fragment/__init__.py
from src.models.fragment.core import (
    AutoBlock, AutoBlockBase, Chain, Parallel, Group,
    InShape, StepInfo, inspect,
    MergeBlock, MergeBlockBase, Merge,
)
from src.models.fragment.explore import Slot, XChain, XParallel, XGroup
from src.models.fragment.blocks import (
    AutoEEGEncoderConvBlock,
    AutoFrequencyAwareConvBlock,
    AutoConvBlock,
    AutoTransformerBlock,
    AutoPerformerBlock,
    AutoLlamaTransformerBlock,
    AutoConformerBlock,
    AutoTCNBlock,
    LayerBlock,
    InitScope,
    Permute, Select, Reduce, Reshape,
    EinopsRearrange, EinopsReduce, EinopsRepeat, TensorShapeExpr,
    Square, SafeLog, Abs, Clamp, Scale, Power, Exp, TensorMathExpr,
    SincResample,
)

__all__ = [
    # core — single-input protocol + base
    'AutoBlock', 'AutoBlockBase',
    # core — multi-input protocol + base (Phase 2)
    'MergeBlock', 'MergeBlockBase', 'Merge',
    # compositors
    'Chain', 'Parallel', 'Group',
    # types / utilities
    'InShape', 'StepInfo', 'inspect',
    # explore
    'Slot', 'XChain', 'XParallel', 'XGroup',
    # convs
    'AutoEEGEncoderConvBlock',
    'AutoFrequencyAwareConvBlock',
    'AutoConvBlock',
    # transformers
    'AutoTransformerBlock',
    'AutoPerformerBlock',
    'AutoLlamaTransformerBlock',
    'AutoConformerBlock',
    # TCN
    'AutoTCNBlock',
    # primitive
    'LayerBlock',
    'InitScope',
    # shape ops
    'Permute', 'Select', 'Reduce', 'Reshape',
    'EinopsRearrange', 'TensorShapeExpr',
    # math ops
    'Square', 'SafeLog', 'Abs', 'Clamp', 'Scale', 'Power', 'Exp', 'TensorMathExpr',
    # signal ops
    'SincResample',
]
