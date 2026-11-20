# src/models/fragment/blocks/__init__.py
from src.models.fragment.blocks.convs import (
    AutoEEGEncoderConvBlock,
    AutoFrequencyAwareConvBlock,
    AutoConvBlock,
)
from src.models.fragment.blocks.transformers import (
    AutoTransformerBlock,
    AutoPerformerBlock,
    AutoLlamaTransformerBlock,
    AutoConformerBlock,
)
from src.models.fragment.blocks.tcn import AutoChomp1d, AutoTCNBlock
from src.models.fragment.blocks.primitive import LayerBlock
from src.models.fragment.blocks.init_scope import InitScope
from src.models.fragment.blocks.ops import (
    Permute, Select, Reduce, Reshape,
    EinopsRearrange, EinopsReduce, EinopsRepeat, TensorShapeExpr,
    Square, SafeLog, Abs, Clamp, Scale, Power, Exp, TensorMathExpr,
    SincResample,
)

__all__ = [
    # convs
    'AutoEEGEncoderConvBlock',
    'AutoFrequencyAwareConvBlock',
    'AutoConvBlock',
    # transformers
    'AutoTransformerBlock',
    'AutoPerformerBlock',
    'AutoLlamaTransformerBlock',
    'AutoConformerBlock',
    # tcn
    'AutoChomp1d',
    'AutoTCNBlock',
    # primitive
    'LayerBlock',
    'InitScope',
    # shape ops
    'Permute', 'Select', 'Reduce', 'Reshape',
    'EinopsRearrange', 'EinopsReduce', 'EinopsRepeat', 'TensorShapeExpr',
    # math ops
    'Square', 'SafeLog', 'Abs', 'Clamp', 'Scale', 'Power', 'Exp', 'TensorMathExpr',
    # signal ops
    'SincResample',
]