from src.augmentation.base             import BaseAugmentation
from src.augmentation.gaussian_noise   import GaussianNoiseAugmentation
from src.augmentation.time_shift       import TimeShiftAugmentation
from src.augmentation.channel_dropout  import ChannelDropoutAugmentation
from src.augmentation.sliding_window   import SlidingWindowAugmentation
from src.augmentation.random_crop      import RandomCropAugmentation
from src.augmentation.random_erasing   import RandomErasingAugmentation
from src.augmentation.mixup            import MixupAugmentation

__all__ = [
    'BaseAugmentation',
    'GaussianNoiseAugmentation',
    'TimeShiftAugmentation',
    'ChannelDropoutAugmentation',
    'SlidingWindowAugmentation',
    'RandomCropAugmentation',
    'RandomErasingAugmentation',
    'MixupAugmentation',
]
