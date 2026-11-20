# src/preprocessing/transforms/augmentation.py
# Backward-compat shim — use src.augmentation.* directly.

from src.augmentation import (
    GaussianNoiseAugmentation,
    TimeShiftAugmentation,
    ChannelDropoutAugmentation,
    SlidingWindowAugmentation,
)


class EEGAugmentation:
    """
    Backward-compat factory. Use the specific classes from src.augmentation instead:
        GaussianNoiseAugmentation, TimeShiftAugmentation,
        ChannelDropoutAugmentation, SlidingWindowAugmentation.
    """

    def __new__(
        cls,
        strategy:      str,
        noise_std:     float = 0.1,
        max_shift:     int   = 50,
        dropout_prob:  float = 0.1,
        window_size:   int   = None,
        window_stride: int   = 32,
        random_state:  int   = 42,
    ):
        if strategy == 'gaussian_noise':
            return GaussianNoiseAugmentation(noise_std=noise_std, random_state=random_state)
        if strategy == 'time_shift':
            return TimeShiftAugmentation(max_shift=max_shift, random_state=random_state)
        if strategy == 'channel_dropout':
            return ChannelDropoutAugmentation(dropout_prob=dropout_prob, random_state=random_state)
        if strategy == 'sliding_window':
            if window_size is None:
                raise ValueError('SlidingWindowAugmentation requires window_size.')
            return SlidingWindowAugmentation(
                window_size=window_size,
                window_stride=window_stride,
                random_state=random_state,
            )
        raise ValueError(f'Unknown augmentation strategy: {strategy!r}')
