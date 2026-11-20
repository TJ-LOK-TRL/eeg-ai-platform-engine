from __future__ import annotations

import matplotlib.pyplot as plt
import matplotlib as mpl


# ── Colour palettes ───────────────────────────────────────────────────────────

# One colour per EEG frequency band
BAND_COLOURS: dict[str, str] = {
    'delta': '#4C72B0',
    'theta': '#55A868',
    'alpha': '#C44E52',
    'beta':  '#8172B2',
    'gamma': '#CCB974',
}

# Sequential palette for multi-channel / multi-subject plots
CHANNEL_PALETTE: str = 'tab20'
SUBJECT_PALETTE: str = 'Set2'


# ── Default rc params ─────────────────────────────────────────────────────────

EEG_STYLE: dict = {
    'figure.facecolor':  'white',
    'axes.facecolor':    'white',
    'axes.grid':         True,
    'grid.alpha':        0.3,
    'grid.linestyle':    '--',
    'axes.spines.top':   False,
    'axes.spines.right': False,
    'font.size':         11,
    'axes.titlesize':    13,
    'axes.labelsize':    11,
    'legend.frameon':    False,
}


def apply_style() -> None:
    '''Apply the EEG visualization style globally.'''
    mpl.rcParams.update(EEG_STYLE)


def get_band_colour(band: str) -> str:
    '''Return the canonical colour for a frequency band.'''
    return BAND_COLOURS.get(band.lower(), '#333333')


def get_channel_colours(n: int) -> list[str]:
    '''Return n colours from the channel palette.'''
    cmap = plt.get_cmap(CHANNEL_PALETTE)
    return [mpl.colors.to_hex(cmap(i / max(n - 1, 1))) for i in range(n)]