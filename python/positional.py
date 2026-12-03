"""Sinusoidal positional encoding from Vaswani et al. 2017, section 3.5.

PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))

For each sin/cos pair, shifting the position by k is a rotation by a fixed
angle. The 2 by 2 matrix depends on k and the pair, not on pos.
"""

import numpy as np


def pe_matrix(n_pos, d_model):
    if d_model % 2:
        raise ValueError("d_model must be even")
    pos = np.arange(n_pos)[:, None].astype(float)
    pair = np.arange(d_model // 2)[None, :].astype(float)
    angles = pos / (10000 ** (2 * pair / d_model))
    pe = np.zeros((n_pos, d_model))
    pe[:, 0::2] = np.sin(angles)
    pe[:, 1::2] = np.cos(angles)
    return pe


def rotation_matrix(k, pair_index, d_model):
    """Return the 2 by 2 matrix that takes PE(pos) to PE(pos+k) for one pair."""
    theta = k / (10000 ** (2 * pair_index / d_model))
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, s], [-s, c]]), theta


def wavelength(pair_index, d_model=512):
    """Positions per full turn of one hand. 2π × 10000^(2i/d)."""
    return 2 * np.pi * 10000 ** (2 * pair_index / d_model)
