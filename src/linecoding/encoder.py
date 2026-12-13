"""Encode bits as two constant-voltage chips per bit."""

import numpy as np

from . import _check_scheme


def encode(bits, scheme):
    """Convert a nonempty binary vector into an (n, 2) voltage array."""
    _check_scheme(scheme)
    bits = np.asarray(bits)
    if bits.ndim != 1 or bits.size == 0 or not np.isin(bits, [0, 1]).all():
        raise ValueError("Expected a nonempty one-dimensional binary sequence")
    polar = 2.0 * bits - 1.0
    if scheme == "NRZ-L":
        return np.column_stack((polar, polar))
    toggles = np.cumsum(bits, dtype=np.int64)
    if scheme == "NRZ-I":
        level = np.where(toggles % 2, 1.0, -1.0)
        return np.column_stack((level, level))
    if scheme == "Manchester":
        return np.column_stack((-polar, polar))
    if scheme == "Differential Manchester":
        # Start from a previous level of -1. Zero toggles at the boundary,
        # and the mandatory mid-bit transition toggles for every bit.
        first = np.where(toggles % 2, -1.0, 1.0)
        return np.column_stack((first, -first))
    level = np.sqrt(2) * bits * np.where(toggles % 2, 1.0, -1.0)
    return np.column_stack((level, level))
