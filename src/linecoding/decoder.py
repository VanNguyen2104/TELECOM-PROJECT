"""Decode averaged half-bit voltage observations."""

import numpy as np

from . import _check_scheme


def decode(chips, scheme):
    """Hard-decision decoder using one averaged observation per half-bit."""
    _check_scheme(scheme)
    chips = np.asarray(chips, dtype=float)
    if chips.ndim != 2 or chips.shape[1] != 2 or not len(chips):
        raise ValueError("Expected a nonempty (n, 2) array of chip observations")
    first, second = chips.T
    average = (first + second) / 2
    if scheme == "NRZ-L":
        decisions = average >= 0
    elif scheme == "NRZ-I":
        positive = average >= 0
        decisions = positive != np.r_[False, positive[:-1]]
    elif scheme == "Manchester":
        decisions = second >= first
    elif scheme == "Differential Manchester":
        decisions = (first >= 0) == np.r_[False, second[:-1] >= 0]
    else:
        decisions = np.abs(average) >= np.sqrt(2) / 2
    return decisions.astype(np.uint8)
