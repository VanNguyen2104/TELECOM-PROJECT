"""Waveform sampling, optional filtering, and AWGN."""

import numpy as np
from scipy import signal


def waveform(chips, samples_per_bit):
    if samples_per_bit < 2 or samples_per_bit % 2:
        raise ValueError("Samples per bit must be a positive even integer")
    return np.repeat(chips.ravel(), samples_per_bit // 2)


def receive(clean, samples_per_bit, ebn0_db, rng, lowpass=None):
    """Add white noise after optional transmit-waveform filtering."""
    if lowpass is not None:
        clean = signal.oaconvolve(clean, lowpass, mode="same")
    gamma = 10.0 ** (ebn0_db / 10)
    return clean + rng.normal(0, np.sqrt(samples_per_bit / (2 * gamma)), len(clean))
