"""AWGN channel, PSD estimation, and channel capacity helpers for Topic 1."""

import numpy as np
from scipy.signal import welch


def awgn_channel(
    waveform: np.ndarray,
    eb_n0_db: float,
    samples_per_bit: int = 8,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Add real white Gaussian noise corresponding to a given Eb/N0 (in dB)."""
    x = np.asarray(waveform, dtype=float)
    if x.ndim != 1 or x.size == 0:
        raise ValueError("waveform must be a non-empty 1D array.")
    if samples_per_bit < 1:
        raise ValueError("samples_per_bit must be >= 1.")

    generator = rng if rng is not None else np.random.default_rng()
    # Average energy per bit in discrete samples: E_b = mean(x^2) * samples_per_bit
    eb = float(np.mean(x**2)) * samples_per_bit
    eb_n0_linear = 10.0 ** (eb_n0_db / 10.0)
    n0 = eb / eb_n0_linear
    # For real baseband AWGN with one-sided PSD N0, sample noise variance is N0 / 2
    noise_sigma = np.sqrt(n0 / 2.0)
    noise = generator.normal(loc=0.0, scale=noise_sigma, size=x.shape)
    return x + noise


def compute_psd_welch(
    waveform: np.ndarray,
    bit_rate: float = 1.0,
    samples_per_bit: int = 8,
    nperseg: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate power spectral density (W/Hz) using Welch's method."""
    x = np.asarray(waveform, dtype=float)
    fs = bit_rate * samples_per_bit
    seg_len = nperseg if nperseg is not None else min(256, x.size)
    freqs, psd = welch(x, fs=fs, nperseg=seg_len)
    return freqs, psd


def nyquist_capacity_bps(bandwidth_hz: float, levels: int = 2) -> float:
    """Compute Nyquist maximum data rate (bps) for M signal levels."""
    if bandwidth_hz <= 0 or levels < 2:
        raise ValueError("bandwidth_hz must be > 0 and levels must be >= 2.")
    return 2.0 * bandwidth_hz * np.log2(levels)


def shannon_capacity_bps(bandwidth_hz: float, snr_linear: float) -> float:
    """Compute Shannon-Hartley channel capacity (bps) given linear SNR."""
    if bandwidth_hz <= 0 or snr_linear < 0:
        raise ValueError("bandwidth_hz must be > 0 and snr_linear must be >= 0.")
    return bandwidth_hz * np.log2(1.0 + snr_linear)
