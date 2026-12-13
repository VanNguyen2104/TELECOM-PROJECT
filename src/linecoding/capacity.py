"""Theoretical Nyquist and Shannon channel limits."""

import numpy as np
from scipy import signal

from .channel import waveform
from .encoder import encode
from .metrics import summarize


def limits(bandwidth_hz, snr_db, levels):
    """Nyquist and Shannon rates in bit/s. SNR here is channel SNR."""
    bandwidth_hz = np.asarray(bandwidth_hz, dtype=float)
    snr_db = np.asarray(snr_db, dtype=float)
    if (not np.isfinite(bandwidth_hz).all() or np.any(bandwidth_hz <= 0)
            or not np.isfinite(snr_db).all() or not isinstance(levels, (int, np.integer))
            or levels < 2):
        raise ValueError("Use positive finite bandwidth, finite SNR, and integer levels >= 2")
    nyquist = 2 * bandwidth_hz * np.log2(levels)
    log_snr = snr_db * (np.log(10) / 10)
    shannon = bandwidth_hz * np.logaddexp(0, log_snr) / np.log(2)
    return nyquist, shannon


def measure_rate_ber(bandwidth, snrs, rates, seeds, samples_per_bit, bits_per_trial):
    """Measure NRZ-L BER after a low-pass channel and coherent bit averaging."""
    guard = 8
    trial_ber = np.empty((len(seeds), len(snrs), len(rates)))
    linear_snr = 10.0 ** (np.asarray(snrs) / 10)
    for rate_index, rate in enumerate(rates):
        sample_rate = samples_per_bit * rate
        taps = signal.firwin(129, bandwidth, fs=sample_rate)
        # Eb/N0 = SNR * bandwidth / bit rate. After averaging a bit's
        # independent noise samples, the noise variance is 1 / (2 * Eb/N0).
        noise_scale = np.sqrt(rate / (2 * bandwidth * linear_snr))
        for seed_index, seed in enumerate(seeds):
            rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
            bits = rng.integers(0, 2, bits_per_trial + 2 * guard, dtype=np.uint8)
            transmitted = waveform(encode(bits, "NRZ-L"), samples_per_bit)
            filtered = signal.oaconvolve(transmitted, taps, mode="same")
            observations = filtered.reshape(len(bits), samples_per_bit).mean(axis=1)[guard:-guard]
            standard_noise = rng.standard_normal(bits_per_trial)
            symbols = bits[guard:-guard].astype(bool)
            decisions = observations + noise_scale[:, None] * standard_noise >= 0
            trial_ber[seed_index, :, rate_index] = np.mean(decisions != symbols, axis=1)
    return summarize(trial_ber)


def select_achieved_rates(rates, ber_upper, target):
    """Select the highest measured passing rate at each SNR, or zero."""
    return np.max(np.where(ber_upper <= target, rates, 0.0), axis=1)
